//! Excel C API (`XLOPER12`) marshaling, registration, and DLL memory lifecycle helpers.

use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::Mutex;

use reserving_kernels::Triangle;
use reserving_kernels::deterministic::ldf::LdfSelectionMethod;
use reserving_kernels::deterministic::tail::Tail;

const XLTYPE_NUM: u32 = 0x0001;
const XLTYPE_STR: u32 = 0x0002;
const XLTYPE_BOOL: u32 = 0x0004;
const XLTYPE_ERR: u32 = 0x0010;
const XLTYPE_MULTI: u32 = 0x0040;
const XLTYPE_MISSING: u32 = 0x0080;
const XLTYPE_NIL: u32 = 0x0100;
const XLTYPE_INT: u32 = 0x0800;
const XL_BIT_XL_FREE: u32 = 0x1000;
const XL_BIT_DLL_FREE: u32 = 0x4000;

pub const XLERR_VALUE: i32 = 15;
pub const XLERR_NUM: i32 = 36;
/// `#N/A`: returned for an empty result range (Excel has no 0-row array).
pub const XLERR_NA: i32 = 42;
/// Maximum characters in an `XLOPER12` string (Excel 2007+).
const XL_MAX_STRING_UNITS: usize = 32_767;

/// Typed cell for mixed-content Excel array returns (`return_table`).
pub enum XlCell {
    Num(f64),
    Str(String),
    Blank,
}

const XL_FREE: i32 = 0x4000;
const XL_GET_NAME: i32 = 0x4009;
const XLF_SET_NAME: i32 = 88;
const XLF_REGISTER: i32 = 149;
const XLF_UNREGISTER: i32 = 201;
const MAX_DIM: i32 = 512;

// The layout and callback signature come from XLCALL.H and XLCALL.CPP in the
// Microsoft Excel XLL SDK. Only the value variants used by this adapter are named.
#[repr(C)]
pub struct Xloper12 {
    value: XlValue,
    kind: u32,
}

#[repr(C)]
union XlValue {
    number: f64,
    integer: i32,
    string: *mut u16,
    array: XlArray,
    _storage: [u64; 3],
}

#[derive(Clone, Copy)]
#[repr(C)]
struct XlArray {
    cells: *mut Xloper12,
    rows: i32,
    cols: i32,
}

const _: () = {
    assert!(size_of::<Xloper12>() == 32);
    assert!(align_of::<Xloper12>() == 8);
    assert!(std::mem::offset_of!(Xloper12, kind) == 24);
};

impl Xloper12 {
    fn number(number: f64) -> Self {
        Self {
            value: XlValue { number },
            kind: XLTYPE_NUM,
        }
    }

    fn nil() -> Self {
        Self {
            value: XlValue { integer: 0 },
            kind: XLTYPE_NIL,
        }
    }

    fn kind(&self) -> u32 {
        self.kind & !(XL_BIT_XL_FREE | XL_BIT_DLL_FREE)
    }

    fn is_omitted(&self) -> bool {
        matches!(self.kind(), XLTYPE_MISSING | XLTYPE_NIL)
    }

    fn read_number(&self) -> Result<f64, i32> {
        match self.kind() {
            // SAFETY: Each tag selects the corresponding union member.
            XLTYPE_NUM => Ok(unsafe { self.value.number }),
            // SAFETY: xltypeInt and xltypeErr both use an i32 value.
            XLTYPE_INT => Ok(f64::from(unsafe { self.value.integer })),
            // SAFETY: xltypeErr uses the integer member for the error code.
            XLTYPE_ERR => Err(unsafe { self.value.integer }),
            _ => Err(XLERR_VALUE),
        }
    }

    fn read_string(&self) -> Result<String, i32> {
        match self.kind() {
            XLTYPE_STR => {
                // SAFETY: xltypeStr selects the length-prefixed UTF-16 string pointer.
                let ptr = unsafe { self.value.string };
                if ptr.is_null() {
                    return Err(XLERR_VALUE);
                }
                // SAFETY: Excel prefixes XLOPER12 strings with a u16 character count.
                let len = usize::from(unsafe { *ptr });
                // SAFETY: `ptr.add(1)` points to `len` initialized UTF-16 code units.
                let units = unsafe { std::slice::from_raw_parts(ptr.add(1), len) };
                String::from_utf16(units).map_err(|_| XLERR_VALUE)
            }
            // SAFETY: xltypeErr uses the integer member for the error code.
            XLTYPE_ERR => Err(unsafe { self.value.integer }),
            _ => Err(XLERR_VALUE),
        }
    }

    fn owned_string(text: &str) -> Self {
        let mut units: Vec<u16> = std::iter::once(0)
            .chain(text.encode_utf16().take(XL_MAX_STRING_UNITS))
            .collect();
        // The unit limit can split a supplementary character in half.
        if units.last().is_some_and(|u| (0xD800..=0xDBFF).contains(u)) {
            units.pop();
        }
        units[0] = (units.len() - 1) as u16;
        let boxed: Box<[u16]> = units.into_boxed_slice();
        Self {
            value: XlValue {
                string: Box::into_raw(boxed).cast(),
            },
            kind: XLTYPE_STR,
        }
    }

    pub fn return_array<const COLS: usize>(rows: Vec<[f64; COLS]>) -> *mut Self {
        let row_count = rows.len();
        let flat: Vec<f64> = rows.into_iter().flatten().collect();
        Self::return_matrix(row_count, COLS, flat)
    }

    pub fn return_matrix(rows: usize, cols: usize, cells: Vec<f64>) -> *mut Self {
        if rows == 0 || cols == 0 {
            return Self::return_error(XLERR_NA);
        }
        let (Ok(row_count), Ok(col_count)) = (i32::try_from(rows), i32::try_from(cols)) else {
            return Self::return_error(XLERR_NUM);
        };
        if rows.checked_mul(cols) != Some(cells.len()) {
            return Self::return_error(XLERR_NUM);
        }
        let cells: Box<[_]> = cells.into_iter().map(Self::number).collect();
        Box::into_raw(Box::new(Self {
            value: XlValue {
                array: XlArray {
                    cells: Box::into_raw(cells).cast(),
                    rows: row_count,
                    cols: col_count,
                },
            },
            kind: XLTYPE_MULTI | XL_BIT_DLL_FREE,
        }))
    }

    pub fn return_table(rows: usize, cols: usize, cells: Vec<XlCell>) -> *mut Self {
        if rows == 0 || cols == 0 {
            return Self::return_error(XLERR_NA);
        }
        let (Ok(row_count), Ok(col_count)) = (i32::try_from(rows), i32::try_from(cols)) else {
            return Self::return_error(XLERR_NUM);
        };
        if rows.checked_mul(cols) != Some(cells.len()) {
            return Self::return_error(XLERR_NUM);
        }
        let cells: Box<[_]> = cells
            .into_iter()
            .map(|cell| match cell {
                XlCell::Num(v) => Self::number(v),
                XlCell::Str(s) => Self::owned_string(&s),
                XlCell::Blank => Self::nil(),
            })
            .collect();
        Box::into_raw(Box::new(Self {
            value: XlValue {
                array: XlArray {
                    cells: Box::into_raw(cells).cast(),
                    rows: row_count,
                    cols: col_count,
                },
            },
            kind: XLTYPE_MULTI | XL_BIT_DLL_FREE,
        }))
    }

    pub fn return_error(error: i32) -> *mut Self {
        Box::into_raw(Box::new(Self {
            value: XlValue { integer: error },
            kind: XLTYPE_ERR | XL_BIT_DLL_FREE,
        }))
    }
}

/// # Safety
/// A string must be a live, exclusively owned result of `owned_string`.
/// Its buffer must never be accessed again after this call.
unsafe fn free_result_string(cell: &Xloper12) {
    if cell.kind() != XLTYPE_STR {
        return;
    }
    // SAFETY: The string tag selects the UTF-16 pointer.
    let ptr = unsafe { cell.value.string };
    if !ptr.is_null() {
        // SAFETY: The prefix excludes itself from the boxed slice length.
        let total_units = usize::from(unsafe { *ptr }) + 1;
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, total_units);
        // SAFETY: The caller transfers exclusive ownership of the original allocation.
        drop(unsafe { Box::from_raw(slice) });
    }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn xlAutoFree12(result: *mut Xloper12) {
    let _ = std::panic::catch_unwind(|| {
        if result.is_null() {
            return;
        }
        // SAFETY: Excel calls this once for each value returned with xlbitDLLFree.
        let result = unsafe { Box::from_raw(result) };
        if result.kind() == XLTYPE_MULTI {
            // SAFETY: xltypeMulti selects the array member allocated in return_matrix/return_table.
            let array = unsafe { result.value.array };
            if !array.cells.is_null()
                && array.rows >= 0
                && array.cols >= 0
                && let Some(len) = (array.rows as usize).checked_mul(array.cols as usize)
            {
                let cells_ptr = std::ptr::slice_from_raw_parts_mut(array.cells, len);
                // SAFETY: The original slice allocation belongs to this result alone.
                let cells = unsafe { Box::from_raw(cells_ptr) };
                for cell in cells.iter() {
                    // SAFETY: return_table allocates a distinct buffer per string cell.
                    unsafe { free_result_string(cell) };
                }
            }
        } else {
            // SAFETY: Excel transfers the standalone DLL-owned result back once.
            unsafe { free_result_string(&result) };
        }
    });
}

/// Marshal a square or ragged/rectangular Excel range into a validated [`Triangle`].
///
/// Each origin row must begin with one or more finite non-negative numeric cells
/// followed only by blank (`XLTYPE_NIL`) cells. Interior gaps or non-numeric cells
/// return `#VALUE!`; negative or non-finite values return `#NUM!`.
pub unsafe fn triangle(input: *const Xloper12) -> Result<Triangle, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.kind() != XLTYPE_MULTI {
        return Err(input.read_number().err().unwrap_or(XLERR_VALUE));
    }
    // SAFETY: xltypeMulti selects the array member.
    let array = unsafe { input.value.array };
    if !(2..=MAX_DIM).contains(&array.rows)
        || !(2..=MAX_DIM).contains(&array.cols)
        || array.cells.is_null()
    {
        return Err(XLERR_VALUE);
    }
    let n_origins = array.rows as usize;
    let n_devs = array.cols as usize;
    let total = n_origins.checked_mul(n_devs).ok_or(XLERR_VALUE)?;
    // SAFETY: Excel provides `rows * cols` initialized cells, valid until this call returns.
    let cells = unsafe { std::slice::from_raw_parts(array.cells, total) };
    let mut data = Vec::with_capacity(total);
    for row_cells in cells.chunks_exact(n_devs) {
        let mut seen_blank = false;
        let mut row_observed = 0usize;
        for cell in row_cells {
            if cell.kind() == XLTYPE_NIL {
                seen_blank = true;
                data.push(f64::NAN);
            } else if seen_blank {
                // Propagate an explicit Excel error cell; otherwise reject interior gap.
                return Err(cell.read_number().err().unwrap_or(XLERR_VALUE));
            } else {
                let value = cell.read_number()?;
                // Only an actual Excel blank can mark the end of the row.
                if !value.is_finite() {
                    return Err(XLERR_NUM);
                }
                data.push(value);
                row_observed += 1;
            }
        }
        if row_observed == 0 {
            return Err(XLERR_VALUE);
        }
    }
    Triangle::from_flat(n_origins, n_devs, data).map_err(|_| XLERR_NUM)
}

/// Marshal a square or ragged incremental Excel range into a cumulative [`Triangle`].
pub unsafe fn incremental_triangle(input: *const Xloper12) -> Result<Triangle, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.kind() != XLTYPE_MULTI {
        return Err(input.read_number().err().unwrap_or(XLERR_VALUE));
    }
    // SAFETY: xltypeMulti selects the array member.
    let array = unsafe { input.value.array };
    if !(2..=MAX_DIM).contains(&array.rows)
        || !(2..=MAX_DIM).contains(&array.cols)
        || array.cells.is_null()
    {
        return Err(XLERR_VALUE);
    }
    let n_origins = array.rows as usize;
    let n_devs = array.cols as usize;
    let total = n_origins.checked_mul(n_devs).ok_or(XLERR_VALUE)?;
    // SAFETY: Excel provides `rows * cols` initialized cells, valid until this call returns.
    let cells = unsafe { std::slice::from_raw_parts(array.cells, total) };
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n_origins);
    for row_cells in cells.chunks_exact(n_devs) {
        let mut seen_blank = false;
        let mut row = Vec::with_capacity(n_devs);
        for cell in row_cells {
            if cell.kind() == XLTYPE_NIL {
                seen_blank = true;
            } else if seen_blank {
                return Err(cell.read_number().err().unwrap_or(XLERR_VALUE));
            } else {
                let value = cell.read_number()?;
                if !value.is_finite() {
                    return Err(XLERR_NUM);
                }
                row.push(value);
            }
        }
        if row.is_empty() {
            return Err(XLERR_VALUE);
        }
        rows.push(row);
    }
    let slices: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    Triangle::from_incremental_rows(&slices).map_err(|_| XLERR_NUM)
}

/// Maximum allowed cell count for XLL `vector_any` / `matrix` marshalling (1,048,576 cells = 8 MiB).
const MAX_XLL_CELLS: usize = 1_048_576;

/// Marshal a 1D Excel range (`N × 1` column or `1 × N` row) of arbitrary length `>= 1`.
pub unsafe fn vector_any(input: *const Xloper12) -> Result<Vec<f64>, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.kind() != XLTYPE_MULTI {
        let v = input.read_number()?;
        return if v.is_finite() {
            Ok(vec![v])
        } else {
            Err(XLERR_NUM)
        };
    }
    // SAFETY: xltypeMulti selects the array member.
    let array = unsafe { input.value.array };
    if array.cells.is_null() || array.rows <= 0 || array.cols <= 0 {
        return Err(XLERR_VALUE);
    }
    if array.rows != 1 && array.cols != 1 {
        return Err(XLERR_VALUE);
    }
    let len = (array.rows as usize)
        .checked_mul(array.cols as usize)
        .ok_or(XLERR_VALUE)?;
    if len > MAX_XLL_CELLS {
        return Err(XLERR_NUM);
    }
    // SAFETY: Excel provides `rows * cols` initialized cells, valid until this call returns.
    let cells = unsafe { std::slice::from_raw_parts(array.cells, len) };
    let mut out = Vec::with_capacity(len);
    for cell in cells {
        let v = cell.read_number()?;
        if !v.is_finite() {
            return Err(XLERR_NUM);
        }
        out.push(v);
    }
    Ok(out)
}

/// Marshal a dense 2D numeric Excel range (`R × C`, `R >= 2`, `C >= 2`) in row-major order.
pub unsafe fn matrix(input: *const Xloper12) -> Result<(usize, usize, Vec<f64>), i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.kind() != XLTYPE_MULTI {
        return Err(input.read_number().err().unwrap_or(XLERR_VALUE));
    }
    // SAFETY: xltypeMulti selects the array member.
    let array = unsafe { input.value.array };
    if array.rows < 2 || array.cols < 2 || array.cells.is_null() {
        return Err(XLERR_VALUE);
    }
    let rows = array.rows as usize;
    let cols = array.cols as usize;
    let total = rows.checked_mul(cols).ok_or(XLERR_VALUE)?;
    if total > MAX_XLL_CELLS {
        return Err(XLERR_NUM);
    }
    // SAFETY: Excel provides `rows * cols` initialized cells, valid until this call returns.
    let cells = unsafe { std::slice::from_raw_parts(array.cells, total) };
    let mut data = Vec::with_capacity(total);
    for cell in cells {
        let v = cell.read_number()?;
        if !v.is_finite() {
            return Err(XLERR_NUM);
        }
        data.push(v);
    }
    Ok((rows, cols, data))
}

/// Marshal a 1D Excel range (`N × 1` column or `1 × N` row) into a `Vec<f64>` of length `expected_len`.
pub unsafe fn vector(input: *const Xloper12, expected_len: usize) -> Result<Vec<f64>, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.kind() != XLTYPE_MULTI {
        if expected_len == 1 {
            let v = input.read_number()?;
            return if v.is_finite() {
                Ok(vec![v])
            } else {
                Err(XLERR_NUM)
            };
        }
        return Err(input.read_number().err().unwrap_or(XLERR_VALUE));
    }
    // SAFETY: xltypeMulti selects the array member.
    let array = unsafe { input.value.array };
    if array.cells.is_null() || array.rows <= 0 || array.cols <= 0 {
        return Err(XLERR_VALUE);
    }
    let is_1d = array.rows == 1 || array.cols == 1;
    let len = (array.rows as usize)
        .checked_mul(array.cols as usize)
        .ok_or(XLERR_VALUE)?;
    if !is_1d || len != expected_len {
        return Err(XLERR_VALUE);
    }
    // SAFETY: Excel provides `rows * cols` initialized cells, valid until this call returns.
    let cells = unsafe { std::slice::from_raw_parts(array.cells, len) };
    let mut out = Vec::with_capacity(len);
    for cell in cells {
        let v = cell.read_number()?;
        if !v.is_finite() {
            return Err(XLERR_NUM);
        }
        out.push(v);
    }
    Ok(out)
}

/// Marshal an optional fixed tail factor (`>= 1.0`, defaults to `1.0`).
pub unsafe fn tail_factor(input: *const Xloper12) -> Result<f64, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.is_omitted() {
        return Ok(1.0);
    }
    let tail = input.read_number()?;
    if tail.is_finite() && tail >= 1.0 {
        Ok(tail)
    } else {
        Err(XLERR_NUM)
    }
}

/// Marshal an optional [`Tail`] (omitted -> `Tail::None`, numeric `>= 1.0` -> `Tail::Fixed`,
/// or string `"bondy" | "gbondy" | "exp" | "invpower" | "weibull"`).
pub unsafe fn tail_spec(input: *const Xloper12) -> Result<Tail, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.is_omitted() {
        return Ok(Tail::None);
    }
    if input.kind() == XLTYPE_STR {
        let text = input.read_string()?;
        return parse_tail_name(&text);
    }
    let tail = input.read_number()?;
    if tail.is_finite() && tail >= 1.0 {
        Ok(Tail::Fixed(tail))
    } else {
        Err(XLERR_NUM)
    }
}

fn parse_tail_name(raw: &str) -> Result<Tail, i32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "none" => Ok(Tail::None),
        "bondy" => Ok(Tail::Bondy),
        "gbondy" | "generalized_bondy" | "generalized-bondy" => Ok(Tail::GeneralizedBondy),
        "exp" | "exponential" => Ok(Tail::Exponential),
        "invpower" | "inverse_power" | "inverse-power" | "sherman" => Ok(Tail::InversePower),
        "weibull" => Ok(Tail::Weibull),
        _ => Err(XLERR_VALUE),
    }
}

/// Marshal an optional [`LdfSelectionMethod`] (omitted -> `VolumeWeighted`, or string
/// `"vw" | "simple" | "median" | "exhilo" | "geo" | "last3" | "last5" | "lastN" | "lastN_simple"`).
pub unsafe fn ldf_method(input: *const Xloper12) -> Result<LdfSelectionMethod, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.is_omitted() {
        return Ok(LdfSelectionMethod::VolumeWeighted);
    }
    let text = input.read_string()?;
    parse_ldf_method(&text)
}

fn parse_ldf_method(raw: &str) -> Result<LdfSelectionMethod, i32> {
    let key = raw.trim().to_ascii_lowercase();
    match key.as_str() {
        "" | "vw" | "volume" | "volume_weighted" => Ok(LdfSelectionMethod::VolumeWeighted),
        "simple" | "avg" | "simple_average" => Ok(LdfSelectionMethod::SimpleAverage),
        "median" | "med" => Ok(LdfSelectionMethod::Median),
        "exhilo" | "ex_hi_lo" | "trimmed" => Ok(LdfSelectionMethod::ExHiLo),
        "geo" | "geometric" => Ok(LdfSelectionMethod::Geometric),
        _ => {
            if let Some(rest) = key.strip_prefix("last") {
                if let Some(n_str) = rest.strip_suffix("_simple") {
                    let n: usize = n_str.parse().map_err(|_| XLERR_VALUE)?;
                    if n == 0 {
                        return Err(XLERR_NUM);
                    }
                    return Ok(LdfSelectionMethod::LastNSimpleAverage { last_n: n });
                }
                let n: usize = rest.parse().map_err(|_| XLERR_VALUE)?;
                if n == 0 {
                    return Err(XLERR_NUM);
                }
                return Ok(LdfSelectionMethod::LastNVolumeWeighted { last_n: n });
            }
            Err(XLERR_VALUE)
        }
    }
}

/// Marshal a required finite scalar `f64`.
pub unsafe fn required_f64(input: *const Xloper12) -> Result<f64, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    let value = input.read_number()?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(XLERR_NUM)
    }
}

/// Marshal an optional finite scalar `f64` (`None` when omitted).
pub unsafe fn opt_f64(input: *const Xloper12) -> Result<Option<f64>, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.is_omitted() {
        return Ok(None);
    }
    let value = input.read_number()?;
    if value.is_finite() {
        Ok(Some(value))
    } else {
        Err(XLERR_NUM)
    }
}

/// Marshal an optional bounded unsigned integer (falls back to `default` when omitted).
pub unsafe fn opt_usize(
    input: *const Xloper12,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.is_omitted() {
        return Ok(default);
    }
    let raw = input.read_number()?;
    let upper_excl = (usize::MAX as u128 + 1) as f64;
    if !raw.is_finite()
        || raw < 0.0
        || raw.fract() != 0.0
        || raw >= upper_excl
        || raw < min as f64
        || raw > max as f64
    {
        return Err(XLERR_NUM);
    }
    let val = raw as usize;
    if val < min || val > max {
        return Err(XLERR_NUM);
    }
    Ok(val)
}

/// Marshal an optional string (trimmed lowercase; `None` when omitted).
pub unsafe fn opt_string(input: *const Xloper12) -> Result<Option<String>, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.is_omitted() {
        return Ok(None);
    }
    Ok(Some(input.read_string()?.trim().to_ascii_lowercase()))
}

/// Marshal an optional boolean (accepts Excel `TRUE`/`FALSE`, numeric `0`/`1`, or `"true"`/`"false"`).
pub unsafe fn opt_bool(input: *const Xloper12, default: bool) -> Result<bool, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.is_omitted() {
        return Ok(default);
    }
    match input.kind() {
        // SAFETY: xltypeBool uses the integer member (0 = FALSE, nonzero = TRUE).
        XLTYPE_BOOL => Ok(unsafe { input.value.integer } != 0),
        XLTYPE_NUM | XLTYPE_INT => {
            let v = input.read_number()?;
            if !v.is_finite() {
                return Err(XLERR_NUM);
            }
            Ok(v != 0.0)
        }
        XLTYPE_STR => match input.read_string()?.trim().to_ascii_lowercase().as_str() {
            "true" | "yes" | "1" => Ok(true),
            "false" | "no" | "0" => Ok(false),
            _ => Err(XLERR_VALUE),
        },
        // SAFETY: xltypeErr uses the integer member for the error code.
        XLTYPE_ERR => Err(unsafe { input.value.integer }),
        _ => Err(XLERR_VALUE),
    }
}

type ProcAddress = unsafe extern "system" fn();
type ExcelCallback = unsafe extern "system" fn(i32, i32, *mut *mut Xloper12, *mut Xloper12) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> Option<ProcAddress>;
}

fn excel_callback() -> Option<ExcelCallback> {
    // SAFETY: A null name requests the process executable module handle.
    let module = unsafe { GetModuleHandleW(null()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: The executable handle is live and the C string is NUL terminated.
    let address = unsafe { GetProcAddress(module, c"MdCallBack12".as_ptr()) }?;
    // SAFETY: MdCallBack12 has the signature specified by the Excel XLL SDK.
    Some(unsafe { std::mem::transmute::<ProcAddress, ExcelCallback>(address) })
}

fn counted_string(text: &str) -> Vec<u16> {
    let mut units: Vec<u16> = std::iter::once(0).chain(text.encode_utf16()).collect();
    units[0] = (units.len() - 1) as u16;
    units
}

fn string_arg(text: &mut [u16]) -> Xloper12 {
    Xloper12 {
        value: XlValue {
            string: text.as_mut_ptr(),
        },
        kind: XLTYPE_STR,
    }
}

#[cfg(test)]
mod tests;

struct Function {
    export: &'static str,
    signature: &'static str,
    name: &'static str,
    arguments: &'static str,
    help: &'static str,
}

const FUNCTIONS: [Function; 51] = [
    // 1. Triangle Transforms, Development Factors, Preprocessing & Cashflows (9)
    Function {
        export: "rk_xll_ldfs",
        signature: "QQQQ$",
        name: "RK.LDFS",
        arguments: "triangle,method,tail",
        help: "Age-to-age LDFs, CDFs, and % reported (method: vw|simple|median|exhilo|geo|lastN).",
    },
    Function {
        export: "rk_xll_tail_fit",
        signature: "QQQ$",
        name: "RK.TAIL_FIT",
        arguments: "triangle,curve",
        help: "Fit parametric tail factor [tail, intercept, slope, R^2] (bondy|gbondy|exp|invpower|weibull).",
    },
    Function {
        export: "rk_xll_project_triangle",
        signature: "QQQQ$",
        name: "RK.PROJECT_TRIANGLE",
        arguments: "triangle,tail,method",
        help: "Squared-off completed cumulative triangle (adds ultimate column when tail != 1.0).",
    },
    Function {
        export: "rk_xll_incremental",
        signature: "QQ$",
        name: "RK.INCREMENTAL",
        arguments: "triangle",
        help: "Convert cumulative triangle to incremental triangle (blanks in unobserved cells).",
    },
    Function {
        export: "rk_xll_cumulative",
        signature: "QQ$",
        name: "RK.CUMULATIVE",
        arguments: "incremental_triangle",
        help: "Convert incremental triangle to cumulative triangle (blanks in unobserved cells).",
    },
    Function {
        export: "rk_xll_cashflows",
        signature: "QQQQ$",
        name: "RK.CASHFLOWS",
        arguments: "triangle,tail,method",
        help: "Future calendar-year expected payout schedule [year_offset, payment, cum_pct_paid].",
    },
    Function {
        export: "rk_xll_trend",
        signature: "QQQQ$",
        name: "RK.TREND",
        arguments: "triangle,origin_factors,retrend",
        help: "Detrend (default) or retrend a cumulative triangle by origin-level trend factors.",
    },
    Function {
        export: "rk_xll_layer_triangle",
        signature: "QQQQ$",
        name: "RK.LAYER_TRIANGLE",
        arguments: "triangle,attachment,limit",
        help: "Cap (att=0, limit), excess (att>0, omit limit), or layer (limit xs att) a triangle.",
    },
    Function {
        export: "rk_xll_onlevel",
        signature: "QQQ$",
        name: "RK.ONLEVEL",
        arguments: "premium,onlevel_factors",
        help: "On-level earned premium vector + total row.",
    },
    // 2. Deterministic Reserving & LAE (13)
    Function {
        export: "rk_xll_chain_ladder",
        signature: "QQQQ$",
        name: "RK.CHAIN_LADDER",
        arguments: "triangle,tail,method",
        help: "Chain Ladder [ultimate, reserve] by origin + total row (supports ragged triangles).",
    },
    Function {
        export: "rk_xll_bf",
        signature: "QQQQQ$",
        name: "RK.BF",
        arguments: "triangle,expected_ultimates,tail,method",
        help: "Bornhuetter-Ferguson [ultimate, reserve] by origin + total row.",
    },
    Function {
        export: "rk_xll_benktander",
        signature: "QQQQQ$",
        name: "RK.BENKTANDER",
        arguments: "triangle,expected_ultimates,iterations,tail",
        help: "Benktander-Hovinen [ultimate, reserve, credibility_Z] by origin + total row.",
    },
    Function {
        export: "rk_xll_cape_cod",
        signature: "QQQQQ$",
        name: "RK.CAPE_COD",
        arguments: "triangle,premium,tail,decay",
        help: "Cape Cod / Gluck Generalized Cape Cod [ultimate, reserve, elr] by origin + total row.",
    },
    Function {
        export: "rk_xll_brosius",
        signature: "QQQ$",
        name: "RK.BROSIUS",
        arguments: "triangle,tail",
        help: "Brosius (1993) OLS credibility [ultimate, reserve] by origin + total row.",
    },
    Function {
        export: "rk_xll_munich_cl",
        signature: "QQQQQ$",
        name: "RK.MUNICH_CL",
        arguments: "paid,incurred,paid_tail,incurred_tail",
        help: "Munich Chain Ladder [paid_ult, paid_res, inc_ult, inc_res] by origin + total row.",
    },
    Function {
        export: "rk_xll_incremental_additive",
        signature: "QQQQ$",
        name: "RK.INCREMENTAL_ADDITIVE",
        arguments: "triangle,exposure,trend",
        help: "Incremental Additive [ultimate, reserve] by origin + total row (optional annual trend).",
    },
    Function {
        export: "rk_xll_case_outstanding",
        signature: "QQQ$",
        name: "RK.CASE_OUTSTANDING",
        arguments: "paid,incurred",
        help: "Case Outstanding development [ultimate, reserve, ibnr] by origin + total row.",
    },
    Function {
        export: "rk_xll_separation",
        signature: "QQQQ$",
        name: "RK.SEPARATION",
        arguments: "triangle,exposures,method",
        help: "Taylor Separation [ultimate, reserve, delay_prop, cal_index] + total (geometric|arithmetic).",
    },
    Function {
        export: "rk_xll_murphy",
        signature: "QQQQQ$",
        name: "RK.MURPHY",
        arguments: "triangle,delta,include_intercept,tail",
        help: "Murphy (1994) weighted regression [ultimate, reserve, se] by origin + total row.",
    },
    Function {
        export: "rk_xll_credibility_cl",
        signature: "QQQQQ$",
        name: "RK.CREDIBILITY_CL",
        arguments: "triangle,prior_ldfs,tau_sq,tail",
        help: "Gisler-Wuthrich (2008) Credibility Chain Ladder [ultimate, reserve, se] + total row.",
    },
    Function {
        export: "rk_xll_ulae",
        signature: "QQQQQQ$",
        name: "RK.ULAE",
        arguments: "paid_ulae,paid_loss,case_reserves,ibnr,opening_weight",
        help: "Paid-to-Paid ULAE estimator [selected_ratio, reserve_base, ulae_reserve].",
    },
    Function {
        export: "rk_xll_alae_ratio",
        signature: "QQQQQ$",
        name: "RK.ALAE_RATIO",
        arguments: "paid_loss,paid_alae,ultimate_loss,tail",
        help: "Paid-to-paid ALAE ratio triangle [ultimate_ratio, ultimate_alae, alae_reserve] + total.",
    },
    // 3. Stochastic, GLM, State-Space & Bayesian (12)
    Function {
        export: "rk_xll_mack",
        signature: "QQQ$",
        name: "RK.MACK",
        arguments: "triangle,tail",
        help: "Mack (1993) distribution-free [ultimate, reserve, se] by origin + total row.",
    },
    Function {
        export: "rk_xll_merz_wuthrich",
        signature: "QQ$",
        name: "RK.MERZ_WUTHRICH",
        arguments: "triangle",
        help: "Merz-Wuthrich (2008) 1-yr Solvency II CDR [ultimate, reserve, cdr_se, emergence] + total.",
    },
    Function {
        export: "rk_xll_bootstrap_odp",
        signature: "QQQQQQ$",
        name: "RK.BOOTSTRAP_ODP",
        arguments: "triangle,iterations,seed,tail,preset",
        help: "ODP residual bootstrap [mean, sd, p50, p75, p90, p95, p99, tvar95, tvar99] (shapland|ev).",
    },
    Function {
        export: "rk_xll_bootstrap_cdr",
        signature: "QQQQQ$",
        name: "RK.BOOTSTRAP_CDR",
        arguments: "triangle,iterations,seed,tail",
        help: "1-year Solvency II CDR ODP bootstrap [mean, sd, p50, p75, p90, p95, p99, tvar95, tvar99].",
    },
    Function {
        export: "rk_xll_clark_mle",
        signature: "QQQ$",
        name: "RK.CLARK_MLE",
        arguments: "triangle,curve",
        help: "Clark (2003) LDF MLE [ultimate, reserve, proc_se, param_se, total_se] + total (loglogistic|weibull).",
    },
    Function {
        export: "rk_xll_mack_bf",
        signature: "QQQQQ$",
        name: "RK.MACK_BF",
        arguments: "triangle,expected_ultimates,prior_se,prior_corr",
        help: "Mack (2008) stochastic BF [ultimate, reserve, proc_se, est_se, total_se] + total row.",
    },
    Function {
        export: "rk_xll_paid_incurred_chain",
        signature: "QQQ$",
        name: "RK.PAID_INCURRED_CHAIN",
        arguments: "paid,incurred",
        help: "Merz-Wuthrich (2010) Paid-Incurred Chain [ultimate, reserve, se, incurred_weight] + total.",
    },
    Function {
        export: "rk_xll_hertig",
        signature: "QQ$",
        name: "RK.HERTIG",
        arguments: "triangle",
        help: "Hertig (1985) [ultimate, reserve, se, skewness]. The total row ends with portfolio CV.",
    },
    Function {
        export: "rk_xll_bayesian_odp",
        signature: "QQ$",
        name: "RK.BAYESIAN_ODP",
        arguments: "triangle",
        help: "Bayesian ODP Laplace [reserve, se] by origin + total row.",
    },
    Function {
        export: "rk_xll_glm",
        signature: "QQQQ$",
        name: "RK.GLM",
        arguments: "triangle,family,power",
        help: "GLM reserving [ultimate, reserve, proc_se, param_se, pred_err] + total (odp|gamma|tweedie|lognormal).",
    },
    Function {
        export: "rk_xll_kalman",
        signature: "QQ$",
        name: "RK.KALMAN",
        arguments: "triangle",
        help: "State-space Kalman filter reserving [ultimate, reserve, se] + total row.",
    },
    Function {
        export: "rk_xll_ptf",
        signature: "QQ$",
        name: "RK.PTF",
        arguments: "triangle",
        help: "Barnett-Zehnwirth (2000) PTF regression [ultimate, reserve, se] + total row.",
    },
    // 4. Diagnostics, Backtesting & Roll-Forward (4)
    Function {
        export: "rk_xll_mack_tests",
        signature: "QQ$",
        name: "RK.MACK_TESTS",
        arguments: "triangle",
        help: "Mack (1994) Appendix G/H tests [corr_t, corr_p, cal_z, cal_p].",
    },
    Function {
        export: "rk_xll_diagnostics",
        signature: "QQ$",
        name: "RK.DIAGNOSTICS",
        arguments: "triangle",
        help: "Triangle health & Mack test summary table [metric, value].",
    },
    Function {
        export: "rk_xll_backtest",
        signature: "QQQQ$",
        name: "RK.BACKTEST",
        arguments: "triangle,holdout,tail",
        help: "Holdout backtest across standard LDF selectors [selector, mape, rmse, mean_error].",
    },
    Function {
        export: "rk_xll_rollforward",
        signature: "QQQQ$",
        name: "RK.ROLLFORWARD",
        arguments: "prior_triangle,current_triangle,tail",
        help: "Reserve roll-forward [old_ult, new_ult, activity, d_ult, old_res, new_res, d_res] + total.",
    },
    // 5. Subannual & Interim Valuation (5)
    Function {
        export: "rk_xll_interp_pattern",
        signature: "QQQQQ$",
        name: "RK.INTERP_PATTERN",
        arguments: "anchor_ages,anchor_cdfs,target_ages,method",
        help: "Subannual CDF interpolation [age, cdf, pct_reported] (exp|invpower|swimon|weibull|ivf12|linear_cdf|linear_pct).",
    },
    Function {
        export: "rk_xll_asymmetric_cl",
        signature: "QQQQQQQ$",
        name: "RK.ASYMMETRIC_CL",
        arguments: "triangle,origin_step,dev_step,first_age,method,tail",
        help: "Subannual asymmetric Chain Ladder [latest_age, cdf, ultimate, ibnr] + total row.",
    },
    Function {
        export: "rk_xll_interim_bf",
        signature: "QQQQQ$",
        name: "RK.INTERIM_BF",
        arguments: "latest,cdfs,expected_ultimates,exposure_fractions",
        help: "Interim-date BF [earned_expected_ult, pct_reported, ultimate, ibnr] + total row.",
    },
    Function {
        export: "rk_xll_interim_cape_cod",
        signature: "QQQQQ$",
        name: "RK.INTERIM_CAPE_COD",
        arguments: "latest,cdfs,premium,exposure_fractions",
        help: "Interim-date Cape Cod [earned_premium, elr, ultimate, ibnr] + total row.",
    },
    Function {
        export: "rk_xll_clark_exact_age",
        signature: "QQQQQQ$",
        name: "RK.CLARK_EXACT_AGE",
        arguments: "triangle,origin_step,dev_step,first_age,curve",
        help: "Exact-age Clark MLE [latest_age, ultimate, reserve, proc_se, param_se, total_se] + total.",
    },
    // 6. Capital, Risk Measures & Dependence (4)
    Function {
        export: "rk_xll_risk_metrics",
        signature: "QQQ$",
        name: "RK.RISK_METRICS",
        arguments: "samples,alpha",
        help: "Empirical distribution risk metrics [mean, sd, p50, var_alpha, tvar_alpha, rvar_50_alpha].",
    },
    Function {
        export: "rk_xll_euler_allocation",
        signature: "QQQ$",
        name: "RK.EULER_ALLOCATION",
        arguments: "loss_matrix,alpha",
        help: "Euler TVaR capital allocation [mean, standalone_tvar, alloc_total, alloc_cap, share, div_credit] + total.",
    },
    Function {
        export: "rk_xll_myers_read",
        signature: "QQQ$",
        name: "RK.MYERS_READ",
        arguments: "loss_matrix,total_assets",
        help: "Myers-Read (2001) surplus allocation [liability, cond_tail, alloc_assets, alloc_surplus, surplus_ratio] + total.",
    },
    Function {
        export: "rk_xll_iman_conover",
        signature: "QQQQ$",
        name: "RK.IMAN_CONOVER",
        arguments: "marginals,corr_matrix,seed",
        help: "Iman-Conover rank-correlation reordering of S x L marginal simulation matrix.",
    },
    // 7. Excess Layer Pricing, ILFs & Aggregate Loss (4)
    Function {
        export: "rk_xll_layer_lognormal",
        signature: "QQQQQ$",
        name: "RK.LAYER_LOGNORMAL",
        arguments: "mean,cv,attachment,limit",
        help: "Lognormal excess layer [expected_loss, layer_ratio, lev_att, lev_top, prob_attach].",
    },
    Function {
        export: "rk_xll_layer_severity",
        signature: "QQQQQQ$",
        name: "RK.LAYER_SEVERITY",
        arguments: "dist,param1,param2,attachment,limit",
        help: "General excess layer (lognormal|lognormal_cv|pareto|spp|exp|gpd) [exp_loss, ratio, lev_att, lev_top, surv_att].",
    },
    Function {
        export: "rk_xll_ilf",
        signature: "QQQQQQ$",
        name: "RK.ILF",
        arguments: "dist,param1,param2,limit,basic_limit",
        help: "Increased Limits Factor [ilf, lev_limit, lev_basic] (lognormal|lognormal_cv|pareto|spp|exp|gpd).",
    },
    Function {
        export: "rk_xll_aggregate_loss",
        signature: "QQQQQ$",
        name: "RK.AGGREGATE_LOSS",
        arguments: "freq_mean,sev_mean,sev_cv,alpha",
        help: "Compound Poisson-Lognormal FFT aggregate loss [mean, sd, p50, var_alpha, tvar_alpha].",
    },
];

static REGISTRATIONS: Mutex<[Option<f64>; FUNCTIONS.len()]> = Mutex::new([None; FUNCTIONS.len()]);

fn register(call: ExcelCallback, module: &mut Xloper12, function: &Function) -> Option<f64> {
    let mut text = [
        function.export,
        function.signature,
        function.name,
        function.arguments,
        "Reserving Kernels",
        "",
        "",
        function.help,
    ]
    .map(counted_string);
    let [
        export,
        signature,
        name,
        arguments,
        category,
        shortcut,
        help_topic,
        help,
    ] = text.each_mut().map(|value| string_arg(value));
    let mut args = [
        export,
        signature,
        name,
        arguments,
        Xloper12::number(1.0),
        category,
        shortcut,
        help_topic,
        help,
    ];
    let [
        export,
        signature,
        name,
        arguments,
        macro_type,
        category,
        shortcut,
        help_topic,
        help,
    ] = args.each_mut();
    let mut pointers = [
        module, export, signature, name, arguments, macro_type, category, shortcut, help_topic,
        help,
    ]
    .map(std::ptr::from_mut);
    let mut result = Xloper12::nil();
    // SAFETY: Argument pointers and counted strings are live for the entire callback.
    let status = unsafe {
        call(
            XLF_REGISTER,
            pointers.len() as i32,
            pointers.as_mut_ptr(),
            &mut result,
        )
    };
    let reg_id = (status == 0 && result.kind() == XLTYPE_NUM)
        .then(|| result.read_number().ok())
        .flatten();
    if result.kind & XL_BIT_XL_FREE != 0 {
        // SAFETY: Excel set xlbitXLFree on `result`, so it must be released via xlFree.
        unsafe { call(XL_FREE, 1, &mut std::ptr::from_mut(&mut result), null_mut()) };
    }
    reg_id
}

fn unregister(call: ExcelCallback, ids: &mut [Option<f64>; FUNCTIONS.len()]) {
    for (function, id) in FUNCTIONS.iter().zip(ids) {
        if let Some(id) = id.take() {
            let mut text = counted_string(function.name);
            let mut name = string_arg(&mut text);
            let mut number = Xloper12::number(id);
            // SAFETY: Each callback takes one live argument. A null result discards the return.
            unsafe {
                call(
                    XLF_SET_NAME,
                    1,
                    &mut std::ptr::from_mut(&mut name),
                    null_mut(),
                );
                call(
                    XLF_UNREGISTER,
                    1,
                    &mut std::ptr::from_mut(&mut number),
                    null_mut(),
                );
            }
        }
    }
}

#[unsafe(no_mangle)]
extern "system" fn xlAutoOpen() -> i32 {
    std::panic::catch_unwind(|| {
        let Some(call) = excel_callback() else {
            return 0;
        };
        let mut ids = REGISTRATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if ids.iter().all(Option::is_some) {
            return 1;
        }
        let mut module = Xloper12::nil();
        // SAFETY: Excel calls xlAutoOpen on its main thread. xlGetName takes no arguments.
        if unsafe { call(XL_GET_NAME, 0, null_mut(), &mut module) } != 0 {
            return 0;
        }
        if module.kind() == XLTYPE_STR {
            for (id, function) in ids.iter_mut().zip(&FUNCTIONS) {
                *id = register(call, &mut module, function);
                if id.is_none() {
                    break;
                }
            }
        }
        // SAFETY: xlFree releases the Excel-owned result of the successful xlGetName call.
        unsafe { call(XL_FREE, 1, &mut std::ptr::from_mut(&mut module), null_mut()) };
        if ids.iter().all(Option::is_some) {
            1
        } else {
            unregister(call, &mut ids);
            0
        }
    })
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
extern "system" fn xlAutoClose() -> i32 {
    std::panic::catch_unwind(|| {
        if let Some(call) = excel_callback() {
            let mut ids = REGISTRATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            unregister(call, &mut ids);
        }
        1
    })
    .unwrap_or(0)
}
