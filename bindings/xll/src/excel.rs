//! Excel C API (`XLOPER12`) marshaling, registration, and DLL memory lifecycle helpers.

use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::Mutex;

use reserving_kernels::Triangle;
use reserving_kernels::deterministic::ldf::LdfSelectionMethod;
use reserving_kernels::deterministic::tail::Tail;

const XLTYPE_NUM: u32 = 0x0001;
const XLTYPE_STR: u32 = 0x0002;
const XLTYPE_ERR: u32 = 0x0010;
const XLTYPE_MULTI: u32 = 0x0040;
const XLTYPE_MISSING: u32 = 0x0080;
const XLTYPE_NIL: u32 = 0x0100;
const XLTYPE_INT: u32 = 0x0800;
const XL_BIT_XL_FREE: u32 = 0x1000;
const XL_BIT_DLL_FREE: u32 = 0x4000;

pub const XLERR_VALUE: i32 = 15;
pub const XLERR_NUM: i32 = 36;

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

    pub fn return_array<const COLS: usize>(rows: Vec<[f64; COLS]>) -> *mut Self {
        let (Ok(row_count), Ok(col_count)) = (i32::try_from(rows.len()), i32::try_from(COLS))
        else {
            return Self::return_error(XLERR_NUM);
        };
        let cells: Box<[_]> = rows.into_iter().flatten().map(Self::number).collect();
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

#[unsafe(no_mangle)]
unsafe extern "system" fn xlAutoFree12(result: *mut Xloper12) {
    let _ = std::panic::catch_unwind(|| {
        if result.is_null() {
            return;
        }
        // SAFETY: Excel calls this once for each value returned with xlbitDLLFree.
        let result = unsafe { Box::from_raw(result) };
        if result.kind() == XLTYPE_MULTI {
            // SAFETY: Our worksheet functions only return arrays of numeric cells. The
            // pointer and dimensions are those from the boxed slice in return_array.
            let array = unsafe { result.value.array };
            if !array.cells.is_null()
                && array.rows >= 0
                && array.cols >= 0
                && let Some(len) = (array.rows as usize).checked_mul(array.cols as usize)
            {
                let cells = std::ptr::slice_from_raw_parts_mut(array.cells, len);
                // SAFETY: The original slice allocation belongs to this result alone.
                drop(unsafe { Box::from_raw(cells) });
            }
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

/// Marshal a 1D Excel range (`N × 1` column or `1 × N` row) into a `Vec<f64>` of length `expected_len`.
pub unsafe fn vector(input: *const Xloper12, expected_len: usize) -> Result<Vec<f64>, i32> {
    // SAFETY: Excel gives the worksheet function a borrowed, tagged XLOPER12.
    let input = unsafe { input.as_ref() }.ok_or(XLERR_VALUE)?;
    if input.kind() != XLTYPE_MULTI {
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
    if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 {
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

const FUNCTIONS: [Function; 13] = [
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
        export: "rk_xll_mack_tests",
        signature: "QQ$",
        name: "RK.MACK_TESTS",
        arguments: "triangle",
        help: "Mack (1994) Appendix G/H tests [corr_t, corr_p, cal_z, cal_p].",
    },
    Function {
        export: "rk_xll_layer_lognormal",
        signature: "QQQQQ$",
        name: "RK.LAYER_LOGNORMAL",
        arguments: "mean,cv,attachment,limit",
        help: "Lognormal excess layer [expected_loss, layer_ratio, lev_att, lev_top, prob_attach].",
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
