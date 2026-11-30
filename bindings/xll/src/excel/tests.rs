use super::*;
use crate::{rk_xll_chain_ladder, rk_xll_mack};

fn sample() -> [Xloper12; 16] {
    [
        Some(100.0),
        Some(160.0),
        Some(195.0),
        Some(205.0),
        Some(120.0),
        Some(190.0),
        Some(232.0),
        None,
        Some(135.0),
        Some(218.0),
        None,
        None,
        Some(150.0),
        None,
        None,
        None,
    ]
    .map(|value| value.map_or_else(Xloper12::nil, Xloper12::number))
}

fn range(cells: &mut [Xloper12; 16]) -> Xloper12 {
    Xloper12 {
        value: XlValue {
            array: XlArray {
                cells: cells.as_mut_ptr(),
                rows: 4,
                cols: 4,
            },
        },
        kind: XLTYPE_MULTI,
    }
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected}"
    );
}

unsafe fn copy_result(result: *mut Xloper12, columns: i32) -> Vec<f64> {
    // SAFETY: The caller supplies a live worksheet result from the XLL.
    let result_ref = unsafe { &*result };
    assert_eq!(result_ref.kind, XLTYPE_MULTI | XL_BIT_DLL_FREE);
    // SAFETY: The checked tag selects the array member.
    let array = unsafe { result_ref.value.array };
    assert_eq!((array.rows, array.cols), (5, columns));
    // SAFETY: The XLL allocated this array with the dimensions returned here.
    let cells =
        unsafe { std::slice::from_raw_parts(array.cells, (array.rows * array.cols) as usize) };
    let numbers = cells
        .iter()
        .map(|cell| cell.read_number().unwrap())
        .collect();
    // SAFETY: The XLL gave the caller ownership of this result.
    unsafe { xlAutoFree12(result) };
    numbers
}

unsafe fn assert_error(result: *mut Xloper12, expected: i32) {
    // SAFETY: The caller supplies a live worksheet error from the XLL.
    let result_ref = unsafe { &*result };
    assert_eq!(result_ref.kind, XLTYPE_ERR | XL_BIT_DLL_FREE);
    assert_eq!(result_ref.read_number(), Err(expected));
    // SAFETY: The XLL gave the caller ownership of this result.
    unsafe { xlAutoFree12(result) };
}

#[test]
fn worksheet_results_include_origin_rows_and_totals() {
    let mut cells = sample();
    let input = range(&mut cells);
    let tail = Xloper12 {
        kind: XLTYPE_MISSING,
        ..Xloper12::nil()
    };
    // SAFETY: The range, its cells, and tail are live and have valid tags.
    let (chain_ladder, mack) = unsafe {
        (
            copy_result(rk_xll_chain_ladder(&input, &tail), 2),
            copy_result(rk_xll_mack(&input, &tail), 3),
        )
    };
    assert_eq!(&chain_ladder[..2], &[205.0, 0.0]);
    for (chain_ladder, mack) in chain_ladder
        .as_chunks::<2>()
        .0
        .iter()
        .zip(mack.as_chunks::<3>().0)
    {
        assert_close(chain_ladder[0], mack[0], 1e-9);
        assert_close(chain_ladder[1], mack[1], 1e-9);
    }
    assert_close(chain_ladder[8], 1_036.311_795, 1e-5);
    assert_close(chain_ladder[9], 231.311_795, 1e-5);
    assert_close(mack[14], 3.408_110, 1e-5);
}

#[test]
fn worksheet_results_apply_explicit_tail_factor() {
    let mut cells = sample();
    let input = range(&mut cells);
    let tail = Xloper12::number(1.05);
    // SAFETY: The range, its cells, and explicit tail are live and have valid tags.
    let (chain_ladder, mack) = unsafe {
        (
            copy_result(rk_xll_chain_ladder(&input, &tail), 2),
            copy_result(rk_xll_mack(&input, &tail), 3),
        )
    };
    for (chain_ladder, mack) in chain_ladder
        .as_chunks::<2>()
        .0
        .iter()
        .zip(mack.as_chunks::<3>().0)
    {
        assert_close(chain_ladder[0], mack[0], 1e-9);
        assert_close(chain_ladder[1], mack[1], 1e-9);
    }
    assert_close(chain_ladder[8], 1_088.127_385, 1e-5);
    assert_close(chain_ladder[9], 283.127_385, 1e-5);
    assert_close(mack[14], 3.578_515, 1e-5);
}

#[test]
fn worksheet_errors_are_excel_errors_and_can_be_freed() {
    let mut valid_cells = sample();
    let valid = range(&mut valid_cells);

    let mut malformed_cells = sample();
    malformed_cells[7] = Xloper12::number(0.0);
    let malformed = range(&mut malformed_cells);

    let mut err_cells = sample();
    err_cells[0] = Xloper12 {
        value: XlValue { integer: 42 },
        kind: XLTYPE_ERR,
    };
    let err_tri = range(&mut err_cells);

    let mut shape_cells = sample();
    let non_square = Xloper12 {
        value: XlValue {
            array: XlArray {
                cells: shape_cells.as_mut_ptr(),
                rows: 3,
                cols: 4,
            },
        },
        kind: XLTYPE_MULTI,
    };
    let mut tiny_cells = [Xloper12::number(100.0)];
    let too_small = Xloper12 {
        value: XlValue {
            array: XlArray {
                cells: tiny_cells.as_mut_ptr(),
                rows: 1,
                cols: 1,
            },
        },
        kind: XLTYPE_MULTI,
    };
    let null_cells = Xloper12 {
        value: XlValue {
            array: XlArray {
                cells: null_mut(),
                rows: 4,
                cols: 4,
            },
        },
        kind: XLTYPE_MULTI,
    };
    let scalar_input = Xloper12::number(100.0);
    let str_tail = Xloper12 {
        value: XlValue { integer: 0 },
        kind: XLTYPE_STR,
    };
    let err_tail = Xloper12 {
        value: XlValue { integer: 29 },
        kind: XLTYPE_ERR,
    };

    // SAFETY: All arguments are live (or intentionally null to exercise FFI null guards).
    unsafe {
        // Invalid tails (< 1.0, NaN, Inf, non-numeric, and propagated #ERR).
        assert_error(
            rk_xll_chain_ladder(&valid, &Xloper12::number(0.5)),
            XLERR_NUM,
        );
        assert_error(
            rk_xll_chain_ladder(&valid, &Xloper12::number(f64::NAN)),
            XLERR_NUM,
        );
        assert_error(
            rk_xll_mack(&valid, &Xloper12::number(f64::INFINITY)),
            XLERR_NUM,
        );
        assert_error(rk_xll_chain_ladder(&valid, &str_tail), XLERR_VALUE);
        assert_error(rk_xll_mack(&valid, &err_tail), 29);

        // Malformed, non-square, too-small, null-buffer, non-array, and #ERR triangles.
        assert_error(rk_xll_mack(&malformed, &Xloper12::nil()), XLERR_VALUE);
        assert_error(rk_xll_mack(&err_tri, &Xloper12::nil()), 42);
        assert_error(
            rk_xll_chain_ladder(&non_square, &Xloper12::nil()),
            XLERR_VALUE,
        );
        assert_error(rk_xll_mack(&too_small, &Xloper12::nil()), XLERR_VALUE);
        assert_error(
            rk_xll_chain_ladder(&null_cells, &Xloper12::nil()),
            XLERR_VALUE,
        );
        assert_error(
            rk_xll_chain_ladder(&scalar_input, &Xloper12::nil()),
            XLERR_VALUE,
        );

        // Null FFI pointers and null free guard.
        assert_error(rk_xll_chain_ladder(null(), &Xloper12::nil()), XLERR_VALUE);
        assert_error(rk_xll_mack(&valid, null()), XLERR_VALUE);
        xlAutoFree12(null_mut());
    }
}
