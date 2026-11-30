use super::*;
use crate::{
    rk_xll_benktander, rk_xll_bf, rk_xll_bootstrap_odp, rk_xll_brosius, rk_xll_cape_cod,
    rk_xll_chain_ladder, rk_xll_layer_lognormal, rk_xll_ldfs, rk_xll_mack, rk_xll_mack_tests,
    rk_xll_merz_wuthrich, rk_xll_munich_cl, rk_xll_tail_fit,
};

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

fn sample_incurred() -> [Xloper12; 16] {
    [
        Some(120.0),
        Some(175.0),
        Some(200.0),
        Some(205.0),
        Some(145.0),
        Some(210.0),
        Some(240.0),
        None,
        Some(165.0),
        Some(235.0),
        None,
        None,
        Some(185.0),
        None,
        None,
        None,
    ]
    .map(|value| value.map_or_else(Xloper12::nil, Xloper12::number))
}

fn range_2d(cells: &mut [Xloper12], rows: i32, cols: i32) -> Xloper12 {
    Xloper12 {
        value: XlValue {
            array: XlArray {
                cells: cells.as_mut_ptr(),
                rows,
                cols,
            },
        },
        kind: XLTYPE_MULTI,
    }
}

fn missing() -> Xloper12 {
    Xloper12 {
        kind: XLTYPE_MISSING,
        ..Xloper12::nil()
    }
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected}"
    );
}

unsafe fn copy_matrix(result: *mut Xloper12, expected_rows: i32, expected_cols: i32) -> Vec<f64> {
    // SAFETY: The caller supplies a live worksheet result from the XLL.
    let result_ref = unsafe { &*result };
    assert_eq!(result_ref.kind, XLTYPE_MULTI | XL_BIT_DLL_FREE);
    // SAFETY: The checked tag selects the array member.
    let array = unsafe { result_ref.value.array };
    assert_eq!((array.rows, array.cols), (expected_rows, expected_cols));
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
    let input = range_2d(&mut cells, 4, 4);
    let miss = missing();
    // SAFETY: All XLOPER12 arguments and backing arrays are live for these calls.
    let (chain_ladder, mack, cdr) = unsafe {
        (
            copy_matrix(rk_xll_chain_ladder(&input, &miss, &miss), 5, 2),
            copy_matrix(rk_xll_mack(&input, &miss), 5, 3),
            copy_matrix(rk_xll_merz_wuthrich(&input), 5, 4),
        )
    };
    assert_eq!(&chain_ladder[..2], &[205.0, 0.0]);
    for (cl, mk) in chain_ladder
        .as_chunks::<2>()
        .0
        .iter()
        .zip(mack.as_chunks::<3>().0)
    {
        assert_close(cl[0], mk[0], 1e-9);
        assert_close(cl[1], mk[1], 1e-9);
    }
    assert_close(chain_ladder[8], 1_036.311_795, 1e-5);
    assert_close(chain_ladder[9], 231.311_795, 1e-5);
    assert_close(mack[14], 3.408_110, 1e-5);
    assert!(cdr[18] <= mack[14] + 1e-9);
}

#[test]
fn worksheet_results_apply_explicit_tail_and_method() {
    let mut cells = sample();
    let input = range_2d(&mut cells, 4, 4);
    let tail = Xloper12::number(1.05);
    let miss = missing();
    let mut method_buf = counted_string("last3");
    let method = string_arg(&mut method_buf);
    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    let (chain_ladder, mack, ldfs) = unsafe {
        (
            copy_matrix(rk_xll_chain_ladder(&input, &tail, &miss), 5, 2),
            copy_matrix(rk_xll_mack(&input, &tail), 5, 3),
            copy_matrix(rk_xll_ldfs(&input, &method, &tail), 4, 3),
        )
    };
    assert_close(chain_ladder[8], 1_088.127_385, 1e-5);
    assert_close(chain_ladder[9], 283.127_385, 1e-5);
    assert_close(mack[14], 3.578_515, 1e-5);
    assert_close(ldfs[9], 1.05, 1e-12);
}

#[test]
fn all_extended_udfs_work_including_ragged_triangles() {
    let mut paid_cells = sample();
    let mut inc_cells = sample_incurred();
    let paid = range_2d(&mut paid_cells, 4, 4);
    let inc = range_2d(&mut inc_cells, 4, 4);
    let miss = missing();

    let mut exp_ult_cells = [210.0, 250.0, 280.0, 310.0].map(Xloper12::number);
    let exp_ult = range_2d(&mut exp_ult_cells, 4, 1);
    let mut prem_cells = [300.0, 340.0, 380.0, 420.0].map(Xloper12::number);
    let prem = range_2d(&mut prem_cells, 1, 4);

    let mut bondy_buf = counted_string("bondy");
    let bondy = string_arg(&mut bondy_buf);
    let mut shapland_buf = counted_string("shapland");
    let shapland = string_arg(&mut shapland_buf);

    // Ragged 3x4 triangle (rows with widths 4, 4, 2).
    let mut ragged_cells = [
        Some(100.0),
        Some(160.0),
        Some(195.0),
        Some(205.0),
        Some(120.0),
        Some(190.0),
        Some(232.0),
        Some(244.0),
        Some(135.0),
        Some(218.0),
        None,
        None,
    ]
    .map(|v| v.map_or_else(Xloper12::nil, Xloper12::number));
    let ragged = range_2d(&mut ragged_cells, 3, 4);

    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    unsafe {
        let tf = copy_matrix(rk_xll_tail_fit(&paid, &bondy), 1, 4);
        assert!(tf[0] >= 1.0);

        let bf = copy_matrix(rk_xll_bf(&paid, &exp_ult, &miss, &miss), 5, 2);
        let bk = copy_matrix(rk_xll_benktander(&paid, &exp_ult, &miss, &miss), 5, 3);
        let cc = copy_matrix(rk_xll_cape_cod(&paid, &prem, &miss, &miss), 5, 3);
        let gcc = copy_matrix(
            rk_xll_cape_cod(&paid, &prem, &miss, &Xloper12::number(0.75)),
            5,
            3,
        );
        let br = copy_matrix(rk_xll_brosius(&paid, &miss), 5, 2);
        let mcl = copy_matrix(rk_xll_munich_cl(&paid, &inc, &miss, &miss), 5, 4);
        let boot = copy_matrix(
            rk_xll_bootstrap_odp(
                &paid,
                &Xloper12::number(100.0),
                &Xloper12::number(42.0),
                &miss,
                &shapland,
            ),
            1,
            9,
        );
        let tests = copy_matrix(rk_xll_mack_tests(&paid), 1, 4);
        let layer = copy_matrix(
            rk_xll_layer_lognormal(
                &Xloper12::number(50_000.0),
                &Xloper12::number(1.5),
                &Xloper12::number(100_000.0),
                &Xloper12::number(250_000.0),
            ),
            1,
            5,
        );
        let ragged_cl = copy_matrix(rk_xll_chain_ladder(&ragged, &miss, &miss), 4, 2);
        let ragged_mack = copy_matrix(rk_xll_mack(&ragged, &miss), 4, 3);

        assert!(bf[9] > 0.0 && bk[13] > 0.0 && cc[13] > 0.0 && gcc[13] > 0.0);
        assert!(br[9].is_finite() && mcl[17].is_finite());
        assert!(boot[8] >= boot[7]); // TVaR 99 >= TVaR 95
        assert!(tests[1].is_finite() && layer[0] > 0.0);
        assert!(ragged_cl[7] > 0.0 && ragged_mack[11].is_finite());
    }
}

#[test]
fn worksheet_errors_are_excel_errors_and_can_be_freed() {
    let mut valid_cells = sample();
    let valid = range_2d(&mut valid_cells, 4, 4);
    let miss = missing();

    // Interior gap (blank at (1, 1) followed by number at (1, 2)) must fail with #VALUE!.
    let mut gap_cells = sample();
    gap_cells[5] = Xloper12::nil();
    let gap = range_2d(&mut gap_cells, 4, 4);

    let mut err_cells = sample();
    err_cells[0] = Xloper12 {
        value: XlValue { integer: 42 },
        kind: XLTYPE_ERR,
    };
    let err_tri = range_2d(&mut err_cells, 4, 4);

    let mut tiny_cells = [Xloper12::number(100.0)];
    let too_small = range_2d(&mut tiny_cells, 1, 1);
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
    let mut bad_str_buf = counted_string("not_a_tail");
    let str_tail = string_arg(&mut bad_str_buf);
    let err_tail = Xloper12 {
        value: XlValue { integer: 29 },
        kind: XLTYPE_ERR,
    };

    // SAFETY: All arguments are live (or intentionally null to exercise FFI null guards).
    unsafe {
        assert_error(
            rk_xll_chain_ladder(&valid, &Xloper12::number(0.5), &miss),
            XLERR_NUM,
        );
        assert_error(
            rk_xll_chain_ladder(&valid, &Xloper12::number(f64::NAN), &miss),
            XLERR_NUM,
        );
        assert_error(
            rk_xll_mack(&valid, &Xloper12::number(f64::INFINITY)),
            XLERR_NUM,
        );
        assert_error(rk_xll_chain_ladder(&valid, &str_tail, &miss), XLERR_VALUE);
        assert_error(rk_xll_mack(&valid, &err_tail), 29);

        assert_error(rk_xll_mack(&gap, &Xloper12::nil()), XLERR_VALUE);
        assert_error(rk_xll_mack(&err_tri, &Xloper12::nil()), 42);
        assert_error(rk_xll_mack(&too_small, &Xloper12::nil()), XLERR_VALUE);
        assert_error(
            rk_xll_chain_ladder(&null_cells, &Xloper12::nil(), &miss),
            XLERR_VALUE,
        );
        assert_error(
            rk_xll_chain_ladder(&scalar_input, &Xloper12::nil(), &miss),
            XLERR_VALUE,
        );

        assert_error(
            rk_xll_chain_ladder(null(), &Xloper12::nil(), &miss),
            XLERR_VALUE,
        );
        assert_error(rk_xll_mack(&valid, null()), XLERR_VALUE);
        xlAutoFree12(null_mut());
    }
}
