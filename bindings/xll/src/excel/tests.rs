use super::*;
use crate::udf_capital::{
    rk_xll_euler_allocation, rk_xll_iman_conover, rk_xll_myers_read, rk_xll_risk_metrics,
};
use crate::udf_deterministic::{
    rk_xll_alae_ratio, rk_xll_benktander, rk_xll_bf, rk_xll_brosius, rk_xll_cape_cod,
    rk_xll_case_outstanding, rk_xll_chain_ladder, rk_xll_credibility_cl,
    rk_xll_incremental_additive, rk_xll_munich_cl, rk_xll_murphy, rk_xll_separation, rk_xll_ulae,
};
use crate::udf_diagnostics::{
    rk_xll_backtest, rk_xll_diagnostics, rk_xll_mack_tests, rk_xll_rollforward,
};
use crate::udf_excess::{
    rk_xll_aggregate_loss, rk_xll_ilf, rk_xll_layer_lognormal, rk_xll_layer_severity,
};
use crate::udf_stochastic::{
    rk_xll_bayesian_odp, rk_xll_bootstrap_cdr, rk_xll_bootstrap_odp, rk_xll_clark_mle, rk_xll_glm,
    rk_xll_hertig, rk_xll_kalman, rk_xll_mack, rk_xll_mack_bf, rk_xll_merz_wuthrich,
    rk_xll_paid_incurred_chain, rk_xll_ptf,
};
use crate::udf_subannual::{
    rk_xll_asymmetric_cl, rk_xll_clark_exact_age, rk_xll_interim_bf, rk_xll_interim_cape_cod,
    rk_xll_interp_pattern,
};
use crate::udf_triangle::{
    rk_xll_cashflows, rk_xll_cumulative, rk_xll_incremental, rk_xll_layer_triangle, rk_xll_ldfs,
    rk_xll_onlevel, rk_xll_project_triangle, rk_xll_tail_fit, rk_xll_trend,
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

unsafe fn verify_table_shape(
    result: *mut Xloper12,
    expected_rows: Option<i32>,
    expected_cols: i32,
) -> (i32, i32) {
    // SAFETY: The caller supplies a live worksheet result from the XLL.
    let result_ref = unsafe { &*result };
    assert_eq!(result_ref.kind, XLTYPE_MULTI | XL_BIT_DLL_FREE);
    // SAFETY: The checked tag selects the array member.
    let array = unsafe { result_ref.value.array };
    if let Some(r) = expected_rows {
        assert_eq!(array.rows, r);
    } else {
        assert!(array.rows > 0);
    }
    assert_eq!(array.cols, expected_cols);
    let shape = (array.rows, array.cols);
    // SAFETY: The XLL gave the caller ownership of this result (including any owned string cells).
    unsafe { xlAutoFree12(result) };
    shape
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
        assert_error(rk_xll_mack_tests(&ragged), XLERR_NUM);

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

#[test]
fn triangle_transforms_and_cashflow_udfs_work() {
    let mut cells = sample();
    let tri = range_2d(&mut cells, 4, 4);
    let miss = missing();
    let tail = Xloper12::number(1.05);

    let mut inc_cells = [
        Some(100.0),
        Some(60.0),
        Some(35.0),
        Some(10.0),
        Some(120.0),
        Some(70.0),
        Some(42.0),
        None,
        Some(135.0),
        Some(83.0),
        None,
        None,
        Some(150.0),
        None,
        None,
        None,
    ]
    .map(|v| v.map_or_else(Xloper12::nil, Xloper12::number));
    let inc = range_2d(&mut inc_cells, 4, 4);

    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    unsafe {
        let proj = copy_matrix(rk_xll_project_triangle(&tri, &miss, &miss), 4, 4);
        assert_close(proj[3], 205.0, 1e-9);
        assert!(proj[15] > 150.0);

        let proj_tail = copy_matrix(rk_xll_project_triangle(&tri, &tail, &miss), 4, 5);
        assert_close(proj_tail[4], 205.0 * 1.05, 1e-9);

        verify_table_shape(rk_xll_incremental(&tri), Some(4), 4);
        verify_table_shape(rk_xll_cumulative(&inc), Some(4), 4);

        let cf = copy_matrix(rk_xll_cashflows(&tri, &miss, &miss), 3, 3);
        assert_close(cf[8], 1.0, 1e-9); // final cumulative % of reserve == 100%
        let sum_payments = cf[1] + cf[4] + cf[7];
        assert_close(sum_payments, 231.311_795, 1e-4);
    }
}

#[test]
fn extended_deterministic_and_lae_udfs_work() {
    let mut paid_cells = sample();
    let mut inc_cells = sample_incurred();
    let paid = range_2d(&mut paid_cells, 4, 4);
    let inc = range_2d(&mut inc_cells, 4, 4);
    let miss = missing();

    let mut exp_cells = [100.0, 115.0, 130.0, 145.0].map(Xloper12::number);
    let exp = range_2d(&mut exp_cells, 4, 1);

    let mut prior_ldfs_cells = [1.6, 1.2, 1.05].map(Xloper12::number);
    let prior_ldfs = range_2d(&mut prior_ldfs_cells, 1, 3);
    let mut tau_sq_cells = [0.02, 0.01, 0.005].map(Xloper12::number);
    let tau_sq = range_2d(&mut tau_sq_cells, 1, 3);

    let mut paid_ulae_cells = [12.0, 14.0, 15.0].map(Xloper12::number);
    let paid_ulae = range_2d(&mut paid_ulae_cells, 3, 1);
    let mut paid_loss_cells = [120.0, 135.0, 150.0].map(Xloper12::number);
    let paid_loss = range_2d(&mut paid_loss_cells, 3, 1);

    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    unsafe {
        let ia = copy_matrix(rk_xll_incremental_additive(&paid, &exp, &miss), 5, 2);
        let co = copy_matrix(rk_xll_case_outstanding(&paid, &inc), 5, 3);
        let sep = copy_matrix(rk_xll_separation(&paid, &exp, &miss), 5, 4);
        let murphy = copy_matrix(rk_xll_murphy(&paid, &miss, &miss, &miss), 5, 3);
        let cred = copy_matrix(
            rk_xll_credibility_cl(&paid, &prior_ldfs, &tau_sq, &miss),
            5,
            3,
        );
        let ulae = copy_matrix(
            rk_xll_ulae(
                &paid_ulae,
                &paid_loss,
                &Xloper12::number(50.0),
                &Xloper12::number(100.0),
                &miss,
            ),
            1,
            3,
        );

        assert!(ia[9] > 0.0 && co[13].is_finite() && sep[17] > 0.0);
        assert!(murphy[14] > 0.0 && cred[14] > 0.0);
        assert_close(ulae[1], 125.0, 1e-9); // 0.5 * 50 + 100
        assert!(ulae[2] > 0.0);
    }
}

#[test]
fn extended_stochastic_and_bayesian_udfs_work() {
    let mut paid_cells = sample();
    let mut inc_cells = sample_incurred();
    let paid = range_2d(&mut paid_cells, 4, 4);
    let inc = range_2d(&mut inc_cells, 4, 4);
    let miss = missing();

    let mut exp_ult_cells = [210.0, 250.0, 280.0, 310.0].map(Xloper12::number);
    let exp_ult = range_2d(&mut exp_ult_cells, 4, 1);
    let mut prior_se_cells = [15.0, 20.0, 25.0, 30.0].map(Xloper12::number);
    let prior_se = range_2d(&mut prior_se_cells, 4, 1);

    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    unsafe {
        let cdr_boot = copy_matrix(
            rk_xll_bootstrap_cdr(
                &paid,
                &Xloper12::number(100.0),
                &Xloper12::number(42.0),
                &miss,
            ),
            1,
            9,
        );
        let clark = copy_matrix(rk_xll_clark_mle(&paid, &miss), 5, 5);
        let mbf = copy_matrix(rk_xll_mack_bf(&paid, &exp_ult, &prior_se, &miss), 5, 5);
        let pic = copy_matrix(rk_xll_paid_incurred_chain(&paid, &inc), 5, 4);
        let hertig = copy_matrix(rk_xll_hertig(&paid), 5, 4);
        let bodp = copy_matrix(rk_xll_bayesian_odp(&paid), 5, 2);

        assert!(cdr_boot[8] >= cdr_boot[7]);
        assert!(clark[24] > 0.0 && mbf[24] > 0.0 && pic[18] > 0.0);
        assert!(hertig[18] > 0.0 && bodp[9] > 0.0);
    }
}

#[test]
fn diagnostics_backtest_rollforward_and_subannual_udfs_work() {
    let mut cells = sample();
    let tri = range_2d(&mut cells, 4, 4);
    let miss = missing();

    let mut anchor_ages_cells = [12.0, 24.0, 36.0, 48.0].map(Xloper12::number);
    let anchor_ages = range_2d(&mut anchor_ages_cells, 1, 4);
    let mut anchor_cdfs_cells = [2.2, 1.4, 1.15, 1.05].map(Xloper12::number);
    let anchor_cdfs = range_2d(&mut anchor_cdfs_cells, 1, 4);
    let mut target_ages_cells = [15.0, 21.0, 30.0].map(Xloper12::number);
    let target_ages = range_2d(&mut target_ages_cells, 1, 3);

    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    unsafe {
        verify_table_shape(rk_xll_diagnostics(&tri), Some(10), 2);
        verify_table_shape(rk_xll_backtest(&tri, &miss, &miss), None, 4);

        let rf = copy_matrix(rk_xll_rollforward(&tri, &tri, &miss), 5, 7);
        assert_close(rf[31], 0.0, 1e-9); // change_in_ultimate == 0 when prior == current

        let pat = copy_matrix(
            rk_xll_interp_pattern(&anchor_ages, &anchor_cdfs, &target_ages, &miss),
            3,
            3,
        );
        assert!(pat[1] > pat[4] && pat[4] > pat[7]); // monotonically decreasing CDFs

        let acl = copy_matrix(
            rk_xll_asymmetric_cl(
                &tri,
                &Xloper12::number(12.0),
                &Xloper12::number(12.0),
                &Xloper12::number(12.0),
                &miss,
                &miss,
            ),
            5,
            4,
        );
        assert_close(acl[19], 231.311_795, 1e-4);
    }
}

#[test]
fn capital_dependence_excess_and_aggregate_udfs_work() {
    let miss = missing();

    let mut samples_cells = [100.0, 120.0, 140.0, 180.0, 250.0, 400.0].map(Xloper12::number);
    let samples = range_2d(&mut samples_cells, 6, 1);

    let mut loss_mat_cells = [
        10.0, 20.0, 15.0, 25.0, 22.0, 18.0, 30.0, 35.0, 50.0, 60.0, 80.0, 90.0,
    ]
    .map(Xloper12::number);
    let loss_mat = range_2d(&mut loss_mat_cells, 6, 2);

    let mut corr_cells = [1.0, 0.5, 0.5, 1.0].map(Xloper12::number);
    let corr = range_2d(&mut corr_cells, 2, 2);

    let mut pareto_buf = counted_string("pareto");
    let pareto = string_arg(&mut pareto_buf);

    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    unsafe {
        let rm = copy_matrix(rk_xll_risk_metrics(&samples, &Xloper12::number(0.8)), 1, 6);
        assert!(rm[4] >= rm[3]); // TVaR >= VaR

        let alloc = copy_matrix(
            rk_xll_euler_allocation(&loss_mat, &Xloper12::number(0.8)),
            3,
            6,
        );
        assert_close(alloc[2] + alloc[8], alloc[14], 1e-9); // Euler additivity

        let ic = copy_matrix(rk_xll_iman_conover(&loss_mat, &corr, &miss), 6, 2);
        assert_eq!(ic.len(), 12);

        let layer = copy_matrix(
            rk_xll_layer_severity(
                &pareto,
                &Xloper12::number(2.5),
                &Xloper12::number(50_000.0),
                &Xloper12::number(100_000.0),
                &Xloper12::number(250_000.0),
            ),
            1,
            5,
        );
        assert!(layer[0] > 0.0 && layer[1] > 0.0 && layer[1] <= 1.0);

        let agg = copy_matrix(
            rk_xll_aggregate_loss(
                &Xloper12::number(5.0),
                &Xloper12::number(10_000.0),
                &Xloper12::number(1.0),
                &Xloper12::number(0.95),
            ),
            1,
            5,
        );
        assert_close(agg[0], 50_000.0, 2_000.0); // E[S] ~= lambda * E[X]
        assert!(agg[4] >= agg[3]); // TVaR >= VaR
    }
}

#[test]
fn final_polish_12_udfs_work() {
    let mut paid_cells = sample();
    let paid = range_2d(&mut paid_cells, 4, 4);
    let miss = missing();

    let mut trend_cells = [1.0, 1.05, 1.10, 1.15].map(Xloper12::number);
    let trend_vec = range_2d(&mut trend_cells, 4, 1);

    let mut prem_cells = [100.0, 120.0, 140.0].map(Xloper12::number);
    let prem = range_2d(&mut prem_cells, 3, 1);
    let mut ol_cells = [1.10, 1.05, 1.0].map(Xloper12::number);
    let ol = range_2d(&mut ol_cells, 3, 1);

    let mut alae_cells = [
        Some(10.0),
        Some(17.0),
        Some(21.0),
        Some(23.0),
        Some(12.0),
        Some(20.0),
        Some(25.0),
        None,
        Some(14.0),
        Some(24.0),
        None,
        None,
        Some(16.0),
        None,
        None,
        None,
    ]
    .map(|v| v.map_or_else(Xloper12::nil, Xloper12::number));
    let alae = range_2d(&mut alae_cells, 4, 4);
    let mut ult_loss_cells = [205.0, 245.0, 280.0, 310.0].map(Xloper12::number);
    let ult_loss = range_2d(&mut ult_loss_cells, 4, 1);

    let mut latest_cells = [200.0, 150.0, 80.0].map(Xloper12::number);
    let latest = range_2d(&mut latest_cells, 3, 1);
    let mut cdfs_cells = [1.05, 1.25, 2.0].map(Xloper12::number);
    let cdfs = range_2d(&mut cdfs_cells, 3, 1);
    let mut exp_u_cells = [210.0, 200.0, 220.0].map(Xloper12::number);
    let exp_u = range_2d(&mut exp_u_cells, 3, 1);
    let mut exp_f_cells = [1.0, 1.0, 0.75].map(Xloper12::number);
    let exp_f = range_2d(&mut exp_f_cells, 3, 1);

    let mut loss_mat_cells = [
        10.0, 20.0, 15.0, 25.0, 22.0, 18.0, 30.0, 35.0, 50.0, 60.0, 80.0, 90.0,
    ]
    .map(Xloper12::number);
    let loss_mat = range_2d(&mut loss_mat_cells, 6, 2);

    let mut pareto_buf = counted_string("pareto");
    let pareto = string_arg(&mut pareto_buf);

    // SAFETY: All XLOPER12 arguments and backing buffers are live for these calls.
    unsafe {
        verify_table_shape(rk_xll_trend(&paid, &trend_vec, &miss), Some(4), 4);
        verify_table_shape(
            rk_xll_layer_triangle(&paid, &Xloper12::number(0.0), &Xloper12::number(180.0)),
            Some(4),
            4,
        );
        let ol_res = copy_matrix(rk_xll_onlevel(&prem, &ol), 4, 1);
        assert_close(ol_res[3], 110.0 + 126.0 + 140.0, 1e-9);

        let alae_res = copy_matrix(rk_xll_alae_ratio(&paid, &alae, &ult_loss, &miss), 5, 3);
        assert!(alae_res[14] > 0.0);

        let glm = copy_matrix(rk_xll_glm(&paid, &miss, &miss), 5, 5);
        let kalman = copy_matrix(rk_xll_kalman(&paid), 5, 3);
        let ptf = copy_matrix(rk_xll_ptf(&paid), 5, 3);
        assert!(glm[24] > 0.0 && kalman[14] > 0.0 && ptf[14] > 0.0);

        let ibf = copy_matrix(rk_xll_interim_bf(&latest, &cdfs, &exp_u, &exp_f), 4, 4);
        let icc = copy_matrix(
            rk_xll_interim_cape_cod(&latest, &cdfs, &exp_u, &exp_f),
            4,
            4,
        );
        let cea = copy_matrix(
            rk_xll_clark_exact_age(
                &paid,
                &Xloper12::number(12.0),
                &Xloper12::number(12.0),
                &Xloper12::number(12.0),
                &miss,
            ),
            5,
            6,
        );
        assert!(ibf[15] > 0.0 && icc[15] > 0.0 && cea[29] > 0.0);

        let mr = copy_matrix(rk_xll_myers_read(&loss_mat, &Xloper12::number(120.0)), 3, 5);
        assert_close(mr[2] + mr[7], mr[12], 1e-9);

        let ilf = copy_matrix(
            rk_xll_ilf(
                &pareto,
                &Xloper12::number(2.5),
                &Xloper12::number(50_000.0),
                &Xloper12::number(500_000.0),
                &Xloper12::number(100_000.0),
            ),
            1,
            3,
        );
        assert!(ilf[0] > 1.0);
    }
}

#[test]
fn empty_result_ranges_return_na_and_strings_respect_the_xloper12_limit() {
    for ptr in [
        Xloper12::return_matrix(0, 3, Vec::new()),
        Xloper12::return_matrix(2, 0, Vec::new()),
        Xloper12::return_table(0, 2, Vec::new()),
    ] {
        // SAFETY: `ptr` is a live boxed XLOPER12 returned above; freed once below.
        unsafe {
            assert_eq!((*ptr).kind & !XL_BIT_DLL_FREE, XLTYPE_ERR);
            assert_eq!((*ptr).value.integer, XLERR_NA);
            xlAutoFree12(ptr);
        }
    }

    let long = "x".repeat(40_000);
    let s = Xloper12::owned_string(&long);
    // SAFETY: `owned_string` stores the UTF-16 length at index 0 of a live buffer.
    let len = unsafe { *s.value.string };
    assert_eq!(usize::from(len), 32_767);
    let ptr = Box::into_raw(Box::new(Xloper12 {
        value: s.value,
        kind: XLTYPE_STR | XL_BIT_DLL_FREE,
    }));
    // SAFETY: Wrapping the owned string in a DLL-freed XLOPER12 hands ownership
    // to `xlAutoFree12`, which releases the string buffer exactly once.
    unsafe { xlAutoFree12(ptr) };
}

#[test]
fn auto_free_releases_standalone_and_table_strings() {
    for text in ["", "𝄞"] {
        let mut result = Xloper12::owned_string(text);
        result.kind |= XL_BIT_DLL_FREE;
        // SAFETY: Transfer this fresh result and its buffer exactly once.
        unsafe { xlAutoFree12(Box::into_raw(Box::new(result))) };
    }
    let table = Xloper12::return_table(
        1,
        3,
        vec![
            XlCell::Str("".into()),
            XlCell::Blank,
            XlCell::Str("𝄞".into()),
        ],
    );
    // SAFETY: Inspect the live result tag and transfer ownership exactly once.
    unsafe {
        assert_eq!((*table).kind(), XLTYPE_MULTI);
        xlAutoFree12(table);
    }
}

#[test]
fn incurred_release_fixture_respects_ragged_observations_and_recovers_from_gaps() {
    let mut cells: Vec<_> = include_str!("../../../../tests/fixtures/incurred_release.csv")
        .lines()
        .flat_map(|row| row.split(','))
        .map(|s| {
            if s.is_empty() {
                Xloper12::nil()
            } else {
                Xloper12::number(s.parse().unwrap())
            }
        })
        .collect();
    let miss = missing();
    for (latest, link) in [(135., 435. / 310.), (90., 300. / 220.)] {
        let input = range_2d(&mut cells, 4, 4);
        // SAFETY: The worksheet arguments and the backing cells are live for this call.
        let result = unsafe { copy_matrix(rk_xll_chain_ladder(&input, &miss, &miss), 5, 2) };
        let first = if latest == 90. { link } else { 1. };
        let expected = [
            175.,
            175. * 1.25,
            latest * first * 1.05 * 1.25,
            80. * link * 1.05 * 1.25,
        ];
        for (i, want) in expected.into_iter().enumerate() {
            assert_close(result[2 * i], want, 1e-10);
        }
        cells[9] = Xloper12::nil();
        cells[1] = Xloper12::nil();
        let input = range_2d(&mut cells, 4, 4);
        // SAFETY: The new range borrows the live cells with an interior blank.
        unsafe { assert_error(rk_xll_chain_ladder(&input, &miss, &miss), XLERR_VALUE) };
        cells[1] = Xloper12::number(150.);
    }
}

#[test]
fn numeric_nan_is_not_an_excel_blank() {
    let mut cells = sample();
    cells[7] = Xloper12::number(f64::NAN);
    let input = range_2d(&mut cells, 4, 4);
    let miss = missing();
    // SAFETY: The worksheet arguments and backing cells remain live.
    unsafe { assert_error(rk_xll_chain_ladder(&input, &miss, &miss), XLERR_NUM) };
}

#[test]
fn owned_strings_truncate_only_at_unicode_scalar_boundaries() {
    let prefix = "x".repeat(XL_MAX_STRING_UNITS - 1);
    let s = Xloper12::owned_string(&format!("{prefix}𝄞"));
    let decoded = s.read_string();
    // SAFETY: Transfer this fresh result's owned string once.
    unsafe { free_result_string(&s) };
    assert!(decoded.is_ok_and(|text| text == prefix));
}

#[test]
fn worksheet_model_fits_do_not_discard_observed_cells() {
    let mut cells = sample();
    cells[7] = Xloper12::number(245.);
    let input = range_2d(&mut cells, 4, 4);
    let miss = missing();
    let year = Xloper12::number(12.);
    // SAFETY: The worksheet arguments and backing cells remain live.
    unsafe {
        assert_error(rk_xll_glm(&input, &miss, &miss), XLERR_NUM);
        assert_error(rk_xll_bayesian_odp(&input), XLERR_NUM);
        assert_error(
            rk_xll_asymmetric_cl(&input, &year, &year, &year, &miss, &miss),
            XLERR_NUM,
        );
        assert_error(
            rk_xll_clark_exact_age(&input, &year, &year, &year, &miss),
            XLERR_NUM,
        );
    }
}

#[test]
fn worksheet_cashflows_respect_small_currency_units_and_tail_factors() {
    let mut cells = sample();
    let miss = missing();
    let input = range_2d(&mut cells, 4, 4);
    let tail = Xloper12::number(1.0 + 5e-13);
    // SAFETY: The worksheet arguments and backing cells remain live.
    let (base, with_tail, projected) = unsafe {
        (
            copy_matrix(rk_xll_cashflows(&input, &miss, &miss), 3, 3),
            copy_matrix(rk_xll_cashflows(&input, &tail, &miss), 4, 3),
            copy_matrix(rk_xll_project_triangle(&input, &tail, &miss), 4, 5),
        )
    };
    assert!(with_tail[10] > 0. && projected[4] > projected[3]);
    for cell in &mut cells {
        if let Ok(v) = cell.read_number() {
            *cell = Xloper12::number(v * 1e-16);
        }
    }
    let input = range_2d(&mut cells, 4, 4);
    // SAFETY: The new range borrows the live cells with rescaled values.
    let small = unsafe { copy_matrix(rk_xll_cashflows(&input, &miss, &miss), 3, 3) };
    for i in [2, 5, 8] {
        assert_close(small[i], base[i], 1e-12);
    }
}

#[test]
fn worksheets_do_not_publish_unconverged_model_estimates() {
    // One residual degree of freedom and a very large second increment.
    let mut cells = [
        Some(1.),
        Some(2.),
        Some(3.),
        Some(1.),
        Some(10_000_000_001.),
        None,
        Some(5.),
        None,
        None,
    ]
    .map(|v| v.map_or_else(Xloper12::nil, Xloper12::number));
    let input = range_2d(&mut cells, 3, 3);
    let mut family = counted_string("gamma");
    let gamma = string_arg(&mut family);
    let miss = missing();
    // SAFETY: All operands and the UTF-16 family string remain live here.
    unsafe {
        let tri = triangle(&input).unwrap();
        assert!(!tri.bayesian_odp().unwrap().converged);
        assert!(
            !tri.glm(&reserving_kernels::prelude::GlmOptions::gamma())
                .unwrap()
                .converged
        );
        assert_error(rk_xll_bayesian_odp(&input), XLERR_NUM);
        assert_error(rk_xll_glm(&input, &gamma, &miss), XLERR_NUM);
    }
}

#[test]
fn worksheet_staircase_checks_cover_paired_inputs_and_recalculation() {
    let mut regular = sample();
    let mut extra = sample();
    extra[7] = Xloper12::number(245.);
    let regular = range_2d(&mut regular, 4, 4);
    let extra = range_2d(&mut extra, 4, 4);
    let mut values = [300., 320., 340., 360.].map(Xloper12::number);
    let values = range_2d(&mut values, 4, 1);
    let mut links = [1.6, 1.2, 1.1].map(Xloper12::number);
    let links = range_2d(&mut links, 3, 1);
    let miss = missing();
    // SAFETY: All input ranges stay live and each result is freed once.
    unsafe {
        for (paid, inc) in [(&regular, &extra), (&extra, &regular)] {
            assert_error(rk_xll_case_outstanding(paid, inc), XLERR_NUM);
            assert_error(rk_xll_paid_incurred_chain(paid, inc), XLERR_NUM);
            assert_error(rk_xll_alae_ratio(paid, inc, &values, &miss), XLERR_NUM);
        }
        assert_error(
            rk_xll_credibility_cl(&extra, &links, &links, &miss),
            XLERR_NUM,
        );
        assert_error(rk_xll_separation(&extra, &values, &miss), XLERR_NUM);
        assert_error(rk_xll_mack_tests(&extra), XLERR_NUM);
        let result = copy_matrix(rk_xll_chain_ladder(&extra, &miss, &miss), 5, 2);
        assert_eq!(&result[2..4], &[245., 0.]);
    }
}

#[test]
fn clark_worksheets_refuse_unconverged_results_then_recover() {
    use reserving_kernels::prelude::{ClarkExactAgeOptions, ClarkOptions, clark_mle_exact_age};
    let mut bad = [
        Some(100.),
        Some(101.),
        Some(102.),
        Some(104.),
        Some(2.),
        Some(3.),
        Some(8.),
        None,
        Some(10.),
        Some(10.),
        None,
        None,
        Some(3.),
        None,
        None,
        None,
    ]
    .map(|x| x.map_or_else(Xloper12::nil, Xloper12::number));
    let mut good = sample();
    let bad = range_2d(&mut bad, 4, 4);
    let good = range_2d(&mut good, 4, 4);
    let miss = missing();
    let year = Xloper12::number(12.);
    // SAFETY: All input ranges stay live and each result is freed once.
    unsafe {
        let tri = triangle(&bad).unwrap();
        let ages = [12., 24., 36., 48.].repeat(4);
        let exact = clark_mle_exact_age(
            tri.data(),
            &ages,
            4,
            4,
            tri.observed_counts(),
            None,
            &ClarkExactAgeOptions::default(),
        )
        .unwrap();
        let regular = tri.clark_ldf(&ClarkOptions::default()).unwrap();
        assert!(!regular.converged && !exact.converged);
        assert!(regular.total_se_aggregate.is_finite() && exact.total_se_aggregate.is_finite());
        for _ in 0..3 {
            assert_error(rk_xll_clark_mle(&bad, &miss), XLERR_NUM);
            assert_error(
                rk_xll_clark_exact_age(&bad, &year, &year, &year, &miss),
                XLERR_NUM,
            );
            assert!(copy_matrix(rk_xll_clark_mle(&good, &miss), 5, 5)[24] > 0.);
            assert!(
                copy_matrix(
                    rk_xll_clark_exact_age(&good, &year, &year, &year, &miss),
                    5,
                    6
                )[29]
                    > 0.
            );
        }
    }
}
