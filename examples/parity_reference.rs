//! Emit the current build's RAA and GenIns results for scripts/verify_parity.py.
use reserving_kernels::{
    datasets,
    stochastic::{
        clark_mle::{ClarkOptions, fit_clark_ldf},
        glm_reserving::{GlmDesign, GlmFamily, GlmOptions, fit_glm},
        mack, merz_wuthrich,
    },
    types::Triangle,
};
use serde_json::json;

fn rows(triangle: &Triangle) -> Vec<&[f64]> {
    triangle.data().chunks_exact(triangle.n_devs()).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raa = datasets::raa();
    let genins = datasets::genins();
    let raa_mack = mack::analyze(&raa.view(), 1.0)?;
    let genins_mack = mack::analyze(&genins.view(), 1.0)?;
    let mw = merz_wuthrich::analyze(&raa.view())?;
    let clark = fit_clark_ldf(&genins.view(), &ClarkOptions::loglogistic())?;
    let glm = fit_glm(
        &genins.view(),
        &GlmOptions::new(GlmFamily::Odp, GlmDesign::CrossClassified),
    )?;

    // Non-finite estimates must never pass as JSON null. Only unobserved
    // triangle cells are allowed to use that representation.
    let values = [
        ("mack_raa_reserve", raa_mack.total_reserve),
        ("mack_raa_se", raa_mack.total_standard_error),
        ("mw_raa_cdr_se", mw.total_cdr_standard_error),
        ("mack_genins_reserve", genins_mack.total_reserve),
        ("mack_genins_se", genins_mack.total_standard_error),
        ("clark_ll_genins_reserve", clark.total_reserve),
        ("glm_odp_genins_reserve", glm.total_reserve),
        ("glm_odp_genins_se", glm.total_prediction_error),
    ];
    if !glm.converged || !clark.converged || clark.at_bound {
        return Err("GenIns GLM or Clark fit failed to converge to an interior solution".into());
    }
    if !values.iter().all(|(_, x)| x.is_finite())
        || ![
            clark.omega,
            clark.theta,
            clark.log_likelihood,
            clark.max_grad_norm,
        ]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err("non-finite parity estimate".into());
    }
    let report = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "fixtures": {"raa": rows(&raa), "genins": rows(&genins)},
        "values": std::collections::BTreeMap::from(values),
        "clark": {
            "omega": clark.omega,
            "theta_years": clark.theta,
            "log_likelihood": clark.log_likelihood,
            "max_grad_norm": clark.max_grad_norm,
            "converged": clark.converged,
            "at_bound": clark.at_bound,
        }
    });
    println!("{report}");
    Ok(())
}
