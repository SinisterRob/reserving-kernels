use reserving_kernels::excess::excess_development::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn exact_conservation_identity_across_all_maturities() {
    let gu_cdfs = [2.40, 1.65, 1.25, 1.08, 1.00];
    let excess_ratios = [0.15, 0.22, 0.28, 0.32, 0.35];
    let ult_ratio = 0.35;
    let limit = 250_000.0;

    let factors = from_excess_ratios(limit, &gu_cdfs, &excess_ratios, ult_ratio).unwrap();

    // Excess CDFs must exceed ground-up CDFs when excess ratio increases with age.
    for j in 0..4 {
        assert!(factors.excess_cdf[j] > factors.ground_up_cdf[j]);
        assert!(factors.limited_cdf[j] < factors.ground_up_cdf[j]);
    }

    // Exact conservation: Lim_Ult + XS_Ult == GU_Ult at every origin.
    let gu_latest = [1_000_000.0, 950_000.0, 900_000.0, 800_000.0, 700_000.0];
    let mut lim_latest = Vec::new();
    let mut xs_latest = Vec::new();
    for i in 0..5 {
        let age = 4 - i;
        let r = excess_ratios[age];
        lim_latest.push(gu_latest[i] * (1.0 - r));
        xs_latest.push(gu_latest[i] * r);
    }

    let proj = project_split_losses(&lim_latest, &xs_latest, &factors).unwrap();
    assert!(proj.max_conservation_error < 1e-8);
    for i in 0..5 {
        let sum = proj.limited_ultimate[i] + proj.excess_ultimate[i];
        assert!((sum - proj.ground_up_ultimate[i]).abs() < 1e-8);
    }
}

#[test]
fn severity_schedule_and_layer_cdfs_are_consistent() {
    let gu_cdfs = [2.0, 1.4, 1.1, 1.0];
    // Severity grows with maturity (typical WC/liability claim-size emergence).
    let dists = [
        SeverityDistribution::Lognormal {
            mu: 9.8,
            sigma: 1.2,
        },
        SeverityDistribution::Lognormal {
            mu: 10.1,
            sigma: 1.25,
        },
        SeverityDistribution::Lognormal {
            mu: 10.3,
            sigma: 1.28,
        },
        SeverityDistribution::Lognormal {
            mu: 10.4,
            sigma: 1.3,
        },
    ];
    let ult = &dists[3];

    let xs = from_severity_schedule(100_000.0, &gu_cdfs, &dists, ult).unwrap();
    assert!(xs.excess_cdf[0] > gu_cdfs[0]);
    assert!((xs.excess_cdf[3] - 1.0).abs() < 1e-12);

    let layer = layer_from_severity_schedule(100_000.0, 400_000.0, &gu_cdfs, &dists, ult).unwrap();
    assert!(layer.layer_cdf[0] > gu_cdfs[0]);
    assert!((layer.layer_cdf[3] - 1.0).abs() < 1e-12);
}
