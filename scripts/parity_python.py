#!/usr/bin/env python3
"""Reproducible chainladder-python parity & timing harness for reserving-kernels.

Requires: `chainladder` (>= 0.10; README timings use 0.10.1) and `numpy`.

Every parity value is asserted against the reserving-kernels reference below
within an explicit tolerance; the script exits non-zero on any mismatch.
Timings are informational only and include Python interpreter / pandas
overhead.

Usage:
    python3 scripts/parity_python.py [--skip-timings] [--report PATH]
"""

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

MIN_CHAINLADDER = (0, 10)

# Reference values produced by reserving-kernels (and asserted in
# tests/source_benchmarks.rs). Tolerances are relative.
REFERENCE = {
    # Mack (1993) RAA: reserve 52,135.23, total SE 26,909.01.
    "mack_raa_reserve": (52_135.23, 1e-6),
    "mack_raa_se": (26_909.01, 1e-5),
    # Taylor & Ashe GenIns: reserve 18,680,855.61, total Mack SE 2,447,094.86.
    "mack_genins_reserve": (18_680_855.61, 1e-6),
    "mack_genins_se": (2_447_094.86, 1e-5),
    # Clark (2003) loglogistic LDF on GenIns (no truncation); crate-derived.
    "clark_ll_genins_reserve": (35_534_710.25, 1e-3),
}


def bench_us(fn, reps: int = 20) -> float:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def check(failures: list[str], key: str, actual: float) -> None:
    expected, rel_tol = REFERENCE[key]
    rel_err = abs(actual - expected) / abs(expected)
    passed = math.isfinite(rel_err) and rel_err <= rel_tol
    status = "OK  " if passed else "FAIL"
    print(f"[{status}] {key:<26} actual={actual:,.2f} expected={expected:,.2f} rel_err={rel_err:.2e} tol={rel_tol:.0e}")
    if not passed:
        failures.append(key)


def main() -> int:
    parser = argparse.ArgumentParser(description="chainladder-python parity & timing harness")
    parser.add_argument("--skip-timings", action="store_true", help="skip single-threaded timing benchmarks")
    parser.add_argument("--report", type=Path, help="save fixtures and estimates for verify_parity.py")
    args = parser.parse_args()

    try:
        import chainladder as cl
    except ImportError:
        print("ERROR: the `chainladder` package is not installed (pip install 'chainladder>=0.10').", file=sys.stderr)
        return 2

    match = re.match(r"^(\d+)\.(\d+)", cl.__version__)
    version = (int(match.group(1)), int(match.group(2))) if match else (0, 0)
    print(f"chainladder-python {cl.__version__}")
    if version < MIN_CHAINLADDER:
        print(f"ERROR: chainladder >= {'.'.join(map(str, MIN_CHAINLADDER))} required", file=sys.stderr)
        return 2

    raa = cl.load_sample("raa")
    genins = cl.load_sample("genins")
    failures: list[str] = []

    print("=== Numerical Parity (casact/chainladder-python) ===")
    # The Rust reference uses Mack's minimum rule for the final variance.
    # Python's default log-linear extrapolation gives a different total SE.
    def fit_mack(triangle):
        developed = cl.Development(sigma_interpolation="mack").fit_transform(triangle)
        return cl.MackChainladder().fit(developed)

    mack_raa = fit_mack(raa)
    mack_gen = fit_mack(genins)
    clark_gen = cl.ClarkLDF(growth="loglogistic").fit(genins)
    # ClarkLDF fits a growth curve. Project the annual GenIns diagonal to
    # infinite age using midpoint ages (months), oldest origin first.
    ages = genins.development.to_numpy()[::-1] - 6.0
    maturity = clark_gen.G_(ages).values.ravel()
    latest = genins.latest_diagonal.values.ravel()
    values = {
        "mack_raa_reserve": float(mack_raa.ibnr_.sum()),
        "mack_raa_se": mack_raa.total_mack_std_err_.values.item(),
        "mack_genins_reserve": float(mack_gen.ibnr_.sum()),
        "mack_genins_se": mack_gen.total_mack_std_err_.values.item(),
        "clark_ll_genins_reserve": float((latest * (1 / maturity - 1)).sum()),
    }
    for key in REFERENCE:
        check(failures, key, values[key])

    if args.report:
        def cells(triangle):
            if triangle.shape != (1, 1, 10, 10):
                raise ValueError(f"unexpected fixture dimensions {triangle.shape}")
            return [[None if math.isnan(x) else float(x) for x in row]
                    for row in triangle.values[0, 0]]

        report = {
            "version": cl.__version__,
            "fixtures": {"raa": cells(raa), "genins": cells(genins)},
            "values": values,
            "clark": {
                "omega": clark_gen.omega_.values.item(),
                "theta_years": clark_gen.theta_.values.item() / 12.0,
                # ClarkLDF retains the fitted parameters but drops scipy's status.
                "converged": None,
            },
        }
        args.report.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")

    if not args.skip_timings:
        print("\n=== Median Single-Threaded Timings (include interpreter overhead) ===")
        print(f"Mack Chain Ladder (RAA 10x10):   {bench_us(lambda: fit_mack(raa), 20):.1f} us")
        print(f"Clark Loglogistic MLE (GenIns):  {bench_us(lambda: cl.ClarkLDF(growth='loglogistic').fit(genins), 20):.1f} us")
        print(
            "ODP Bootstrap (GenIns, 1k sims): "
            f"{bench_us(lambda: cl.BootstrapODPSample(n_sims=1000, random_state=42).fit_transform(genins), 5) / 1e3:.2f} ms"
        )

    if failures:
        print(f"\nPARITY FAILED: {', '.join(failures)}", file=sys.stderr)
        return 1
    print("\nAll parity checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
