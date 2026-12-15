#!/usr/bin/env python3
"""Compare the current Rust build with pinned, independently fitted R and Python models."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from parity_python import REFERENCE

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {"R": "0.2.21", "Python": "0.10.1"}
# The R suite covers all five Python metrics plus CDR and GLM.
TOLERANCES = {key: tol for key, (_, tol) in REFERENCE.items()} | {
    "mw_raa_cdr_se": 1e-5,
    "glm_odp_genins_reserve": 1e-6,
    "glm_odp_genins_se": 1e-4,
}


def positive(value, label):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")
    return value


def check_fixtures(fixtures):
    if set(fixtures) != {"raa", "genins"}:
        raise ValueError("expected the RAA and GenIns fixtures")
    for name, rows in fixtures.items():
        if len(rows) != 10 or any(len(row) != 10 for row in rows):
            raise ValueError(f"{name} must be 10 by 10")
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                if i + j < 10:
                    positive(value, f"{name}[{i},{j}]")
                elif value is not None:
                    raise ValueError(f"{name}[{i},{j}] must be unobserved")


def clark_objective(rows, fit):
    """Evaluate the same unscaled profile log likelihood at each fitted curve."""
    omega = positive(fit["omega"], "omega")
    theta = positive(fit["theta_years"], "theta_years")
    growth = [0.0] + [1 / (1 + (theta / (j + 0.5)) ** omega) for j in range(10)]
    terms = []
    for i, row in enumerate(rows):
        count = 10 - i
        ultimate = row[count - 1] / growth[count]
        previous = 0.0
        for j, cumulative in enumerate(row[:count]):
            mean = ultimate * (growth[j + 1] - growth[j])
            terms.append((cumulative - previous) * math.log(mean) - mean)
            previous = cumulative
    return math.fsum(terms)


def verify(reports):
    if set(reports) != {"Rust", "R", "Python"}:
        raise ValueError("all three implementations are required")
    rust = reports["Rust"]
    checks = []
    objectives = {}
    for name, report in reports.items():
        if name in VERSIONS and report["version"] != VERSIONS[name]:
            raise ValueError(f"{name} requires {VERSIONS[name]}, got {report['version']}")
        check_fixtures(report["fixtures"])
        if report["fixtures"] != rust["fixtures"]:
            raise ValueError(f"{name} triangle cells differ from Rust")
        expected_keys = REFERENCE if name == "Python" else TOLERANCES
        if report["values"].keys() != expected_keys.keys():
            raise ValueError(f"{name} missing or unexpected metrics: "
                             f"{report['values'].keys() ^ expected_keys.keys()}")
        for key, value in report["values"].items():
            actual = positive(value, f"{name} {key}")
            if name == "Rust":
                continue
            reference = positive(rust["values"][key], f"Rust {key}")
            error = abs(actual - reference) / reference
            if error > TOLERANCES[key]:
                raise ValueError(f"{name} {key} = {actual}, Rust = {reference}, "
                                 f"relative error {error:.6g} exceeds {TOLERANCES[key]}")
            checks.append({"implementation": name, "metric": key, "rust": reference,
                           "actual": actual, "relative_error": error, "tolerance": TOLERANCES[key]})

        fit = report["clark"]
        # Python 0.10.1 retains no optimizer status. Never infer success from
        # agreement of the reserves.
        if fit["converged"] is not True and not (name == "Python" and fit["converged"] is None):
            raise ValueError(f"{name} Clark fit did not converge")
        objective = clark_objective(report["fixtures"]["genins"], fit)
        objectives[name] = positive(objective, f"{name} Clark objective")
        if name == "Rust":
            if fit["at_bound"] is not False or not math.isclose(
                objective, fit["log_likelihood"], rel_tol=1e-12
            ):
                raise ValueError("Rust Clark fit at bound or objective mismatch")
    return {"checks": checks, "clark_profile_log_likelihood": objectives, "reports": reports}


def run():
    rust = subprocess.check_output(
        ["cargo", "run", "--locked", "--quiet", "--example", "parity_reference"],
        cwd=ROOT, text=True,
    )
    reports = {"Rust": json.loads(rust)}
    with TemporaryDirectory() as directory:
        for name, command in [
            ("R", ["Rscript", "--vanilla", "scripts/parity_r.R"]),
            ("Python", [sys.executable, "scripts/parity_python.py"]),
        ]:
            path = Path(directory) / f"{name}.json"
            subprocess.run([*command, "--skip-timings", "--report", path], cwd=ROOT, check=True)
            reports[name] = json.loads(path.read_text(encoding="utf-8"))
    return verify(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="save the verified results, fits and inputs as JSON")
    args = parser.parse_args()
    try:
        result = run()
        for check in result["checks"]:
            print("{implementation:6} {metric:26} Rust={rust:.9f} external={actual:.9f} "
                  "relative error={relative_error:.3g} tolerance={tolerance:.0e}".format(**check))
        for name, objective in result["clark_profile_log_likelihood"].items():
            fit = result["reports"][name]["clark"]
            status = "converged" if fit["converged"] else "status unavailable"
            print(f"{name:6} Clark omega={fit['omega']:.9g} theta={fit['theta_years']:.9g} years "
                  f"profile log likelihood={objective:.6f} ({status})")
        if args.output:
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
        parser.exit(1, f"Live parity failed: {exc}\n")
    print(f"All {len(result['checks'])} live comparisons passed.")


if __name__ == "__main__":
    main()
