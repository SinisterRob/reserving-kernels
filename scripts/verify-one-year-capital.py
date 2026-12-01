"""Independently reconcile one_year_reserve_capital JSON/CSV exports."""

import argparse
import csv
from fractions import Fraction
from itertools import groupby
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import statistics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label, abs_tol=1e-8):
    require(
        isclose(actual, expected, rel_tol=2e-13, abs_tol=abs_tol),
        f"{label}: {actual} != {expected}",
    )


def exact_tail_weights(totals, confidence):
    """Integrate probability mass over each distinct loss's empirical CDF step."""
    order = sorted(range(len(totals)), key=totals.__getitem__)
    weights = [0.0] * len(totals)
    start = 0
    alpha = Fraction(str(confidence))
    for _, indices in groupby(order, key=totals.__getitem__):
        tied = list(indices)
        end = start + len(tied)
        mass = max(0, Fraction(end, len(totals)) - max(alpha, Fraction(start, len(totals))))
        weight = float(mass / ((1 - alpha) * len(tied)))
        for index in tied:
            weights[index] = weight
        start = end
    return weights


def verify_portfolio(report):
    lines, trials, rows = report["lines"], report["trials"], report["cash_flows"]
    require(lines == ["mw2008_odp", "genins_mack"] and trials == 4096, "unexpected fixture")
    require(len(rows) == trials * len(lines), "incomplete cash-flow export")
    by_source = {line: {} for line in lines}
    draws = {line: [] for line in lines}
    totals, reported_weights = [], []
    max_residual = 0.0
    for trial in range(trials):
        trial_rows = rows[trial * len(lines) : (trial + 1) * len(lines)]
        for line, row in zip(lines, trial_rows, strict=True):
            require((row["trial"], row["line"]) == (trial, line), "trial/line index mismatch")
            opening, paid, closing, adverse = (
                row[key] for key in ("opening_reserve", "paid", "closing_reserve", "adverse_development")
            )
            require(all(map(isfinite, (opening, paid, closing, adverse))), "non-finite cash flow")
            close(adverse, fsum((paid, closing, -opening)), f"{line}/{trial} roll-forward")
            max_residual = max(max_residual, abs(adverse - fsum((paid, closing, -opening))))
            source = row["source_trial"]
            require(source not in by_source[line], f"{line}/{source} reused source trial")
            by_source[line][source] = (opening, paid, closing, adverse)
            draws[line].append(adverse)
        totals.append(fsum(row["adverse_development"] for row in trial_rows))
        weight = trial_rows[0]["portfolio_tail_weight"]
        require(all(row["portfolio_tail_weight"] == weight for row in trial_rows), "unaligned weights")
        reported_weights.append(weight)
    for line in lines:
        require(by_source[line].keys() == set(range(trials)), f"{line} missing source trial")

    expected = exact_tail_weights(totals, report["confidence"])
    for actual, weight in zip(reported_weights, expected, strict=True):
        close(actual, weight, "scenario weight", abs_tol=2e-14)
    close(fsum(reported_weights), 1.0, "weight normalization", abs_tol=2e-14)
    tail_mean = fsum(loss * weight for loss, weight in zip(totals, expected, strict=True))
    mean = fsum(totals) / trials
    allocation = report["allocation"]
    close(allocation["portfolio_risk_measure"], tail_mean, "portfolio TVaR")
    close(allocation["portfolio_mean"], mean, "portfolio mean")
    close(allocation["portfolio_risk_capital"], tail_mean - mean, "portfolio risk capital")
    for i, line in enumerate(lines):
        euler = fsum(loss * weight for loss, weight in zip(draws[line], expected, strict=True))
        close(allocation["allocated_total"][i], euler, f"{line} Euler TVaR")
        close(allocation["allocated_capital"][i], euler - fsum(draws[line]) / trials, f"{line} capital")
    close(fsum(allocation["allocated_capital"]), tail_mean - mean, "allocated risk capital")

    achieved = statistics.correlation(*(draws[line] for line in lines), method="ranked")
    close(report["achieved_spearman"], achieved, "Spearman rank correlation")
    require(abs(achieved - report["target_spearman"]) < 0.02, "missed dependence target")
    print(
        f"target={report['target_spearman']:.2f} achieved={achieved:.6f} "
        f"TVaR={tail_mean:.2f} capital={tail_mean - mean:.2f} "
        f"max cash-flow residual={max_residual:.3g}"
    )
    return by_source, tail_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portfolio", type=Path)
    parser.add_argument("cash_flows", type=Path)
    parser.add_argument("sensitivity", nargs="*", type=Path)
    args = parser.parse_args()
    report = json.loads(args.portfolio.read_text(encoding="utf-8"))
    with args.cash_flows.open(encoding="utf-8", newline="") as stream:
        parsed = [
            {
                key: (value if key == "line" else int(value) if key in ("trial", "source_trial") else float(value))
                for key, value in row.items()
            }
            for row in csv.DictReader(stream)
        ]
    require(parsed == report["cash_flows"], "CSV numeric rows differ from JSON")
    reference, risk = verify_portfolio(report)
    sweep = [(report["target_spearman"], risk)]
    for path in args.sensitivity:
        alternative = json.loads(path.read_text(encoding="utf-8"))
        draws, risk = verify_portfolio(alternative)
        require(draws == reference, "sensitivity changed the original source cash flows")
        sweep.append((alternative["target_spearman"], risk))
    risks = [risk for _, risk in sorted(sweep)]
    require(all(a < b for a, b in zip(risks, risks[1:])), "TVaR did not increase in this sweep")
    print(f"Verified {len(parsed)} JSON/CSV cash-flow rows and {len(sweep)} dependence settings.")


if __name__ == "__main__":
    main()
