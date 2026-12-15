"""Exercise the live parity checker without installing the external model packages."""

from copy import deepcopy
import json
import subprocess
import unittest

from verify_parity import REFERENCE, ROOT, VERSIONS, verify


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rust = json.loads(subprocess.check_output(
            ["cargo", "run", "--quiet", "--locked", "--example", "parity_reference"],
            cwd=ROOT, text=True,
        ))

    def setUp(self):
        # These copies test report validation only. verify_parity.py performs
        # the independent R and Python fits in a separate, opt-in run.
        self.reports = {"Rust": deepcopy(self.rust)}
        for name, version in VERSIONS.items():
            self.reports[name] = dict(deepcopy(self.rust), version=version)
        python = self.reports["Python"]
        python["values"] = {key: python["values"][key] for key in REFERENCE}
        python["clark"]["converged"] = None

    def test_complete_run(self):
        result = verify(self.reports)
        self.assertEqual(len(result["checks"]), 13)
        self.assertEqual(set(result["clark_profile_log_likelihood"]), set(self.reports))

    def test_live_drift_even_if_fixed_references_match(self):
        self.reports["Rust"]["values"]["mack_raa_se"] *= 1.001
        with self.assertRaisesRegex(ValueError, "mack_raa_se.*exceeds"):
            verify(self.reports)

    def test_reject_incomplete_or_extra_metrics(self):
        del self.reports["R"]["values"]["glm_odp_genins_se"]
        with self.assertRaisesRegex(ValueError, "glm_odp_genins_se"):
            verify(self.reports)
        self.reports["R"]["values"] = dict(self.rust["values"], extra=1.0)
        with self.assertRaisesRegex(ValueError, "extra"):
            verify(self.reports)

    def test_reject_non_numeric_or_invalid_metrics(self):
        for value in [None, True, float("inf"), float("nan"), 0]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive finite"):
                self.reports["Python"]["values"]["mack_genins_se"] = value
                verify(self.reports)

    def test_reject_cell_and_shape_drift(self):
        row = self.reports["R"]["fixtures"]["genins"][1]
        row[0] += 1.0
        with self.assertRaisesRegex(ValueError, "cells differ"):
            verify(self.reports)
        row[-1] = 0.0
        with self.assertRaisesRegex(ValueError, "unobserved"):
            verify(self.reports)
        row.pop()
        with self.assertRaisesRegex(ValueError, "10 by 10"):
            verify(self.reports)

    def test_require_versions_and_models(self):
        self.reports["Python"]["version"] = "0.10.2"
        with self.assertRaisesRegex(ValueError, "requires"):
            verify(self.reports)
        del self.reports["Python"]
        with self.assertRaisesRegex(ValueError, "three implementations"):
            verify(self.reports)

    def test_reject_bad_fit_or_inconsistent_objective(self):
        self.reports["Python"]["clark"]["converged"] = False
        with self.assertRaisesRegex(ValueError, "did not converge"):
            verify(self.reports)
        self.reports["Rust"]["clark"]["theta_years"] *= 12
        with self.assertRaisesRegex(ValueError, "objective mismatch"):
            verify(self.reports)


if __name__ == "__main__":
    unittest.main()
