import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from computebudget import Scenario, capacity, estimate

ROOT = Path(__file__).parent
S = Scenario(**json.loads((ROOT / "example.json").read_text()))

class CapacityTests(unittest.TestCase):
    def test_both_boundaries_agree_with_estimator(self):
        for sharded in (True, False):
            with self.subTest(sharded=sharded):
                s = replace(S, kv_sharded=sharded)
                result = capacity(s)
                for key, field in (("maximum_batch_at_context", "batch"),
                                   ("maximum_context_at_batch", "context_tokens")):
                    n = result[key]["maximum"]
                    self.assertGreater(n, 0)
                    self.assertTrue(estimate(replace(s, **{field: n}))["fits"])
                    self.assertFalse(estimate(replace(s, **{field: n + 1}))["fits"])

    def test_weights_too_large_reports_zero(self):
        result = capacity(replace(S, parameters=10**12))
        for key in ("maximum_batch_at_context", "maximum_context_at_batch"):
            self.assertEqual(result[key]["maximum"], 0)
            self.assertTrue(result[key]["none_fit"])
        self.assertFalse(result["current"]["fits"])

    def test_reports_supported_input_ceiling(self):
        s = replace(S, parameters=1, layers=1, kv_heads=1, head_dim=1,
                    batch=1, context_tokens=1, memory_gib_per_device=100000)
        result = capacity(s)
        self.assertEqual(result["maximum_batch_at_context"]["maximum"], 10**12)
        self.assertTrue(result["maximum_batch_at_context"]["validation_limit_reached"])

    def test_cli_capacity_and_conflicting_options(self):
        cmd = [sys.executable, str(ROOT / "computebudget.py"), str(ROOT / "example.json"), "--capacity"]
        ok = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(json.loads(ok.stdout), capacity(S))
        bad = subprocess.run(cmd + ["--contexts", "1024"], capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(bad.stdout, "")
