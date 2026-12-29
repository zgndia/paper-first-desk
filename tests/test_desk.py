"""Tests for desk.py. Synthetic data only; nothing here is market evidence.

Run: python3 -m unittest discover -s tests -v
"""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta

from scripts.desk import pass_mark

DESK = os.path.join(os.path.dirname(__file__), "..", "scripts", "desk.py")


def run(*args):
    proc = subprocess.run([sys.executable, DESK, *args],
                          capture_output=True, text=True)
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else {}


def write_prices(path, closes, symbol="DEMO", source="synthetic-test"):
    start = date(2024, 1, 1)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp", "symbol", "open", "high", "low", "close", "volume", "source"])
        prev = closes[0]
        for i, close in enumerate(closes):
            writer.writerow([(start + timedelta(days=i)).isoformat(), symbol,
                             prev, max(prev, close) * 1.001, min(prev, close) * 0.999,
                             close, 1000, source])
            prev = close


def trending_closes(n=800):
    return [100 * (1.001 ** i) * (1 + 0.01 * math.sin(i / 9.0)) for i in range(n)]


class DeskTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.project = os.path.join(self.dir, "desk")
        code, _ = run("init", "--project", self.project)
        self.assertEqual(code, 0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_check_data_clean_and_outlier_blocked(self):
        clean = os.path.join(self.dir, "clean.csv")
        write_prices(clean, [100 + (i % 5) for i in range(60)])
        code, out = run("check-data", clean)
        self.assertEqual((code, out["verdict"]), (0, "CLEAN"))

        bad = os.path.join(self.dir, "bad.csv")
        closes = [100 + (i % 5) for i in range(60)]
        closes[30] = 1000  # planted typo
        write_prices(bad, closes)
        code, out = run("check-data", bad)
        self.assertEqual(code, 2)
        self.assertEqual(out["verdict"], "BLOCKED")
        self.assertTrue(any("outlier" in p for b in out["blocked"] for p in b["problems"]))

    def test_check_data_accepts_utf8_bom(self):
        path = os.path.join(self.dir, "bom.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            fh.write("\ufefftimestamp,symbol,open,high,low,close,volume,source\n")
            fh.write("2024-01-01,DEMO,100,101,99,100,1000,synthetic-test\n")
        code, out = run("check-data", path)
        self.assertEqual((code, out["verdict"], out["rows_checked"]), (0, "CLEAN", 1))

    def test_check_data_flags_out_of_order_timestamps_per_symbol(self):
        disordered = os.path.join(self.dir, "disordered.csv")
        with open(disordered, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "symbol", "open", "high", "low", "close", "volume", "source"])
            writer.writerow(["2024-01-01", "AAA", 100, 101, 99, 100, 1000, "synthetic-test"])
            writer.writerow(["2024-01-03", "AAA", 100, 101, 99, 100, 1000, "synthetic-test"])
            writer.writerow(["2024-01-02", "AAA", 100, 101, 99, 100, 1000, "synthetic-test"])
        code, out = run("check-data", disordered)
        self.assertEqual((code, out["verdict"]), (2, "BLOCKED"))
        self.assertEqual(out["blocked"][0]["row"], 2)
        self.assertTrue(any("timestamps out of order for AAA" in p for p in out["blocked"][0]["problems"]))

        interleaved = os.path.join(self.dir, "interleaved.csv")
        with open(interleaved, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "symbol", "open", "high", "low", "close", "volume", "source"])
            writer.writerow(["2024-01-01", "AAA", 100, 101, 99, 100, 1000, "synthetic-test"])
            writer.writerow(["2024-01-05", "BBB", 200, 201, 199, 200, 1000, "synthetic-test"])
            writer.writerow(["2024-01-02", "AAA", 100, 101, 99, 100, 1000, "synthetic-test"])
            writer.writerow(["2024-01-06", "BBB", 200, 201, 199, 200, 1000, "synthetic-test"])
        code, out = run("check-data", interleaved)
        self.assertEqual((code, out["verdict"]), (0, "CLEAN"))

        def test_check_data_blocks_empty_csv_and_empty_file(self):
                header_only = os.path.join(self.dir, "header_only.csv")
                with open(header_only, "w", newline="", encoding="utf-8") as fh:
                    fh.write("timestamp,symbol,open,high,low,close,volume,source\n")
                code, out = run("check-data", header_only)
                self.assertEqual((code, out["verdict"], out["rows_checked"]), (2, "BLOCKED", 0))
                self.assertTrue(any("no data rows" in p for b in out["blocked"] for p in b["problems"]))
            
                empty_file = os.path.join(self.dir, "empty.csv")
                with open(empty_file, "w", newline="", encoding="utf-8") as fh:
                    pass
                code, out = run("check-data", empty_file)
                self.assertEqual((code, out["verdict"], out["rows_checked"]), (2, "BLOCKED", 0))
                self.assertTrue(any("no data rows" in p for b in out["blocked"] for p in b["problems"]))

    def test_backtest_rejects_invalid_costs_before_reading_data(self):
        for flag in ("--fee-bps", "--slippage-bps"):
            for value in ("-10", "nan", "inf"):
                with self.subTest(flag=flag, value=value):
                    proc = subprocess.run([sys.executable, DESK, "backtest",
                                           "missing.csv", flag, value],
                                          capture_output=True, text=True)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("finite non-negative number", proc.stderr)
                    self.assertNotIn("Traceback", proc.stderr)

    def test_backtest_accepts_zero_costs(self):
        prices = os.path.join(self.dir, "prices.csv")
        write_prices(prices, trending_closes())
        code, out = run("backtest", prices, "--fee-bps", "0", "--slippage-bps", "0")
        self.assertEqual(code, 0)
        self.assertEqual(out["fee_bps_per_side"], 0)
        self.assertEqual(out["slippage_bps_per_side"], 0)

    def test_backtest_walk_forward_and_trial_log(self):
        prices = os.path.join(self.dir, "prices.csv")
        write_prices(prices, trending_closes())
        trials = os.path.join(self.project, "reports", "trials.csv")
        code, out = run("backtest", prices, "--strategy", "trend",
                        "--log-trial", trials)
        self.assertEqual(code, 0)
        self.assertTrue(out["walk_forward"])
        self.assertGreater(out["check_days"], 300)
        self.assertIn("sharpe", out)
        with open(trials, encoding="utf-8") as fh:
            self.assertEqual(len(list(csv.DictReader(fh))), 1)

    def test_judge_pass_mark_rises_and_rejects_luck(self):
        code, out = run("judge", "--t-stat", "2.5", "--trials", "1000",
                        "--sharpe", "1.2", "--buyhold-sharpe", "0.8", "--trades", "150")
        self.assertEqual((code, out["verdict"]), (2, "REJECTED"))
        self.assertGreater(out["pass_mark"], 3.0)

        code, out = run("judge", "--t-stat", "4.5", "--trials", "10",
                        "--sharpe", "1.2", "--buyhold-sharpe", "0.8", "--trades", "40")
        self.assertEqual(out["verdict"], "INSUFFICIENT")

        code, out = run("judge", "--t-stat", "4.5", "--trials", "10",
                        "--sharpe", "1.2", "--buyhold-sharpe", "0.8", "--trades", "150")
        self.assertEqual((code, out["verdict"]), (0, "ACCEPTED"))

    def test_judge_rejects_impossible_inputs(self):
        base = {
            "--t-stat": "4.5",
            "--trials": "10",
            "--sharpe": "1.2",
            "--buyhold-sharpe": "0.8",
            "--trades": "150",
        }
        bad_cases = [
            ("--trials", "0"),
            ("--trials", "-5"),
            ("--trades", "-1"),
            ("--t-stat", "nan"),
            ("--t-stat", "inf"),
            ("--sharpe", "nan"),
            ("--sharpe", "-inf"),
            ("--buyhold-sharpe", "nan"),
            ("--buyhold-sharpe", "inf"),
        ]
        for flag, value in bad_cases:
            with self.subTest(flag=flag, value=value):
                params = dict(base)
                params[flag] = value
                args = ["judge"]
                for k, v in params.items():
                    args.append(f"{k}={v}")
                code, out = run(*args)
                self.assertEqual(code, 2)
                self.assertIn("error", out)
                self.assertNotIn("verdict", out)

        # Valid ACCEPTED and REJECTED verdicts stay unchanged.
        code, out = run("judge", "--t-stat", "4.5", "--trials", "10",
                        "--sharpe", "1.2", "--buyhold-sharpe", "0.8", "--trades", "150")
        self.assertEqual((code, out["verdict"]), (0, "ACCEPTED"))
        code, out = run("judge", "--t-stat", "1.5", "--trials", "10",
                        "--sharpe", "0.5", "--buyhold-sharpe", "0.8", "--trades", "150")
        self.assertEqual((code, out["verdict"]), (2, "REJECTED"))

    def test_pass_mark_is_monotonic_and_pinned_at_trial_counts(self):
        trial_counts = [0, 1, 5, 12, 50, 200]
        marks = [pass_mark(trials) for trials in trial_counts]
        self.assertEqual(marks, sorted(marks))
        self.assertEqual(marks[:4], [3.0, 3.0, 3.0, 3.0])
        self.assertAlmostEqual(pass_mark(50), 3.090232, places=5)
        self.assertAlmostEqual(pass_mark(200), 3.480756, places=5)

    def order(self, **overrides):
        base = {"order_id": "ord-1", "symbol": "DEMO", "side": "buy",
                "entry": 100, "stop": 95, "strategy": "trend",
                "price_timestamp": "2026-12-27T00:00:00+00:00"}
        base.update(overrides)
        return json.dumps(base)

    def test_guard_sizes_from_risk_and_kill_switch_blocks(self):
        code, out = run("guard", "--project", self.project,
                        "--order-json", self.order(),
                        "--now", "2026-12-27T01:00:00+00:00")
        self.assertEqual((code, out["verdict"]), (0, "PASS"))
        self.assertAlmostEqual(out["quantity"], 10.0)  # $50 budget / $5 stop
        self.assertAlmostEqual(out["risk_amount"], 50.0)

        with open(os.path.join(self.project, "KILL"), "w", encoding="utf-8") as fh:
            fh.write("stop")
        code, out = run("guard", "--project", self.project,
                        "--order-json", self.order(),
                        "--now", "2026-12-27T01:00:00+00:00")
        self.assertEqual((code, out["verdict"]), (2, "BLOCKED"))

    def test_guard_blocks_oversized_and_stale(self):
        code, out = run("guard", "--project", self.project,
                        "--order-json", self.order(quantity=100),
                        "--now", "2026-12-27T01:00:00+00:00")
        self.assertEqual(out["verdict"], "BLOCKED")
        code, out = run("guard", "--project", self.project,
                        "--order-json", self.order(),
                        "--now", "2026-12-30T01:00:00+00:00")
        self.assertEqual(out["verdict"], "BLOCKED")

    def test_paper_order_idempotent(self):
        args = ("paper-order", "--project", self.project,
                "--order-json", self.order(), "--now", "2026-12-27T01:00:00+00:00")
        code, out = run(*args)
        self.assertEqual((code, out["status"]), (0, "paper_fill_recorded"))
        code, out = run(*args)
        self.assertEqual(out["status"], "duplicate_no_new_fill")
        fills = os.path.join(self.project, "reports", "fills.csv")
        with open(fills, encoding="utf-8") as fh:
            self.assertEqual(len(list(csv.DictReader(fh))), 1)

    def test_allocate_caps_and_correlated_share_slot(self):
        path = os.path.join(self.dir, "returns.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "calm", "wild", "calm_twin"])
            for i in range(200):
                calm = 0.001 * math.sin(i / 7.0)
                writer.writerow([f"2024-01-{(i % 28) + 1:02d}", calm,
                                 0.01 * math.cos(i / 5.0), calm * 1.01])
        code, out = run("allocate", path)
        self.assertEqual(code, 0)
        self.assertTrue(all(w <= 0.3501 for w in out["allocation"].values()))
        self.assertIn(["calm", "calm_twin"], out["groups_sharing_a_slot"])
        self.assertAlmostEqual(sum(out["allocation"].values()) + out["cash"], 1.0, places=3)

    def test_regime_and_auditor(self):
        prices = os.path.join(self.dir, "prices.csv")
        write_prices(prices, trending_closes(200))
        code, out = run("regime", prices)
        self.assertEqual(code, 0)
        self.assertTrue(0 < out["size"] <= 1.0)

        paper = os.path.join(self.dir, "paper.csv")
        with open(paper, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "return"])
            for i in range(30):
                writer.writerow([f"2026-12-{(i % 28) + 1:02d}", -0.004])
        code, out = run("auditor", "--paper-returns", paper,
                        "--test-mean-daily", "0.001", "--daily-vol", "0.01")
        self.assertEqual(code, 0)
        self.assertLess(out["gap_score"], -2)
        self.assertEqual(out["action"], "step_down_one_level")


if __name__ == "__main__":
    unittest.main()
