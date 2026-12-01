from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from skynet_next.alpha_dsl import evaluate_genome, strategy_signal
from skynet_next.config import RiskLimits
from skynet_next.contracts import Action, Mode, PortfolioIntent, PortfolioSnapshot, RiskVerdict
from skynet_next.data_quality import DataQualityGate
from skynet_next.execution_model import MarketExecutionState
from skynet_next.research_demo import example_genome, example_limits, example_passport, example_prices, run_research_demo
from skynet_next.risk import HardRiskKernel
from skynet_next.storage import EventStore
from skynet_next.time_series import aligned_log_returns
from skynet_next.validation import (
    combinatorial_purged_cv_splits, performance_metrics, purged_walk_forward_splits,
)


class ResearchOfflineTests(unittest.TestCase):
    def setUp(self):
        for target in ("socket.socket", "socket.create_connection", "urllib.request.urlopen", "subprocess.Popen"):
            blocker = patch(target, side_effect=AssertionError("External I/O forbidden in offline tests"))
            blocker.start()
            self.addCleanup(blocker.stop)
        self.scratch = TemporaryDirectory(prefix="skynet-test-", dir=Path.cwd())
        self.addCleanup(self.scratch.cleanup)
        self.store = EventStore(Path(self.scratch.name) / "test.sqlite3")
        self.addCleanup(self.store.close)
        self.risk = HardRiskKernel(self.store, example_limits())
        self.snapshot = PortfolioSnapshot(10_000, 10_000, 10_000, 10_000, 0.0, 0.0, {})
        self.inputs = dict(
            market_age_seconds=1.0, uncertainty=0.2, probability_of_loss=0.3,
            interval_lower=0.01, interval_upper=0.05, independent_sources=2,
            effective_experts=2.0, market_price=100.0
        )

    def intent(self, **kwargs):
        return replace(PortfolioIntent(
            "synthetic-risk", "DEMO", Action.ENTER_LONG, 500.0, 10.0, 95.0, 110.0, 0.8,
            strategy_id="manual-example",
        ), **kwargs)

    def evaluate(self, intent=None, snapshot=None, mode=Mode.PAPER, **kwargs):
        return self.risk.evaluate(intent or self.intent(), snapshot or self.snapshot, mode,
                                  **{**self.inputs, **kwargs})

    def test_synthetic_research_demo(self):
        result = run_research_demo(Path(self.scratch.name))
        self.assertTrue(result["synthetic_data"])
        self.assertEqual(result["mode"], "PAPER")
        self.assertGreater(result["test_segment_observations"], 0)
        self.assertGreater(result["simulated_turnover_events"], 0)
        self.assertTrue(result["dataset_metadata_gate"])
        self.assertTrue(result["missing_dataset_passport_denied"])
        self.assertEqual(result["risk_fresh_example"], "ALLOW")
        self.assertEqual(result["risk_stale_example"], "DENY")
        self.assertTrue(result["risk_audit_valid"])

    def test_backtest_costs_and_prefix_causality(self):
        genome, prices = example_genome(), example_prices()
        free = evaluate_genome(genome, prices, cost_bps=0)
        charged = evaluate_genome(genome, prices, cost_bps=10)
        self.assertGreater(charged.trades, 0)
        self.assertEqual(free.positions, charged.positions)
        self.assertEqual(len(charged.returns), len(charged.signals))
        self.assertAlmostEqual(sum(free.returns) - sum(charged.returns), charged.costs)
        changed = prices[:20] + [900.0] * (len(prices) - 20)
        self.assertEqual(strategy_signal(genome, prices, 19), strategy_signal(genome, changed, 19))
        first = evaluate_genome(genome, prices, end_index=19)
        second = evaluate_genome(genome, changed, end_index=19)
        self.assertEqual(first.returns, second.returns)

    def test_walk_forward_and_cpcv_exclusions(self):
        splits = list(purged_walk_forward_splits(100, train_size=30, validation_size=10, test_size=10, purge=3, embargo=2))
        self.assertGreater(len(splits), 1)
        for s in splits:
            self.assertLess(max(s.train), min(s.validation))
            self.assertLess(max(s.validation), min(s.test))
            self.assertTrue(set(s.train).isdisjoint(s.purged + s.embargoed + s.test))
            self.assertEqual(len(s.purged), 3)
        combinations = list(combinatorial_purged_cv_splits(100, groups=5, test_groups=2, purge=2, embargo=2))
        self.assertEqual(len(combinations), 10)
        for s in combinations:
            self.assertTrue(set(s.train).isdisjoint(s.test + s.purged + s.embargoed))

    def test_metrics_preserve_loss_and_reject_nonfinite(self):
        metrics = performance_metrics([0.1, -0.5, 0.1])
        self.assertAlmostEqual(metrics.total_return, 1.1 * 0.5 * 1.1 - 1)
        self.assertAlmostEqual(metrics.max_drawdown, 0.5)
        self.assertEqual(performance_metrics([0.1, -1.0, 0.2]).max_drawdown, 1.0)
        for invalid in (math.nan, math.inf, -1.1):
            with self.assertRaises(ValueError):
                performance_metrics([0.1, invalid])

    def test_passport_integrity_and_missing_gate(self):
        passport = example_passport(example_prices())
        self.assertTrue(DataQualityGate.evaluate(passport)["passed"])
        self.assertFalse(DataQualityGate.evaluate(None)["passed"])
        passport.row_count += 1
        tampered = DataQualityGate.evaluate(passport)
        self.assertFalse(tampered["passed"])
        self.assertIn("PASSPORT_HASH_MISMATCH", tampered["failed"])
        unsafe = replace(example_passport(example_prices()), point_in_time_safe=False, passport_hash="")
        denied = DataQualityGate.evaluate(unsafe)
        self.assertFalse(denied["passed"])
        self.assertIn("point_in_time", denied["failed"])

    def test_risk_allows_valid_example_and_records_audit(self):
        result = self.evaluate()
        self.assertEqual(result.verdict, RiskVerdict.ALLOW)
        self.assertEqual(result.approved_notional, 500.0)
        self.assertAlmostEqual(result.limits_checked["computed_stop_loss"], 25.0)
        self.assertTrue(self.store.verify_audit_chain()["valid"])
        self.assertEqual(len(self.store.recent("RiskDecision", 10)), 1)

    def test_risk_rejects_understated_loss_and_stale_price(self):
        too_large = self.evaluate(self.intent(target_notional=1500.0, stop_price=70.0, max_loss=1.0))
        self.assertEqual(too_large.verdict, RiskVerdict.DENY)
        self.assertIn("TRADE_RISK_LIMIT", too_large.reason_codes)
        self.assertEqual(too_large.approved_notional, 0.0)
        stale = self.evaluate(market_age_seconds=999)
        self.assertEqual(stale.verdict, RiskVerdict.DENY)
        self.assertIn("STALE_MARKET_DATA", stale.reason_codes)

    def test_risk_rejects_invalid_numeric_and_preserves_drawdown_kill(self):
        invalid = self.evaluate(uncertainty=math.nan)
        self.assertEqual(invalid.verdict, RiskVerdict.DENY)
        self.assertIn("INVALID_RISK_INPUT", invalid.reason_codes)
        drawdown = self.evaluate(snapshot=replace(self.snapshot, equity=7000), uncertainty=math.nan)
        self.assertEqual(drawdown.verdict, RiskVerdict.KILL_SWITCH)
        self.assertIn("DAILY_DRAWDOWN_LIMIT", drawdown.reason_codes)
        self.assertIn("TOTAL_DRAWDOWN_LIMIT", drawdown.reason_codes)

    def test_risk_blocks_halt_and_close_only_entry(self):
        halted = self.evaluate(market_state=MarketExecutionState(halt=True))
        self.assertEqual(halted.verdict, RiskVerdict.DENY)
        self.assertIn("MARKET_HALTED", halted.reason_codes)
        restricted = self.evaluate(mode=Mode.CLOSE_ONLY)
        self.assertEqual(restricted.verdict, RiskVerdict.DENY)
        self.assertIn("CLOSE_ONLY", restricted.reason_codes)

    def test_time_series_rejects_unrelated_dates(self):
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        left = [{"event_time": (start + timedelta(minutes=i)).isoformat(), "price": 100 + i} for i in range(30)]
        right = [{"event_time": (start + timedelta(minutes=i, seconds=2)).isoformat(), "price": 200 + 2 * i} for i in range(30)]
        a, b = aligned_log_returns(left, right)
        self.assertEqual(len(a), 29)
        self.assertEqual(a, b)
        unrelated = [{**row, "event_time": (datetime.fromisoformat(row["event_time"]) + timedelta(days=1)).isoformat()} for row in right]
        self.assertEqual(aligned_log_returns(left, unrelated), ([], []))

    def test_risk_limits_require_explicit_parameters(self):
        with self.assertRaises(TypeError):
            RiskLimits()
        with self.assertRaises(ValueError):
            replace(example_limits(), max_trade_risk=math.inf)
        with self.assertRaises(ValueError):
            replace(example_limits(), min_independent_sources=1.5)


if __name__ == "__main__":
    unittest.main()
