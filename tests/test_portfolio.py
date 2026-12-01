from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from skynet_next.adaptive_memory import AdaptiveMemory
from skynet_next.config import Settings
from skynet_next.contracts import ExecutionIntent
from skynet_next.demo import run_demo
from skynet_next.execution_model import MarketExecutionState
from skynet_next.feature_store import FeatureDefinition, FeatureValue, PointInTimeFeatureStore
from skynet_next.point_in_time import PointInTimeStore
from skynet_next.simulator import PaperSimulator
from skynet_next.storage import EventStore


class OfflineTests(unittest.TestCase):
    def setUp(self):
        for target in ("socket.socket", "socket.create_connection", "urllib.request.urlopen", "subprocess.Popen"):
            blocker = patch(target, side_effect=AssertionError("External I/O forbidden in offline tests"))
            blocker.start()
            self.addCleanup(blocker.stop)
        self.scratch = TemporaryDirectory(prefix="skynet-test-", dir=Path.cwd())
        self.addCleanup(self.scratch.cleanup)
        self.store = EventStore(Path(self.scratch.name) / "test.sqlite3")
        self.addCleanup(self.store.close)
        self.sim = PaperSimulator(self.store, Settings())

    def order(self, key, *, side="BUY", notional=500.0, **kwargs):
        return ExecutionIntent("synthetic-risk", "DEMO", side, notional, "MARKET", None, key, **kwargs)

    def test_demo_end_to_end(self):
        result = run_demo(Path(self.scratch.name))
        self.assertEqual(result["mode"], "PAPER")
        self.assertEqual(result["point_in_time_signal"], 1.0)
        self.assertEqual(result["fill_status"], "FILLED")
        self.assertTrue(result["idempotent_replay"])
        self.assertTrue(result["audit_chain_valid"])
        self.assertEqual(result["memory_status"], "FILLED")

    def test_idempotent_fill_and_reopen(self):
        order = self.order("repeat")
        first = self.sim.execute(order, 100.0)
        cash = self.sim.snapshot().cash
        quantity = self.sim.snapshot().positions["DEMO"]["quantity"]
        self.assertEqual(first.status, "FILLED")
        self.assertGreater(quantity, 0)
        self.store.close()
        with EventStore(Path(self.scratch.name) / "test.sqlite3") as reopened:
            simulator = PaperSimulator(reopened, Settings())
            second = simulator.execute(order, 100.0)
            self.assertEqual(first.result_id, second.result_id)
            self.assertEqual(cash, simulator.snapshot().cash)
            self.assertEqual(quantity, simulator.snapshot().positions["DEMO"]["quantity"])
            self.assertTrue(reopened.verify_audit_chain()["valid"])

    def test_invalid_price_rejected(self):
        result = self.sim.execute(self.order("bad-price"), 0.0)
        self.assertEqual(result.status, "REJECTED")
        self.assertEqual(self.sim.snapshot().positions, {})

    def test_limited_liquidity_and_fok(self):
        market = MarketExecutionState(available_notional=125.0, displayed_depth_notional=50.0)
        fill = self.sim.execute(self.order("partial"), 100.0, market_state=market)
        self.assertEqual(fill.status, "PARTIALLY_FILLED")
        self.assertLessEqual(fill.filled_notional, 125.0 + 1e-8)
        before = self.sim.snapshot()
        reject = self.sim.execute(self.order("fok", time_in_force="FOK"), 100.0, market_state=market)
        self.assertEqual(reject.status, "REJECTED")
        self.assertEqual(before.cash, self.sim.snapshot().cash)
        self.assertEqual(before.positions, self.sim.snapshot().positions)

    def test_exact_quantity_close_never_flips(self):
        self.sim.execute(self.order("open"), 100.0)
        before = self.sim.snapshot().positions["DEMO"]["quantity"]
        close = self.order("close", side="SELL", notional=before * 110.0,
                           metadata={"risk_reducing": True, "quantity_close": True, "max_close_quantity": before})
        result = self.sim.execute(close, 110.0)
        self.assertEqual(result.status, "FILLED")
        self.assertNotIn("DEMO", self.sim.snapshot().positions)
        self.assertEqual(result.result_id, self.sim.execute(close, 110.0).result_id)
        self.assertNotIn("DEMO", self.sim.snapshot().positions)

    def test_restrictive_control_blocks_entry(self):
        self.store.set_control_state({"mode": "EMERGENCY_STOP", "kill_switch": True})
        result = self.sim.execute(self.order("blocked", metadata={"portfolio_intent_id": "synthetic"}), 100.0)
        self.assertEqual(result.status, "REJECTED")
        self.assertEqual(self.sim.snapshot().positions, {})

    def test_future_revision_excluded(self):
        f = PointInTimeFeatureStore(self.store)
        f.register(FeatureDefinition("signal", "float", "demo", "synthetic", "v1", [], 10_000, True))
        for value, knowledge in [(1.0, "10:01"), (9.0, "10:05")]:
            f.write(FeatureValue("DEMO", "signal", value, "2024-01-01T10:00:00+00:00",
                                 f"2024-01-01T{knowledge}:00+00:00",
                                 f"2024-01-01T{knowledge}:00+00:00", "demo", [], 1.0))
        self.assertEqual(f.vector("DEMO", "2024-01-01T10:02:00+00:00"), {"signal": 1.0})
        self.assertEqual(f.vector("DEMO", "2024-01-01T10:06:00+00:00"), {"signal": 9.0})

    def test_memory_revision(self):
        memory = AdaptiveMemory(self.store)
        a = memory.remember("fact", "demo", {"value": 1}, confidence=0.8, half_life_seconds=3600)
        b = memory.remember("fact", "demo", {"value": 2}, confidence=0.9, half_life_seconds=3600)
        self.assertEqual(b.supersedes, a.record_id)
        self.assertEqual(memory.latest("fact", "demo")["value"], {"value": 2})
        self.assertEqual(memory.retrieve("fact", as_of="2000-01-01T00:00:00+00:00"), [])

    def test_leakage_audit_flags_future(self):
        findings = PointInTimeStore.leakage_audit([{"record_id": "demo", "publication_time": "2024-01-02T00:00:00+00:00"}], "2024-01-01T00:00:00+00:00")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].reason, "PUBLICATION_TIME_AFTER_DECISION")

    def test_live_surface_absent(self):
        self.assertEqual(Settings.mode, "PAPER")
        self.assertFalse(Settings.network_enabled)
        self.assertFalse(Settings.allow_live_trading)
        self.assertFalse(hasattr(PaperSimulator, "apply_external_execution"))
        for module in ("broker_api", "brokers", "live_feed", "runtime_runner", "llm_gateway", "policy", "integration_vault"):
            self.assertIsNone(importlib.util.find_spec("skynet_next." + module))
        with self.assertRaises(TypeError):
            Settings(mode="LIVE")
        with self.assertRaises(ValueError):
            Settings(starting_cash=math.nan)


if __name__ == "__main__":
    unittest.main()
