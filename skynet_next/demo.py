"""Run a synthetic, local-only paper trading demonstration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .adaptive_memory import AdaptiveMemory
from .config import Settings
from .contracts import ExecutionIntent
from .feature_store import FeatureDefinition, FeatureValue, PointInTimeFeatureStore
from .simulator import PaperSimulator
from .storage import EventStore


def run_demo(scratch: Path) -> dict:
    # Always create a fresh, disposable database. Do not accept an existing database.
    with TemporaryDirectory(prefix="skynet-demo-", dir=scratch) as directory:
        with EventStore(Path(directory) / "synthetic.sqlite3") as store:
            features = PointInTimeFeatureStore(store)
            features.register(FeatureDefinition(
                "example_signal", "float", "demo", "Fabricated input", "demo-v1",
                ["synthetic"], 10_000.0, True
            ))
            features.write(FeatureValue(
                "DEMO", "example_signal", 1.0, "2024-01-01T10:00:00+00:00",
                "2024-01-01T10:01:00+00:00", "2024-01-01T10:01:00+00:00",
                "synthetic-transform-v1", [], 1.0
            ))
            features.write(FeatureValue(
                "DEMO", "example_signal", 9.0, "2024-01-01T10:00:00+00:00",
                "2024-01-01T10:05:00+00:00", "2024-01-01T10:05:00+00:00",
                "synthetic-transform-v1", [], 1.0
            ))
            snapshot = features.snapshot(["DEMO"], "2024-01-01T10:02:00+00:00")

            simulator = PaperSimulator(store, Settings())
            intent = ExecutionIntent(
                "synthetic-risk-example", "DEMO", "BUY", 500.0, "MARKET", None,
                "demo-paper-buy-1", strategy_id="manual-example"
            )
            fill = simulator.execute(intent, 100.0)
            replayed = simulator.execute(intent, 100.0)
            memory = AdaptiveMemory(store)
            memory.remember("execution", "synthetic-first-order",
                            {"status": fill.status}, confidence=0.8,
                            half_life_seconds=3600.0)
            portfolio = simulator.snapshot({"DEMO": 100.0})
            audit = store.verify_audit_chain()
            return {
                "mode": "PAPER",
                "synthetic_data": True,
                "point_in_time_signal": snapshot["assets"]["DEMO"]["example_signal"],
                "fill_status": fill.status,
                "filled_notional": round(fill.filled_notional, 2),
                "fees": round(fill.fees, 4),
                "position_quantity": round(portfolio.positions.get("DEMO", {}).get("quantity", 0.0), 6),
                "idempotent_replay": fill.result_id == replayed.result_id,
                "memory_status": memory.latest("execution", "synthetic-first-order")["value"]["status"],
                "audit_chain_valid": audit["valid"],
                "audit_event_count": audit["events"],
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="paper", choices=["paper"])
    parser.parse_args()
    print(json.dumps(run_demo(Path.cwd()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
