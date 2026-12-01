"""Synthetic backtest, dataset passport and deterministic risk decision examples."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .alpha_dsl import FactorTerm, StrategyGenome, evaluate_genome
from .config import RiskLimits
from .contracts import Action, Mode, PortfolioIntent, PortfolioSnapshot
from .data_quality import DataQualityGate, DatasetPassport
from .risk import HardRiskKernel
from .storage import EventStore
from .util import sha256_json
from .validation import performance_metrics, purged_walk_forward_splits


def example_limits() -> RiskLimits:
    """Invented test limits, intentionally not taken from the operator configuration."""
    return RiskLimits(
        max_daily_drawdown=0.15, max_total_drawdown=0.25,
        max_gross_exposure=0.8, max_net_exposure=0.7,
        max_asset_exposure=0.2, max_trade_risk=0.025,
        max_epistemic_uncertainty=0.6, max_probability_of_loss=0.55,
        stale_market_seconds=120, min_independent_sources=2,
        min_effective_experts=2.0, max_order_participation=0.1,
        max_single_order_notional=1800.0, liquidity_haircut=0.75,
        max_correlated_cluster_exposure=0.3, correlation_threshold=0.85,
        max_strategy_exposure=0.25, max_open_position_plans=4,
    )


def example_genome() -> StrategyGenome:
    """A deliberately simple illustrative rule, not a private or validated strategy."""
    return StrategyGenome(
        name="Synthetic momentum example",
        thesis="Exercise the evaluator on a fabricated oscillating price series.",
        asset_class="SYNTHETIC", horizon="1D",
        terms=[FactorTerm("momentum", 1.0, window=3)],
        entry_threshold=0.015, exit_threshold=0.003,
        max_holding_steps=4, stop_loss=0.08, take_profit=0.1,
        long_enabled=True, short_enabled=False, source="synthetic_example",
    )


def example_prices() -> list[float]:
    return [100.0 + 2.0 * (i % 12 if i % 12 < 6 else 12 - i % 12) for i in range(72)]


def example_passport(prices: list[float]) -> DatasetPassport:
    """Metadata for a fabricated series; the gate checks claims, not market truth."""
    return DatasetPassport(
        dataset_id="synthetic-example-v1", source="generated-by-demo",
        content_hash=sha256_json(prices), start_time="2024-01-01",
        end_time="2024-03-12", row_count=len(prices),
        point_in_time_safe=True, survivorship_safe=True,
        corporate_actions_adjusted=True, adjustment_method="SYNTHETIC-NOT-APPLICABLE",
        symbol_master_version="synthetic-v1", calendar_id="synthetic-daily",
        lineage_uri="generated:example_prices", license_id="synthetic-demo",
        metadata={"synthetic": True},
    )


def run_research_demo(scratch: Path) -> dict:
    prices = example_prices()
    genome = example_genome()
    split = next(purged_walk_forward_splits(
        len(prices), train_size=24, validation_size=12, test_size=12, purge=2, embargo=2
    ))
    backtest = evaluate_genome(
        genome, prices, cost_bps=10,
        start_index=split.test[0], end_index=split.test[-1],
    )
    metrics = performance_metrics(backtest.returns)
    passport = DataQualityGate.evaluate(example_passport(prices))
    with TemporaryDirectory(prefix="skynet-demo-", dir=scratch) as directory:
        with EventStore(Path(directory) / "research.sqlite3") as store:
            risk = HardRiskKernel(store, example_limits())
            snapshot = PortfolioSnapshot(10_000, 10_000, 10_000, 10_000, 0.0, 0.0, {})
            intent = PortfolioIntent(
                "synthetic-decision", "DEMO", Action.ENTER_LONG, 500.0,
                10.0, 95.0, 110.0, 0.8, strategy_id="manual-example"
            )
            inputs = dict(
                market_age_seconds=1.0, uncertainty=0.2, probability_of_loss=0.3,
                interval_lower=0.01, interval_upper=0.05, independent_sources=2,
                effective_experts=2.0, market_price=100.0
            )
            admitted = risk.evaluate(intent, snapshot, Mode.PAPER, **inputs)
            denied = risk.evaluate(intent, snapshot, Mode.PAPER, **{**inputs, "market_age_seconds": 999.0})
            audit = store.verify_audit_chain()
            return {
                "synthetic_data": True,
                "mode": "PAPER",
                "test_segment_observations": metrics.observations,
                "simulated_turnover_events": backtest.trades,
                "simulated_transaction_cost_fraction": backtest.costs,
                "simulated_max_drawdown": metrics.max_drawdown,
                "dataset_metadata_gate": passport["passed"],
                "missing_dataset_passport_denied": not DataQualityGate.evaluate(None)["passed"],
                "risk_fresh_example": admitted.verdict.value,
                "risk_stale_example": denied.verdict.value,
                "risk_stale_reasons": denied.reason_codes,
                "risk_audit_valid": audit["valid"],
                "risk_audit_events": audit["events"],
            }


def main() -> None:
    print(json.dumps(run_research_demo(Path.cwd()), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
