"""Public demonstration settings. No configuration files or environment are loaded."""

from dataclasses import dataclass
import math
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class Settings:
    """Illustrative simulation parameters, not the original operator settings."""

    starting_cash: float = 10_000.0
    base_slippage_bps: float = 2.0
    fee_bps: float = 1.0

    mode: ClassVar[str] = "PAPER"
    network_enabled: ClassVar[bool] = False
    allow_live_trading: ClassVar[bool] = False

    def __post_init__(self):
        for name in ("starting_cash", "base_slippage_bps", "fee_bps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.starting_cash <= 0:
            raise ValueError("starting cash must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class RiskLimits:
    """Explicit local experiment limits; no original configuration defaults."""

    max_daily_drawdown: float
    max_total_drawdown: float
    max_gross_exposure: float
    max_net_exposure: float
    max_asset_exposure: float
    max_trade_risk: float
    max_epistemic_uncertainty: float
    max_probability_of_loss: float
    stale_market_seconds: int
    min_independent_sources: int
    min_effective_experts: float
    max_order_participation: float
    max_single_order_notional: float
    liquidity_haircut: float
    max_correlated_cluster_exposure: float
    correlation_threshold: float
    max_strategy_exposure: float
    max_open_position_plans: int

    def __post_init__(self):
        fractions = (
            "max_daily_drawdown", "max_total_drawdown", "max_trade_risk",
            "max_epistemic_uncertainty", "max_probability_of_loss",
            "max_order_participation", "liquidity_haircut", "correlation_threshold",
        )
        integers = ("stale_market_seconds", "min_independent_sources", "max_open_position_plans")
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if name in fractions and value > 1:
                raise ValueError(f"{name} must be a fraction")
            if name in integers and not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
