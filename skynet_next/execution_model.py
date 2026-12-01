from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True)
class MarketExecutionState:
    bid: float | None = None
    ask: float | None = None
    daily_volume_notional: float = 10_000_000.0
    available_notional: float = 1_000_000.0
    displayed_depth_notional: float = 250_000.0
    queue_ahead_notional: float = 0.0
    volatility: float = 0.02
    latency_ms: float = 100.0
    halt: bool = False
    short_available: bool = True
    borrow_bps_annual: float = 0.0
    tick_size: float = 0.01
    session_phase: str = "CONTINUOUS"
    auction_imbalance_notional: float = 0.0
    borrow_recall: bool = False
    venue_reject_probability: float = 0.0

    def validate(self, reference_price: float) -> None:
        if reference_price <= 0 or not math.isfinite(reference_price):
            raise ValueError("reference price must be positive")
        if self.bid is not None and self.ask is not None:
            if self.bid <= 0 or self.ask <= 0 or self.bid > self.ask:
                raise ValueError("invalid or crossed market")
        if self.daily_volume_notional <= 0 or self.available_notional < 0 or self.displayed_depth_notional < 0:
            raise ValueError("invalid liquidity")
        if self.volatility < 0 or self.latency_ms < 0 or self.tick_size <= 0:
            raise ValueError("invalid market state")
        if self.session_phase.upper() not in {"PREOPEN", "OPENING_AUCTION", "CONTINUOUS", "CLOSING_AUCTION", "CLOSED"}:
            raise ValueError("invalid session phase")
        if self.auction_imbalance_notional < 0:
            raise ValueError("invalid auction imbalance")
        if not 0.0 <= self.venue_reject_probability <= 1.0:
            raise ValueError("invalid venue reject probability")

    def spread_bps(self, reference_price: float) -> float:
        if self.bid is None or self.ask is None:
            return 0.0
        return max(0.0, (self.ask - self.bid) / reference_price * 10_000.0)

    def participation(self, notional: float) -> float:
        return max(0.0, notional / max(1.0, self.daily_volume_notional))

    def square_root_impact_bps(self, notional: float, coefficient: float = 0.50) -> float:
        # Square-root impact scaled by daily volatility. The coefficient is deliberately
        # configurable at the call site and should be calibrated per venue/instrument.
        participation = self.participation(notional)
        return max(0.0, coefficient * self.volatility * math.sqrt(participation) * 10_000.0)

    def queue_fill_probability(self, executable_notional: float) -> float:
        service = max(1.0, self.displayed_depth_notional + executable_notional)
        queue_penalty = math.exp(-self.queue_ahead_notional / service)
        liquidity_ratio = min(1.0, self.available_notional / max(1.0, executable_notional))
        volatility_penalty = 1.0 / (1.0 + 4.0 * self.volatility)
        return max(0.0, min(1.0, queue_penalty * liquidity_ratio * volatility_penalty))
