from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .util import new_id, sha256_json, utc_now


ALLOWED_FEATURES = {
    "momentum",
    "mean_reversion",
    "zscore",
    "volatility",
    "breakout",
    "drawdown",
    "trend",
}
ALLOWED_HORIZONS = {"EVENT", "15M", "4H", "1D", "5D", "20D"}


@dataclass(slots=True)
class FactorTerm:
    feature: str
    weight: float
    window: int = 20
    short_window: int = 10
    long_window: int = 50
    transform: str = "identity"


@dataclass(slots=True)
class StrategyGenome:
    name: str
    thesis: str
    asset_class: str
    horizon: str
    terms: list[FactorTerm]
    entry_threshold: float
    exit_threshold: float
    max_holding_steps: int
    stop_loss: float
    take_profit: float
    long_enabled: bool = True
    short_enabled: bool = True
    parent_ids: list[str] = field(default_factory=list)
    generation: int = 0
    candidate_id: str = field(default_factory=lambda: new_id("alpha"))
    created_at: str = field(default_factory=utc_now)
    semantic_hash: str = ""
    source: str = "deterministic_seed"

    def __post_init__(self) -> None:
        validate_genome(self)
        self.semantic_hash = self.behavior_hash()

    def behavior_hash(self) -> str:
        # Hash the actual evaluator inputs, never untrusted identity or narrative metadata.
        # Retain term order because floating-point summation is order sensitive.
        validate_genome(self)
        def number(value):
            return float(value) if value else 0.0
        terms = []
        for term in self.terms:
            item = {"feature": term.feature, "weight": number(term.weight),
                    "window": int(term.window), "transform": term.transform}
            if term.feature == "trend":
                item.update(short_window=int(term.short_window), long_window=int(term.long_window))
            terms.append(item)
        return sha256_json({"version": "arena-behavior-v1", "terms": terms,
            "entry_threshold": number(self.entry_threshold), "exit_threshold": number(self.exit_threshold),
            "max_holding_steps": int(self.max_holding_steps), "stop_loss": number(self.stop_loss),
            "take_profit": number(self.take_profit), "long_enabled": bool(self.long_enabled),
            "short_enabled": bool(self.short_enabled)})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StrategyEvaluation:
    candidate_id: str
    returns: list[float]
    positions: list[int]
    signals: list[float]
    trades: int
    costs: float
    start_index: int
    data_points: int


def validate_genome(genome: StrategyGenome) -> None:
    if not genome.name.strip() or len(genome.name) > 120:
        raise ValueError("strategy name is required and bounded")
    if genome.horizon not in ALLOWED_HORIZONS:
        raise ValueError(f"unsupported horizon: {genome.horizon}")
    if not 1 <= len(genome.terms) <= 12:
        raise ValueError("strategy must contain 1..12 factor terms")
    if not 0.0 < genome.entry_threshold <= 5.0:
        raise ValueError("entry_threshold outside safe range")
    if not 0.0 <= genome.exit_threshold < genome.entry_threshold:
        raise ValueError("exit_threshold must be non-negative and below entry_threshold")
    if not 1 <= genome.max_holding_steps <= 10_000:
        raise ValueError("max_holding_steps outside safe range")
    if not 0.0001 <= genome.stop_loss <= 0.50:
        raise ValueError("stop_loss outside safe range")
    if not 0.0001 <= genome.take_profit <= 1.00:
        raise ValueError("take_profit outside safe range")
    if not (genome.long_enabled or genome.short_enabled):
        raise ValueError("at least one direction must be enabled")
    for term in genome.terms:
        if term.feature not in ALLOWED_FEATURES:
            raise ValueError(f"unsupported feature: {term.feature}")
        if not math.isfinite(term.weight) or abs(term.weight) > 10.0:
            raise ValueError("factor weight outside safe range")
        if not 2 <= int(term.window) <= 1000:
            raise ValueError("window outside safe range")
        if not 2 <= int(term.short_window) < int(term.long_window) <= 2000:
            raise ValueError("trend windows invalid")
        if term.transform not in {"identity", "tanh", "sign", "clip"}:
            raise ValueError("unsupported transform")


def feature_value(prices: Sequence[float], index: int, term: FactorTerm) -> float | None:
    if index <= 0 or prices[index] <= 0:
        return None
    window = int(term.window)
    start = index - window + 1
    if term.feature == "trend":
        if index + 1 < term.long_window:
            return None
        short_slice = prices[index - term.short_window + 1 : index + 1]
        long_slice = prices[index - term.long_window + 1 : index + 1]
        short_mean = statistics.fmean(short_slice)
        long_mean = statistics.fmean(long_slice)
        value = (short_mean / long_mean - 1.0) if long_mean > 0 else 0.0
    else:
        if start < 0:
            return None
        sample = list(prices[start : index + 1])
        if any(price <= 0 for price in sample):
            return None
        last = sample[-1]
        if term.feature == "momentum":
            value = last / sample[0] - 1.0
        elif term.feature == "mean_reversion":
            center = statistics.fmean(sample)
            value = -(last / center - 1.0) if center > 0 else 0.0
        elif term.feature == "zscore":
            center = statistics.fmean(sample)
            sigma = statistics.pstdev(sample)
            value = (last - center) / sigma if sigma > 1e-12 else 0.0
        elif term.feature == "volatility":
            returns = [sample[i] / sample[i - 1] - 1.0 for i in range(1, len(sample))]
            value = statistics.pstdev(returns) if len(returns) > 1 else 0.0
        elif term.feature == "breakout":
            low, high = min(sample[:-1]), max(sample[:-1])
            width = max(1e-12, high - low)
            value = (last - (high + low) / 2.0) / width
        elif term.feature == "drawdown":
            peak = max(sample)
            value = last / peak - 1.0 if peak > 0 else 0.0
        else:
            raise ValueError(term.feature)
    if term.transform == "tanh":
        return math.tanh(value)
    if term.transform == "sign":
        return 1.0 if value > 0 else -1.0 if value < 0 else 0.0
    if term.transform == "clip":
        return max(-1.0, min(1.0, value))
    return value


def strategy_signal(genome: StrategyGenome, prices: Sequence[float], index: int) -> float | None:
    values: list[tuple[float, float]] = []
    for term in genome.terms:
        value = feature_value(prices, index, term)
        if value is None or not math.isfinite(value):
            return None
        values.append((term.weight, value))
    normalizer = sum(abs(weight) for weight, _ in values)
    if normalizer <= 1e-12:
        return 0.0
    return sum(weight * value for weight, value in values) / normalizer


def evaluate_genome(
    genome: StrategyGenome,
    prices: Sequence[float],
    *,
    cost_bps: float = 5.0,
    start_index: int | None = None,
    end_index: int | None = None,
) -> StrategyEvaluation:
    values = [float(x) for x in prices]
    if len(values) < 10:
        return StrategyEvaluation(genome.candidate_id, [], [], [], 0, 0.0, 0, len(values))
    max_window = max(
        max(term.window, term.long_window if term.feature == "trend" else term.window)
        for term in genome.terms
    )
    start = max(max_window, int(start_index or max_window))
    end = min(len(values) - 1, int(end_index or (len(values) - 1)))
    position = 0
    age = 0
    entry_price = 0.0
    returns: list[float] = []
    positions: list[int] = []
    signals: list[float] = []
    trades = 0
    total_costs = 0.0
    one_way_cost = max(0.0, float(cost_bps)) / 10_000.0
    for index in range(start, end):
        signal = strategy_signal(genome, values, index)
        if signal is None:
            continue
        next_return = values[index + 1] / values[index] - 1.0 if values[index] > 0 else 0.0
        target = position
        if position == 0:
            if signal >= genome.entry_threshold and genome.long_enabled:
                target = 1
            elif signal <= -genome.entry_threshold and genome.short_enabled:
                target = -1
        else:
            age += 1
            pnl = position * (values[index] / entry_price - 1.0) if entry_price > 0 else 0.0
            if (
                abs(signal) <= genome.exit_threshold
                or age >= genome.max_holding_steps
                or pnl <= -genome.stop_loss
                or pnl >= genome.take_profit
            ):
                target = 0
            elif position == 1 and signal <= -genome.entry_threshold and genome.short_enabled:
                target = -1
            elif position == -1 and signal >= genome.entry_threshold and genome.long_enabled:
                target = 1
        turnover = abs(target - position)
        cost = turnover * one_way_cost
        if turnover:
            trades += 1
            total_costs += cost
            if target != 0:
                entry_price = values[index]
                age = 0
        period_return = target * next_return - cost
        returns.append(max(-0.99, period_return))
        positions.append(target)
        signals.append(signal)
        position = target
    return StrategyEvaluation(
        genome.candidate_id, returns, positions, signals, trades, total_costs, start, len(values)
    )
