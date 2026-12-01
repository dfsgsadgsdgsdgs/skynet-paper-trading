from __future__ import annotations

import math
from dataclasses import asdict

from .config import RiskLimits
from .contracts import Action, Mode, PortfolioIntent, PortfolioSnapshot, RiskDecision, RiskVerdict
from .execution_model import MarketExecutionState
from .storage import EventStore
from .time_series import aligned_log_returns


class HardRiskKernel:
    """Deterministic, LLM-independent portfolio and execution risk kernel."""

    def __init__(self, store: EventStore, limits: RiskLimits):
        self.store = store
        self.limits = limits

    def evaluate(
        self,
        intent: PortfolioIntent,
        snapshot: PortfolioSnapshot,
        mode: Mode,
        *,
        market_age_seconds: float,
        uncertainty: float,
        probability_of_loss: float,
        interval_lower: float | None = None,
        interval_upper: float | None = None,
        independent_sources: int = 0,
        effective_experts: float = 0.0,
        market_state: MarketExecutionState | None = None,
        market_price: float | None = None,
    ) -> RiskDecision:
        def finite(value: object) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

        # Evaluate each trustworthy drawdown anchor independently of entry data.
        # A malformed unrelated input must never downgrade an established kill.
        drawdown_checks: dict[str, float] = {}
        drawdown_reasons: list[str] = []
        for label, anchor, limit, reason in (
            ("daily_drawdown", snapshot.daily_start_equity, self.limits.max_daily_drawdown, "DAILY_DRAWDOWN_LIMIT"),
            ("total_drawdown", snapshot.peak_equity, self.limits.max_total_drawdown, "TOTAL_DRAWDOWN_LIMIT"),
        ):
            if finite(snapshot.equity) and finite(anchor) and anchor > 0 and finite(limit):
                dd = max(0.0, (anchor - snapshot.equity) / max(1.0, anchor))
                if math.isfinite(dd):
                    drawdown_checks[label] = dd
                if dd >= limit:
                    drawdown_reasons.append(reason)

        def invalid_numeric(fields: list[str]) -> RiskDecision:
            # Do not persist NaN/Infinity in the audit payload itself.
            verdict = RiskVerdict.KILL_SWITCH if drawdown_reasons else RiskVerdict.DENY
            risk = RiskDecision(intent.intent_id, verdict, 0.0,
                                {"invalid_fields": ",".join(fields), **drawdown_checks},
                                [*drawdown_reasons, "INVALID_RISK_INPUT"])
            self.store.append_payload("RiskDecision", asdict(risk), source="hard_risk_kernel",
                                      record_id=risk.risk_decision_id, parent_ids=[intent.intent_id])
            return risk

        numeric = {
            "market_age_seconds": market_age_seconds, "uncertainty": uncertainty,
            "probability_of_loss": probability_of_loss, "independent_sources": independent_sources,
            "effective_experts": effective_experts, "target_notional": intent.target_notional,
            "max_loss": intent.max_loss, "confidence": intent.confidence,
            "cash": snapshot.cash, "equity": snapshot.equity, "peak_equity": snapshot.peak_equity,
            "daily_start_equity": snapshot.daily_start_equity, "gross_exposure": snapshot.gross_exposure,
            "net_exposure": snapshot.net_exposure,
        }
        numeric.update({f"limit.{k}": v for k, v in asdict(self.limits).items()})
        for key, value in (("interval_lower", interval_lower), ("interval_upper", interval_upper),
                           ("market_price", market_price), ("stop_price", intent.stop_price),
                           ("take_profit_price", intent.take_profit_price)):
            if value is not None:
                numeric[key] = value
        if market_state is not None:
            for key, value in asdict(market_state).items():
                if key not in {"halt", "short_available", "session_phase", "borrow_recall"} and (value is not None or key not in {"bid", "ask"}):
                    numeric[f"market_state.{key}"] = value
        for asset, position in snapshot.positions.items():
            for key in ("notional", "quantity", "average_price", "mark_price"):
                if key in position:
                    numeric[f"position.{asset}.{key}"] = position[key]
        invalid = [key for key, value in numeric.items() if not finite(value)]
        if invalid:
            return invalid_numeric(invalid)
        invalid = [key for key in ("market_age_seconds", "independent_sources", "effective_experts",
                                   "target_notional", "max_loss", "gross_exposure") if numeric[key] < 0]
        invalid.extend(key for key in ("uncertainty", "probability_of_loss", "confidence")
                       if not 0 <= numeric[key] <= 1)
        invalid.extend(key for key in ("equity", "peak_equity", "daily_start_equity") if numeric[key] <= 0)
        if interval_lower is not None and interval_upper is not None and interval_lower > interval_upper:
            invalid.append("interval_order")
        if market_state is not None:
            try:
                # Use the existing execution-state contract without changing its thresholds.
                market_state.validate(market_price if market_price is not None else 1.0)
            except (ValueError, TypeError, AttributeError):
                invalid.append("market_state.contract")
            for key in ("bid", "ask"):
                value = getattr(market_state, key)
                if value is not None and value <= 0:
                    invalid.append(f"market_state.{key}")
            if market_state.queue_ahead_notional < 0:
                invalid.append("market_state.queue_ahead_notional")
        if invalid:
            return invalid_numeric(invalid)
        reasons: list[str] = []
        checks: dict[str, float | bool | str] = {
            "mode": mode.value,
            "market_age_seconds": market_age_seconds,
            "uncertainty": uncertainty,
            "probability_of_loss": probability_of_loss,
            "independent_sources": independent_sources,
            "effective_experts": effective_experts,
        }
        if mode in {Mode.STOPPED, Mode.RESEARCH_ONLY, Mode.REPLAY, Mode.SHADOW, Mode.EMERGENCY_STOP}:
            reasons.append("MODE_NOT_EXECUTABLE")
        if mode == Mode.CLOSE_ONLY and intent.action not in {Action.EXIT, Action.REDUCE}:
            reasons.append("CLOSE_ONLY")
        if intent.action == Action.NO_TRADE or intent.target_notional <= 0:
            reasons.append("NO_EXECUTABLE_INTENT")
        if market_age_seconds > self.limits.stale_market_seconds:
            reasons.append("STALE_MARKET_DATA")
        fast_lane = intent.horizon in {"EVENT", "15M"} and intent.urgency == "HOT"
        required_sources = 1 if fast_lane else self.limits.min_independent_sources
        required_experts = min(1.5, self.limits.min_effective_experts) if fast_lane else self.limits.min_effective_experts
        checks.update(fast_lane=fast_lane, required_sources=required_sources, required_experts=required_experts)
        if independent_sources < required_sources:
            reasons.append("INDEPENDENT_SOURCE_LIMIT")
        if effective_experts < required_experts:
            reasons.append("EFFECTIVE_EXPERT_LIMIT")
        if interval_lower is not None and interval_upper is not None and interval_lower <= 0 <= interval_upper:
            reasons.append("UNCERTAINTY_INTERVAL_CROSSES_ZERO")
        checks.update(drawdown_checks)
        reasons.extend(drawdown_reasons)
        kill = bool(drawdown_reasons)
        equity = max(1.0, snapshot.equity)
        open_plans = self.store.position_plans(status="OPEN")
        if any(not finite(plan.get("remaining_notional", 0.0)) for plan in open_plans):
            return invalid_numeric(["open_plan.remaining_notional"])
        virtual_gross_notional = sum(abs(float(plan.get("remaining_notional", 0.0))) for plan in open_plans)
        direction = 1.0 if intent.action == Action.ENTER_LONG else -1.0
        gross_before = max(snapshot.gross_exposure, virtual_gross_notional / equity)
        gross_after = gross_before + intent.target_notional / equity
        net_after = snapshot.net_exposure + direction * intent.target_notional / equity
        checks.update(gross_before=gross_before, gross_after=gross_after, net_after=net_after)
        if gross_after > self.limits.max_gross_exposure:
            reasons.append("GROSS_EXPOSURE_LIMIT")
        if abs(net_after) > self.limits.max_net_exposure:
            reasons.append("NET_EXPOSURE_LIMIT")
        asset_current = sum(
            abs(float(plan.get("remaining_notional", 0.0)))
            for plan in open_plans if str(plan.get("asset", "")).upper() == intent.asset.upper()
        )
        if asset_current <= 0:
            asset_current = abs(float(snapshot.positions.get(intent.asset, {}).get("notional", 0.0)))
        asset_after = asset_current + intent.target_notional
        checks["asset_exposure_after"] = asset_after / equity
        if asset_after / equity > self.limits.max_asset_exposure:
            reasons.append("ASSET_EXPOSURE_LIMIT")
        checks["open_position_plans_after"] = len(open_plans) + 1
        if len(open_plans) + 1 > self.limits.max_open_position_plans:
            reasons.append("OPEN_POSITION_PLAN_LIMIT")
        strategy_notional = sum(
            abs(float(plan.get("remaining_notional", 0.0)))
            for plan in open_plans
            if plan.get("strategy_id") == intent.strategy_id
        ) + intent.target_notional
        checks["strategy_exposure_after"] = strategy_notional / equity
        if strategy_notional / equity > self.limits.max_strategy_exposure:
            reasons.append("STRATEGY_EXPOSURE_LIMIT")
        correlated_notional, correlated_assets = self._correlated_cluster(intent.asset, snapshot, open_plans)
        correlated_after = (correlated_notional + intent.target_notional) / equity
        checks["correlated_cluster_after"] = correlated_after
        checks["correlated_assets"] = ",".join(correlated_assets)
        if correlated_assets and correlated_after > self.limits.max_correlated_cluster_exposure:
            reasons.append("CORRELATED_CLUSTER_LIMIT")
        if intent.max_loss > equity * self.limits.max_trade_risk * 1.001:
            reasons.append("TRADE_RISK_LIMIT")
        if intent.action in {Action.ENTER_LONG, Action.ENTER_SHORT}:
            # Independently compute stop exposure from the trusted call-site mark,
            # never from the allocator's declared max_loss.
            if (market_price is None or market_price <= 0 or intent.stop_price is None
                    or intent.stop_price <= 0
                    or (intent.action == Action.ENTER_LONG and intent.stop_price >= market_price)
                    or (intent.action == Action.ENTER_SHORT and intent.stop_price <= market_price)):
                reasons.append("INVALID_ENTRY_STOP_REFERENCE")
            else:
                stop_loss = intent.target_notional * abs(market_price - intent.stop_price) / market_price
                if not math.isfinite(stop_loss):
                    reasons.append("INVALID_ENTRY_STOP_REFERENCE")
                else:
                    checks["computed_stop_loss"] = stop_loss
                    if stop_loss > equity * self.limits.max_trade_risk * 1.001:
                        if "TRADE_RISK_LIMIT" not in reasons:
                            reasons.append("TRADE_RISK_LIMIT")
        if intent.target_notional > self.limits.max_single_order_notional:
            reasons.append("SINGLE_ORDER_LIMIT")
        if uncertainty > self.limits.max_epistemic_uncertainty:
            reasons.append("UNCERTAINTY_LIMIT")
        if probability_of_loss > self.limits.max_probability_of_loss:
            reasons.append("LOSS_PROBABILITY_LIMIT")
        if market_state:
            checks["market_halt"] = market_state.halt
            checks["available_notional"] = market_state.available_notional
            checks["participation"] = market_state.participation(intent.target_notional)
            if market_state.halt:
                reasons.append("MARKET_HALTED")
            if direction < 0 and not market_state.short_available:
                reasons.append("SHORT_UNAVAILABLE")
            if market_state.participation(intent.target_notional) > self.limits.max_order_participation:
                reasons.append("PARTICIPATION_LIMIT")
            if market_state.available_notional < intent.target_notional * self.limits.liquidity_haircut:
                reasons.append("INSUFFICIENT_LIQUIDITY")
        verdict = RiskVerdict.KILL_SWITCH if kill else RiskVerdict.DENY if reasons else RiskVerdict.ALLOW
        approved = 0.0 if reasons else intent.target_notional
        risk = RiskDecision(intent.intent_id, verdict, approved, checks, reasons or ["ALL_HARD_LIMITS_PASSED"])
        self.store.append_payload(
            "RiskDecision", asdict(risk), source="hard_risk_kernel", record_id=risk.risk_decision_id,
            parent_ids=[intent.intent_id],
        )
        return risk

    def _correlated_cluster(
        self, asset: str, snapshot: PortfolioSnapshot, open_plans: list[dict]
    ) -> tuple[float, list[str]]:
        target_history = self.store.market_history(asset, 500)
        if len(target_history) < 21:
            return 0.0, []
        total = 0.0
        correlated: list[str] = []
        gross_by_asset: dict[str, float] = {}
        for plan in open_plans:
            symbol = str(plan.get("asset", "")).upper()
            gross_by_asset[symbol] = gross_by_asset.get(symbol, 0.0) + abs(
                float(plan.get("remaining_notional", 0.0))
            )
        for other, position in snapshot.positions.items():
            gross_by_asset.setdefault(other, abs(float(position.get("notional", 0.0))))
        for other, notional in gross_by_asset.items():
            if other == asset:
                continue
            peer_history = self.store.market_history(other, 500)
            target, peer = aligned_log_returns(
                target_history, peer_history, min_points=21, max_points=250
            )
            corr = _correlation(target, peer)
            if abs(corr) >= self.limits.correlation_threshold:
                total += abs(notional)
                correlated.append(other)
        return total, correlated

def _correlation(left: list[float], right: list[float]) -> float:
    size = min(len(left), len(right))
    if size < 20:
        return 0.0
    left = left[-size:]
    right = right[-size:]
    mean_left = sum(left) / size
    mean_right = sum(right) / size
    var_left = sum((value - mean_left) ** 2 for value in left)
    var_right = sum((value - mean_right) ** 2 for value in right)
    if var_left <= 1e-16 or var_right <= 1e-16:
        return 0.0
    covariance = sum(
        (x - mean_left) * (y - mean_right) for x, y in zip(left, right)
    )
    return covariance / math.sqrt(var_left * var_right)
