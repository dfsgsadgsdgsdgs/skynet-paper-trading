from __future__ import annotations

import hashlib
import json
import math
import random
import time
import threading
from contextlib import nullcontext
from dataclasses import asdict

from .config import Settings
from .contracts import ExecutionIntent, ExecutionResult, PortfolioSnapshot
from .execution_model import MarketExecutionState
from .execution import entry_permitted
from .storage import EventStore
from .util import canonical_json, new_id, utc_now


class PaperSimulator:
    """Deterministic event-driven paper execution simulator.

    The simulator models spread, latency, square-root market impact, queue priority, partial
    fills, short availability and a full order-event trail. It is deliberately conservative;
    missing depth data widens costs rather than inventing perfect fills.
    """

    def __init__(self, store: EventStore, settings: Settings):
        self.store = store
        self.settings = settings
        # Account and position mutations form one serial ledger. Serializing them inside
        # a process avoids shared-SQLite-connection misuse and lost-update races; the
        # durable claim table still protects duplicate submission across processes.
        self._execution_lock = threading.RLock()
        self._ensure_account()

    def _ensure_account(self) -> None:
        with self.store.locked_transaction() as conn:
            row = conn.execute("SELECT singleton FROM account WHERE singleton=1").fetchone()
            if not row:
                now = utc_now()
                day = now[:10]
                conn.execute(
                    "INSERT INTO account VALUES(1,?,?,?,?,?,?,?)",
                    (self.settings.starting_cash, 0.0, 0.0, self.settings.starting_cash,
                     self.settings.starting_cash, day, now),
                )

    def snapshot(self, prices: dict[str, float] | None = None) -> PortfolioSnapshot:
        with self._execution_lock:
            return self._snapshot_serialized(prices)

    def _snapshot_serialized(self, prices: dict[str, float] | None = None) -> PortfolioSnapshot:
        prices = prices or {}
        with self.store.locked_transaction() as conn:
            account = conn.execute("SELECT * FROM account WHERE singleton=1").fetchone()
            rows = conn.execute("SELECT * FROM positions").fetchall()
            positions: dict[str, dict[str, float]] = {}
            market_value = 0.0
            gross = net = 0.0
            for row in rows:
                asset, quantity, avg, mark, updated = row
                mark = float(prices.get(asset, mark))
                notional = quantity * mark
                positions[asset] = {"quantity": quantity, "average_price": avg, "mark_price": mark, "notional": notional}
                market_value += notional
                gross += abs(notional)
                net += notional
            cash = float(account[1])
            equity = cash + market_value
            peak = max(float(account[4]), equity)
            now = utc_now()
            today = now[:10]
            daily_start = float(account[5])
            # Daily drawdown must use the first marked equity of the current UTC day, not
            # the account's launch-day equity forever. The rollover is persisted so restarts
            # cannot silently change the risk baseline.
            if str(account[6]) != today:
                daily_start = equity
            if peak != float(account[4]) or str(account[6]) != today:
                conn.execute(
                    "UPDATE account SET peak_equity=?,daily_start_equity=?,day_key=?,updated_at=? WHERE singleton=1",
                    (peak, daily_start, today, now),
                )
            return PortfolioSnapshot(
                cash=cash, equity=equity, peak_equity=peak, daily_start_equity=daily_start,
                gross_exposure=gross / max(1.0, equity), net_exposure=net / max(1.0, equity), positions=positions,
            )

    @staticmethod
    def _rng(key: str) -> random.Random:
        seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
        return random.Random(seed)

    def execute(
        self,
        intent: ExecutionIntent,
        market_price: float,
        liquidity: float = 1.0,
        market_state: MarketExecutionState | None = None,
    ) -> ExecutionResult:
        with self._execution_lock:
            return self._execute_serialized(intent, market_price, liquidity, market_state)

    def _execute_serialized(
        self,
        intent: ExecutionIntent,
        market_price: float,
        liquidity: float = 1.0,
        market_state: MarketExecutionState | None = None,
    ) -> ExecutionResult:
        # Backward compatibility for databases created before durable execution claims.
        old = self.store.get_idempotency(intent.idempotency_key)
        if old:
            return ExecutionResult(**old)
        claim = self.store.claim_execution(intent.idempotency_key, intent.execution_intent_id)
        if not claim["acquired"]:
            # A concurrent in-process caller normally finishes in milliseconds. Briefly
            # wait for its durable result; never submit a second order while state is open.
            for _ in range(200):
                current = self.store.execution_claim(intent.idempotency_key)
                if current and current.get("state") == "COMPLETE" and current.get("result"):
                    return ExecutionResult(**current["result"])
                if current and current.get("state") == "UNKNOWN":
                    break
                time.sleep(0.005)
            return self._unknown_result(intent, "execution already claimed; venue state is not safely retryable")
        try:
            return self._execute_claimed(intent, market_price, liquidity, market_state)
        except Exception as exc:
            # An exception after SUBMITTED may mean the venue accepted the order. Persist
            # UNKNOWN and block automatic retries rather than risk a duplicate fill.
            detail = {"error": type(exc).__name__, "message": str(exc)[:1000]}
            self.store.mark_execution_unknown(intent.idempotency_key, detail)
            self.store.append_payload(
                "ExecutionStateUnknown",
                {"execution_intent_id": intent.execution_intent_id, "asset": intent.asset, **detail},
                source="paper_simulator", parent_ids=[intent.execution_intent_id],
            )
            return self._unknown_result(intent, f"execution state unknown after failure: {type(exc).__name__}")

    def _execute_claimed(
        self,
        intent: ExecutionIntent,
        market_price: float,
        liquidity: float,
        market_state: MarketExecutionState | None,
    ) -> ExecutionResult:
        order_id = new_id("paper_order")
        if (not math.isfinite(intent.notional) or intent.notional <= 0
                or not math.isfinite(market_price) or market_price <= 0):
            return self._reject(intent, order_id, "invalid order")
        if intent.side.upper() not in {"BUY", "SELL"} or intent.order_type.upper() not in {"MARKET", "LIMIT"}:
            return self._reject(intent, order_id, "invalid order side or type")
        if intent.order_type.upper() == "LIMIT" and (intent.limit_price is None or not math.isfinite(intent.limit_price) or intent.limit_price <= 0):
            return self._reject(intent, order_id, "invalid limit price")
        liquidity = max(0.01, min(1.0, liquidity))
        state = market_state or MarketExecutionState(
            bid=market_price * (1.0 - self.settings.base_slippage_bps / 20_000.0),
            ask=market_price * (1.0 + self.settings.base_slippage_bps / 20_000.0),
            daily_volume_notional=max(1_000_000.0, intent.notional / max(1e-6, 0.01 * liquidity)),
            available_notional=max(intent.notional * liquidity, 1.0),
            displayed_depth_notional=max(intent.notional * 0.5 * liquidity, 1.0),
            volatility=0.02 / math.sqrt(liquidity),
            latency_ms=100.0 / liquidity,
        )
        try:
            state.validate(market_price)
        except ValueError as exc:
            return self._reject(intent, order_id, str(exc))
        if state.halt:
            return self._reject(intent, order_id, "market halted")
        phase = state.session_phase.upper()
        if phase == "CLOSED":
            return self._reject(intent, order_id, "market session closed")
        if phase == "PREOPEN" and intent.time_in_force.upper() not in {"OPG"}:
            return self._reject(intent, order_id, "order not eligible for pre-open session")
        if phase == "OPENING_AUCTION" and intent.time_in_force.upper() not in {"OPG", "DAY"}:
            return self._reject(intent, order_id, "order not eligible for opening auction")
        if phase == "CLOSING_AUCTION" and intent.time_in_force.upper() not in {"CLS", "DAY"}:
            return self._reject(intent, order_id, "order not eligible for closing auction")
        current = self.snapshot({intent.asset: market_price}).positions.get(intent.asset, {})
        current_qty = float(current.get("quantity", 0.0))
        side_sign = 1.0 if intent.side.upper() == "BUY" else -1.0
        opening_short = intent.side.upper() == "SELL" and current_qty <= 0
        if opening_short and not state.short_available:
            return self._reject(intent, order_id, "short unavailable")

        risk_reducing = bool(intent.metadata.get("risk_reducing", False))
        quantity_close = risk_reducing and intent.metadata.get("quantity_close") is True
        max_close_quantity: float | None = None
        effective_notional = float(intent.notional)
        if risk_reducing:
            valid_close = (current_qty > 0 and side_sign < 0) or (current_qty < 0 and side_sign > 0)
            if not valid_close:
                return self._reject(intent, order_id, "risk-reducing order would not reduce the current position")
            if quantity_close:
                raw_close = intent.metadata.get("max_close_quantity")
                if not isinstance(raw_close, (int, float)) or isinstance(raw_close, bool) or not math.isfinite(raw_close) or raw_close <= 0:
                    return self._reject(intent, order_id, "invalid exact close quantity")
                requested_close = float(raw_close)
            else:
                requested_close = float(intent.metadata.get("max_close_quantity", abs(current_qty)) or abs(current_qty))
            if intent.time_in_force.upper() == "FOK" and requested_close > abs(current_qty) + 1e-12:
                return self._reject(intent, order_id, "fill-or-kill close exceeds available quantity")
            max_close_quantity = min(abs(current_qty), max(0.0, requested_close))
            if max_close_quantity <= 1e-12:
                return self._reject(intent, order_id, "no position quantity available to close")
            effective_notional = (max_close_quantity * market_price if quantity_close
                                  else min(effective_notional, max_close_quantity * market_price))

        self.store.append_order_event(order_id, intent.execution_intent_id, "SUBMITTED", asdict(intent))
        self.store.append_order_event(order_id, intent.execution_intent_id, "ACKNOWLEDGED", {"venue": "PAPER"})
        rng = self._rng(intent.idempotency_key)
        if rng.random() < state.venue_reject_probability:
            return self._reject(intent, order_id, "venue rejected order", latency_ms=state.latency_ms)
        spread_bps = state.spread_bps(market_price)
        participation_cap = min(max(0.0001, intent.max_participation), 1.0)
        max_by_participation = state.daily_volume_notional * participation_cap
        executable = min(effective_notional, state.available_notional, max_by_participation)
        queue_probability = state.queue_fill_probability(executable)
        latency_ms = state.latency_ms * (0.8 + 0.4 * rng.random())
        latency_adverse_bps = state.volatility * math.sqrt(max(0.0, latency_ms) / 86_400_000.0) * 10_000.0
        impact_bps = state.square_root_impact_bps(executable)
        if phase in {"OPENING_AUCTION", "CLOSING_AUCTION"}:
            imbalance_ratio = state.auction_imbalance_notional / max(1.0, state.daily_volume_notional)
            impact_bps += state.volatility * math.sqrt(max(0.0, imbalance_ratio)) * 10_000.0
        base_fill_probability = max(0.0, min(1.0, queue_probability * liquidity))
        if intent.time_in_force.upper() == "FOK" and (executable < effective_notional or base_fill_probability < 0.98):
            return self._reject(intent, order_id, "fill-or-kill not fully executable", latency_ms=latency_ms)
        executable_ratio = min(1.0, executable / max(effective_notional, 1e-12))
        if intent.order_type.upper() == "MARKET":
            # Aggressive market orders consume displayed/available liquidity; they do not
            # wait behind a passive queue. Partial fills arise only from explicit liquidity
            # or participation caps, not an artificial queue lottery.
            fill_ratio = executable_ratio
        else:
            stochastic_service = 0.70 + 0.30 * rng.random()
            fill_ratio = executable_ratio * base_fill_probability * stochastic_service
        if fill_ratio < 0.01:
            return self._reject(intent, order_id, "insufficient executable liquidity", latency_ms=latency_ms)
        target_notional = effective_notional * min(1.0, fill_ratio)
        total_cost_bps = spread_bps / 2.0 + impact_bps + latency_adverse_bps + self.settings.base_slippage_bps
        expected_price = market_price * (1.0 + side_sign * total_cost_bps / 10_000.0)
        if intent.order_type.upper() == "LIMIT" and intent.limit_price is not None:
            if (side_sign > 0 and expected_price > intent.limit_price) or (side_sign < 0 and expected_price < intent.limit_price):
                return self._reject(intent, order_id, "limit not marketable", latency_ms=latency_ms)

        fill_count = max(1, min(8, math.ceil(target_notional / max(1.0, state.displayed_depth_notional * 0.5))))
        remaining_target = target_notional
        remaining_close_qty = max_close_quantity
        executed_notional = 0.0
        executed_quantity = 0.0
        fees = 0.0
        actual_fill_count = 0
        planned_fills = []
        # Explicit market-state liquidity is a monetary cap even for a
        # quantity order. Synthetic fallback availability is derived from the
        # order's reference notional, not an independent cash-depth observation.
        remaining_liquidity = min(state.available_notional if market_state is not None else math.inf, max_by_participation)
        for index in range(fill_count):
            target_part = remaining_target if index == fill_count - 1 else target_notional / fill_count
            remaining_target -= target_part
            progress = (index + 1) / fill_count
            local_impact = impact_bps * math.sqrt(progress)
            noise_bps = state.volatility * 10_000.0 * 0.02 * (rng.random() - 0.5)
            price = market_price * (
                1.0 + side_sign * (spread_bps / 2.0 + self.settings.base_slippage_bps + local_impact + latency_adverse_bps + noise_bps) / 10_000.0
            )
            price = round(price / state.tick_size) * state.tick_size
            if not math.isfinite(price) or price <= 0:
                return self._reject(intent, order_id, "invalid final fill price", latency_ms=latency_ms)
            if intent.order_type.upper() == "LIMIT" and (
                (side_sign > 0 and price > intent.limit_price) or (side_sign < 0 and price < intent.limit_price)
            ):
                return self._reject(intent, order_id, "final fill price violates limit", latency_ms=latency_ms)
            quantity = target_part / (market_price if quantity_close else max(price, 1e-12))
            if quantity_close:
                quantity = min(quantity, max(0.0, remaining_liquidity) / price)
            if remaining_close_qty is not None:
                quantity = min(quantity, remaining_close_qty)
                remaining_close_qty -= quantity
            if quantity <= 1e-12:
                break
            part_notional = quantity * price
            if quantity_close:
                remaining_liquidity -= part_notional
            part_fee = part_notional * self.settings.fee_bps / 10_000.0
            executed_notional += part_notional
            executed_quantity += quantity
            fees += part_fee
            qty_delta = side_sign * quantity
            actual_fill_count += 1
            planned_fills.append((qty_delta, price, part_fee,
                "FILL" if index == fill_count - 1 or (remaining_close_qty is not None and remaining_close_qty <= 1e-12) else "PARTIAL_FILL",
                {"fill_index": actual_fill_count, "notional": part_notional, "quantity": quantity, "price": price, "fee": part_fee}))
        if executed_quantity <= 1e-12:
            return self._reject(intent, order_id, "no executable quantity after position cap", latency_ms=latency_ms)
        average_price = executed_notional / executed_quantity
        unfilled = max(0.0, intent.notional - executed_notional)
        closed_requested_quantity = max_close_quantity is not None and remaining_close_qty is not None and remaining_close_qty <= 1e-12
        if quantity_close:
            unfilled = max(0.0, requested_close - executed_quantity) * market_price
            closed_requested_quantity = requested_close - executed_quantity <= 1e-12
        if intent.time_in_force.upper() == "FOK" and (
            (max_close_quantity is not None and not closed_requested_quantity)
            or (max_close_quantity is None and not math.isclose(executed_notional, intent.notional, rel_tol=1e-12, abs_tol=1e-12))
        ):
            return self._reject(intent, order_id, "fill-or-kill final fills incomplete", latency_ms=latency_ms)
        status = "FILLED" if closed_requested_quantity or (not quantity_close and unfilled <= max(0.01, intent.notional * 1e-6)) else "PARTIALLY_FILLED"
        result = ExecutionResult(
            execution_intent_id=intent.execution_intent_id,
            status=status,
            asset=intent.asset,
            side=intent.side,
            requested_notional=intent.notional,
            filled_notional=executed_notional,
            average_price=average_price,
            fees=fees,
            slippage_bps=side_sign * (average_price / market_price - 1.0) * 10_000.0,
            broker_order_id=order_id,
            message="event-driven paper simulator fill",
            unfilled_notional=unfilled,
            latency_ms=latency_ms,
            impact_bps=impact_bps,
            fill_count=actual_fill_count,
        )
        # Commit the local quantity close and its result/audit atomically. The
        # existing immediate-write context supports append_payload and idempotency;
        # the claim and order events use direct SQL to avoid nested commits.
        blocked = False
        with (self.store.atomic_learning() if quantity_close else nullcontext()):
            with (self.store.locked_connection() if quantity_close else self.store.locked_transaction()) as conn:
                if not quantity_close:
                    conn.execute("BEGIN IMMEDIATE")
                if quantity_close:
                    row = conn.execute("SELECT quantity FROM positions WHERE asset=?", (intent.asset,)).fetchone()
                    live_qty = float(row[0]) if row else 0.0
                    blocked = (live_qty != current_qty or live_qty * side_sign >= 0
                               or executed_quantity > abs(live_qty) + 1e-12)
                if intent.metadata.get("portfolio_intent_id") and not risk_reducing:
                    row = conn.execute("SELECT state_json FROM control_state WHERE singleton=1").fetchone()
                    blocked = not entry_permitted(json.loads(row[0]) if row else None)
                if not blocked:
                    for qty_delta, price, part_fee, event_type, payload in planned_fills:
                        self._apply_fill_in_transaction(conn, intent.asset, qty_delta, price, part_fee)
                        conn.execute("INSERT INTO order_events(order_id,execution_intent_id,event_type,event_time,payload_json) VALUES(?,?,?,?,?)",
                                     (order_id, intent.execution_intent_id, event_type, utc_now(), canonical_json(payload)))
                    if quantity_close:
                        data = asdict(result)
                        conn.execute("INSERT INTO order_events(order_id,execution_intent_id,event_type,event_time,payload_json) VALUES(?,?,?,?,?)",
                                     (order_id, intent.execution_intent_id, status, utc_now(), canonical_json(data)))
                        updated = conn.execute("UPDATE execution_claims SET state='COMPLETE',result_json=?,updated_at=? WHERE key=? AND state='CLAIMED' AND execution_intent_id=?",
                                               (canonical_json(data), utc_now(), intent.idempotency_key, intent.execution_intent_id))
                        if updated.rowcount != 1:
                            raise RuntimeError("local close claim changed")
                        self.store.remember_idempotency(intent.idempotency_key, data)
                        self.store.append_payload("ExecutionResult", data, source="paper_simulator",
                                                  record_id=result.result_id, parent_ids=[intent.execution_intent_id])
        if blocked:
            return self._reject(intent, order_id, "position changed before close" if quantity_close else "entry blocked by current control state", latency_ms=latency_ms)
        if quantity_close:
            return result
        self.store.append_order_event(order_id, intent.execution_intent_id, status, asdict(result))
        self.store.complete_execution_claim(intent.idempotency_key, asdict(result))
        self.store.remember_idempotency(intent.idempotency_key, asdict(result))
        self.store.append_payload(
            "ExecutionResult", asdict(result), source="paper_simulator", record_id=result.result_id,
            parent_ids=[intent.execution_intent_id],
        )
        return result

    def _unknown_result(self, intent: ExecutionIntent, message: str) -> ExecutionResult:
        digest = hashlib.sha256(intent.idempotency_key.encode("utf-8")).hexdigest()[:20]
        return ExecutionResult(
            execution_intent_id=intent.execution_intent_id, status="UNKNOWN", asset=intent.asset,
            side=intent.side, requested_notional=intent.notional, filled_notional=0.0,
            average_price=None, fees=0.0, slippage_bps=0.0,
            broker_order_id=f"unknown_{digest}", message=message,
            result_id=f"exec_unknown_{digest}", unfilled_notional=intent.notional,
        )

    def _reject(
        self,
        intent: ExecutionIntent,
        order_id: str,
        message: str,
        *,
        latency_ms: float = 0.0,
    ) -> ExecutionResult:
        result = ExecutionResult(
            execution_intent_id=intent.execution_intent_id,
            status="REJECTED",
            asset=intent.asset,
            side=intent.side,
            requested_notional=intent.notional,
            filled_notional=0.0,
            average_price=None,
            fees=0.0,
            slippage_bps=0.0,
            broker_order_id=order_id,
            message=message,
            unfilled_notional=max(0.0, intent.notional),
            latency_ms=latency_ms,
            impact_bps=0.0,
            fill_count=0,
        )
        self.store.append_order_event(order_id, intent.execution_intent_id, "REJECTED", asdict(result))
        self.store.complete_execution_claim(intent.idempotency_key, asdict(result))
        self.store.remember_idempotency(intent.idempotency_key, asdict(result))
        self.store.append_payload(
            "ExecutionResult", asdict(result), source="paper_simulator", record_id=result.result_id,
            parent_ids=[intent.execution_intent_id],
        )
        return result

    def _apply_fill(self, asset: str, qty_delta: float, price: float, fees: float) -> None:
        with self.store.locked_transaction() as conn:
            self._apply_fill_in_transaction(conn, asset, qty_delta, price, fees)

    def _apply_fill_in_transaction(self, conn, asset: str, qty_delta: float, price: float, fees: float) -> None:
        acct = conn.execute("SELECT cash,realized_pnl,fees FROM account WHERE singleton=1").fetchone()
        cash = float(acct[0]) - qty_delta * price - fees
        row = conn.execute("SELECT quantity,average_price FROM positions WHERE asset=?", (asset,)).fetchone()
        old_qty = float(row[0]) if row else 0.0
        old_avg = float(row[1]) if row else 0.0
        closed_qty = min(abs(old_qty), abs(qty_delta)) if old_qty * qty_delta < 0 else 0.0
        realized = closed_qty * (price - old_avg) * (1.0 if old_qty > 0 else -1.0)
        conn.execute(
            "UPDATE account SET cash=?,realized_pnl=?,fees=?,updated_at=? WHERE singleton=1",
            (cash, float(acct[1]) + realized, float(acct[2]) + fees, utc_now()),
        )
        new_qty = old_qty + qty_delta
        if abs(new_qty) < 1e-12:
            conn.execute("DELETE FROM positions WHERE asset=?", (asset,))
            return
        same_direction = old_qty == 0 or old_qty * qty_delta > 0
        if same_direction:
            new_avg = (abs(old_qty) * old_avg + abs(qty_delta) * price) / (abs(old_qty) + abs(qty_delta))
        else:
            new_avg = old_avg if old_qty * new_qty > 0 else price
        conn.execute(
            "INSERT OR REPLACE INTO positions(asset,quantity,average_price,mark_price,updated_at) VALUES(?,?,?,?,?)",
            (asset, new_qty, new_avg, price, utc_now()),
        )
