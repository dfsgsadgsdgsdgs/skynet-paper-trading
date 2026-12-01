from __future__ import annotations

import math
from datetime import datetime, timezone
from statistics import median
from typing import Any, Iterable


def _timestamp(value: Any) -> float | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def _series(history: Iterable[dict[str, Any]]) -> list[tuple[float, float]]:
    rows: list[tuple[float, float]] = []
    for row in history:
        ts = _timestamp(row.get("event_time"))
        try:
            price = float(row.get("price", 0.0))
        except (TypeError, ValueError):
            continue
        if ts is not None and math.isfinite(price) and price > 0:
            rows.append((ts, price))
    rows.sort(key=lambda item: item[0])
    # Keep only the last observation at an identical timestamp.
    deduplicated: list[tuple[float, float]] = []
    for row in rows:
        if deduplicated and row[0] == deduplicated[-1][0]:
            deduplicated[-1] = row
        else:
            deduplicated.append(row)
    return deduplicated


def _typical_interval(series: list[tuple[float, float]]) -> float | None:
    gaps = [
        series[index][0] - series[index - 1][0]
        for index in range(1, len(series))
        if series[index][0] > series[index - 1][0]
    ]
    return median(gaps) if gaps else None


def aligned_price_pairs(
    left_history: Iterable[dict[str, Any]],
    right_history: Iterable[dict[str, Any]],
    *,
    min_points: int = 2,
    max_points: int = 500,
) -> list[tuple[float, float, float]]:
    """Point-in-time align two price histories without tail/index matching.

    Each observation can be used at most once. The tolerance is derived from the slower
    series' median cadence and capped at six hours; this permits ordinary timestamp jitter
    while refusing to correlate observations from unrelated dates or sessions.
    """
    left = _series(left_history)
    right = _series(right_history)
    if len(left) < min_points or len(right) < min_points:
        return []
    left_gap = _typical_interval(left)
    right_gap = _typical_interval(right)
    gaps = [gap for gap in (left_gap, right_gap) if gap and gap > 0]
    if not gaps:
        tolerance = 1.0
    else:
        tolerance = max(1.0, min(21_600.0, 0.25 * max(gaps)))

    pairs: list[tuple[float, float, float]] = []
    i = j = 0
    while i < len(left) and j < len(right):
        left_ts, left_price = left[i]
        right_ts, right_price = right[j]
        delta = left_ts - right_ts
        if abs(delta) <= tolerance:
            pairs.append((max(left_ts, right_ts), left_price, right_price))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return pairs[-max_points:] if len(pairs) >= min_points else []


def aligned_log_returns(
    left_history: Iterable[dict[str, Any]],
    right_history: Iterable[dict[str, Any]],
    *,
    min_points: int = 21,
    max_points: int = 250,
) -> tuple[list[float], list[float]]:
    pairs = aligned_price_pairs(
        left_history, right_history, min_points=min_points, max_points=max_points + 1
    )
    if len(pairs) < min_points:
        return [], []
    left_returns: list[float] = []
    right_returns: list[float] = []
    for index in range(1, len(pairs)):
        _, left_previous, right_previous = pairs[index - 1]
        _, left_current, right_current = pairs[index]
        if left_previous <= 0 or right_previous <= 0:
            continue
        left_returns.append(math.log(left_current / left_previous))
        right_returns.append(math.log(right_current / right_previous))
    return left_returns[-max_points:], right_returns[-max_points:]
