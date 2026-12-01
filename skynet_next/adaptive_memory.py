from __future__ import annotations

import math
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .storage import EventStore
from .util import new_id, utc_now


@dataclass(slots=True)
class MemoryRecord:
    memory_type: str
    key: str
    value: dict[str, Any]
    confidence: float
    created_at: str
    half_life_seconds: float
    regime: str = "UNKNOWN"
    evidence_ids: list[str] = field(default_factory=list)
    supersedes: str | None = None
    record_id: str = field(default_factory=lambda: new_id("memory"))


class AdaptiveMemory:
    """Typed memory with decay, belief revision and regime-conditioned retrieval."""

    TYPES = {"fact", "episode", "causal", "participant", "narrative", "regime", "strategy", "error", "execution", "experiment"}

    def __init__(self, store: EventStore):
        self.store = store

    def remember(
        self, memory_type: str, key: str, value: dict[str, Any], *, confidence: float,
        half_life_seconds: float, regime: str = "UNKNOWN", evidence_ids: list[str] | None = None,
    ) -> MemoryRecord:
        if memory_type not in self.TYPES:
            raise ValueError("unsupported memory type")
        confidence = _finite(confidence)
        half_life_seconds = _finite(half_life_seconds)
        prior = self.latest(memory_type, key, include_decayed=True)
        record = MemoryRecord(
            memory_type, key, dict(value), max(0.0, min(1.0, confidence)), utc_now(),
            max(1.0, float(half_life_seconds)), regime, list(evidence_ids or []),
            prior["record_id"] if prior else None,
        )
        self.store.append_payload(
            "AdaptiveMemoryRecord", asdict(record), source="adaptive_memory",
            record_id=record.record_id, parent_ids=record.evidence_ids + ([record.supersedes] if record.supersedes else []),
        )
        return record

    def retrieve(
        self, memory_type: str, *, as_of: str | None = None, regime: str | None = None,
        minimum_effective_confidence: float = 0.05, limit: int = 500,
    ) -> list[dict[str, Any]]:
        return self._retrieve(memory_type, as_of=as_of, regime=regime,
                              minimum_effective_confidence=minimum_effective_confidence, limit=limit)

    def _retrieve(self, memory_type, *, as_of=None, regime=None,
                  minimum_effective_confidence=0.05, limit=500, key=None):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit <= 10000:
            raise ValueError("invalid memory limit")
        threshold = _finite(minimum_effective_confidence)
        if not 0 <= threshold <= 1:
            raise ValueError("invalid confidence threshold")
        now = _time(utc_now() if as_of is None else as_of)
        if not limit:
            return []
        latest = {}
        # Type/key restriction is applied before any cap. Parse timestamps in Python
        # (SQLite textual comparisons cannot safely order mixed timezone offsets).
        sql = "SELECT payload_json,ingestion_time FROM events WHERE schema_name=? AND json_extract(payload_json,'$.memory_type')=?"
        params = ["AdaptiveMemoryRecord", memory_type]
        if key is not None:
            sql += " AND json_extract(payload_json,'$.key')=?"
            params.append(key)
        sql += " ORDER BY sequence DESC LIMIT 100001"
        with self.store.locked_connection() as conn:
            cursor = conn.execute(sql, params)
            for count, row in enumerate(cursor, 1):
                if count > 100000:
                    raise RuntimeError("memory PIT scan bound exceeded")
                payload = json.loads(row["payload_json"])
                created = _time(payload["created_at"])
                known = _time(row["ingestion_time"])
                if created > now or known > now:
                    continue
                latest.setdefault(str(payload["key"]), payload)
        output = []
        for payload in latest.values():
            if regime and payload.get("regime") not in {regime, "UNKNOWN"}:
                continue
            age = (now - _time(payload["created_at"])).total_seconds()
            confidence = _finite(payload["confidence"])
            half_life = _finite(payload["half_life_seconds"])
            if not 0 <= confidence <= 1 or half_life < 1:
                raise ValueError("invalid memory confidence or half-life")
            confidence *= 0.5 ** (age / half_life)
            if confidence >= threshold:
                output.append({**payload, "effective_confidence": confidence, "age_seconds": age})
        return sorted(output, key=lambda value: (-value["effective_confidence"], str(value["key"])))[:limit]

    def revise(
        self, memory_type: str, key: str, new_value: dict[str, Any], *, evidence_strength: float,
        contradiction: float, regime: str = "UNKNOWN",
    ) -> MemoryRecord:
        prior = self.latest(memory_type, key, include_decayed=True)
        evidence_strength = _finite(evidence_strength)
        contradiction = _finite(contradiction)
        prior_confidence = float(prior.get("confidence", 0.0)) if prior else 0.0
        confidence = max(0.0, min(1.0, 0.5 * prior_confidence + 0.5 * evidence_strength - 0.5 * contradiction))
        half_life = float(prior.get("half_life_seconds", 86_400.0)) if prior else 86_400.0
        return self.remember(memory_type, key, new_value, confidence=confidence, half_life_seconds=half_life, regime=regime)

    def latest(self, memory_type: str, key: str, *, include_decayed: bool = False) -> dict[str, Any] | None:
        rows = self._retrieve(memory_type, minimum_effective_confidence=0.0 if include_decayed else 0.05, limit=1, key=key)
        return next((row for row in rows if row.get("key") == key), None)

    def readiness(self) -> dict[str, Any]:
        rows = self.store.recent("AdaptiveMemoryRecord", 10000)
        types = {row["payload"].get("memory_type") for row in rows}
        report = {"status": "PASS" if types.issuperset(self.TYPES) else "NOT_READY", "records": len(rows), "types": sorted(value for value in types if value), "missing_types": sorted(self.TYPES - types)}
        self.store.append_payload("AdaptiveMemoryReadiness", report, source="adaptive_memory")
        return report


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timezone required")
    return parsed.astimezone(timezone.utc)


def _finite(value):
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric observation")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite memory input")
    return result
