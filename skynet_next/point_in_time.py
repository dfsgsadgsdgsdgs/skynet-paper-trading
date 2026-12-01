from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Iterable

from .contracts import NormalizedEvent
from .storage import EventStore
from .util import canonical_json, new_id, sha256_json, utc_now


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclass(slots=True)
class BitemporalFact:
    fact_key: str
    entity: str
    valid_time: str
    knowledge_time: str
    revision_time: str
    value: dict[str, Any]
    source: str
    quality: float
    event_id: str
    supersedes: str | None = None
    fact_id: str = field(default_factory=lambda: new_id("fact"))


@dataclass(slots=True)
class LeakageFinding:
    record_id: str
    reason: str
    decision_time: str
    offending_time: str
    severity: str = "ERROR"


class PointInTimeStore:
    """Bitemporal fact store.

    `valid_time` is when the fact applies in the world. `knowledge_time` is when Skynet could
    first have known it. Queries always constrain both axes and therefore cannot silently use
    revisions or publications that arrived after the simulated decision time.
    """

    def __init__(self, store: EventStore):
        self.store = store

    @staticmethod
    def event_fact_key(event: NormalizedEvent) -> str:
        explicit = event.facts.get("fact_key")
        if explicit:
            return str(explicit)
        subjects = sorted(set(event.assets + event.entities))
        claim = str(event.facts.get("claim", event.facts.get("headline", "")))[:240]
        return sha256_json({"type": event.event_type, "subjects": subjects, "claim": claim})

    def record_event(self, event: NormalizedEvent) -> BitemporalFact:
        entity = (event.assets or event.entities or ["GLOBAL"])[0]
        fact_key = self.event_fact_key(event)
        revision_time = str(event.facts.get("revision_time") or event.publication_time)
        previous = self.store.latest_fact_id(fact_key, entity, event.source)
        fact = BitemporalFact(
            fact_key=fact_key,
            entity=entity,
            valid_time=event.event_time,
            knowledge_time=event.ingestion_time,
            revision_time=revision_time,
            value={
                "event_type": event.event_type,
                "assets": event.assets,
                "entities": event.entities,
                "facts": event.facts,
                "reliability": event.reliability,
                "quality": event.quality,
            },
            source=event.source,
            quality=max(0.0, min(1.0, event.quality)),
            event_id=event.event_id,
            supersedes=previous,
        )
        self.store.append_fact(asdict(fact))
        self.store.append_payload(
            "BitemporalFact",
            asdict(fact),
            source=event.source,
            record_id=fact.fact_id,
            event_time=fact.valid_time,
            publication_time=event.publication_time,
            parent_ids=[event.event_id] + ([previous] if previous else []),
        )
        return fact

    def as_of(
        self,
        as_of: str,
        *,
        entity: str | None = None,
        fact_key: str | None = None,
        valid_at: str | None = None,
        limit: int = 5000,
    ) -> list[dict[str, Any]]:
        rows = self.store.facts_as_of(
            as_of,
            entity=entity,
            fact_key=fact_key,
            valid_at=valid_at or as_of,
            limit=limit,
        )
        # A fact may have revisions. Keep the latest revision known at `as_of` for each
        # (fact_key, entity, source), never the physically latest database row.
        latest: dict[tuple[str, str, str], dict[str, Any]] = {}
        for row in rows:
            key = (row["fact_key"], row["entity"], row["source"])
            current = latest.get(key)
            if current is None or (row["revision_time"], row["knowledge_time"]) > (
                current["revision_time"], current["knowledge_time"]
            ):
                latest[key] = row
        return sorted(latest.values(), key=lambda x: (x["valid_time"], x["knowledge_time"]))[-limit:]

    def snapshot_hash(self, as_of: str, *, entity: str | None = None) -> str:
        compact = [
            {
                "fact_id": row["fact_id"],
                "fact_key": row["fact_key"],
                "entity": row["entity"],
                "valid_time": row["valid_time"],
                "knowledge_time": row["knowledge_time"],
                "revision_time": row["revision_time"],
                "value": row["value"],
            }
            for row in self.as_of(as_of, entity=entity)
        ]
        return sha256_json(compact)

    @staticmethod
    def leakage_audit(records: Iterable[dict[str, Any]], decision_time: str) -> list[LeakageFinding]:
        cutoff = _dt(decision_time)
        findings: list[LeakageFinding] = []
        for record in records:
            record_id = str(record.get("fact_id") or record.get("record_id") or "unknown")
            for field_name in ("publication_time", "knowledge_time", "ingestion_time"):
                value = record.get(field_name)
                if value and _dt(str(value)) > cutoff:
                    findings.append(
                        LeakageFinding(record_id, f"{field_name.upper()}_AFTER_DECISION", decision_time, str(value))
                    )
            valid = record.get("valid_time") or record.get("event_time")
            if valid and _dt(str(valid)) > cutoff:
                findings.append(LeakageFinding(record_id, "VALID_TIME_AFTER_DECISION", decision_time, str(valid)))
        return findings
