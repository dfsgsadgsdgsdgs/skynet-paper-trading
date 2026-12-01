from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import math

from .storage import EventStore
from .util import new_id, sha256_json, utc_now


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass(slots=True)
class FeatureDefinition:
    name: str
    dtype: str
    owner: str
    description: str
    transform_version: str
    source_fields: list[str]
    maximum_age_seconds: float
    point_in_time_safe: bool
    definition_id: str = field(default_factory=lambda: new_id("feature_definition"))


@dataclass(slots=True)
class FeatureValue:
    asset: str
    feature_name: str
    value: float
    event_time: str
    knowledge_time: str
    revision_time: str
    transform_hash: str
    source_ids: list[str]
    quality: float
    value_id: str = field(default_factory=lambda: new_id("feature_value"))


class PointInTimeFeatureStore:
    """Feature registry and bitemporal values with immutable snapshot hashes."""

    def __init__(self, store: EventStore):
        self.store = store

    def register(self, definition: FeatureDefinition) -> str:
        if definition.dtype not in {"float", "int", "bool"}:
            raise ValueError("unsupported feature dtype")
        if not definition.point_in_time_safe:
            raise ValueError("active feature definitions must be point-in-time safe")
        self.store.append_payload(
            "FeatureDefinition", asdict(definition), source="feature_store",
            record_id=definition.definition_id,
        )
        self.store.set_kv(f"feature_definition:{definition.name}", asdict(definition))
        return definition.definition_id

    def write(self, value: FeatureValue) -> str:
        definition = self.store.get_kv(f"feature_definition:{value.feature_name}", None)
        if not isinstance(definition, dict):
            raise KeyError(f"feature definition not registered: {value.feature_name}")
        if _time(value.knowledge_time) < _time(value.event_time):
            # Ingestion may happen after the event, never before it.
            raise ValueError("knowledge_time cannot precede event_time")
        # Parse revision even when it is a future scheduled/corrected version;
        # reads must exclude it until both revision and knowledge are visible.
        _time(value.revision_time)
        if not math.isfinite(float(value.value)):
            raise ValueError("nonfinite feature value")
        value.asset = value.asset.upper()
        value.quality = max(0.0, min(1.0, float(value.quality)))
        self.store.append_payload(
            "FeatureValue", asdict(value), source="feature_store",
            record_id=value.value_id, event_time=value.event_time,
            parent_ids=value.source_ids + [str(definition["definition_id"])],
        )
        return value.value_id

    def vector(self, asset: str, as_of: str, *, valid_at: str | None = None) -> dict[str, float]:
        cutoff = _time(as_of)
        valid_cutoff = _time(valid_at or as_of)
        latest: dict[str, tuple[tuple, dict[str, Any], dict[str, Any]]] = {}
        # Filter asset in SQL before reading records: unrelated high-volume assets
        # must not push historical values outside EventStore.recent's global cap.
        import json
        with self.store.locked_connection() as conn:
            rows = conn.execute("""SELECT sequence,payload_json,parent_ids_json FROM events
                WHERE schema_name='FeatureValue'
                AND UPPER(CAST(json_extract(payload_json,'$.asset') AS TEXT))=?
                ORDER BY sequence""", (asset.upper(),))
            for row in rows:
                payload = json.loads(row["payload_json"])
                try:
                    knowledge = _time(payload["knowledge_time"])
                    revision = _time(payload["revision_time"])
                    event = _time(payload["event_time"])
                    if knowledge > cutoff or revision > cutoff or event > valid_cutoff or event > cutoff:
                        continue
                    if knowledge < event or not math.isfinite(float(payload["value"])):
                        continue
                    # Definitions are immutable event parents, not mutable current KV.
                    parents = json.loads(row["parent_ids_json"])
                    definition_row = self.store.get(parents[-1]) if parents else None
                    if not definition_row or definition_row["schema_name"] != "FeatureDefinition":
                        continue
                    definition = definition_row["payload"]
                    name = payload["feature_name"]
                    if definition.get("name") != name or definition.get("point_in_time_safe") is not True:
                        continue
                    key = (revision, knowledge, event, row["sequence"])
                    if name not in latest or key > latest[name][0]:
                        latest[name] = (key, payload, definition)
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
        output: dict[str, float] = {}
        for name, (_, payload, definition) in latest.items():
            age = max(0.0, (cutoff - _time(payload["knowledge_time"])).total_seconds())
            if age > float(definition.get("maximum_age_seconds", float("inf"))):
                continue
            output[name] = float(payload["value"])
        return output

    def snapshot(self, assets: list[str], as_of: str) -> dict[str, Any]:
        vectors = {asset.upper(): self.vector(asset, as_of) for asset in sorted(set(assets))}
        payload = {
            "as_of": as_of,
            "assets": vectors,
            "snapshot_hash": sha256_json(vectors),
            "feature_count": sum(len(value) for value in vectors.values()),
        }
        self.store.append_payload("FeatureSnapshot", payload, source="feature_store")
        return payload

    def readiness(self) -> dict[str, Any]:
        definitions = self.store.recent("FeatureDefinition", 10000)
        values = self.store.recent("FeatureValue", 100000)
        report = {
            "status": "PASS" if definitions and values else "NOT_READY",
            "definitions": len(definitions),
            "values": len(values),
            "point_in_time_safe": all(row["payload"].get("point_in_time_safe") for row in definitions),
            "transform_versions": sorted({row["payload"].get("transform_version") for row in definitions}),
        }
        self.store.append_payload("FeatureStoreReadiness", report, source="feature_store")
        return report
