from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .util import sha256_json, utc_now


@dataclass(slots=True)
class DatasetPassport:
    """Immutable research-data provenance contract.

    A passport does not make a dataset safe by assertion alone. It records the claims,
    source identity and content hash that must be independently produced by the importer.
    Promotion gates fail closed when any mandatory field is absent or internally inconsistent.
    """

    dataset_id: str
    source: str
    content_hash: str
    start_time: str
    end_time: str
    row_count: int
    point_in_time_safe: bool
    survivorship_safe: bool
    corporate_actions_adjusted: bool
    symbol_master_version: str
    calendar_id: str
    lineage_uri: str
    license_id: str
    adjustment_method: str = "NONE"
    revision_policy: str = "IMMUTABLE_SNAPSHOT"
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)
    passport_hash: str = ""

    def __post_init__(self) -> None:
        if not self.passport_hash:
            payload = asdict(self)
            payload["passport_hash"] = ""
            self.passport_hash = sha256_json(payload)

    def validate(self) -> list[str]:
        failures: list[str] = []
        required_text = {
            "dataset_id": self.dataset_id,
            "source": self.source,
            "content_hash": self.content_hash,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "symbol_master_version": self.symbol_master_version,
            "calendar_id": self.calendar_id,
            "lineage_uri": self.lineage_uri,
            "license_id": self.license_id,
        }
        for name, value in required_text.items():
            if not str(value).strip():
                failures.append(f"MISSING_{name.upper()}")
        if self.row_count <= 0:
            failures.append("INVALID_ROW_COUNT")
        if len(self.content_hash) < 32:
            failures.append("INVALID_CONTENT_HASH")
        payload = asdict(self)
        claimed = payload.pop("passport_hash", "")
        if claimed != sha256_json({**payload, "passport_hash": ""}):
            failures.append("PASSPORT_HASH_MISMATCH")
        if self.end_time < self.start_time:
            failures.append("INVALID_TIME_RANGE")
        if self.corporate_actions_adjusted and self.adjustment_method.upper() in {"", "NONE", "UNKNOWN"}:
            failures.append("ADJUSTMENT_METHOD_MISSING")
        return failures

    def gates(self) -> dict[str, bool]:
        valid = not self.validate()
        return {
            "data_lineage": valid and bool(self.lineage_uri),
            "point_in_time": valid and self.point_in_time_safe,
            "survivorship": valid and self.survivorship_safe,
            "corporate_actions": valid and self.corporate_actions_adjusted,
            "symbol_master": valid and bool(self.symbol_master_version),
            "exchange_calendar": valid and bool(self.calendar_id),
            "licensed_source": valid and bool(self.license_id),
            "immutable_snapshot": valid and self.revision_policy == "IMMUTABLE_SNAPSHOT",
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DataQualityGate:
    REQUIRED_REPLAY = {
        "data_lineage",
        "point_in_time",
        "survivorship",
        "corporate_actions",
        "symbol_master",
        "exchange_calendar",
        "licensed_source",
        "immutable_snapshot",
    }

    @classmethod
    def evaluate(cls, passport: DatasetPassport | dict[str, Any] | None) -> dict[str, Any]:
        if passport is None:
            return {
                "passed": False,
                "failed": sorted(cls.REQUIRED_REPLAY | {"dataset_passport"}),
                "gates": {},
                "passport_hash": "",
            }
        resolved = passport if isinstance(passport, DatasetPassport) else DatasetPassport(**passport)
        gates = resolved.gates()
        failures = resolved.validate()
        failed = sorted({name for name in cls.REQUIRED_REPLAY if not gates.get(name, False)} | set(failures))
        return {
            "passed": not failed,
            "failed": failed,
            "gates": gates,
            "passport_hash": resolved.passport_hash,
            "dataset_id": resolved.dataset_id,
        }
