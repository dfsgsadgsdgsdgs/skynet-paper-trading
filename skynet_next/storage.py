from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

from .contracts import Envelope
from .util import canonical_json, new_id, sha256_json, utc_now


_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=30000;
CREATE TABLE IF NOT EXISTS events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id TEXT NOT NULL UNIQUE,
    schema_name TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    event_time TEXT NOT NULL,
    publication_time TEXT NOT NULL,
    ingestion_time TEXT NOT NULL,
    source TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    parent_ids_json TEXT NOT NULL,
    code_version TEXT NOT NULL,
    config_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_schema_sequence ON events(schema_name, sequence);
CREATE INDEX IF NOT EXISTS idx_events_hash ON events(payload_hash);
CREATE TABLE IF NOT EXISTS idempotency (
    key TEXT PRIMARY KEY,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS execution_claims (
    key TEXT PRIMARY KEY,
    execution_intent_id TEXT NOT NULL,
    state TEXT NOT NULL,
    result_json TEXT,
    claimed_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_registry (
    source_id TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    health_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS control_state (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    asset TEXT PRIMARY KEY,
    quantity REAL NOT NULL,
    average_price REAL NOT NULL,
    mark_price REAL NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runtime_kv (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS service_state (
    service TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    pid INTEGER,
    detail TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS market_prices (
    asset TEXT PRIMARY KEY,
    price REAL NOT NULL,
    bid REAL,
    ask REAL,
    source TEXT NOT NULL,
    event_time TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS account (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    cash REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    fees REAL NOT NULL,
    peak_equity REAL NOT NULL,
    daily_start_equity REAL NOT NULL,
    day_key TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bitemporal_facts (
    fact_id TEXT PRIMARY KEY,
    fact_key TEXT NOT NULL,
    entity TEXT NOT NULL,
    valid_time TEXT NOT NULL,
    knowledge_time TEXT NOT NULL,
    revision_time TEXT NOT NULL,
    value_json TEXT NOT NULL,
    source TEXT NOT NULL,
    quality REAL NOT NULL,
    event_id TEXT NOT NULL,
    supersedes TEXT
);
CREATE INDEX IF NOT EXISTS idx_facts_asof ON bitemporal_facts(entity,knowledge_time,valid_time);
CREATE INDEX IF NOT EXISTS idx_facts_key ON bitemporal_facts(fact_key,entity,source,revision_time);
CREATE TABLE IF NOT EXISTS order_events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    execution_intent_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    event_time TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_order_events_order ON order_events(order_id,sequence);
CREATE TABLE IF NOT EXISTS position_plans (
    plan_id TEXT PRIMARY KEY,
    asset TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    horizon TEXT NOT NULL,
    side TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_position_plans_asset_status ON position_plans(asset,status);
CREATE TABLE IF NOT EXISTS universe_candidates (
    asset TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    score REAL NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_universe_candidates_tier_score ON universe_candidates(tier,score DESC);
CREATE TABLE IF NOT EXISTS research_attempts (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id TEXT NOT NULL UNIQUE,
    attempt_type TEXT NOT NULL,
    semantic_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    previous_hash TEXT NOT NULL,
    chain_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_research_attempts_type ON research_attempts(attempt_type,sequence);
CREATE INDEX IF NOT EXISTS idx_research_attempts_semantic ON research_attempts(semantic_hash);
CREATE TABLE IF NOT EXISTS audit_chain (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id TEXT NOT NULL UNIQUE,
    previous_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS strategy_weights (
    strategy_id TEXT NOT NULL,
    horizon TEXT NOT NULL,
    regime TEXT NOT NULL,
    weight REAL NOT NULL,
    samples INTEGER NOT NULL,
    mean_reward REAL NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(strategy_id,horizon,regime)
);
"""


class EventStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, timeout=30.0, check_same_thread=False)
        self._closed = False
        self._learning_transaction_active = False
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_SCHEMA)
        self._backfill_audit_chain()

    def close(self) -> None:
        with self._lock:
            if not getattr(self, "_closed", True):
                self._conn.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _backfill_audit_chain(self) -> None:
        """One-time upgrade path for databases created before the audit chain existed."""
        with self._lock, self._conn:
            event_count = int(self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            chain_count = int(self._conn.execute("SELECT COUNT(*) FROM audit_chain").fetchone()[0])
            if event_count == chain_count:
                return
            if chain_count not in {0, event_count}:
                # A partial chain is not silently repaired because that could hide corruption.
                raise RuntimeError("audit chain is incomplete; manual recovery required")
            if chain_count == event_count:
                return
            previous = "GENESIS"
            cursor = self._conn.execute(
                "SELECT record_id,schema_name,payload_hash,ingestion_time FROM events ORDER BY sequence"
            )
            while True:
                rows = cursor.fetchmany(512)
                if not rows:
                    break
                for row in rows:
                    entry_hash = sha256_json({
                        "previous_hash": previous,
                        "record_id": str(row["record_id"]),
                        "schema_name": str(row["schema_name"]),
                        "payload_hash": str(row["payload_hash"]),
                        "ingestion_time": str(row["ingestion_time"]),
                    })
                    self._conn.execute(
                        "INSERT INTO audit_chain(record_id,previous_hash,entry_hash,created_at) VALUES(?,?,?,?)",
                        (str(row["record_id"]), previous, entry_hash, str(row["ingestion_time"])),
                    )
                    previous = entry_hash

    @contextmanager
    def atomic_learning(self):
        """One forecast-label commit, including event chain, credit and done marker.

        Only use the scheduler's audited append/KV/idempotency write paths here.
        BEGIN IMMEDIATE serializes competing SQLite writers, not just local threads.
        """
        with self._lock:
            if self._learning_transaction_active or self._conn.in_transaction:
                raise RuntimeError("nested or pre-existing learning transaction")
            self._conn.execute("BEGIN IMMEDIATE")
            self._learning_transaction_active = True
            try:
                yield
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            finally:
                self._learning_transaction_active = False

    @contextmanager
    def atomic_universe_refresh(self):
        """Join the candidate replacement, rejection state and transition event.

        Reuse the existing immediate-write transaction; the refresh call graph
        uses only replace_universe_candidates, set_kv and append_payload.
        """
        with self.atomic_learning():
            yield

    @contextmanager
    def _learning_write(self):
        with self._lock:
            if self._learning_transaction_active:
                if not self._conn.in_transaction:
                    raise RuntimeError("learning transaction lost")
                yield
            else:
                with self._conn:
                    yield

    def append(self, envelope: Envelope) -> int:
        with self._learning_write():
            cur = self._conn.execute(
                """INSERT INTO events(record_id,schema_name,schema_version,event_time,
                publication_time,ingestion_time,source,payload_json,payload_hash,
                parent_ids_json,code_version,config_version)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    envelope.record_id,
                    envelope.schema_name,
                    envelope.schema_version,
                    envelope.event_time,
                    envelope.publication_time,
                    envelope.ingestion_time,
                    envelope.source,
                    canonical_json(envelope.payload),
                    envelope.payload_hash,
                    canonical_json(envelope.parent_ids),
                    envelope.code_version,
                    envelope.config_version,
                ),
            )
            prior = self._conn.execute(
                "SELECT entry_hash FROM audit_chain ORDER BY sequence DESC LIMIT 1"
            ).fetchone()
            previous_hash = str(prior[0]) if prior else "GENESIS"
            entry_hash = sha256_json({
                "previous_hash": previous_hash,
                "record_id": envelope.record_id,
                "schema_name": envelope.schema_name,
                "payload_hash": envelope.payload_hash,
                "ingestion_time": envelope.ingestion_time,
            })
            self._conn.execute(
                "INSERT INTO audit_chain(record_id,previous_hash,entry_hash,created_at) VALUES(?,?,?,?)",
                (envelope.record_id, previous_hash, entry_hash, envelope.ingestion_time),
            )
            return int(cur.lastrowid)

    def append_payload(
        self,
        schema_name: str,
        payload: dict[str, Any],
        *,
        source: str,
        record_id: str | None = None,
        event_time: str | None = None,
        publication_time: str | None = None,
        parent_ids: list[str] | None = None,
    ) -> str:
        now = utc_now()
        env = Envelope(
            schema_name=schema_name,
            schema_version=1,
            record_id=record_id or new_id(schema_name.lower()),
            event_time=event_time or now,
            publication_time=publication_time or event_time or now,
            ingestion_time=now,
            source=source,
            payload=payload,
            parent_ids=parent_ids or [],
        )
        self.append(env)
        return env.record_id

    def append_coalesced_payload(self, schema_name: str, payload: dict[str, Any], *, source: str,
                                 coalesce_key: str, parent_ids: list[str] | None = None,
                                 **append_options: Any) -> str:
        key = f"coalesce:{schema_name}:{coalesce_key}"
        # The check, append and idempotency marker must share one process lock.
        # Otherwise two ingress threads can both observe a missing marker and
        # write the same logical observation.
        with self._lock:
            prior = self.get_idempotency(key)
            if prior and prior.get("record_id"):
                return str(prior["record_id"])
            record_id = self.append_payload(
                schema_name,
                payload,
                source=source,
                parent_ids=parent_ids,
                **append_options,
            )
            self.remember_idempotency(key, {"record_id": record_id})
            return record_id

    def recent(self, schema_name: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 5000))
        with self._lock:
            if schema_name:
                rows = self._conn.execute(
                    "SELECT * FROM events WHERE schema_name=? ORDER BY sequence DESC LIMIT ?",
                    (schema_name, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM events ORDER BY sequence DESC LIMIT ?", (limit,)
                ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            item["parent_ids"] = json.loads(item.pop("parent_ids_json"))
            out.append(item)
        return out


    def get(self, record_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM events WHERE record_id=?", (record_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        item["parent_ids"] = json.loads(item.pop("parent_ids_json"))
        return item

    def find_by_hash(self, payload_hash: str, schema_name: str = "NormalizedEvent") -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_id FROM events WHERE payload_hash=? AND schema_name=? ORDER BY sequence LIMIT 1",
                (payload_hash, schema_name),
            ).fetchone()
        return str(row[0]) if row else None

    def remember_idempotency(self, key: str, result: dict[str, Any]) -> None:
        with self._learning_write():
            self._conn.execute(
                "INSERT OR REPLACE INTO idempotency(key,result_json,created_at) VALUES(?,?,?)",
                (key, canonical_json(result), utc_now()),
            )

    def get_idempotency(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT result_json FROM idempotency WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def claim_execution(self, key: str, execution_intent_id: str) -> dict[str, Any]:
        """Atomically reserve an execution idempotency key.

        A claim is intentionally durable. If a process dies after the venue may have
        accepted an order, later callers see CLAIMED/UNKNOWN and fail closed instead
        of submitting the same order again.
        """
        now = utc_now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """INSERT OR IGNORE INTO execution_claims(
                key,execution_intent_id,state,result_json,claimed_at,updated_at)
                VALUES(?,?,'CLAIMED',NULL,?,?)""",
                (key, execution_intent_id, now, now),
            )
            acquired = cur.rowcount == 1
            row = self._conn.execute(
                "SELECT execution_intent_id,state,result_json,claimed_at,updated_at "
                "FROM execution_claims WHERE key=?", (key,),
            ).fetchone()
        if not row:
            raise RuntimeError(f"execution claim disappeared: {key}")
        return {
            "acquired": acquired,
            "execution_intent_id": str(row[0]),
            "state": str(row[1]),
            "result": json.loads(row[2]) if row[2] else None,
            "claimed_at": str(row[3]),
            "updated_at": str(row[4]),
        }

    def execution_claim(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT execution_intent_id,state,result_json,claimed_at,updated_at "
                "FROM execution_claims WHERE key=?", (key,),
            ).fetchone()
        if not row:
            return None
        return {
            "execution_intent_id": str(row[0]),
            "state": str(row[1]),
            "result": json.loads(row[2]) if row[2] else None,
            "claimed_at": str(row[3]),
            "updated_at": str(row[4]),
        }

    def complete_execution_claim(self, key: str, result: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE execution_claims SET state='COMPLETE',result_json=?,updated_at=? WHERE key=?",
                (canonical_json(result), utc_now(), key),
            )

    def mark_execution_unknown(self, key: str, detail: dict[str, Any] | None = None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE execution_claims SET state='UNKNOWN',result_json=?,updated_at=? WHERE key=?",
                (canonical_json(detail or {}), utc_now(), key),
            )

    def set_control_state(self, state: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO control_state(singleton,state_json,updated_at) VALUES(1,?,?)",
                (canonical_json(state), utc_now()),
            )

    def get_control_state(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT state_json FROM control_state WHERE singleton=1").fetchone()
        return json.loads(row[0]) if row else None


    def set_kv(self, key: str, value: dict[str, Any] | list | str | int | float | bool | None) -> None:
        with self._learning_write():
            self._conn.execute(
                "INSERT OR REPLACE INTO runtime_kv(key,value_json,updated_at) VALUES(?,?,?)",
                (key, canonical_json(value), utc_now()),
            )

    def get_kv(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value_json FROM runtime_kv WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_service_state(self, service: str, state: str, *, pid: int | None = None, detail: str = "") -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO service_state(service,state,pid,detail,updated_at) VALUES(?,?,?,?,?)",
                (service, state, pid, detail[:2000], utc_now()),
            )

    def service_states(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM service_state ORDER BY service").fetchall()
        return [dict(r) for r in rows]

    def upsert_market_price(self, asset: str, price: float, *, bid: float | None = None, ask: float | None = None, source: str, event_time: str, payload: dict[str, Any] | None = None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO market_prices(asset,price,bid,ask,source,event_time,ingested_at,payload_json) VALUES(?,?,?,?,?,?,?,?)",
                (asset.upper(), float(price), bid, ask, source, event_time, utc_now(), canonical_json(payload or {})),
            )

    def market_price(self, asset: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM market_prices WHERE asset=?", (asset.upper(),)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def market_prices(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM market_prices ORDER BY asset").fetchall()
        out=[]
        for row in rows:
            item=dict(row); item["payload"]=json.loads(item.pop("payload_json")); out.append(item)
        return out

    def account_snapshot_readonly(self) -> dict[str, Any]:
        """Build the UI account view without marking or mutating the ledger."""
        with self._lock:
            account = self._conn.execute("SELECT * FROM account WHERE singleton=1").fetchone()
            positions = self._conn.execute("SELECT * FROM positions ORDER BY asset").fetchall()
            marks = {
                str(row[0]): float(row[1])
                for row in self._conn.execute("SELECT asset,price FROM market_prices").fetchall()
            }
        if not account:
            return {
                "cash": 0.0, "equity": 0.0, "peak_equity": 0.0,
                "daily_start_equity": 0.0, "gross_exposure": 0.0,
                "net_exposure": 0.0, "positions": {}, "as_of": utc_now(),
            }
        cash = float(account[1])
        equity = cash
        gross = 0.0
        net = 0.0
        out: dict[str, dict[str, float]] = {}
        for row in positions:
            asset, quantity, average_price, mark_price, _updated = row
            mark = float(marks.get(asset, mark_price))
            notional = float(quantity) * mark
            out[str(asset)] = {
                "quantity": float(quantity),
                "average_price": float(average_price),
                "mark_price": mark,
                "notional": notional,
            }
            equity += notional
            gross += abs(notional)
            net += notional
        return {
            "cash": cash,
            "equity": equity,
            "peak_equity": float(account[4]),
            "daily_start_equity": float(account[5]),
            "gross_exposure": gross / max(1.0, equity),
            "net_exposure": net / max(1.0, equity),
            "positions": out,
            "as_of": utc_now(),
        }

    def latest(self, schema_name: str) -> dict[str, Any] | None:
        rows = self.recent(schema_name, 1)
        return rows[0] if rows else None

    def children_of(self, record_id: str, limit: int = 500) -> list[dict[str, Any]]:
        # Parent IDs are stored as JSON; this is intentionally bounded and used for UI diagnostics.
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events ORDER BY sequence DESC LIMIT ?",
                (max(1, min(limit, 5000)),),
            ).fetchall()
        out=[]
        for row in rows:
            parents=json.loads(row["parent_ids_json"])
            if record_id not in parents:
                continue
            item=dict(row); item["payload"]=json.loads(item.pop("payload_json")); item["parent_ids"]=parents; out.append(item)
        return out

    def append_fact(self, fact: dict[str, Any]) -> None:
        with self._learning_write():
            self._conn.execute(
                """INSERT OR REPLACE INTO bitemporal_facts(
                fact_id,fact_key,entity,valid_time,knowledge_time,revision_time,value_json,
                source,quality,event_id,supersedes) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    fact["fact_id"], fact["fact_key"], str(fact["entity"]).upper(),
                    fact["valid_time"], fact["knowledge_time"], fact["revision_time"],
                    canonical_json(fact["value"]), fact["source"], float(fact["quality"]),
                    fact["event_id"], fact.get("supersedes"),
                ),
            )

    def latest_fact_id(self, fact_key: str, entity: str, source: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                """SELECT fact_id FROM bitemporal_facts WHERE fact_key=? AND entity=? AND source=?
                ORDER BY knowledge_time DESC,revision_time DESC LIMIT 1""",
                (fact_key, entity.upper(), source),
            ).fetchone()
        return str(row[0]) if row else None

    def facts_as_of(
        self, as_of: str, *, entity: str | None = None, fact_key: str | None = None,
        valid_at: str | None = None, limit: int = 5000,
    ) -> list[dict[str, Any]]:
        clauses = ["knowledge_time<=?", "valid_time<=?"]
        args: list[Any] = [as_of, valid_at or as_of]
        if entity:
            clauses.append("entity=?")
            args.append(entity.upper())
        if fact_key:
            clauses.append("fact_key=?")
            args.append(fact_key)
        args.append(max(1, min(int(limit), 50000)))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM bitemporal_facts WHERE {' AND '.join(clauses)} "
                "ORDER BY knowledge_time DESC,revision_time DESC LIMIT ?", args,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["value"] = json.loads(item.pop("value_json"))
            out.append(item)
        return out

    def append_order_event(
        self, order_id: str, execution_intent_id: str, event_type: str, payload: dict[str, Any],
        *, event_time: str | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO order_events(order_id,execution_intent_id,event_type,event_time,payload_json) VALUES(?,?,?,?,?)",
                (order_id, execution_intent_id, event_type, event_time or utc_now(), canonical_json(payload)),
            )

    def order_events(self, order_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM order_events WHERE order_id=? ORDER BY sequence", (order_id,),
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            out.append(item)
        return out



    def upsert_position_plan(self, plan: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT OR REPLACE INTO position_plans(
                plan_id,asset,strategy_id,horizon,side,status,payload_json,updated_at)
                VALUES(?,?,?,?,?,?,?,?)""",
                (
                    plan["plan_id"], str(plan["asset"]).upper(), plan.get("strategy_id", "ensemble"),
                    plan.get("horizon", "1D"), plan.get("side", "BUY"), plan.get("status", "OPEN"),
                    canonical_json(plan), utc_now(),
                ),
            )

    def position_plans(self, asset: str | None = None, status: str | None = "OPEN") -> list[dict[str, Any]]:
        clauses, args = [], []
        if asset:
            clauses.append("asset=?"); args.append(asset.upper())
        if status:
            clauses.append("status=?"); args.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT payload_json FROM position_plans{where} ORDER BY updated_at", args
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def get_position_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM position_plans WHERE plan_id=?", (plan_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def upsert_universe_candidate(self, candidate: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO universe_candidates(asset,tier,score,payload_json,updated_at) VALUES(?,?,?,?,?)",
                (
                    str(candidate["asset"]).upper(), candidate.get("tier", "COLD"),
                    float(candidate.get("score", 0.0)), canonical_json(candidate), utc_now(),
                ),
            )

    def replace_universe_candidates(self, candidates: list[dict[str, Any]]) -> None:
        """Atomically replace the ephemeral discovery snapshot.

        Candidates are a current rotating view, not an append-only history. Historical
        evidence remains available through UniverseSnapshot events.
        """
        rows = [
            (
                str(candidate["asset"]).upper(),
                candidate.get("tier", "COLD"),
                float(candidate.get("score", 0.0)),
                canonical_json(candidate),
                utc_now(),
            )
            for candidate in candidates
        ]
        with self._learning_write():
            self._conn.execute("DELETE FROM universe_candidates")
            if rows:
                self._conn.executemany(
                    "INSERT INTO universe_candidates(asset,tier,score,payload_json,updated_at) VALUES(?,?,?,?,?)",
                    rows,
                )

    def universe_snapshot_rows(self) -> list[dict[str, Any]]:
        """Read the whole current registry for atomic refresh comparison."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM universe_candidates ORDER BY asset"
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def universe_candidates(self, tier: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            if tier:
                rows = self._conn.execute(
                    "SELECT payload_json FROM universe_candidates WHERE tier=? ORDER BY score DESC LIMIT ?",
                    (tier, max(1, min(int(limit), 5000))),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM universe_candidates ORDER BY score DESC LIMIT ?",
                    (max(1, min(int(limit), 5000)),),
                ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def set_strategy_weight(
        self, strategy_id: str, horizon: str, regime: str, weight: float, samples: int, mean_reward: float
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT OR REPLACE INTO strategy_weights(
                strategy_id,horizon,regime,weight,samples,mean_reward,updated_at)
                VALUES(?,?,?,?,?,?,?)""",
                (strategy_id, horizon, regime, float(weight), int(samples), float(mean_reward), utc_now()),
            )

    def strategy_weights(self, horizon: str | None = None, regime: str | None = None) -> dict[str, float]:
        clauses, args = [], []
        if horizon:
            clauses.append("horizon=?"); args.append(horizon)
        if regime:
            clauses.append("regime IN (?, 'UNKNOWN')"); args.append(regime)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT strategy_id,weight FROM strategy_weights{where}", args
            ).fetchall()
        return {str(row[0]): float(row[1]) for row in rows}

    def register_research_attempt(self, payload: dict[str, Any]) -> dict[str, Any]:
        attempt_id = str(payload["attempt_id"])
        semantic_hash = str(payload["semantic_hash"])
        attempt_type = str(payload["attempt_type"])
        created_at = str(payload.get("created_at") or utc_now())
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT payload_json,chain_hash FROM research_attempts WHERE attempt_id=?",
                (attempt_id,),
            ).fetchone()
            if existing:
                row = json.loads(existing[0])
                row["chain_hash"] = str(existing[1])
                return row
            prior = self._conn.execute(
                "SELECT chain_hash FROM research_attempts ORDER BY sequence DESC LIMIT 1"
            ).fetchone()
            previous_hash = str(prior[0]) if prior else "GENESIS"
            chain_hash = sha256_json({
                "previous_hash": previous_hash,
                "attempt_id": attempt_id,
                "semantic_hash": semantic_hash,
                "created_at": created_at,
            })
            stored = dict(payload)
            stored["previous_hash"] = previous_hash
            stored["chain_hash"] = chain_hash
            self._conn.execute(
                """INSERT INTO research_attempts(
                attempt_id,attempt_type,semantic_hash,payload_json,previous_hash,chain_hash,created_at
                ) VALUES(?,?,?,?,?,?,?)""",
                (attempt_id, attempt_type, semantic_hash, canonical_json(stored), previous_hash, chain_hash, created_at),
            )
            return stored

    def research_attempt_count(self) -> int:
        return int(self.scalar("SELECT COUNT(*) FROM research_attempts") or 0)

    def research_attempt_summary(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT attempt_type,COUNT(*) AS count FROM research_attempts GROUP BY attempt_type ORDER BY attempt_type"
            ).fetchall()
        return [dict(row) for row in rows]

    def verify_research_attempt_chain(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT attempt_id,semantic_hash,previous_hash,chain_hash,created_at FROM research_attempts ORDER BY sequence"
            ).fetchall()
        previous = "GENESIS"
        for index, row in enumerate(rows, start=1):
            expected = sha256_json({
                "previous_hash": previous,
                "attempt_id": str(row["attempt_id"]),
                "semantic_hash": str(row["semantic_hash"]),
                "created_at": str(row["created_at"]),
            })
            if str(row["previous_hash"]) != previous or str(row["chain_hash"]) != expected:
                return {"valid": False, "failed_sequence": index, "attempt_id": str(row["attempt_id"])}
            previous = expected
        return {"valid": True, "attempts": len(rows), "head_hash": previous}

    def verify_audit_chain(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT a.sequence,a.record_id,a.previous_hash,a.entry_hash,a.created_at,
                e.schema_name,e.payload_hash,e.ingestion_time
                FROM audit_chain a JOIN events e ON e.record_id=a.record_id ORDER BY a.sequence"""
            ).fetchall()
        previous = "GENESIS"
        for row in rows:
            expected = sha256_json({
                "previous_hash": previous,
                "record_id": str(row["record_id"]),
                "schema_name": str(row["schema_name"]),
                "payload_hash": str(row["payload_hash"]),
                "ingestion_time": str(row["ingestion_time"]),
            })
            if str(row["previous_hash"]) != previous or str(row["entry_hash"]) != expected:
                return {"valid": False, "failed_sequence": int(row["sequence"]), "record_id": str(row["record_id"])}
            previous = expected
        return {"valid": True, "events": len(rows), "head_hash": previous}

    def market_history(self, asset: str, limit: int = 2000) -> list[dict[str, Any]]:
        # Filter by asset before LIMIT. The previous global LIMIT silently returned an
        # empty or truncated history for quiet instruments whenever another symbol had
        # many newer quotes. SQLite JSON1 is part of supported Python SQLite builds.
        target = asset.upper()
        with self._lock:
            rows = self._conn.execute(
                """SELECT sequence,event_time,payload_json,source FROM events
                WHERE schema_name='MarketQuote'
                  AND UPPER(CAST(json_extract(payload_json,'$.asset') AS TEXT))=?
                ORDER BY sequence DESC LIMIT ?""",
                (target, max(1, min(int(limit), 20000))),
            ).fetchall()
        out = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            try:
                price = float(payload.get("price"))
            except (TypeError, ValueError):
                continue
            out.append({"sequence": int(row["sequence"]), "event_time": row["event_time"], "price": price, "source": row["source"], "payload": payload})
        out.reverse()
        return out

    @contextmanager
    def locked_connection(self):
        """Serialize direct SQLite reads that are not covered by a higher-level method."""
        with self._lock:
            yield self._conn

    @contextmanager
    def locked_transaction(self):
        """Serialize and atomically commit a direct SQLite transaction."""
        with self._lock, self._conn:
            yield self._conn

    def scalar(self, sql: str, args: tuple[Any, ...] = ()) -> Any:
        with self._lock:
            row = self._conn.execute(sql, args).fetchone()
        return row[0] if row else None

    def transaction(self):
        # Backward-compatible escape hatch for tests and offline maintenance. Runtime
        # code should use locked_connection/locked_transaction or typed store methods.
        return self._conn
