from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from .util import new_id, sha256_json, utc_now
from . import __version__


class Mode(StrEnum):
    STOPPED = "STOPPED"
    RESEARCH_ONLY = "RESEARCH_ONLY"
    REPLAY = "REPLAY"
    SHADOW = "SHADOW"
    PAPER = "PAPER"
    CLOSE_ONLY = "CLOSE_ONLY"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class Horizon(StrEnum):
    EVENT = "EVENT"
    MICRO_1M = "1M"
    MICRO_5M = "5M"
    SCALP = "15M"
    HALF_HOUR = "30M"
    HOURLY = "1H"
    INTRADAY = "4H"
    DAILY = "1D"
    SWING = "5D"
    POSITION = "20D"
    LONG_TERM = "60D+"


class Action(StrEnum):
    NO_TRADE = "NO_TRADE"
    WATCH = "WATCH"
    ENTER_LONG = "ENTER_LONG"
    ENTER_SHORT = "ENTER_SHORT"
    REDUCE = "REDUCE"
    EXIT = "EXIT"
    HEDGE = "HEDGE"


class RiskVerdict(StrEnum):
    ALLOW = "ALLOW"
    ALLOW_REDUCED = "ALLOW_REDUCED"
    HEDGE_REQUIRED = "HEDGE_REQUIRED"
    CLOSE_ONLY = "CLOSE_ONLY"
    DENY = "DENY"
    KILL_SWITCH = "KILL_SWITCH"


@dataclass(slots=True)
class Envelope:
    schema_name: str
    schema_version: int
    record_id: str
    event_time: str
    publication_time: str
    ingestion_time: str
    source: str
    payload: dict[str, Any]
    parent_ids: list[str] = field(default_factory=list)
    code_version: str = __version__
    config_version: str = "default"
    payload_hash: str = ""

    def __post_init__(self) -> None:
        if not self.payload_hash:
            self.payload_hash = sha256_json(self.payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SourceObservation:
    source: str
    event_type: str
    event_time: str
    publication_time: str
    payload: dict[str, Any]
    entities: list[str] = field(default_factory=list)
    assets: list[str] = field(default_factory=list)
    reliability: float = 0.5
    quality: float = 0.5
    observation_id: str = field(default_factory=lambda: new_id("obs"))
    ingestion_time: str = field(default_factory=utc_now)


@dataclass(slots=True)
class NormalizedEvent:
    event_type: str
    event_time: str
    publication_time: str
    ingestion_time: str
    source: str
    entities: list[str]
    assets: list[str]
    facts: dict[str, Any]
    reliability: float
    quality: float
    event_id: str = field(default_factory=lambda: new_id("evt"))
    duplicate_of: str | None = None


@dataclass(slots=True)
class EvidenceItem:
    event_id: str
    source: str
    claim: str
    direction: float
    strength: float
    reliability: float
    freshness: float
    contradictory: bool = False
    source_group: str = "unknown"
    independence_weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    semantic_tags: list[str] = field(default_factory=list)
    modality: str = "text"


@dataclass(slots=True)
class EvidencePack:
    asset: str
    as_of: str
    items: list[EvidenceItem]
    coverage: float
    quality: float
    contradictions: int
    evidence_id: str = field(default_factory=lambda: new_id("evidence"))
    independent_source_groups: int = 0
    effective_sample_size: float = 0.0
    point_in_time_snapshot_hash: str = ""


@dataclass(slots=True)
class WorldState:
    as_of: str
    regime: str
    volatility_regime: str
    liquidity_regime: str
    growth_bias: float
    inflation_bias: float
    geopolitical_stress: float
    systemic_uncertainty: float
    dominant_narratives: list[str]
    evidence_ids: list[str]
    world_state_id: str = field(default_factory=lambda: new_id("world"))
    monetary_regime: str = "UNKNOWN"
    growth_regime: str = "UNKNOWN"
    inflation_regime: str = "UNKNOWN"
    credit_stress: float = 0.0
    supply_chain_stress: float = 0.0
    narrative_acceleration: float = 0.0
    latent_state: dict[str, float] = field(default_factory=dict)
    regime_probabilities: dict[str, float] = field(default_factory=dict)
    level_states: dict[str, dict[str, float]] = field(default_factory=dict)
    causal_scenarios: list[str] = field(default_factory=list)
    expectation_gap: float = 0.0
    transition_confidence: float = 0.0
    graph_impact_summary: dict[str, float] = field(default_factory=dict)
    relational_graph_summary: dict[str, Any] = field(default_factory=dict)
    counterfactual_scenarios: list[dict[str, Any]] = field(default_factory=list)
    semantic_coverage: float = 0.0
    world_model_capability_level: str = "L1_PREDICT"
    relational_uncertainty: float = 1.0


@dataclass(slots=True)
class CrowdState:
    asset: str
    as_of: str
    attention: float
    fear: float
    euphoria: float
    disagreement: float
    crowding: float
    reflexivity_risk: float
    participant_states: dict[str, dict[str, float]]
    evidence_ids: list[str]
    crowd_state_id: str = field(default_factory=lambda: new_id("crowd"))
    positioning_confidence: float = 0.0
    attention_acceleration: float = 0.0
    herding_risk: float = 0.0
    flow_pressure: float = 0.0
    squeeze_probability: float = 0.0
    deleveraging_probability: float = 0.0
    reflexivity_gain: float = 0.0
    narrative_states: list[dict[str, Any]] = field(default_factory=list)
    participant_constraints: dict[str, list[str]] = field(default_factory=dict)
    manipulation_risk: float = 0.0
    identity_coverage: float = 0.0
    reputation_coverage: float = 0.0
    propagation_concentration: float = 0.0
    platform_concentration: float = 0.0
    representativeness: float = 0.0
    position_authenticity: float = 0.0
    prediction_market_quality: float = 0.0
    first_mover_share: float = 0.0
    crowd_intelligence_summary: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExpertForecast:
    expert_id: str
    asset: str
    horizon: str
    expected_return: float
    downside: float
    probability_of_loss: float
    confidence: float
    epistemic_uncertainty: float
    action: Action
    supporting_evidence_ids: list[str]
    contradicting_evidence_ids: list[str]
    invalidation: list[str]
    forecast_id: str = field(default_factory=lambda: new_id("forecast"))
    distribution_std: float = 0.02
    regime_compatibility: float = 0.5
    data_quality: float = 0.5


@dataclass(slots=True)
class PolicyDecision:
    asset: str
    horizon: str
    action: Action
    expected_return: float
    downside: float
    probability_of_loss: float
    epistemic_uncertainty: float
    confidence: float
    expert_weights: dict[str, float]
    reason_codes: list[str]
    forecast_ids: list[str]
    decision_id: str = field(default_factory=lambda: new_id("decision"))
    interval_lower: float = -1.0
    interval_upper: float = 1.0
    ensemble_std: float = 1.0
    effective_experts: float = 0.0
    regime: str = "UNKNOWN"
    point_in_time_snapshot_hash: str = ""
    strategy_id: str = "ensemble"
    lane: str = "balanced"
    holding_period_seconds: int = 86_400
    urgency: str = "NORMAL"
    event_driven: bool = False


@dataclass(slots=True)
class PortfolioSnapshot:
    cash: float
    equity: float
    peak_equity: float
    daily_start_equity: float
    gross_exposure: float
    net_exposure: float
    positions: dict[str, dict[str, float]]
    as_of: str = field(default_factory=utc_now)


@dataclass(slots=True)
class PortfolioIntent:
    decision_id: str
    asset: str
    action: Action
    target_notional: float
    max_loss: float
    stop_price: float | None
    take_profit_price: float | None
    confidence: float
    intent_id: str = field(default_factory=lambda: new_id("intent"))
    strategy_id: str = "ensemble"
    horizon: str = "1D"
    holding_period_seconds: int = 86_400
    urgency: str = "NORMAL"
    trailing_atr_mult: float = 2.5
    breakeven_trigger_r: float = 1.0
    partial_take_profit_r: float = 1.0
    partial_take_profit_fraction: float = 0.5
    time_stop_seconds: int = 86_400
    thesis_event_ids: list[str] = field(default_factory=list)
    thesis_id: str = ""
    primary_event_type: str = ""
    alpha_half_life_seconds: float = 0.0
    entry_expected_edge: float = 0.0
    entry_cost_bps: float = 0.0


@dataclass(slots=True)
class RiskDecision:
    intent_id: str
    verdict: RiskVerdict
    approved_notional: float
    limits_checked: dict[str, float | bool | str]
    reason_codes: list[str]
    risk_decision_id: str = field(default_factory=lambda: new_id("risk"))


@dataclass(slots=True)
class ExecutionIntent:
    risk_decision_id: str
    asset: str
    side: str
    notional: float
    order_type: str
    limit_price: float | None
    idempotency_key: str
    execution_intent_id: str = field(default_factory=lambda: new_id("exec_intent"))
    time_in_force: str = "IOC"
    max_participation: float = 0.05
    submitted_at: str = field(default_factory=utc_now)
    strategy_id: str = "ensemble"
    horizon: str = "1D"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExecutionResult:
    execution_intent_id: str
    status: str
    asset: str
    side: str
    requested_notional: float
    filled_notional: float
    average_price: float | None
    fees: float
    slippage_bps: float
    broker_order_id: str
    message: str
    result_id: str = field(default_factory=lambda: new_id("exec_result"))
    timestamp: str = field(default_factory=utc_now)
    unfilled_notional: float = 0.0
    latency_ms: float = 0.0
    impact_bps: float = 0.0
    fill_count: int = 0


@dataclass(slots=True)
class Outcome:
    decision_id: str
    asset: str
    horizon: str
    realized_return: float
    net_pnl: float
    max_adverse_excursion: float
    max_favorable_excursion: float
    costs: float
    outcome_id: str = field(default_factory=lambda: new_id("outcome"))
    strategy_id: str = "ensemble"


@dataclass(slots=True)
class UniverseCandidate:
    asset: str
    score: float
    tier: str
    reasons: list[str]
    source_ids: list[str]
    discovered_at: str = field(default_factory=utc_now)
    expires_at: str | None = None
    asset_class: str = "UNKNOWN"
    liquidity_score: float = 0.5
    catalyst_score: float = 0.0
    novelty_score: float = 0.0
    tradable: bool = True


@dataclass(slots=True)
class PositionPlan:
    plan_id: str
    asset: str
    strategy_id: str
    horizon: str
    side: str
    entry_price: float
    initial_notional: float
    remaining_notional: float
    initial_stop: float | None
    initial_take_profit: float | None
    current_stop: float | None
    current_take_profit: float | None
    risk_per_unit: float
    highest_price: float
    lowest_price: float
    opened_at: str
    time_stop_at: str
    breakeven_trigger_r: float = 1.0
    partial_take_profit_r: float = 1.0
    partial_take_profit_fraction: float = 0.5
    trailing_atr_mult: float = 2.5
    partial_taken: bool = False
    breakeven_armed: bool = False
    status: str = "OPEN"
    thesis_event_ids: list[str] = field(default_factory=list)
    updated_at: str = field(default_factory=utc_now)
    decision_id: str = ""
    initial_quantity: float = 0.0
    remaining_quantity: float = 0.0
    realized_exit_value: float = 0.0
    realized_exit_quantity: float = 0.0
    realized_costs: float = 0.0
    promotion_history: list[dict[str, Any]] = field(default_factory=list)
    thesis_id: str = ""
    primary_event_type: str = ""
    alpha_half_life_seconds: float = 0.0
    entry_expected_edge: float = 0.0
    entry_cost_bps: float = 0.0
    last_thesis_review_at: str = ""


@dataclass(slots=True)
class ManagementAction:
    plan_id: str
    asset: str
    side: str
    notional: float
    reason: str
    new_stop: float | None = None
    close_fraction: float = 0.0
    action_id: str = field(default_factory=lambda: new_id("manage"))
