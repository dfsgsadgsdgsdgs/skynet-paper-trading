# Offline architecture

This repository exposes a deliberately narrow slice of the original SKYNET design. Every data input is fabricated and the examples run locally without broker, provider, or language-model connectivity.

```mermaid
flowchart TD
    F[Fabricated price series] --> D[Dataset passport metadata gate]
    F --> B[Generic factor DSL evaluator]
    B --> V[Performance metrics and temporal split utilities]
    S[Synthetic portfolio and intent] --> R[Deterministic hard risk kernel]
    R --> A[SQLite risk decision audit]
    O[Separate manually specified paper order] --> P[Local paper simulator]
    P --> A
    M[Point-in-time features and adaptive memory] --> A
```

The backtest evaluator accepts an explicit generic factor definition and computes simulated position paths, costs and returns. Its illustrative momentum rule is newly authored for the demo; no stored private strategy, original strategy genome, model artifacts, or research data is included. The hard risk kernel evaluates manually supplied intents and snapshots, with caller-defined limits. The demo shows both an admitted hypothetical intent and one rejected for stale data; it does not turn a backtest result into an order or claim a production risk enforcement pipeline. The separate paper execution example performs no real transaction.

## Dependency closure and omitted systems

- `alpha_dsl.py` depends only on the standard library and local utility module. The convenience genome parser with default parameters and the generated-source helper are removed.
- `validation.py` and `time_series.py` depend only on the standard library. `data_quality.py` uses the existing local hash utility.
- `risk.py` uses local contracts, event storage, execution-state definitions, aligned historical prices and an explicit `RiskLimits` dataclass. The original configuration loader, operational risk values and vault are absent.
- The full `ReplayEngine` imports the full `SkynetNext` orchestrator, which reaches provider, broker and policy code. It is not included. Alpha Lab, Arena, autonomous strategy mining, research orchestration, execution routing and original strategy experts are outside this disclosure boundary. The included evaluator operates on a local list of prices without those components.

## Boundaries of the evidence

The original evaluator uses an observed price as the entry reference and next-period returns, omits final forced liquidation costs, and clips extreme per-period losses. It is an illustrative backtest mechanism, not an exchange-calibrated simulation or evidence of predictive power. The temporal split helpers build index partitions; they do not train models, authenticate source timestamps, or prove that a real research experiment avoided leakage. Other inherited statistical utilities, including Sharpe-based hypothesis testing, have not been comprehensively requalified and should not be used to claim empirical validity. The dataset passport tests metadata consistency and asserted quality flags; it does not verify the actual input data, licensing, or survivorship independently.

The deterministic risk kernel is tested on selected synthetic long-entry, drawdown, stale-price, malformed-input and halt cases. It is not a comprehensive risk system; for example, missing correlation history is treated as no correlated cluster, and the original full portfolio/routing lifecycle is not included. An ALLOW verdict is only an offline computation. It cannot authorize or route an actual order.

No trading performance figures are used in CV claims. The tests verify engineering behavior, not financial returns.
