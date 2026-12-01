# SKYNET — Paper Trading & Research Infrastructure

An offline portfolio excerpt from SKYNET, an experimental market intelligence and adaptive research project. It demonstrates backtesting infrastructure, deterministic risk evaluation, dataset validation, local execution simulation, event lineage, point-in-time feature selection and revision-aware memory, using fabricated data.

## Try it locally

Requires Python 3.11+ (standard library only). From the repository directory:

```bash
python -B -m skynet_next.demo
python -B -m skynet_next.research_demo
python -B -m unittest discover -s tests -v
```

The paper execution example submits a manually specified simulated order, replays its idempotency key, selects a historical synthetic feature without its later revision, stores an execution observation, and checks the audit chain. The research example runs a generic factor evaluator on fabricated prices, constructs a chronological test segment, checks a dataset passport and evaluates two hypothetical risk decisions. Each demo creates and deletes a fresh temporary SQLite database.

Export validation (2026-12-01, Python 3.14.2): all 21 offline tests passed, including the original ten and eleven additional research/risk tests. Both synthetic demos exited successfully, and attempting to select `--mode live` was rejected by the paper CLI. This qualifies only the included test cases.

## Included engineering

- **Paper execution:** event-driven simulated fills, spread, latency, market impact, liquidity caps, limit/FOK checks and local quantity-based closes.
- **Backtesting:** generic factor evaluator, simulated transaction costs, return metrics, chronological walk-forward and combinatorial purged cross-validation split helpers.
- **Risk evaluation:** deterministic hard risk checks for stop exposure, stale inputs, drawdown, uncertainty, halt and portfolio limits using explicit synthetic settings.
- **Data validation:** hash-bound dataset metadata passports and quality gates; timestamp alignment for historical price series.
- **Persistence:** SQLite event store, execution claims, idempotency records, transaction boundaries and hash-linked audit entries.
- **Temporal data:** as-of queries, versioned feature definitions and revision-aware feature snapshots.
- **Adaptive memory:** typed observations, confidence decay, supersession and temporal retrieval.
- **Reproducibility:** local synthetic tests, explicit provenance, and no provider dependencies.

The research demo contains only a newly authored illustrative momentum rule and fabricated prices; no private strategy or real market signal is included. The original broker adapters, network feeds, LLM providers, private decision policies, operator configuration, deployment scripts, credentials and historical state are omitted. Live mode cannot be selected in this package; there is no code to submit a real order.

## Background and contribution

The underlying project explored adaptive market analysis, evidence handling, model evaluation and risk controls. This excerpt retains selected implementation modules from the Stage VI audit candidate, with a small public-only configuration and runnable synthetic example. The project was owner-directed and developed with LLM assistance, including implementation and audit work. It should not be represented as entirely hand-written or as a validated autonomous trading system.

## Limitations

This is a research prototype and portfolio demonstration, not investment advice or production software. Simulated fills do not establish achievable market performance. The source system's audit was incomplete: ten controlled integration groups completed with exit code zero; the broader native campaign attempted 39 of 45 planned modules and recorded 294 passed, 16 failed and one skipped test call. Those are historical source-system results, not this excerpt's test count. The local audit chain is not independently authenticated and the simulator is not a guarantee of transaction durability, exchange realism or risk control. No returns, live readiness, or autonomous learning capability are claimed.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the offline module boundaries and technical limitations, and [PROVENANCE.md](PROVENANCE.md) for source lineage, export changes and publication limitations.
