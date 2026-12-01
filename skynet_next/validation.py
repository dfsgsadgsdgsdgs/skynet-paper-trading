from __future__ import annotations

import itertools
import math
import random
import statistics
from dataclasses import asdict, dataclass, field
from typing import Iterator, Sequence


@dataclass(slots=True)
class PerformanceMetrics:
    observations: int
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    hit_rate: float
    profit_factor: float
    skewness: float
    excess_kurtosis: float
    expected_shortfall_95: float = 0.0
    omega_ratio: float = 0.0


@dataclass(slots=True, frozen=True)
class TemporalSplit:
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]
    purged: tuple[int, ...]
    embargoed: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class CPCVSplit:
    train: tuple[int, ...]
    test: tuple[int, ...]
    purged: tuple[int, ...]
    embargoed: tuple[int, ...]
    test_groups: tuple[int, ...]


@dataclass(slots=True)
class ValidationReport:
    metrics: PerformanceMetrics
    benchmark: PerformanceMetrics
    probabilistic_sharpe: float
    deflated_sharpe: float
    pbo: float
    minimum_track_record: int
    sharpe_ci_low: float
    sharpe_ci_high: float
    gates: dict[str, bool]
    verdict: str
    alpha_ci_low: float = 0.0
    alpha_ci_high: float = 0.0
    benchmark_superiority_probability: float = 0.0
    reality_check_pvalue: float = 1.0
    effective_trials: int = 1
    protocol_findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _moments(values: Sequence[float]) -> tuple[float, float]:
    if len(values) < 3:
        return 0.0, 0.0
    mean = statistics.fmean(values)
    m2 = statistics.fmean((x - mean) ** 2 for x in values)
    if m2 <= 1e-18:
        return 0.0, 0.0
    m3 = statistics.fmean((x - mean) ** 3 for x in values)
    m4 = statistics.fmean((x - mean) ** 4 for x in values)
    return m3 / (m2 ** 1.5), m4 / (m2 ** 2) - 3.0


def performance_metrics(returns: Sequence[float], periods_per_year: int = 252) -> PerformanceMetrics:
    values = [float(x) for x in returns]
    if any(not math.isfinite(x) or x < -1.0 for x in values):
        raise ValueError("invalid simple return; cannot compute trustworthy performance metrics")
    if not values:
        return PerformanceMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    equity = peak = 1.0
    max_dd = wins = losses = 0.0
    downside_values: list[float] = []
    for r in values:
        equity *= 1.0 + r
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / max(peak, 1e-12))
        if r > 0:
            wins += r
        elif r < 0:
            losses += -r
            downside_values.append(r)
    mean = statistics.fmean(values)
    vol = statistics.stdev(values) if len(values) > 1 else 0.0
    downside_dev = math.sqrt(statistics.fmean(x * x for x in downside_values)) if downside_values else 0.0
    ann_vol = vol * math.sqrt(periods_per_year)
    sharpe = mean / vol * math.sqrt(periods_per_year) if vol > 0 else 0.0
    sortino = mean / downside_dev * math.sqrt(periods_per_year) if downside_dev > 0 else 0.0
    ann_return = equity ** (periods_per_year / len(values)) - 1.0 if equity > 0 else -1.0
    calmar = ann_return / max_dd if max_dd > 0 else (float("inf") if ann_return > 0 else 0.0)
    skew, kurt = _moments(values)
    ordered = sorted(values)
    tail_n = max(1, math.ceil(0.05 * len(ordered)))
    expected_shortfall = statistics.fmean(ordered[:tail_n])
    threshold = 0.0
    gains = sum(max(0.0, value - threshold) for value in values)
    shortfalls = sum(max(0.0, threshold - value) for value in values)
    omega = gains / shortfalls if shortfalls > 0 else (float("inf") if gains else 0.0)
    return PerformanceMetrics(
        len(values), equity - 1.0, ann_return, ann_vol, sharpe, sortino, calmar, max_dd,
        sum(1 for x in values if x > 0) / len(values),
        wins / losses if losses > 0 else (float("inf") if wins else 0.0), skew, kurt,
        expected_shortfall, omega,
    )


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    benchmark_sharpe: float,
    observations: int,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> float:
    if observations <= 1:
        return 0.0
    variance = 1.0 - skewness * observed_sharpe + ((excess_kurtosis + 2.0) / 4.0) * observed_sharpe**2
    denominator = math.sqrt(max(1e-12, variance / (observations - 1)))
    return normal_cdf((observed_sharpe - benchmark_sharpe) / denominator)


def expected_maximum_sharpe(trials: int, sharpe_std: float = 1.0) -> float:
    trials = max(1, trials)
    if trials == 1:
        return 0.0
    gamma = 0.5772156649015329
    dist = statistics.NormalDist()
    z1 = dist.inv_cdf(1.0 - 1.0 / trials)
    z2 = dist.inv_cdf(1.0 - 1.0 / (trials * math.e))
    return sharpe_std * ((1.0 - gamma) * z1 + gamma * z2)


def deflated_sharpe_ratio(
    observed_sharpe: float,
    observations: int,
    tried_strategies: int,
    sharpe_std: float = 1.0,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> float:
    return probabilistic_sharpe_ratio(
        observed_sharpe,
        expected_maximum_sharpe(tried_strategies, sharpe_std),
        observations,
        skewness,
        excess_kurtosis,
    )


def minimum_track_record_length(
    observed_sharpe: float,
    target_probability: float = 0.95,
    benchmark_sharpe: float = 0.0,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> int:
    if observed_sharpe <= benchmark_sharpe:
        return 2**31 - 1
    z = statistics.NormalDist().inv_cdf(target_probability)
    variance = max(1e-12, 1.0 - skewness * observed_sharpe + ((excess_kurtosis + 2.0) / 4.0) * observed_sharpe**2)
    return max(2, math.ceil(1.0 + variance * (z / (observed_sharpe - benchmark_sharpe)) ** 2))


def purged_walk_forward_splits(
    observations: int,
    *,
    train_size: int,
    validation_size: int,
    test_size: int,
    step_size: int | None = None,
    purge: int = 0,
    embargo: int = 0,
) -> Iterator[TemporalSplit]:
    if min(observations, train_size, validation_size, test_size) <= 0:
        raise ValueError("split sizes and observations must be positive")
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be non-negative")
    step = step_size or test_size
    origin = train_size
    while origin + validation_size + test_size <= observations:
        validation_start = origin
        validation_end = validation_start + validation_size
        test_start = validation_end
        test_end = test_start + test_size
        excluded = set(range(max(0, validation_start - purge), min(observations, test_end + embargo)))
        train_start = max(0, origin - train_size)
        train = tuple(i for i in range(train_start, validation_start) if i not in excluded)
        validation = tuple(range(validation_start, validation_end))
        test = tuple(range(test_start, test_end))
        purged = tuple(range(max(train_start, validation_start - purge), validation_start))
        embargoed = tuple(range(test_end, min(observations, test_end + embargo)))
        if train:
            yield TemporalSplit(train, validation, test, purged, embargoed)
        origin += step


def combinatorial_purged_cv_splits(
    observations: int,
    *,
    groups: int = 8,
    test_groups: int = 2,
    purge: int = 0,
    embargo: int = 0,
) -> Iterator[CPCVSplit]:
    """Combinatorial purged cross-validation over contiguous chronological groups."""
    if observations < groups or groups < 4 or not 1 <= test_groups < groups:
        raise ValueError("invalid CPCV dimensions")
    boundaries = [round(i * observations / groups) for i in range(groups + 1)]
    blocks = [tuple(range(boundaries[i], boundaries[i + 1])) for i in range(groups)]
    all_indices = set(range(observations))
    for chosen in itertools.combinations(range(groups), test_groups):
        test = set(i for group in chosen for i in blocks[group])
        purged: set[int] = set()
        embargoed: set[int] = set()
        for group in chosen:
            start, end = boundaries[group], boundaries[group + 1]
            purged.update(range(max(0, start - purge), start))
            embargoed.update(range(end, min(observations, end + embargo)))
        train = tuple(sorted(all_indices - test - purged - embargoed))
        if train:
            yield CPCVSplit(train, tuple(sorted(test)), tuple(sorted(purged)), tuple(sorted(embargoed)), chosen)


def cscv_pbo(strategy_returns: Sequence[Sequence[float]], slices: int = 8) -> float:
    if not strategy_returns or len(strategy_returns) < 2:
        return 1.0
    n = min(len(row) for row in strategy_returns)
    if n < slices or slices < 4 or slices % 2:
        return 1.0
    block = n // slices
    indices = [list(range(i * block, (i + 1) * block if i < slices - 1 else n)) for i in range(slices)]
    logits: list[float] = []
    for chosen in itertools.combinations(range(slices), slices // 2):
        chosen_set = set(chosen)
        ins = [j for i in chosen for j in indices[i]]
        oos = [j for i in range(slices) if i not in chosen_set for j in indices[i]]
        in_scores = [performance_metrics([row[j] for j in ins]).sharpe for row in strategy_returns]
        winner = max(range(len(in_scores)), key=in_scores.__getitem__)
        oos_scores = [performance_metrics([row[j] for j in oos]).sharpe for row in strategy_returns]
        rank = sorted(range(len(oos_scores)), key=lambda k: oos_scores[k]).index(winner) + 1
        omega = rank / (len(oos_scores) + 1.0)
        logits.append(math.log(omega / max(1e-12, 1.0 - omega)))
    return sum(1 for value in logits if value <= 0.0) / max(1, len(logits))


def _stationary_indices(n: int, rng: random.Random, mean_block: int) -> list[int]:
    p = 1.0 / max(1, mean_block)
    indices: list[int] = []
    index = rng.randrange(n)
    while len(indices) < n:
        indices.append(index)
        index = rng.randrange(n) if rng.random() < p else (index + 1) % n
    return indices


def stationary_block_bootstrap_sharpe(
    returns: Sequence[float], *, samples: int = 1000, mean_block: int = 10, seed: int = 17,
) -> tuple[float, float]:
    values = [float(x) for x in returns]
    if len(values) < 3:
        return 0.0, 0.0
    rng = random.Random(seed)
    sharpes: list[float] = []
    for _ in range(max(100, samples)):
        idx = _stationary_indices(len(values), rng, mean_block)
        sharpes.append(performance_metrics([values[i] for i in idx]).sharpe)
    sharpes.sort()
    return sharpes[int(0.025 * (len(sharpes) - 1))], sharpes[int(0.975 * (len(sharpes) - 1))]


def stationary_bootstrap_alpha(
    returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    samples: int = 2000,
    mean_block: int = 10,
    seed: int = 19,
) -> tuple[float, float, float]:
    n = min(len(returns), len(benchmark_returns))
    if n < 3:
        return 0.0, 0.0, 0.0
    differential = [float(returns[i]) - float(benchmark_returns[i]) for i in range(n)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(max(200, samples)):
        idx = _stationary_indices(n, rng, mean_block)
        means.append(statistics.fmean(differential[i] for i in idx))
    means.sort()
    low = means[int(0.025 * (len(means) - 1))]
    high = means[int(0.975 * (len(means) - 1))]
    superiority = sum(value > 0 for value in means) / len(means)
    return low, high, superiority


def reality_check_pvalue(
    strategy_returns: Sequence[Sequence[float]],
    benchmark_returns: Sequence[float],
    *,
    samples: int = 1000,
    mean_block: int = 10,
    seed: int = 23,
) -> float:
    """Stationary-bootstrap White-style reality check for the best tested strategy."""
    if not strategy_returns:
        return 1.0
    n = min(len(benchmark_returns), *(len(row) for row in strategy_returns))
    if n < 20:
        return 1.0
    diffs = [[float(row[i]) - float(benchmark_returns[i]) for i in range(n)] for row in strategy_returns]
    observed = max(statistics.fmean(row) for row in diffs)
    centered = [[value - statistics.fmean(row) for value in row] for row in diffs]
    rng = random.Random(seed)
    maxima: list[float] = []
    for _ in range(max(200, samples)):
        idx = _stationary_indices(n, rng, mean_block)
        maxima.append(max(statistics.fmean(row[i] for i in idx) for row in centered))
    return (1.0 + sum(value >= observed for value in maxima)) / (len(maxima) + 1.0)


def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> list[bool]:
    indexed = sorted(enumerate(max(0.0, min(1.0, float(p))) for p in pvalues), key=lambda x: x[1])
    cutoff_rank = 0
    m = len(indexed)
    for rank, (_, pvalue) in enumerate(indexed, start=1):
        if pvalue <= alpha * rank / max(1, m):
            cutoff_rank = rank
    rejected = [False] * m
    for rank, (original, _) in enumerate(indexed, start=1):
        if rank <= cutoff_rank:
            rejected[original] = True
    return rejected


def protocol_audit(
    *,
    costs_included: bool,
    point_in_time_safe: bool,
    survivorship_safe: bool,
    corporate_actions_adjusted: bool,
    execution_modelled: bool,
    experiment_registered: bool,
) -> list[str]:
    checks = {
        "TRANSACTION_COSTS_MISSING": costs_included,
        "POINT_IN_TIME_SAFETY_MISSING": point_in_time_safe,
        "SURVIVORSHIP_CONTROL_MISSING": survivorship_safe,
        "CORPORATE_ACTIONS_MISSING": corporate_actions_adjusted,
        "EXECUTION_MODEL_MISSING": execution_modelled,
        "EXPERIMENT_NOT_REGISTERED": experiment_registered,
    }
    return [finding for finding, passed in checks.items() if not passed]


def rigorous_validation_report(
    returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    tried_strategies: int,
    alternatives: Sequence[Sequence[float]] | None = None,
    costs_included: bool = True,
    min_observations: int = 252,
    max_drawdown: float = 0.20,
    point_in_time_safe: bool = False,
    survivorship_safe: bool = False,
    corporate_actions_adjusted: bool = False,
    execution_modelled: bool = False,
    experiment_registered: bool = False,
) -> ValidationReport:
    metrics = performance_metrics(returns)
    benchmark = performance_metrics(benchmark_returns)
    effective_trials = max(1, tried_strategies, len(alternatives or []))
    psr = probabilistic_sharpe_ratio(
        metrics.sharpe, benchmark.sharpe, metrics.observations, metrics.skewness, metrics.excess_kurtosis
    )
    dsr = deflated_sharpe_ratio(
        metrics.sharpe, metrics.observations, effective_trials,
        skewness=metrics.skewness, excess_kurtosis=metrics.excess_kurtosis,
    )
    pbo = cscv_pbo(alternatives, 8) if alternatives else 1.0
    mtrl = minimum_track_record_length(
        metrics.sharpe, 0.95, benchmark.sharpe, metrics.skewness, metrics.excess_kurtosis
    )
    ci_low, ci_high = stationary_block_bootstrap_sharpe(returns)
    alpha_low, alpha_high, superiority = stationary_bootstrap_alpha(returns, benchmark_returns)
    reality_p = reality_check_pvalue(alternatives or [returns], benchmark_returns)
    findings = protocol_audit(
        costs_included=costs_included,
        point_in_time_safe=point_in_time_safe,
        survivorship_safe=survivorship_safe,
        corporate_actions_adjusted=corporate_actions_adjusted,
        execution_modelled=execution_modelled,
        experiment_registered=experiment_registered,
    )
    gates = {
        "costs_included": costs_included,
        "point_in_time_safe": point_in_time_safe,
        "survivorship_safe": survivorship_safe,
        "corporate_actions_adjusted": corporate_actions_adjusted,
        "execution_modelled": execution_modelled,
        "experiment_registered": experiment_registered,
        "minimum_observations": metrics.observations >= min_observations,
        "minimum_track_record": metrics.observations >= mtrl,
        "beats_benchmark": metrics.sharpe > benchmark.sharpe,
        "positive_bootstrap_sharpe_lower_bound": ci_low > 0.0,
        "positive_alpha_lower_bound": alpha_low > 0.0,
        "benchmark_superiority_95": superiority >= 0.95,
        "psr_95": psr >= 0.95,
        "dsr_95": dsr >= 0.95,
        "pbo_20": pbo <= 0.20,
        "reality_check_05": reality_p <= 0.05,
        "drawdown": metrics.max_drawdown <= max_drawdown,
    }
    return ValidationReport(
        metrics=metrics,
        benchmark=benchmark,
        probabilistic_sharpe=psr,
        deflated_sharpe=dsr,
        pbo=pbo,
        minimum_track_record=mtrl,
        sharpe_ci_low=ci_low,
        sharpe_ci_high=ci_high,
        gates=gates,
        verdict="PASS_REPLAY_GATE" if all(gates.values()) else "REJECT",
        alpha_ci_low=alpha_low,
        alpha_ci_high=alpha_high,
        benchmark_superiority_probability=superiority,
        reality_check_pvalue=reality_p,
        effective_trials=effective_trials,
        protocol_findings=findings,
    )
