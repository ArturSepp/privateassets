"""Immutable decision records. The ordinary panel fit remains retrospective."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any

import numpy as np
import pandas as pd

from privateassets.matf._betas import DEFAULT_SPAN
from privateassets.matf._estimator import _deflator_panel, _pricing_path, estimate_matf_alpha
from privateassets.matf._valuation import as_of_ledger, valuation_range


def _records(frame: pd.DataFrame) -> list[dict]:
    """serialise dates explicitly and keep full precision on finite numerical values."""
    return frame.astype(object).where(frame.notna(), None).to_dict('records')


def _series(series: pd.Series) -> dict:
    return {pd.Timestamp(k).isoformat(): (float(v) if np.isfinite(v) else None) for k, v in series.items()}


def _restore(values: dict) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.to_datetime(list(values)), dtype=float)


def _pack(data: Any) -> str:
    def scalar(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        return value.isoformat()

    return json.dumps(data, default=scalar, allow_nan=False, separators=(',', ':'))


@dataclass(frozen=True)
class FrozenReview:
    """immutable JSON snapshot of a single investment review, including its selected ledger.

    Attributes:
        record: JSON payload. Keep this private when the inputs are private.
    """

    record: str

    @property
    def inputs(self) -> dict:
        """decoded copy of the frozen inputs, selection, model and decision."""
        return json.loads(self.record)

    @property
    def effective_from(self) -> pd.Timestamp:
        """first calendar day eligible for implementation, after the decision."""
        return pd.Timestamp(self.inputs['cutoff']).normalize() + pd.Timedelta(days=1)

    @property
    def identifier(self) -> str:
        """content fingerprint, independent of any future records."""
        return sha256(self.record.encode()).hexdigest()

    def _frames(self, data: dict) -> tuple:
        cf, marks = pd.DataFrame(data['cash']), pd.DataFrame(data['marks'])
        for frame in (cf, marks):
            for col in ('date', 'received_at', 'revised_at'):
                frame[col] = pd.to_datetime(frame[col], format='mixed')
        levels = pd.DataFrame({key: _restore(path) for key, path in data['factor_levels'].items()})
        return cf, marks, levels, _restore(data['rf_rate'])

    def valuation_range(self, fund: str, **terms: Any) -> pd.DataFrame:
        """evaluate a named fund with the original dated paths and fixed exposures."""
        data = self.inputs
        cash, marks, levels, rates = self._frames(data)
        cash = cash.loc[cash.fund == fund].sort_values('date', kind='stable')
        marks = marks.loc[marks.fund == fund]
        if cash.empty or marks.empty:
            raise ValueError(f"no available ledger and mark for {fund!r}")
        end = pd.Timestamp(data['valuation_date'])
        beta = pd.Series(data['beta'])
        grid = _deflator_panel(levels, rates, list(beta.index), data['max_close_age_days'])
        path = {pd.Timestamp(k): np.asarray(v) for k, v in data['matrices'].items()}
        dates = [*cash.date, end]
        values, reason, date, factor = _pricing_path(dates, *grid, beta, path)
        if reason != 'priced':
            raise ValueError(f"review unavailable for {fund!r}: {reason} at {date} {factor or ''}")
        growth = pd.Series(values, index=dates)
        table = valuation_range(cash, marks, cutoff=pd.Timestamp(data['cutoff']), valuation_date=end,
                                benchmark=_restore(data['benchmark']),
                                matf_levels=growth[~growth.index.duplicated()], **terms)
        table['review_id'] = self.identifier
        table['effective_from'] = self.effective_from
        decision = _pack(_records(table.reset_index()))
        table['decision_id'] = sha256(decision.encode()).hexdigest()
        table.attrs['decision_record'] = decision
        return table

    def refit_sensitivity(self, fund: str, *, low: float, base: float, high: float) -> pd.DataFrame:
        """refit exposures and smoothing separately under each hypothetical closing mark."""
        data = self.inputs
        cash, marks, levels, rates = self._frames(data)
        closing = pd.Timestamp(data['valuation_date'])
        if not np.isfinite([low, base, high]).all() or not 0 <= low <= base <= high:
            raise ValueError("expected an ordered nonnegative range")
        history = marks.loc[marks.fund == fund]
        if 'kind' in cash and cash.loc[cash.fund == fund, 'kind'].eq('terminal_receipt').any():
            raise ValueError("a settled interest cannot be repriced as a residual")
        if history.empty or not closing.is_quarter_end:
            raise ValueError("a known fund and a quarterly valuation date are required for a refit")
        path = {pd.Timestamp(k): pd.DataFrame(v, index=levels.columns, columns=levels.columns)
                for k, v in data['matrices'].items()}
        rows = []
        for case, nav in (('low', low), ('base', base), ('high', high)):
            hypothetical = history.iloc[-1:].assign(date=closing, nav=nav)
            retained = marks.loc[~((marks.fund == fund) & (marks.date == closing))]
            fit = estimate_matf_alpha(cash, pd.concat([retained, hypothetical], ignore_index=True),
                                      levels, rates, sigma_by_period=path, seed=data['seed'],
                                      fit_kwargs={'span': data['fit_span']},
                                      max_close_age_days=data['max_close_age_days'])
            alpha = fit.vintage_alpha.set_index('fund').at[fund, 'matf_alpha']
            rows.append(dict(case=case, refit_alpha=alpha, theta=fit.theta,
                             **{f'beta_{key}': value for key, value in fit.betas.beta.items()}))
        return pd.DataFrame(rows).set_index('case')


def freeze_matf_review(cf: pd.DataFrame, navs: pd.DataFrame, factor_levels: pd.DataFrame,
                       rf_rate: pd.Series, *, cutoff: pd.Timestamp, valuation_date: pd.Timestamp,
                       benchmark: pd.Series, benchmark_id: str, premia: pd.Series,
                       premia_as_of: pd.Timestamp, admission: float, beta: pd.Series | None = None,
                       beta_as_of: pd.Timestamp | None = None, beta_source: str | None = None,
                       sigma_by_period: dict[pd.Timestamp, pd.DataFrame] | None = None,
                       seed: int = 1, fit_span: int | None = DEFAULT_SPAN, covar_span_months: int = 60,
                       max_close_age_days: int = 4) -> FrozenReview:
    """fit and freeze a decision using only data available by its cutoff.

    Args:
        cf: dated investor ledger, with event identifiers for corrections.
        navs: NAV observations with received_at, rights, currency and fee_basis.
        factor_levels: excess index levels, observed on their index dates.
        rf_rate: simple quarterly yields, observed on their index dates.
        cutoff: inclusive information timestamp.
        valuation_date: economic endpoint, at or before cutoff.
        benchmark: total-return levels, observed on their index dates.
        benchmark_id: unambiguous identifier for the selected comparator.
        premia: annual factor premia in decimal units indexed by factor name.
        premia_as_of: date the premia were available.
        admission: fraction of the measured annual alpha admitted into assumptions.
        beta: optional supplied exposures.
        beta_as_of: estimation date of supplied exposures.
        beta_source: source of supplied exposures.
        sigma_by_period: optional dated quarterly FactorLasso matrices.
        seed: estimator seed.
        fit_span: factor-loading loss span, None for equal weighting.
        covar_span_months: span for automatic FactorLasso estimates.
        max_close_age_days: acceptable stale-close age in calendar days.

    Returns:
        A reproducible record. Market series must be as originally available.
        A later restatement needs its own data vintage or an upstream release filter.
    """
    cutoff, end = pd.Timestamp(cutoff), pd.Timestamp(valuation_date)
    cash, marks = as_of_ledger(cf, navs, cutoff=cutoff, valuation_date=end)
    if not {'rights', 'currency', 'fee_basis'} <= set(marks):
        raise ValueError("specify rights, currency and fee_basis on every NAV")
    if not 0 <= admission <= 1 or not benchmark_id.strip():
        raise ValueError("provide a benchmark_id and admission in [0, 1]")
    if beta is not None and (not beta_source or beta_as_of is None):
        raise ValueError("supply beta_source and beta_as_of for external exposures")
    source = beta_source if beta is not None else 'fitted'
    fit_date = pd.Timestamp(beta_as_of) if beta is not None else end
    for date in (fit_date, pd.Timestamp(premia_as_of)):
        if pd.isna(date) or date > cutoff:
            raise ValueError("exposures and premia must be known by cutoff")
    levels = factor_levels.loc[factor_levels.index <= end]
    if beta is not None:
        if not beta.index.isin(levels.columns).all():
            raise ValueError("beta names factors absent from the review")
        levels = levels.loc[:, beta.index]
    rates = rf_rate.loc[rf_rate.index <= end]
    index = benchmark.loc[benchmark.index <= end]
    if (index.empty or not index.index.is_unique or not isinstance(index.index, pd.DatetimeIndex)
            or not index.index.is_monotonic_increasing or index.index.hasnans):
        raise ValueError("a dated, unique benchmark is required")
    if (not levels.columns.is_unique or not premia.index.is_unique or set(levels) != set(premia.index)
            or not np.isfinite(premia).all()):
        raise ValueError("premia must be finite and aligned with selected factors")
    path = None if sigma_by_period is None else {
        k: v for k, v in sigma_by_period.items() if pd.Timestamp(k) <= end}
    fit = estimate_matf_alpha(cash, marks, levels, rates, beta=beta, sigma_by_period=path,
                              seed=seed, fit_kwargs={'span': fit_span}, covar_span_months=covar_span_months,
                              max_close_age_days=max_close_age_days)
    matrices = {k.isoformat(): v.tolist() for k, v in sorted(fit.sigma_by_period.items()) if k <= end}
    raw = fit.cap_weighted_alpha if np.isfinite(fit.cap_weighted_alpha) else None
    prov = fit.provenance
    receipt = prov['covariance_receipt']
    covariance_id = sha256(_pack(receipt).encode()).hexdigest()
    return FrozenReview(_pack(dict(
        cutoff=cutoff, valuation_date=end, cash=_records(cash), marks=_records(marks),
        benchmark_id=benchmark_id, benchmark=_series(index), premia=premia.loc[levels.columns].to_dict(),
        premia_as_of=pd.Timestamp(premia_as_of), beta=prov['beta'], beta_source=source, beta_as_of=fit_date,
        factor_levels={key: _series(levels[key]) for key in levels}, rf_rate=_series(rates),
        theta=fit.theta if np.isfinite(fit.theta) else None, fit_span=fit_span, seed=seed,
        n_periods=prov['n_periods'], dpi_threshold=prov['dpi_threshold'], factor_order=prov['factor_order'],
        covariance_units=prov['covariance_units'], qis_version=prov['qis_version'],
        privateassets_version=prov['privateassets_version'],
        covar_span_months=covar_span_months, covariance_id=covariance_id, matrices=matrices,
        covariance_receipt=receipt,
        covariance_source=prov['covariance_source'], factorlasso_version=prov['factorlasso_version'],
        max_close_age_days=max_close_age_days, raw_alpha=raw, admission=admission,
        admitted_alpha=admission * raw if raw is not None else None,
        vintage_alpha=_records(fit.vintage_alpha), coverage=prov['coverage'])))
