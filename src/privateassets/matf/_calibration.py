"""Quarterly calibration of reported returns and conditional, time-weighted alphas."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

# packages
import numpy as np
import pandas as pd

# qis / project
from ._betas import DEFAULT_WARMUP_PERIOD, PriorDiagnostics
from ._cohorts import CohortCashFlows, cohorts_to_cash_flows
from ._deflator import DEFAULT_COVAR_SPAN_MONTHS
from ._estimator import _close_levels, _deflator_panel, _pricing_path, estimate_matf_alpha
from ._factorlasso import provider, request_path, supplied_path
from ._ledger import validated_ledger
from ._returns import nav_implied_returns, pool_vintage_returns

Ledger = tuple[pd.DataFrame, pd.DataFrame]
Source = Mapping[tuple[str, int], CohortCashFlows] | Ledger
Sigma = Mapping[pd.Timestamp, pd.DataFrame]
_Rows = tuple[list[dict], dict, list[dict]]


class _UnidentifiedLag(ValueError):
    """The provider cannot identify the slopes on this sample."""


class LassoModel(Protocol):
    """Caller-supplied optional provider model. Each review fits its own copy."""

    coef_: pd.DataFrame
    alpha_const_: pd.Series
    prior_bound_diagnostics_: pd.DataFrame | None

    def copy(self) -> LassoModel: ...

    def fit(self, x: pd.DataFrame, y: pd.DataFrame, *, span: int, verbose: bool) -> LassoModel: ...


@dataclass(frozen=True)
class LagSumLoading:
    """Sum and Bartlett SE of slopes ordered from contemporaneous to oldest lag.

    Residuals are quarterly simple returns. Effective observations measure weight
    concentration, before any adjustment for serial dependence.
    """

    loading: float
    se: float
    slopes: pd.Series
    intercept: float
    residuals: pd.Series
    observations: int
    n_eff: float


@dataclass(frozen=True)
class ResidualAlpha:
    """Annual simple alpha, conditional annual log SE and annual log volatility."""

    alpha_tw: float
    alpha_tw_se: float
    residual_vol: float


@dataclass(frozen=True)
class CalibrationTables:
    """Long-form loadings, annual residual statistics, prior bounds and quarterly covariance."""

    betas: pd.DataFrame
    alphas: pd.DataFrame
    priors: pd.DataFrame
    sigma_quarterly: pd.DataFrame


def _quarters(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if (not isinstance(index, pd.DatetimeIndex) or index.empty or not index.is_unique
            or not index.is_monotonic_increasing or index.tz is not None
            or not index.is_quarter_end.all() or not index.equals(index.normalize())):
        raise ValueError("expected unique ascending unzoned calendar quarter ends")
    return pd.date_range(index[0], index[-1], freq='QE')


def _aligned(returns: pd.Series, weights: pd.Series | None) -> tuple[pd.Series, pd.Series]:
    grid = _quarters(returns.index)
    y = returns.reindex(grid).astype(float)
    if np.isinf(y).any():
        raise ValueError("infinite return")
    w = pd.Series(1., index=grid) if weights is None else weights.reindex(grid)
    w = w.where(y.notna(), 0.).astype(float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("each observation needs a finite nonnegative weight")
    return y, w


def lag_sum_loading(returns: pd.Series, factor: pd.Series, *,
                    lags: int = 6,  # past quarters
                    weights: pd.Series | None = None,  # loss weights by quarter
                    hac_lags: int = 4,  # Bartlett bandwidth
                    ) -> LagSumLoading:
    """regress reported returns on a factor and its calendar lags with an intercept.

    Args:
        returns: quarterly simple total returns, indexed by quarter end.
        factor: quarterly log excess returns including the required prehistory.
        lags: number of past quarters in addition to the current quarter.
        weights: nonnegative loss weights by date. None gives equal weights.
        hac_lags: Bartlett bandwidth in calendar quarters.

    Returns:
        Sum of slopes with the full covariance contrast and finite-sample correction.
        Missing responses retain their positions in the HAC calendar.

    Raises:
        ValueError: missing factor history, invalid input or unidentified regression.
    """
    if not isinstance(lags, int) or lags < 0:
        raise ValueError("lags must be a nonnegative integer")
    y, w = _aligned(returns, weights)
    f = factor.reindex(_quarters(factor.index))
    x = pd.concat([f.shift(i) for i in range(lags + 1)], axis=1, ignore_index=True).reindex(y.index)
    if not np.isfinite(x.loc[w > 0]).all().all():
        raise ValueError("missing factor history for a required calendar lag")
    fit = provider().compute_wls_hac_statistics(x, y, weights=w, hac_lags=hac_lags, return_covariance=True)
    if fit.status != 'ok':
        raise _UnidentifiedLag(fit.status)
    slopes = pd.Series(fit.coefficients[1:], index=x.columns, name='slope')
    intercept = float(fit.coefficients[0])
    residuals = y - intercept - x @ slopes
    variance = fit.covariance[1:, 1:].sum()
    return LagSumLoading(float(slopes.sum()), float(np.sqrt(max(variance, 0.))), slopes, intercept,
                         residuals, fit.observations, fit.effective_n)


def residual_alpha(returns: pd.Series, beta: pd.Series, levels: pd.DataFrame, rf_rate: pd.Series, *,
                   sigma_by_period: Sigma,  # quarterly covariance
                   weights: pd.Series | None = None,  # observation weights
                   hac_lags: int = 4,  # Bartlett bandwidth
                   ) -> ResidualAlpha:
    """compound the weighted mean log return relative to a dated factor deflator.

    Args:
        returns: reported quarterly simple total returns on quarter ends.
        beta: fixed loading vector indexed by factor name.
        levels: daily excess factor index levels including the prior quarter close.
        rf_rate: quarterly simple cash returns.
        sigma_by_period: labelled quarterly covariance matrices available at each close.
        weights: quarter-end weights, equal when omitted.
        hac_lags: Bartlett bandwidth in calendar quarters.

    Returns:
        Annual statistics conditional on beta. The origin is the close preceding
        the first return. Volatility uses the variance denominator W - Q / W,
        where W sums weights and Q sums squared weights.

    Raises:
        ValueError: invalid support, missing benchmark coverage or unidentified mean.
    """
    y, w = _aligned(returns, weights)
    if (y <= -1).any() or not beta.index.is_unique or not np.isfinite(beta).all():
        raise ValueError("expected simple returns above -1 and unique finite loadings")
    dates = [y.index[0] - pd.offsets.QuarterEnd(), *y.index]
    panel = _deflator_panel(levels, rf_rate, list(beta.index))
    matrices = supplied_path(dict(sigma_by_period), beta.index)
    path, status, date, _ = _pricing_path(dates, *panel, beta, matrices)
    if path is None or not np.isfinite(path).all() or (path <= 0).any():
        raise ValueError(f"unavailable deflator: {status} at {date}")
    logs = np.log1p(y) - np.diff(np.log(path))
    fit = provider().compute_wls_hac_statistics(np.empty((len(y), 0)), logs, weights=w, hac_lags=hac_lags)
    if fit.status != 'ok':
        raise ValueError(fit.status)
    valid = w > 0
    # The intercept-only provider fit supplies both the mean and W²/Q.
    squared_errors = (logs[valid] - fit.coefficients[0])**2
    variance = np.average(squared_errors, weights=w[valid]) / (1 - 1 / fit.effective_n)
    return ResidualAlpha(float(np.expm1(4 * fit.coefficients[0])), float(4 * fit.standard_error[0]),
                         float(2 * np.sqrt(variance)))


def calibration_sample(source: Source, data_date: pd.Timestamp, *,
                       first_vintage: int,  # inclusive year
                       max_quarters: int,  # per-fund window
                       ) -> Ledger:
    """cut cohorts or a tidy ledger to a common data date and a per-fund return window.

    Args:
        source: cohort mapping or cash-flow and NAV frames. Ledger vintage comes
            from the cash-flow vintage column or the year of the first call.
        data_date: inclusive economic cutoff. No release timestamp is required.
        first_vintage: earliest admitted vintage year.
        max_quarters: calendar quarters from the first usable return, including it.

    Returns:
        Cash flows and NAVs including the opening mark. Funds with a first call
        but no usable return yet remain in the sample.

    Raises:
        ValueError: invalid cutoff, ledger or window length.
    """
    date = pd.Timestamp(data_date)
    _quarters(pd.DatetimeIndex([date]))
    if not isinstance(max_quarters, int) or max_quarters < 1:
        raise ValueError("max_quarters must be a positive integer")
    if isinstance(source, Mapping):
        cf, navs = cohorts_to_cash_flows(dict(source))
        cf['vintage'] = cf.vintage_label.map({c.label: c.vintage for c in source.values()})
    else:
        cf, navs = source
    cf, navs = validated_ledger(*(f.loc[pd.to_datetime(f.date) <= date] for f in (cf, navs)))
    calls = cf.loc[cf.amount < 0].groupby('vintage_label')
    years = calls.date.min().dt.year
    if 'vintage' in cf:
        if (calls.vintage.nunique(dropna=False) != 1).any() or calls.vintage.first().isna().any():
            raise ValueError("one vintage year is required per fund")
        years = calls.vintage.first().astype(int)
    labels = years.index[years >= first_vintage]
    cf, navs = (f.loc[f.vintage_label.isin(labels)].copy() for f in (cf, navs))
    if not cf.empty and not navs.empty:
        panel, _ = nav_implied_returns(cf, navs, require_regular=False)
        ends = {label: series.first_valid_index() + pd.offsets.QuarterEnd(max_quarters - 1)
                for label, series in panel.items() if series.notna().any()}
        cf, navs = (f.loc[f.date <= f.vintage_label.map(ends).fillna(date)] for f in (cf, navs))
    return cf.reset_index(drop=True), navs.reset_index(drop=True)


def _weights(index: pd.DatetimeIndex, date: pd.Timestamp, span: int | None) -> pd.Series:
    ages = date.to_period('Q').ordinal - index.to_period('Q').asi8
    if (ages < 0).any():
        raise ValueError("observation beyond the calibration cutoff")
    return pd.Series(1. if span is None else ((span - 1.) / (span + 1.)) ** ages, index=index)


def _joint_fit(levels: pd.DataFrame, responses: pd.DataFrame, model: LassoModel,
               span: int) -> tuple[LassoModel, pd.DataFrame]:
    """Difference prices on the response calendar. Its first row has no preceding close."""
    if not _quarters(responses.index).equals(responses.index):
        raise ValueError("joint responses require a complete quarterly calendar")
    prices = _close_levels(levels, 'QE', 4).reindex(responses.index)
    factors = np.log(prices).diff()
    if not np.isfinite(factors.iloc[1:]).all().all():
        raise ValueError("incomplete joint factor closes")
    fitted = model.copy()
    fitted.fit(x=factors, y=responses, span=span, verbose=False)
    return fitted, factors


def _capitalization(cf: pd.DataFrame) -> float:
    if 'capitalization' not in cf:
        return np.nan
    peaks = cf.groupby('vintage_label').capitalization
    if (peaks.nunique() > 1).any():
        raise ValueError("inconsistent capitalization for one fund")
    return peaks.max().sum(min_count=1)


def _statistics(key: dict, pooled: pd.Series, support: pd.DatetimeIndex, cap: float, beta: pd.Series,
                intercept: float, theta: float, levels: pd.DataFrame, cash: pd.Series, sigma: Sigma,
                span: int | None, *, se: float = np.nan, multiplier: float = np.nan,
                residual: pd.Series | None = None,
                prior: PriorDiagnostics | pd.Series | None = None) -> _Rows:
    """Keep pricing on reported returns and regression diagnostics on the fit's own support."""
    date = key['data_date']
    weights = _weights(support, date, span)
    stats = residual_alpha(pooled, beta, levels, cash, sigma_by_period=sigma,
                           weights=_weights(pooled.index, date, span))
    alpha_fit = np.nan
    if residual is not None:
        mean = np.average(residual.loc[support], weights=weights)
        alpha_fit = np.expm1(4 * mean)
    alpha = dict(**key, alpha_tw=stats.alpha_tw, alpha_tw_se=stats.alpha_tw_se, alpha_fit=alpha_fit,
                 residual_vol=stats.residual_vol, intercept=intercept, theta=theta, quarters=len(support),
                 n_eff=weights.sum()**2 / (weights @ weights), first_quarter=support[0],
                 last_quarter=support[-1], capitalization=cap, status='ok')
    betas = [dict(**key, factor=name, beta=value, se=se, se_to_paper=multiplier)
             for name, value in beta.items()]
    priors = [] if prior is None else [dict(**key, factor=prior.factor, centre=prior.centre,
                                           se_hac=prior.se_hac, floor=prior.floor, imposed=prior.imposed)]
    return betas, alpha, priors


def _missing(key: dict, factors: pd.Index, cap: float, status: str) -> _Rows:
    betas = [dict(**key, factor=f, beta=np.nan, se=np.nan, se_to_paper=np.nan) for f in factors]
    alpha = dict(**key, alpha_tw=np.nan, alpha_tw_se=np.nan, alpha_fit=np.nan, residual_vol=np.nan,
                 intercept=np.nan, theta=np.nan, quarters=0, n_eff=np.nan, first_quarter=pd.NaT,
                 last_quarter=pd.NaT, capitalization=cap, status=status)
    return betas, alpha, []


def _one_date(units: Mapping[str, Source], date: pd.Timestamp, review: pd.Timestamp, levels: pd.DataFrame,
              equity: pd.Series, cash: pd.Series, first_vintage: int, max_quarters: int, span: int,
              options: Mapping[str, dict], joint_units: Sequence[str], joint_model: LassoModel,
              equity_sigma: Sigma, sigma: Sigma) -> Iterator[_Rows]:
    price = equity.to_frame()
    factor = np.log(_close_levels(price, 'QE', 4).iloc[:, 0]).diff()
    x = np.log(_close_levels(levels, 'QE', 4)).diff()
    ew = f'ewma{span}'
    responses, series, thetas, capital = {}, {}, {}, {}
    for unit, source in units.items():
        cf, navs = calibration_sample(source, date, first_vintage=first_vintage, max_quarters=max_quarters)
        cap = capital[unit] = _capitalization(cf)
        pooled = pd.Series(dtype=float)
        can_fit_theta = False
        if not cf.empty and not navs.empty:
            returns, capital_at_work = nav_implied_returns(cf, navs)
            pooled = pool_vintage_returns(returns, capital_at_work)
            can_fit_theta = returns.count().ge(3).any()
        series[unit] = pooled
        config = dict(options[unit])
        fit_kwargs = dict(config.pop('fit_kwargs', {}))
        # The descriptive covariance needs two aligned observations after warm-up.
        warmup = fit_kwargs.get('warmup_period', DEFAULT_WARMUP_PERIOD)
        aligned = len(pooled.index.intersection(x.dropna().index))
        for window, weighting in ((span, ew), (None, 'equal')):
            row = dict(data_date=date, review_date=review, strategy=unit, weighting=weighting)
            key = dict(**row, estimator='six_lag')
            if len(pooled) <= 8:
                yield _missing(key, price.columns, cap, 'insufficient_observations')
            else:
                try:
                    lag = lag_sum_loading(pooled, factor, weights=_weights(pooled.index, date, window))
                except _UnidentifiedLag as error:
                    yield _missing(key, price.columns, cap, str(error))
                else:
                    beta = pd.Series([lag.loading], index=price.columns)
                    yield _statistics(key, pooled, pooled.index, cap, beta, lag.intercept, np.nan, price,
                                      cash, equity_sigma, window, se=lag.se,
                                      multiplier=(np.sqrt((lag.observations - 8) / lag.observations)
                                                  if window is None else np.nan))
            key = dict(**row, estimator='standalone')
            if not can_fit_theta or aligned < max(4, warmup + 2):
                yield _missing(key, levels.columns, cap, 'insufficient_observations')
                continue
            answer = estimate_matf_alpha(cf, navs, levels, cash, sigma_by_period=sigma, **config,
                                         fit_kwargs={**fit_kwargs, 'span': window})
            fit = answer.betas
            y = answer.unsmoothed_returns
            rates = cash.reindex(y.index)
            if (y <= -1).any() or (rates <= -1).any() or not np.isfinite(rates).all():
                raise ValueError("invalid stand-alone response or cash rate")
            residual = (np.log1p(y) - np.log1p(rates) - x.reindex(y.index) @ fit.beta).dropna()
            yield _statistics(key, pooled, residual.index, cap, fit.beta, fit.alpha_const, answer.theta,
                              levels, cash, sigma, window, residual=residual, prior=fit.prior)
            if window is not None and unit in joint_units:
                rates = cash.reindex(y.index)
                if (y <= -1).any() or (rates <= -1).any() or not np.isfinite(rates).all():
                    raise ValueError("invalid joint response or cash rate")
                responses[unit] = np.log1p(y) - np.log1p(rates)
                thetas[unit] = answer.theta
    if not joint_units:
        return
    joint_key = dict(data_date=date, review_date=review, estimator='joint', weighting=ew)
    if len(responses) != len(joint_units):
        for unit in joint_units:
            yield _missing(dict(**joint_key, strategy=unit), levels.columns, capital[unit],
                           'incomplete_joint_panel')
        return
    panel = pd.DataFrame(responses).loc[:, list(joint_units)].sort_index()
    model, design = _joint_fit(levels, panel, joint_model, span)
    bounds = model.prior_bound_diagnostics_
    for unit in joint_units:
        beta = model.coef_.loc[unit, levels.columns]
        residual = (panel[unit] - design @ beta).dropna()
        prior = None
        if bounds is not None and not bounds.empty:
            selected = bounds.loc[bounds.asset == unit].rename(columns={'reference_beta': 'centre'})
            if len(selected) > 1:
                raise ValueError("expected at most one expert prior per unit")
            if len(selected):
                prior = selected.iloc[0]
        yield _statistics(dict(**joint_key, strategy=unit), series[unit], residual.index, capital[unit],
                          beta, model.alpha_const_.loc[unit], thetas[unit], levels, cash, sigma, span,
                          residual=residual, prior=prior)


def calibrate_strategies(units: Mapping[str, Source], reviews: Mapping[pd.Timestamp, pd.Timestamp],
                         levels: pd.DataFrame, equity_levels: pd.Series, rf_rate: pd.Series, *,
                         first_vintage: int,  # inclusive year
                         max_quarters: int,  # per-fund window
                         span: int,  # loss span in quarters
                         standalone_kwargs: Mapping[str, dict],  # per-unit estimator settings
                         joint_units: Sequence[str],  # ordered response columns
                         joint_model: LassoModel,  # quarterly settings
                         equity_sigma_by_period: Sigma,  # single-index path
                         sigma_by_period: Sigma | None = None,  # full-panel path
                         ) -> CalibrationTables:
    """calibrate one or more data dates with equal and exponentially weighted reference fits.

    Args:
        units: named cohort sets or ledger pairs. Optional cash-flow capitalization
            gives each fund's disclosed peak in millions, counted once.
        reviews: mapping from data cutoff to later review date.
        levels: daily log-excess factor index levels (positive prices).
        equity_levels: named daily excess index for the distributed lag fit.
        rf_rate: simple quarterly cash returns.
        first_vintage: inclusive lower vintage bound.
        max_quarters: maximum return window for each fund.
        span: EWMA span in quarters. Calendar ages are measured from the data date.
        standalone_kwargs: per-unit estimator options. The driver sets the loss span
            and refits beta and theta at each cutoff. Fixed values are invalid.
        joint_units: ordered subset for the joint EWMA fit.
        joint_model: configured factorlasso.LassoModel with quarterly policy settings.
        equity_sigma_by_period: separate one-factor quarterly covariance path.
        sigma_by_period: labelled path for the full factor panel. When omitted,
            compute it once from monthly log returns.

    Returns:
        Four frames. Regression counts use actual fit support. Time-weighted alphas
        use reported returns. Both factor fits report alpha_fit on unsmoothed log
        returns over cash, annualized by compounding the quarterly mean four times.
        Each intercept retains the fit's original response basis. Only equal-weight
        six-lag rows carry se_to_paper. Missing estimates carry a status in the alpha table.
        Each covariance quarter records the first applicable review.

    Raises:
        ValueError: fixed beta or theta, inconsistent dates, labels, windows or benchmark coverage.
    """
    if not reviews or not units or not isinstance(span, int) or span <= 1:
        raise ValueError("expected units, data dates and an integer span above one")
    if len(set(joint_units)) != len(joint_units) or not set(joint_units) <= set(units):
        raise ValueError("joint units must be a unique subset of units")
    if equity_levels.name is None or set(standalone_kwargs) != set(units):
        raise ValueError("name the index and supply options for each unit")
    for unit, options in standalone_kwargs.items():
        for parameter in ('beta', 'theta'):
            if options.get(parameter) is not None:
                raise ValueError(f"calibration must refit {parameter} for {unit!r} at each cutoff")
    dates = sorted(reviews)
    _quarters(pd.DatetimeIndex(dates))
    if any(pd.isna(reviews[d]) or reviews[d] < d for d in dates):
        raise ValueError("review precedes data date")
    if sigma_by_period is None:
        # Use the same provider as rolling_factor_covar with the calendar cutoff.
        # Keep the actual quote dates so weekend closes still undergo age checks.
        path, _ = request_path(levels.loc[:dates[-1]], DEFAULT_COVAR_SPAN_MONTHS,
                               cutoff=dates[-1], max_age=4)
        sigma_by_period = {d: pd.DataFrame(a, index=levels.columns, columns=levels.columns)
                           for d, a in path.items()}
    betas, alphas, priors, matrices = [], [], [], []
    sigma = {}
    for date in dates:
        for quarter, matrix in sorted(sigma_by_period.items()):
            if quarter <= date and quarter not in sigma:
                sigma[quarter] = matrix
                matrices.extend((quarter, i, j, matrix.at[i, j], reviews[date])
                                for i in levels for j in levels)
        equity_sigma = {d: a for d, a in equity_sigma_by_period.items() if d <= date}
        rows = _one_date(units, date, reviews[date], levels.loc[:date], equity_levels.loc[:date],
                         rf_rate.loc[:date], first_vintage, max_quarters, span, standalone_kwargs,
                         joint_units, joint_model, equity_sigma, sigma)
        for exposure, stats, bounds in rows:
            betas.extend(exposure)
            alphas.append(stats)
            priors.extend(bounds)
    prior_cols = ['data_date', 'review_date', 'strategy', 'estimator', 'weighting',
                  'factor', 'centre', 'se_hac', 'floor', 'imposed']
    sigma_cols = ['quarter_end', 'factor_i', 'factor_j', 'value', 'review_date']
    return CalibrationTables(pd.DataFrame(betas), pd.DataFrame(alphas),
                             pd.DataFrame(priors, columns=prior_cols),
                             pd.DataFrame(matrices, columns=sigma_cols))
