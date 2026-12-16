"""
privateassets.matf._estimator — the MATF estimator, end to end.

Composes the pieces into one call and returns everything it computed:

    marks and cash flows
      -> reported returns per vintage           (_returns)
      -> pooled manager series                  (_returns)
      -> smoothing coefficient theta            (_panel_mle)
      -> unsmoothed series                      (qis.unsmooth_returns_glm)
      -> factor loadings beta                   (_betas)
      -> point-in-time factor covariance        (_deflator)
      -> per-vintage deflator and alpha         (_deflator, _pme)
      -> capital-weighted aggregate             (here)
      -> resampled interval on beta             (_inference, optional)

Two properties the precursor did not have.

**Nothing is printed and nothing is written to disk.** Every intermediate a
caller might want — the loadings, the covariance in force, the per-vintage
alphas, the interval — is a field on the returned object. A confidence interval
that can only be read out of a spreadsheet is not a result a program can use.

**The covariance is point-in-time.** The deflator at a cash-flow date uses the
covariance estimated from returns observed by that date. A single full-sample
matrix applied to every flow deflates a 2001 contribution with a covariance that
knows about 2008, which is correct for a descriptive exhibit and wrong the moment
the deflator is described as a portfolio an investor could have held.

The loadings remain in-sample by construction: one beta over the whole panel,
applied to every vintage. That is the identification design and it is recorded in
``MatfResult.provenance`` so it cannot be forgotten when the number is quoted.
"""

# packages
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple
# qis / project
import qis
from privateassets.matf._betas import (DEFAULT_SPAN, ExpertPrior, FactorBetas, SignConstraint,
                                        fit_factor_betas)
from privateassets.matf._deflator import matf_deflator
from privateassets.matf._factorlasso import checked, covariance_receipt, request_path, supplied_path
from privateassets.matf._ledger import coverage, terminal, validated_ledger
from privateassets.matf._inference import BetaBootstrap, bootstrap_factor_betas
from privateassets.matf._panel_mle import BiasCorrection, fit_panel_ar1
from privateassets.matf._pme import vintage_direct_alpha
from privateassets.matf._returns import (infer_reporting_frequency, nav_implied_returns,
                                         pool_vintage_returns)

DEFAULT_DPI_THRESHOLD = 0.8  # a vintage enters the aggregate above this realised multiple
DEFLATOR_FREQ = 'QE'  # the factor panel grid the deflator runs on, whatever the reporting frequency


@dataclass(frozen=True)
class MatfResult:
    """Everything the estimator computed, in one immutable snapshot.

    Attributes:
        vintage_alpha: one row per vintage with contributions, distributions,
            DPI, and the annualised MATF alpha. NaN alpha means the vintage could
            not be priced, normally because it starts before the covariance
            burn-in.
        cap_weighted_alpha: contribution-weighted alpha across mature vintages.
        equal_weighted_alpha: unweighted mean across the same vintages.
        n_mature: how many vintages cleared the DPI gate and priced.
        betas: the factor-loading fit, or None when loadings were supplied.
        beta_bootstrap: resampled interval on the loadings, when requested.
        theta: the AR(1) smoothing coefficient used, corrected when asked.
        theta_raw: the uncorrected estimate, or the supplied value.
        theta_se: asymptotic standard error of the raw estimate. A bias
            correction moves the point estimate without narrowing it.
        pooled_returns: the pooled manager series before unsmoothing.
        unsmoothed_returns: the series the loadings were fitted on.
        sigma_by_period: point-in-time factor covariance, quarterly units.
        provenance: package versions, seed, and the specification choices a
            published number has to be quoted with.
    """

    vintage_alpha: pd.DataFrame
    cap_weighted_alpha: float
    equal_weighted_alpha: float
    n_mature: int
    betas: Optional[FactorBetas]
    beta_bootstrap: Optional[BetaBootstrap]
    theta: float
    theta_raw: float
    theta_se: float
    pooled_returns: pd.Series
    unsmoothed_returns: pd.Series
    sigma_by_period: Dict[pd.Timestamp, np.ndarray]
    provenance: Dict[str, Any] = field(default_factory=dict)


def estimate_matf_alpha(cf: pd.DataFrame,
                        navs: pd.DataFrame,
                        factor_levels: pd.DataFrame,  # daily EXCESS factor index levels
                        rf_rate: pd.Series,  # simple risk-free yield per quarter, quarter-end index
                        freq: str = 'QE',  # frequency the funds report on
                        sign_constraints: Optional[Dict[str, SignConstraint]] = None,  # None: all free
                        prior_beta: Optional[Dict[str, float]] = None,  # None: shrink towards zero
                        covar_span_months: int = 60,  # EWMA span for the factor covariance
                        dpi_threshold: float = DEFAULT_DPI_THRESHOLD,  # maturity gate for the aggregate
                        beta: Optional[pd.Series] = None,  # None: fit it; otherwise price against this
                        theta: Optional[float] = None,  # None: estimate it from the panel
                        bias_correction: BiasCorrection = BiasCorrection.NONE,  # for the estimated theta
                        num_bootstrap: int = 0,  # 0 skips the resampled interval
                        block_size: int = 12,  # mean resample block, in reporting periods
                        seed: int = 1,
                        sigma_default: Optional[np.ndarray] = None,  # covariance before the first estimate
                        fit_kwargs: Optional[Dict[str, Any]] = None,  # passed to fit_factor_betas
                        *,
                        expert_prior: Optional[ExpertPrior] = None,  # selected-factor OLS centre and floor
                        sigma_by_period: dict[pd.Timestamp, pd.DataFrame] | None = None,  # labelled quarterly
                        max_close_age_days: int = 4,  # calendar days from last observation to period end
                        ) -> MatfResult:
    """estimate multi-factor money-weighted alpha for a panel of vintages.

    Args:
        cf: tidy cash-flow frame. Contributions negative.
        navs: tidy NAV frame.
        factor_levels: factor index levels, excess of the risk-free rate, at
            daily or higher frequency.
        rf_rate: simple risk-free yield per quarter, on a quarter-end index.
        freq: frequency the funds report on. The deflator always runs on the
            factor panel's quarterly grid, so this governs the return
            reconstruction and the loading fit only.
        sign_constraints: admissible sign per factor.
        prior_beta: shrinkage target per factor. None shrinks towards zero.
        expert_prior: optional OLS centre and HAC floor, re-estimated for each
            bootstrap draw. Ignored when beta is supplied. Use fit_kwargs with
            span=None for equally weighted estimation and bootstrap points.
        beta: price against these loadings instead of fitting them, indexed by
            factor name. Supplying them skips the fit and the resampling, which
            is how a production loading vector is applied to a new panel, and how
            the deflator path is tested without the in-sample fit moving under it.
        covar_span_months: EWMA span for the point-in-time factor covariance.
        dpi_threshold: a vintage enters the aggregate when its DPI exceeds this.
        theta: fix the smoothing coefficient instead of estimating it. Passing a
            value taken from another dataset makes the result depend on data not
            supplied here, so record it if you do.
        bias_correction: correct the small-sample bias in the estimated
            coefficient. Ignored when ``theta`` is supplied. The default leaves
            the estimate alone, and the raw value is reported either way.
        num_bootstrap: resample draws for the interval on the loadings. Zero
            skips it, which is much faster.
        block_size: mean resample block length, in reporting periods.
        seed: seed for the resampling.
        sigma_default: covariance to use before the first point-in-time
            estimate. None leaves those vintages unpriced rather than lending
            them a matrix estimated later.
        sigma_by_period: optional dated FactorLasso results in quarterly units, labelled on
            both axes in beta order. Supply with beta to run without the factors extra.
        max_close_age_days: maximum age of each factor close in calendar days.
        fit_kwargs: forwarded to :func:`~privateassets.matf.fit_factor_betas`.

    Returns:
        A :class:`MatfResult`.

    Raises:
        ValueError: if the panel does not report at one frequency, if the factor
            panel does not overlap the fit window, or if a supplied matrix is invalid.
        ImportError: if automatic estimation is requested without the factors extra.
    """
    if expert_prior is not None and not isinstance(expert_prior, ExpertPrior):
        raise ValueError(f"expert_prior must be an ExpertPrior, got {expert_prior!r}")
    if fit_kwargs and 'expert_prior' in fit_kwargs:
        raise ValueError("pass expert_prior as its named argument, not inside fit_kwargs")
    if not isinstance(max_close_age_days, int) or max_close_age_days < 0:
        raise ValueError("max_close_age_days must be a nonnegative integer")
    for name, data in (('factor_levels', factor_levels), ('rf_rate', rf_rate)):
        index = data.index
        if (not isinstance(index, pd.DatetimeIndex) or index.hasnans or not index.is_unique
                or not index.is_monotonic_increasing or index.tz is not None):
            raise ValueError(f"{name} requires unique ascending unzoned observation dates")
    if not rf_rate.index.is_quarter_end.all():
        raise ValueError("rf_rate must use quarter ends")
    if factor_levels.empty or not factor_levels.columns.is_unique:
        raise ValueError("factor_levels must be nonempty with unique factors")
    if beta is not None:
        beta = pd.Series(beta)
        if not beta.index.is_unique or beta.empty or not np.isfinite(beta).all():
            raise ValueError("beta must have unique labels and finite values")
        unknown = [f for f in beta.index if f not in factor_levels.columns]
        if unknown:
            raise ValueError(f"beta names factors absent from factor_levels: {unknown}")
        factor_levels = factor_levels[list(beta.index)]
    cf, navs = validated_ledger(cf, navs)
    factor_levels = factor_levels.astype(float)
    factor_levels = factor_levels.where(np.isfinite(factor_levels) & (factor_levels > 0))
    returns_panel, capital = nav_implied_returns(cf, navs, freq=freq, require_regular=True)
    pooled = pool_vintage_returns(returns_panel, capital)
    if pooled.empty and beta is None:
        raise ValueError("no reporting period carries a usable return for any vintage")

    theta_se = float('nan')
    theta_raw = theta
    if theta is None:
        series_list = []
        for vintage in returns_panel.columns:
            values = returns_panel[vintage].dropna().values
            if len(values) >= 3:
                series_list.append((str(vintage), values - values.mean()))
        if series_list:
            panel_fit = fit_panel_ar1(series_list, bias_correction=bias_correction, seed=seed)
            theta = float(panel_fit['theta_hat'])
            theta_se = float(panel_fit['se'])
            theta_raw = float(panel_fit['theta_raw'])
        elif beta is None:
            raise ValueError("no vintage has enough observations to estimate theta")
        else:
            # Fixed exposures price the cash ledger without a return fit.
            theta = theta_raw = float('nan')

    unsmoothed = (qis.unsmooth_returns_glm(pooled, ar_order=1, theta=theta)
                  if len(pooled) > 1 and np.isfinite(theta) else pooled.iloc[:0])
    unsmoothed = pd.Series(unsmoothed, index=pooled.index, name='unsmoothed').dropna()

    factor_returns = np.log(_close_levels(factor_levels, freq, max_close_age_days)).diff()
    aligned_index = unsmoothed.index.intersection(factor_returns.dropna(how='any').index)
    if len(aligned_index) < 3 and beta is None:
        raise ValueError(f"factor panel overlaps the reporting window in only "
                         f"{len(aligned_index)} periods; check the factor levels cover it")

    betas: Optional[FactorBetas] = None
    if beta is None:
        # Preserve the original grid so expert-prior validation can detect internal gaps.
        fit_asset = unsmoothed if expert_prior is not None else unsmoothed.loc[aligned_index]
        fit_factors = factor_returns if expert_prior is not None else factor_returns.loc[aligned_index]
        betas = fit_factor_betas(fit_asset, fit_factors,
                                 sign_constraints=sign_constraints,
                                 prior_beta=prior_beta,
                                 expert_prior=expert_prior,
                                 **(fit_kwargs or {}))
        beta = betas.beta

    if sigma_default is not None and np.shape(sigma_default) != (len(beta), len(beta)):
        raise ValueError(f"sigma_default shape {np.shape(sigma_default)} does not match "
                         f"beta covariance shape {(len(beta), len(beta))}")

    if sigma_default is not None:
        sigma_default = checked(sigma_default, len(beta))
    fit_span = (fit_kwargs or {}).get('span', DEFAULT_SPAN) if betas is not None else None
    beta_bootstrap = None
    if num_bootstrap > 0 and betas is not None:
        beta_bootstrap = bootstrap_factor_betas(unsmoothed.loc[aligned_index],
                                                factor_returns.loc[aligned_index],
                                                num_samples=num_bootstrap,
                                                block_size=block_size,
                                                seed=seed,
                                                fit_kwargs={'span': fit_span,
                                                            'sign_constraints': sign_constraints,
                                                            'prior_beta': prior_beta,
                                                            'expert_prior': expert_prior,
                                                            **(fit_kwargs or {})})

        if (beta_bootstrap.span != fit_span or not beta_bootstrap.point.index.equals(beta.index)
                or not np.allclose(beta_bootstrap.point, beta, rtol=1e-8, atol=1e-10)):
            raise ValueError("bootstrap point differs from the reported loading fit")

    source = 'supplied' if sigma_by_period is not None else 'factorlasso'
    if sigma_by_period is None:
        # A calendar quarter may close on a weekend. When a requested settlement has
        # reached that close, label its eligible prior quote on the estimation grid.
        # Keep the original observation date for the age and coverage checks below.
        observed = factor_levels.index[-1]
        close = pd.offsets.QuarterEnd().rollforward(observed)
        # A frozen review can have an older ledger and a current quarter-end cash rate.
        request_end = max(cf.date.max(), navs.date.max(), rf_rate.index.max())
        end = observed
        if observed < close <= request_end and (close - observed).days <= max_close_age_days:
            end = close
        matrices, diagnostics = request_path(factor_levels, covar_span_months, cutoff=end,
                                             review_freq=DEFLATOR_FREQ, max_age=max_close_age_days)
    else:
        matrices = supplied_path(sigma_by_period, beta.index)
        diagnostics = {pd.Timestamp(k): matrix.attrs for k, matrix in sigma_by_period.items()}
    receipt = covariance_receipt(matrices, diagnostics, beta.index, sigma_by_period is None)
    panel = _deflator_panel(factor_levels, rf_rate, list(beta.index), max_close_age_days)
    rows = _price_vintages(cf, navs, *panel, beta, matrices, sigma_default)
    vintage_alpha = pd.DataFrame(rows).sort_values('first_call').reset_index(drop=True)
    priced = np.isfinite(vintage_alpha.matf_alpha)
    policy = (vintage_alpha.DPI > dpi_threshold) & (vintage_alpha.contributions > 0)
    vintage_alpha['eligible'] = policy & priced
    vintage_alpha['excluded_by_policy'] = ~policy
    summary = coverage(vintage_alpha.contributions, priced, policy)
    mature = vintage_alpha[vintage_alpha.eligible]
    weights = mature['contributions']
    cap_weighted = (float((mature['matf_alpha'] * weights).sum() / weights.sum())
                    if weights.sum() > 0 else float('nan'))
    equal_weighted = float(mature['matf_alpha'].mean()) if len(mature) else float('nan')

    return MatfResult(
        vintage_alpha=vintage_alpha,
        cap_weighted_alpha=cap_weighted,
        equal_weighted_alpha=equal_weighted,
        n_mature=len(mature),
        betas=betas,
        beta_bootstrap=beta_bootstrap,
        theta=theta,
        theta_raw=theta_raw,
        theta_se=theta_se,
        pooled_returns=pooled,
        unsmoothed_returns=unsmoothed,
        sigma_by_period=matrices,
        provenance=_provenance(freq=freq, covar_span_months=covar_span_months,
                               dpi_threshold=dpi_threshold, seed=seed, coverage=summary,
                               covariance_source=source, covariance_units='quarterly',
                               covariance_receipt=receipt,
                               factor_order=list(beta.index), max_close_age_days=max_close_age_days,
                               num_bootstrap=num_bootstrap, theta=theta,
                               bias_correction=bias_correction.value,
                               n_periods=len(aligned_index),
                               beta_was_supplied=betas is None, beta=beta.to_dict(), fit_span=fit_span,
                               bootstrap_span=beta_bootstrap.span if beta_bootstrap else None,
                               expert_prior=asdict(expert_prior) if expert_prior is not None else None,
                               reporting_months=infer_reporting_frequency(navs).median()),
    )


def _close_levels(factor_levels: pd.DataFrame, freq: str, max_age: int) -> pd.DataFrame:
    """check the actual last observation in a period before assigning a period-end label."""
    raw = factor_levels.astype(float)
    # The last row may explicitly be unavailable. Never search past it for a better quote.
    observed = raw.index.to_series().resample(freq).last()
    closes = raw.reindex(pd.DatetimeIndex(observed)).set_axis(observed.index)
    valid = (np.isfinite(raw) & (raw > 0)).resample(freq).min()
    ages = (observed.index.to_series() - observed).dt.days
    return closes.where(valid.eq(True)).where(ages.le(max_age), axis=0)


def _deflator_panel(factor_levels: pd.DataFrame,
                    rf_rate: pd.Series,
                    factors: list,
                    max_age: int = 4,
                    ) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """log levels and cash accruals, retaining gaps on the calendar quarter grid."""
    closes = _close_levels(factor_levels[factors], DEFLATOR_FREQ, max_age)
    levels = np.log(closes)
    # Levels avoid treating the return immediately after a gap as zero. A later
    # vintage may start afresh on a valid close, without crossing the earlier gap.
    levels = levels - levels.iloc[0].where(levels.iloc[0].notna(), 0.)
    rates = rf_rate.reindex(closes.index).astype(float)
    rates = rates.where(np.isfinite(rates) & (rates > -1))
    return closes.index, levels.to_numpy(), np.log1p(rates).cumsum().to_numpy()


def _pricing_path(dates: list[pd.Timestamp], quarter_ends: pd.DatetimeIndex,
                  cum_log_factor: np.ndarray, cum_log_rf: np.ndarray,
                  beta: pd.Series, sigma_by_period: dict[pd.Timestamp, np.ndarray],
                  sigma_default: np.ndarray | None = None) -> tuple:
    """apply the same required close, rate and burn-in decisions to prices and review scenarios."""
    first_sigma = min(sigma_by_period, default=None)
    start = pd.offsets.QuarterEnd().rollback(dates[0])
    end = pd.offsets.QuarterEnd().rollback(dates[-1])
    required = pd.date_range(start, end, freq='QE')
    positions = quarter_ends.get_indexer(required)
    for j, (date, pos) in enumerate(zip(required, positions, strict=True)):
        if pos < 0 or not np.isfinite(cum_log_factor[pos]).all():
            missing = beta.index if pos < 0 else beta.index[~np.isfinite(cum_log_factor[pos])]
            return None, 'factor_level', date, ', '.join(map(str, missing))
        if j and not np.isfinite(cum_log_rf[pos]):
            return None, 'cash_rate', date, None
    for flow in dates:
        close = pd.offsets.QuarterEnd().rollback(flow)
        if close not in sigma_by_period:
            if first_sigma is not None and close < first_sigma:
                if sigma_default is not None:
                    continue
                return None, 'burn_in', close, None
            return None, 'missing_covariance', close, None
    # A rate ending on the origin belongs to the preceding interval.
    cash = cum_log_rf[positions].copy()
    if not np.isfinite(cash[0]):
        previous = cum_log_rf[:positions[0]]
        earlier = previous[np.isfinite(previous)]
        cash[0] = earlier[-1] if len(earlier) else 0.
    deflators = matf_deflator(dates, dates[0], cum_log_factor[positions], cash, required,
                              beta.to_numpy(), sigma_by_period, sigma_default)
    return deflators, 'priced', pd.NaT, None


def _price_vintages(cf: pd.DataFrame,
                    navs: pd.DataFrame,
                    quarter_ends: pd.DatetimeIndex,
                    cum_log_factor: np.ndarray,
                    cum_log_rf: np.ndarray,
                    beta: pd.Series,
                    sigma_by_period: Dict[pd.Timestamp, np.ndarray],
                    sigma_default: Optional[np.ndarray],
                    ) -> list:
    """price only complete intervals, preserving the first failure for each interest."""
    rows = []
    for vintage, group in cf.groupby('vintage_label', sort=True):
        ledger = group.sort_values('date', kind='stable')
        mark = terminal(ledger, navs[navs.vintage_label == vintage])
        dates = [*ledger.date, mark.cutoff]
        alpha, reason, failed, factor = np.nan, mark.status, mark.cutoff, None
        if np.isfinite(mark.residual):
            deflators, reason, failed, factor = _pricing_path(
                dates, quarter_ends, cum_log_factor, cum_log_rf, beta, sigma_by_period, sigma_default)
        if reason == 'priced':
            alpha = vintage_direct_alpha(ledger, mark.residual, dates, deflators)
            if not np.isfinite(alpha):
                reason = 'no_root' if np.isfinite(deflators).all() else 'invalid_deflator'
        contributions = -ledger.loc[ledger.amount < 0, 'amount'].sum()
        distributions = ledger.loc[ledger.amount > 0, 'amount'].sum()
        rows.append({
            'fund': ledger.fund.iloc[0] if 'fund' in ledger else vintage,
            'vintage_label': vintage,
            'first_call': ledger.loc[ledger.amount < 0, 'date'].min(),
            'contributions': contributions,
            'distributions': distributions,
            **mark.fields(),
            'DPI': distributions / contributions if contributions > 0 else np.nan,
            'market_cutoff': pd.offsets.QuarterEnd().rollback(mark.cutoff),
            'partial_quarter': not mark.cutoff.is_quarter_end,
            'matf_alpha': alpha,
            'reason': reason,
            'failed_date': failed,
            'failed_factor': factor,
        })
    return rows


def _provenance(**spec: Any) -> Dict[str, Any]:
    """package versions and specification, recorded with the result.

    A resampled or unsmoothed number is not reproducible without the version that
    produced it: ``qis.BootstrapType.STATIONARY`` changed its wrapping at
    ``qis 5.1.0``.
    """
    from importlib.metadata import PackageNotFoundError, version

    def _version(name: str) -> str:
        try:
            return version(name)
        except PackageNotFoundError:  # pragma: no cover
            return 'not installed'

    return {
        'qis_version': _version('qis'),
        'factorlasso_version': _version('factorlasso'),
        'privateassets_version': _version('privateassets'),
        'betas_are_in_sample': not spec.get('beta_was_supplied', False),
        'no_interpolation': True,
        'covariance_is_point_in_time': True,
        **spec,
    }
