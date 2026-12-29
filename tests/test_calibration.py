"""Independent checks for the quarterly calibration contract on synthetic series."""
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from privateassets import matf
from tests.synthetic_data import make_factor_driven_panel, make_cohort_extract


def _panel():
    cf, nav, levels, rf = make_factor_driven_panel(n_funds=2)
    y = matf.pool_vintage_returns(*matf.nav_implied_returns(cf, nav))
    index = levels.iloc[:, 0].rename('index')
    x = np.log(index.resample('QE').last()).diff()
    w = pd.Series(.95 ** np.arange(len(y))[::-1], index=y.index)
    return y, x, w, index.to_frame(), rf


def _sigma(levels, dates):
    return {d: pd.DataFrame(np.eye(len(levels.columns)) * (.001 + i / 100000),
                            index=levels.columns, columns=levels.columns) for i, d in enumerate(dates)}


def _bartlett(score, width, p):
    n = len(score)
    value = score @ score
    for lag in range(1, width + 1):
        value += 2 * (1 - lag / (width + 1)) * (score[lag:] @ score[:-lag])
    return np.sqrt(value * n / (n - p))


def test_lag_sum_hac():
    pytest.importorskip('factorlasso')
    y, x, w, _, _ = _panel()
    actual = matf.lag_sum_loading(y, x, weights=w, lags=3, hac_lags=2)
    design = np.column_stack([np.ones(len(y)), *[x.shift(i).loc[y.index] for i in range(4)]])
    weighted = design.T * w.to_numpy()
    influence = np.linalg.solve(weighted @ design, weighted)
    b = influence @ y.to_numpy()
    residual = y.to_numpy() - design @ b
    np.testing.assert_allclose(actual.slopes, b[1:], atol=1e-12)
    np.testing.assert_allclose(actual.residuals, residual, atol=1e-12)
    assert actual.loading == pytest.approx(sum(b[1:]), abs=1e-12)
    assert actual.se == pytest.approx(_bartlett(influence[1:].sum(axis=0) * residual, 2, 5), abs=1e-12)
    with pytest.raises(ValueError, match='history'):
        matf.lag_sum_loading(y, x.drop(y.index[3]))


def test_deflator_alpha():
    pytest.importorskip('factorlasso')
    y, x, w, levels, rf = _panel()
    b = .65
    sigma = _sigma(levels, rf.index)
    actual = matf.residual_alpha(y, pd.Series({'index': b}), levels, rf, sigma_by_period=sigma, weights=w)
    dates = y.index.insert(0, y.index[0] - pd.offsets.QuarterEnd())
    h = np.maximum(1, (dates - dates[0]).days.to_numpy()) * 4 / 365.25
    growth = .5 * (b - b**2) * h * np.array([sigma[d].iat[0, 0] for d in dates])
    z = (np.log1p(y) - b * x.loc[y.index] - np.log1p(rf.loc[y.index])).to_numpy() - np.diff(growth)
    p = w.to_numpy() / w.sum()
    mean = z @ p
    expected = [np.expm1(4 * mean), 4 * _bartlett(p * (z - mean), 4, 1),
                2 * np.sqrt(p @ (z - mean)**2 / (1 - p @ p))]
    np.testing.assert_allclose([actual.alpha_tw, actual.alpha_tw_se, actual.residual_vol], expected,
                               atol=1e-12, rtol=0)


def test_unit_weights():
    pytest.importorskip('factorlasso')
    y, x, _, levels, rf = _panel()
    ones = pd.Series(1., index=y.index)
    a, b = (matf.lag_sum_loading(y, x, weights=w) for w in (None, ones))
    np.testing.assert_allclose([a.loading, a.se, a.intercept, a.n_eff],
                               [b.loading, b.se, b.intercept, b.n_eff], atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.slopes, b.slopes, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.residuals, b.residuals, atol=1e-12, rtol=0)
    alpha = [matf.residual_alpha(y, pd.Series({'index': .9}), levels, rf,
                                 sigma_by_period=_sigma(levels, rf.index), weights=w) for w in (None, ones)]
    np.testing.assert_allclose(list(vars(alpha[0]).values()), list(vars(alpha[1]).values()),
                               atol=1e-12, rtol=0)


def test_effective_n():
    pytest.importorskip('factorlasso')
    y, x, _, _, _ = _panel()
    span = 20
    decay = (span - 1) / (span + 1)
    w = pd.Series(decay ** np.arange(len(y))[::-1], index=y.index)
    fit = matf.lag_sum_loading(y, x, weights=w)
    assert fit.n_eff == pytest.approx(span * (1 - decay**len(y)) / (1 + decay**len(y)), abs=1e-12)
    hole = y.index[5]
    sparse = matf.lag_sum_loading(y.drop(hole), x, weights=w)
    kept = w.drop(hole)
    assert sparse.n_eff == pytest.approx(kept.sum()**2 / (kept @ kept), abs=1e-12)
    assert np.isnan(sparse.residuals.at[hole])


def test_sample_forms():
    extract = matf.load_cohort_extract(StringIO(make_cohort_extract().to_csv(index=False)))
    cohorts = matf.build_cohorts(extract)
    cf, nav = matf.cohorts_to_cash_flows(cohorts)
    cf['vintage'] = cf.fund.map({c.label: c.vintage for c in cohorts.values()})
    date = pd.Timestamp('2006-12-31')
    a, b = (matf.calibration_sample(source, date, first_vintage=2004, max_quarters=6)
            for source in (cohorts, (cf, nav)))
    for left, right in zip(a, b):
        pd.testing.assert_frame_equal(left, right)
        assert left.date.max() <= date
    assert set(a[0].vintage) == {2004}
    panel, _ = matf.nav_implied_returns(*a)
    assert panel.count().eq(6).all()


def _case():
    fl = pytest.importorskip('factorlasso')
    cf, navs, levels, rf = make_factor_driven_panel(n_funds=2)
    index = levels.iloc[:, 0].rename('index')
    end = pd.Timestamp('2014-06-30')
    return dict(units={'A': (cf, navs)}, reviews={end: end + pd.offsets.QuarterEnd(2)},
                levels=levels, equity_levels=index, rf_rate=rf, first_vintage=2004, max_quarters=40,
                span=20, standalone_kwargs={'A': {}}, joint_units=['A'],
                joint_model=fl.LassoModel(span=20, solver='CLARABEL'),
                equity_sigma_by_period=_sigma(index.to_frame(), rf.index),
                sigma_by_period=_sigma(levels, rf.index))


def test_cutoff():
    args = _case()
    end = min(args['reviews'])
    result = matf.calibrate_strategies(**args)
    args['units']['A'][1].loc[lambda f: f.date > end, 'nav'] *= 10
    args['levels'].loc[lambda f: f.index > end] *= 3
    args['rf_rate'].loc[lambda s: s.index > end] = .9
    other = matf.calibrate_strategies(**args)
    for name in vars(result):
        pd.testing.assert_frame_equal(getattr(result, name), getattr(other, name), check_exact=True)
    assert result.alphas.last_quarter.max() <= end
    assert result.sigma_quarterly.quarter_end.max() <= end


def test_joint_isolation():
    args = _case()
    model = args['joint_model']
    before = model.coef_
    result = matf.calibrate_strategies(**args)
    assert model.coef_ is before
    row = result.alphas.query("estimator == 'joint'").iloc[0]
    assert row.weighting == 'ewma20'
    assert row.quarters == result.alphas.query("estimator == 'standalone'").quarters.iloc[0] - 1
    assert np.isfinite(row.alpha_fit)


def test_table_keys():
    args = _case()
    args['reviews'][pd.Timestamp('2015-06-30')] = pd.Timestamp('2015-12-31')
    result = matf.calibrate_strategies(**args)
    key = ['data_date', 'strategy', 'weighting', 'estimator']
    assert len(result.alphas) == 10 and not result.alphas.duplicated(key).any()
    assert len(result.betas) == 28 and not result.betas.duplicated(key + ['factor']).any()
    assert not result.priors.duplicated(key).any()
    cov = result.sigma_quarterly
    assert not cov.duplicated(['quarter_end', 'factor_i', 'factor_j']).any()
    assert cov.groupby('review_date').size().size == 2
    assert set(result.alphas.status) == {'ok'}


def test_weekend_covariance_cutoff() -> None:
    args = _case()
    args['sigma_by_period'] = None
    date, review = pd.Timestamp('2012-06-30'), pd.Timestamp('2012-12-31')
    batch = matf.calibrate_strategies(**{**args, 'reviews': {date: review, **args['reviews']}})
    args['reviews'] = {date: review}
    for key in ('levels', 'equity_levels', 'rf_rate'):
        args[key] = args[key].loc[:date]
    assert args['levels'].index[-1] == date - pd.Timedelta(days=1)
    single = matf.calibrate_strategies(**args)
    assert single.sigma_quarterly.quarter_end.max() == date
    assert single.alphas.status.eq('ok').all()
    for name, actual in vars(single).items():
        expected = getattr(batch, name)
        expected = expected.loc[expected.review_date == review].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    args['levels'] = args['levels'].loc[:date - pd.Timedelta(days=5)]
    with pytest.raises(ValueError, match='factor_level|stale'):
        matf.calibrate_strategies(**args)


def test_short_fit_preserves_other_estimates() -> None:
    args = _case()
    date = pd.Timestamp('2009-06-30')  # thirteen quarters, one left after warm-up
    args['reviews'][date] = pd.Timestamp('2009-12-31')
    result = matf.calibrate_strategies(**args)
    early = result.alphas.loc[result.alphas.data_date == date]
    assert early.groupby('estimator').status.apply(list).to_dict() == {
        'six_lag': ['ok'] * 2, 'standalone': ['insufficient_observations'] * 2,
        'joint': ['incomplete_joint_panel']}
    assert early.loc[early.estimator != 'six_lag', ['alpha_tw', 'alpha_fit']].isna().all().all()
    missing = (result.betas.data_date == date) & (result.betas.estimator != 'six_lag')
    assert missing.sum() == 3 * len(args['levels'].columns)
    assert result.betas.loc[missing, 'beta'].isna().all()
    assert result.alphas.loc[result.alphas.data_date > date, 'status'].tolist() == ['ok'] * 5


def test_rank_deficient_lag_is_local() -> None:
    args = _case()
    args['equity_levels'] = pd.Series(100., name='index', index=args['levels'].index)
    result = matf.calibrate_strategies(**args)
    lag = result.alphas.estimator == 'six_lag'
    assert result.alphas.loc[lag, 'status'].tolist() == ['rank_deficient'] * 2
    assert result.alphas.loc[lag, 'alpha_tw'].isna().all()
    assert result.betas.loc[result.betas.estimator == 'six_lag', 'beta'].isna().all()
    assert result.alphas.loc[~lag, 'status'].tolist() == ['ok'] * 3


@pytest.mark.parametrize('parameter', ['theta', 'beta'])
def test_calibration_rejects_fixed_parameters(parameter: str) -> None:
    args = _case()
    args['standalone_kwargs']['A'][parameter] = .15 if parameter == 'theta' else pd.Series(
        0., index=args['levels'].columns)
    with pytest.raises(ValueError, match=parameter):
        matf.calibrate_strategies(**args)


def test_standalone_alpha_fit_over_cash() -> None:
    args = _case()
    args['joint_units'] = []
    date, = args['reviews']
    levels = args['levels'].loc[:date]
    cash = args['rf_rate'].loc[:date]
    ledger = matf.calibration_sample(args['units']['A'], date, first_vintage=2004, max_quarters=40)
    changes = np.log(levels.resample('QE').last()).diff()
    result = matf.calibrate_strategies(**args)
    rows = result.alphas.query("estimator == 'standalone'").set_index('weighting')
    for label, span in [('equal', None), ('ewma20', 20)]:
        fit = matf.estimate_matf_alpha(*ledger, levels, cash, sigma_by_period=args['sigma_by_period'],
                                       fit_kwargs={'span': span})
        y = fit.unsmoothed_returns
        excess = np.log((1 + y) / (1 + cash.loc[y.index]))
        residual = excess - changes.loc[y.index].dot(fit.betas.beta)
        mean = residual.mean() if span is None else residual.ewm(span=span, adjust=True).mean().iloc[-1]
        assert rows.at[label, 'alpha_fit'] == pytest.approx(np.expm1(4 * mean), abs=1e-12, rel=0)
        assert rows.at[label, 'intercept'] == fit.betas.alpha_const


def test_paper_multiplier_only_for_equal_lags() -> None:
    result = matf.calibrate_strategies(**_case())
    keys = ['data_date', 'strategy', 'estimator', 'weighting']
    rows = result.betas.merge(result.alphas[keys + ['quarters']], on=keys, validate='many_to_one')
    eligible = rows.estimator.eq('six_lag') & rows.weighting.eq('equal')
    assert eligible.sum() == 1
    assert rows.se_to_paper.notna().equals(eligible)
    n = rows.loc[eligible, 'quarters'].item()
    assert rows.loc[eligible, 'se_to_paper'].item() == pytest.approx(np.sqrt((n - 8) / n))
