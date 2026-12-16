"""Supplied-beta pricing regressions also run without the optional loading fitter."""

# packages
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
# qis / project
from privateassets.matf import estimate_matf_alpha
from tests.synthetic_data import make_factor_driven_panel


def _price(cf, navs, levels, rf, *, beta, **kwargs):
    """Exercise automatic pricing with the extra and fixed provider inputs in core."""
    if find_spec('factorlasso') is None:
        path = {date: pd.DataFrame(np.eye(len(beta)) * .002, index=beta.index, columns=beta.index)
                for date in levels.resample('QE').last().index}
        kwargs['sigma_by_period'] = path
    return estimate_matf_alpha(cf, navs, levels, rf, beta=beta, **kwargs)


@pytest.mark.parametrize('order', [['Equity', 'Credit'], ['Credit', 'Equity'],
                                 ['Commodities', 'Credit', 'Rates', 'Equity']])
def test_subset_and_reordered_beta_price_like_the_full_vector(order):
    """Fails on the old all-factor covariance paired with a shorter or reordered beta."""
    panel = make_factor_driven_panel()
    beta = pd.Series({'Equity': 0.7, 'Rates': 0.0, 'Credit': 0.5, 'Commodities': 0.0})
    full = _price(*panel, beta=beta, theta=0.0, sigma_default=np.zeros((4, 4)))
    selected = _price(*panel, beta=beta.loc[order], theta=0.0,
                                   sigma_default=np.zeros((len(order), len(order))))
    np.testing.assert_allclose(selected.vintage_alpha.matf_alpha, full.vintage_alpha.matf_alpha,
                               rtol=0, atol=1e-10)
    assert all(sigma.shape == (len(order), len(order)) for sigma in selected.sigma_by_period.values())


def test_supplied_beta_covariance_shape_error_names_both_shapes():
    """Fails if an invalid seed covariance reaches matrix multiplication or is unused silently."""
    with pytest.raises(ValueError, match=r'shape \(4, 4\).*shape \(2, 2\)'):
        _price(*make_factor_driven_panel(), beta=pd.Series({'Credit': .5, 'Equity': .7}),
                            sigma_default=np.zeros((4, 4)))


def test_unused_missing_factor_does_not_block_supplied_subset():
    """Fails if an unused all-missing factor removes the selected factors' pricing window."""
    cf, navs, levels, rf = make_factor_driven_panel()
    beta = pd.Series({'Credit': .5, 'Equity': .7})
    levels['Rates'] = np.nan
    selected = _price(cf, navs, levels[beta.index], rf, beta=beta, theta=0.0)
    full = _price(cf, navs, levels, rf, beta=beta, theta=0.0)
    np.testing.assert_allclose(full.vintage_alpha.matf_alpha, selected.vintage_alpha.matf_alpha,
                               atol=1e-10, rtol=0)
    assert full.provenance['n_periods'] == selected.provenance['n_periods']


@pytest.mark.parametrize('gap', ['factor', 'rate', 'end', 'bad_rate', 'bad_level'])
def test_market_coverage_respects_selected_factors(gap: str) -> None:
    cf, navs, levels, rf = make_factor_driven_panel()
    beta = pd.Series({'Equity': .7, 'Credit': .5})
    levels['Rates'] = np.nan
    date = pd.Timestamp('2012-06-30')
    if gap == 'factor':
        levels = levels.loc[levels.index.to_period('Q') != date.to_period('Q')]
    elif gap == 'rate':
        rf = rf.drop(date)
    elif gap == 'bad_rate':
        rf.loc[date] = -1.
    elif gap == 'bad_level':
        levels.loc['2012-06-29', 'Equity'] = 0.
    else:
        levels = levels.loc[:'2012-04-03']
    result = _price(cf, navs, levels, rf, beta=beta, theta=0.)
    rows = result.vintage_alpha
    inside = (rows.first_call < date) & (rows.vintage_label.isin(
        navs.loc[navs.date >= date, 'vintage_label']))
    assert inside.any() and rows.loc[inside, 'matf_alpha'].isna().all()
    assert rows.loc[inside, 'failed_date'].eq(date).all()
    assert rows.loc[inside, 'reason'].eq('cash_rate' if 'rate' in gap else 'factor_level').all()
    assert result.provenance['coverage']['n_total'] == len(rows)


def test_missing_rate_is_not_a_zero_rate() -> None:
    cf, navs, levels, rf = make_factor_driven_panel()
    beta = pd.Series({'Credit': .5, 'Equity': .7})
    rf.loc['2012-06-30'] = 0.
    result = _price(cf, navs, levels, rf, beta=beta, theta=0.)
    trimmed = _price(cf, navs, levels, rf.iloc[1:], beta=beta, theta=0.)
    assert np.isfinite(result.cap_weighted_alpha)
    assert trimmed.cap_weighted_alpha == pytest.approx(result.cap_weighted_alpha, abs=1e-12)
    assert result.vintage_alpha.reason.eq('priced').all()


def test_stale_vintage_not_lifted_to_last_flow_date() -> None:
    cf, navs, levels, rf = make_factor_driven_panel()
    keep = (navs.vintage_label != 'Fund 1') | (navs.date < cf[cf.vintage_label == 'Fund 1'].date.max())
    result = _price(cf, navs[keep], levels, rf, beta=pd.Series({'Equity': .7}), theta=0.)
    row = result.vintage_alpha.set_index('vintage_label').loc['Fund 1']
    assert np.isnan(row.matf_alpha) and row.reason == 'stale_nav'


def test_dated_factorlasso_inputs_and_no_silent_fallback() -> None:
    cf, navs, levels, rf = make_factor_driven_panel()
    beta = pd.Series({'Equity': .7})
    supplied = {date: pd.DataFrame([[.002]], index=beta.index, columns=beta.index) for date in rf.index}
    kwargs = dict(beta=beta, theta=0., sigma_by_period=supplied, sigma_default=np.zeros((1, 1)))
    result = estimate_matf_alpha(cf, navs, levels, rf, **kwargs)
    assert np.isfinite(result.cap_weighted_alpha)
    assert result.provenance['covariance_source'] == 'supplied'
    date = cf.date.min()
    supplied.pop(date)
    failed = estimate_matf_alpha(cf, navs, levels, rf, **kwargs).vintage_alpha.iloc[0]
    assert np.isnan(failed.matf_alpha) and failed.reason == 'missing_covariance'
    supplied[date] = pd.DataFrame([[.002]], index=['Other'], columns=['Other'])
    with pytest.raises(ValueError, match='labels'):
        estimate_matf_alpha(cf, navs, levels, rf, **kwargs)


def test_interior_level_gap_does_not_create_flat_returns() -> None:
    from privateassets.matf._estimator import _deflator_panel
    from privateassets.matf import matf_deflator

    grid = pd.date_range('2020-03-31', periods=4, freq='QE')
    levels = pd.DataFrame({'A': [100., 110., 121., 133.1]}, index=grid)

    def growth(observed: pd.DataFrame, start: int) -> float:
        dates, logs, cash = _deflator_panel(observed, pd.Series(0., index=grid), ['A'])
        return matf_deflator([grid[-1]], grid[start], logs, cash, dates,
                             np.ones(1), sigma_default=np.zeros((1, 1)))[0]

    assert growth(levels, 0) == pytest.approx(1.331)
    assert np.isnan(growth(levels.drop(grid[1]), 0))
    assert growth(levels.drop(grid[1]), 2) == pytest.approx(1.1)


def test_no_marks_keeps_unknown_rows_and_reconciles_capital() -> None:
    cf, navs, levels, rf = make_factor_driven_panel()
    matrix = pd.DataFrame([[.001]], index=['Equity'], columns=['Equity'])
    result = estimate_matf_alpha(cf, navs.iloc[:0], levels, rf, beta=pd.Series({'Equity': .7}),
                                 sigma_by_period=dict.fromkeys(rf.index, matrix))
    assert result.vintage_alpha.reason.eq('missing_nav').all()
    assert result.n_mature == 0 and np.isnan(result.cap_weighted_alpha)
    summary = result.provenance['coverage']
    assert summary['capital_coverage'] == 0 and summary['n_excluded'] == cf.fund.nunique()
    assert summary['excluded_contributions'] == pytest.approx(-cf[cf.amount < 0].amount.sum())


def test_supplied_provider_rejection_and_lookahead() -> None:
    cf, navs, levels, rf = make_factor_driven_panel()
    matrix = pd.DataFrame([[.001]], index=['Equity'], columns=['Equity'])
    for metadata in ({'units': 'annual'}, {'as_of': rf.index[-1]}, {'validated': False}):
        matrix.attrs = metadata
        with pytest.raises(ValueError, match='covariance'):
            estimate_matf_alpha(cf, navs, levels, rf, beta=pd.Series({'Equity': .7}), theta=0.,
                                sigma_by_period={rf.index[0]: matrix})
