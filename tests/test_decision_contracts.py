"""Independent cross-path checks for pricing, selection and downstream reporting."""
import numpy as np
import pandas as pd
import pytest

from privateassets import matf

GRID = pd.date_range('2020-03-31', periods=4, freq='QE')


def ledger() -> tuple:
    cash = pd.DataFrame(dict(fund='A', vintage_label='A', date=GRID[[0, 3]],
                             amount=[-100., 20.], kind=['contribution', 'distribution']))
    marks = pd.DataFrame(dict(fund='A', vintage_label='A', date=GRID, received_at=GRID,
                              rights='common', currency='USD', fee_basis='net', nav=[100., 100., 100., 80.]))
    return cash, marks


def fixed() -> tuple:
    levels = pd.DataFrame({'X': 1.}, index=GRID)
    rates = pd.Series(0., index=GRID)
    beta = pd.Series({'X': 1.})
    path = {d: pd.DataFrame([[.01]], index=['X'], columns=['X']) for d in GRID}
    return levels, rates, beta, path


def test_equal_timestamp_is_one_shadow_settlement_with_two_gross_legs() -> None:
    cf, nav = ledger()
    cf.loc[1, 'date'] = cf.date.iloc[0]
    index = pd.Series(1., index=GRID)
    for order in (cf, cf.iloc[::-1]):
        result = matf.long_nickels_pme(order.date, order.amount, 80., GRID[-1], index)
        assert not result['shadow_negative'] and result['shadow_nav'] == pytest.approx(80.)
        row = matf.compute_vintage_stats(order, nav, benchmarks={'X': index}).iloc[0]
        assert row.contributions == 100. and row.distributions == 20.
        assert row.KS_PME_X == 1. and row.LN_PME_X == 1.


def test_same_day_terminal_booking_does_not_double_fitted_returns() -> None:
    cash, nav = ledger()
    receipt = cash.iloc[-1:].assign(kind='terminal_receipt', amount=80.)
    settled = pd.concat([cash, receipt], ignore_index=True)
    for dated in (False, True):
        returns, _ = matf.nav_implied_returns(settled, nav, dated=dated)
        assert returns.iloc[-1, 0] == pytest.approx(0.)
    assert matf.compute_vintage_stats(settled, nav).iloc[0].TVPI == 1.


def test_unresolved_intermediate_nav_cannot_feed_a_loading_fit() -> None:
    cash, nav = ledger()
    nav['status'] = 'post_settlement'
    nav.loc[1, 'status'] = 'pre_settlement'
    cash.loc[1, 'date'] = GRID[1]
    with pytest.raises(ValueError, match='settlement'):
        matf.nav_implied_returns(cash, nav)


def test_pairwise_and_common_comparisons_reconcile_separately() -> None:
    stats = pd.DataFrame(dict(contributions=[50., 30., 20.], DPI=1., KS_PME_A=[2., 1., np.nan],
                              Direct_Alpha_A=[.2, .1, .4], KS_PME_B=[1.5, np.nan, 1.],
                              Direct_Alpha_B=[.3, np.nan, .5], LN_PME_A=[1., np.nan, np.nan]))
    results = matf.cap_weighted_aggregates(stats, ['A', 'B'])
    np.testing.assert_allclose(results.capital_coverage, [.8, .7])
    assert results.common_n_eligible.eq(1).all()
    assert results.common_capital_coverage.eq(.5).all()
    np.testing.assert_allclose(results.common_cap_wtd_Direct_Alpha, [.2, .3])
    assert results.LN_PME_coverage.iloc[0] == .5
    stats.loc[0, 'KS_PME_A'] = np.nan
    empty = matf.cap_weighted_aggregates(stats, ['A', 'B'])
    assert empty.common_n_eligible.eq(0).all()
    assert empty.common_cap_wtd_KS_PME.isna().all()


def test_explicitly_missing_month_end_is_not_a_prior_close() -> None:
    levels = pd.DataFrame({'X': [100., 101., np.nan, 102., 104.]},
                          index=pd.to_datetime(['2020-01-31', '2020-02-27', '2020-02-28',
                                                '2020-03-31', '2020-04-30']))
    result = matf.factor_monthly_log_returns(levels)
    assert result.index.equals(pd.date_range('2020-02-29', periods=3, freq='ME'))
    assert result.X.iloc[:2].isna().all()
    assert result.X.iloc[2] == pytest.approx(np.log(104 / 102))


@pytest.mark.parametrize('attrs', [{'validated': 'False'}, {'validated': np.nan},
                                   {'status': 'rejected'}, {'last_observation': GRID[-1]}])
def test_invalid_provider_receipts_are_never_treated_as_approval(attrs: dict) -> None:
    cash, nav = ledger()
    levels, rates, beta, path = fixed()
    path[GRID[0]].attrs.update(attrs)
    with pytest.raises(ValueError, match='covariance'):
        matf.estimate_matf_alpha(cash, nav, levels, rates, beta=beta, theta=0., sigma_by_period=path)


def test_partial_quarter_and_provider_vintage_are_auditable() -> None:
    cf, marks = ledger()
    levels, rates, beta, path = fixed()
    end = GRID[-1] + pd.Timedelta(days=5)
    marks = pd.concat([marks, marks.tail(1).assign(date=end, received_at=end)], ignore_index=True)
    path[GRID[-1]].attrs.update(result_id='v1', validated=True, last_observation=GRID[-1])
    args = dict(cutoff=end, valuation_date=end, benchmark=levels.X, benchmark_id='cash',
                premia=beta * .05, premia_as_of=GRID[0], beta=beta, beta_as_of=GRID[0],
                beta_source='prior', admission=.5, sigma_by_period=path)
    a = matf.freeze_matf_review(cf, marks, levels, rates, **args)
    row = a.inputs['vintage_alpha'][0]
    assert row['partial_quarter'] and pd.Timestamp(row['market_cutoff']) == GRID[-1]
    receipt = a.inputs['covariance_receipt']
    assert receipt['results'][GRID[-1].isoformat()]['result_id'] == 'v1'
    path[GRID[-1]].attrs['result_id'] = 'v2'
    b = matf.freeze_matf_review(cf, marks, levels, rates, **args)
    assert a.identifier != b.identifier
    assert a.inputs['covariance_id'] != b.inputs['covariance_id']
    assert a.inputs['beta'] == b.inputs['beta']


def test_settled_receipt_and_real_loss_remain_visible_in_coverage() -> None:
    cf, nav = ledger()
    cf.loc[1, 'amount'] = 120.
    row = matf.compute_vintage_stats(cf, nav.assign(nav=0.),
                                     benchmarks={'X': pd.Series(1., index=GRID)}).iloc[0]
    assert row.ln_reason_X == 'negative_shadow' and row.reason_X == 'priced'
    assert not row.quote_age_checked_X
