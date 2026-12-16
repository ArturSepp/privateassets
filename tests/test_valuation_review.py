"""Independent decision-date valuation checks."""
import numpy as np
import pandas as pd
import pytest

from privateassets import matf


def example() -> tuple:
    dates = pd.date_range('2019-12-31', periods=3, freq='YE')
    cf = pd.DataFrame(dict(date=dates[:2], amount=[-100., 20.], event_id=['a', 'b'],
                           fund='F', vintage_label='F', kind=['contribution', 'distribution']))
    navs = pd.DataFrame(dict(fund='F', vintage_label='F', date=dates[0],
                             received_at=[dates[0], dates[0]], revised_at=[pd.NaT, dates[-1]],
                             nav=[100., 250.], rights='common', currency='USD', fee_basis='net'))
    kwargs = dict(cutoff=dates[1], valuation_date=dates[1],
                  benchmark=pd.Series(100., index=dates), matf_levels=pd.Series(1., index=dates),
                  low=70., base=80., high=90., debt=40., advance_rate=.5,
                  owner='Reviewer', deadline=dates[-1], evidence='Updated debt statement')
    return cf, navs, kwargs


@pytest.mark.parametrize('hurdle', [0., .08, -.1])
def test_switching_nav_reprices_to_zero_adjusted_pv(hurdle: float) -> None:
    dates = pd.to_datetime(['2019-03-01', '2020-12-04', '2023-10-01'])
    d = np.array([1., 1.17, 1.4])
    value = matf.break_even_nav(dates, [-100., 20.], d, hurdle=hurdle)
    years = (dates - dates[0]).days.to_numpy() / 365.25
    assert sum(np.r_[-100., 20., value] / d / (1 + hurdle)**years) == pytest.approx(0., abs=1e-11)


def test_switching_value_can_be_negative_and_does_not_select_an_irr() -> None:
    dates = pd.date_range('2018-12-31', periods=4, freq='YE')
    assert matf.break_even_nav(dates[:3], [-100., 120.], np.ones(3)) == -20.
    assert matf.break_even_nav(dates, [-100., 230., -132.], np.ones(4)) == pytest.approx(2.)
    for invalid in ([1., np.nan, 1.], [1., 0., 1.], [1., 2.]):
        with pytest.raises(ValueError):
            matf.break_even_nav(dates[:3], [-100., 20.], invalid)
    with pytest.raises(ValueError, match='hurdle'):
        matf.break_even_nav(dates[:3], [-100., 20.], np.ones(3), hurdle=-1.)


def test_range_is_frozen_and_bridge_reconciles() -> None:
    cf, marks, kw = example()
    table = matf.valuation_range(cf, marks, **kw)
    pd.testing.assert_frame_equal(table, matf.valuation_range(cf, marks.iloc[:1], **kw))
    assert table.reported_nav.eq(100).all() and table.cash_only_nav.eq(80).all()
    assert table.direct_switch.eq(80.).all() and table.matf_switch.eq(80.).all()
    np.testing.assert_allclose(table.TVPI, [.9, 1., 1.1])
    np.testing.assert_allclose(table.collateral_headroom, [-5., 0., 5.])
    np.testing.assert_allclose(table.unexplained, [-10., 0., 10.])
    assert table.loc['base', 'matf_alpha'] == pytest.approx(0., abs=1e-8)
    assert table.loc['low', 'action'] != table.loc['high', 'action']
    assert table.decision_changes.all() and table.owner.eq('Reviewer').all()
    moved = matf.valuation_range(cf, marks, operations=4., repricing=-1., financing=-1., fx=1., **kw)
    assert moved.loc['base', 'unexplained'] == -3.


def test_receipts_revisions_and_identity_are_not_interchangeable() -> None:
    cf, navs, kw = example()
    late = cf.iloc[-1:].assign(received_at='2024-01-02', amount=500.)
    original = matf.valuation_range(cf, navs, **kw)
    cf['received_at'] = cf.date
    pd.testing.assert_frame_equal(matf.valuation_range(pd.concat([cf, late]), navs, **kw), original)
    with pytest.raises(ValueError, match='rights'):
        matf.valuation_range(cf.assign(rights='preferred'), navs, **kw)
    with pytest.raises(ValueError, match='available'):
        matf.valuation_range(cf, navs.assign(received_at=pd.Timestamp('2025-01-01')), **kw)
    with pytest.raises(ValueError, match='quote'):
        matf.valuation_range(cf, navs, **{**kw, 'benchmark': kw['benchmark'].iloc[1:]})


def test_cash_correction_moving_beyond_valuation_does_not_revive_old_flow() -> None:
    cf, marks, kw = example()
    end = kw['valuation_date']
    cf['received_at'] = cf.date
    changed = cf.iloc[-1:].assign(date=end + pd.Timedelta(days=4), revised_at=end + pd.Timedelta(days=1))
    cash, _ = matf.as_of_ledger(pd.concat([cf, changed]), marks, cutoff=end + pd.Timedelta(days=5),
                                valuation_date=end)
    assert cash.amount.to_list() == [-100.]


def test_dealing_transfers_conserve_wealth() -> None:
    cf, navs, kw = example()
    rows = matf.valuation_range(cf, navs, **kw, units=10., subscriptions=2., redemptions=1.)
    trades = rows[['incoming_transfer', 'redeeming_transfer', 'continuing_transfer']]
    np.testing.assert_allclose(trades.sum(axis=1), 0.)
    np.testing.assert_allclose(trades.loc['base'], 0.)
    assert trades.loc['low', 'incoming_transfer'] == 2.


def test_maturity_policies_expose_realised_losses() -> None:
    stats = pd.DataFrame(dict(contributions=[100., 100.], distributions=[90., 60.],
                              rvpi_nav=[80., 0.], matf_alpha=[.1, -.2]))
    table = matf.maturity_comparison(stats)
    assert table.loc['dpi', 'excluded_losses'] == 1
    assert table.loc['low_residual', 'alpha'] == -.2
    assert table.loc['all', 'alpha'] == pytest.approx(-.05)
    assert table.loc['realised_share', 'alpha'] == pytest.approx((.1 * 90 / 170 - .2) / (90 / 170 + 1))


def test_review_rejects_future_parameters_or_premia() -> None:
    cf, navs, kw = example()
    end = kw['cutoff']
    grid = pd.date_range(cf.date.min(), end, freq='QE')
    beta = pd.Series({'A': 1.})
    levels = pd.DataFrame({'A': 100.}, index=grid)
    matrices = {t: pd.DataFrame([[.01]], index=['A'], columns=['A']) for t in grid}
    args = dict(valuation_date=end, cutoff=end, benchmark=kw['benchmark'], benchmark_id='cash',
                beta=beta, beta_as_of=grid[0], beta_source='committee', premia=beta * .05, premia_as_of=end,
                sigma_by_period=matrices, admission=.5, seed=17)
    for field in ('beta_as_of', 'premia_as_of'):
        with pytest.raises(ValueError, match='cutoff'):
            matf.freeze_matf_review(cf, navs, levels, pd.Series(0., index=grid),
                                    **{**args, field: end + pd.Timedelta(days=1)})
    review = matf.freeze_matf_review(cf, navs, levels, pd.Series(0., index=grid), **args)
    assert review.inputs['beta'] == {'A': 1.} and review.inputs['seed'] == 17
    assert review.inputs['beta_source'] == 'committee'
    assert review.effective_from > end
    assert review.inputs['covariance_id']
    args = {k: v for k, v in kw.items() if k not in ['valuation_date', 'cutoff', 'benchmark', 'matf_levels']}
    result = review.valuation_range('F', **args)
    assert result.matf_switch.eq(80).all()
    assert result.decision_id.nunique() == 1 and result.debt.eq(40.).all()
    changed = review.valuation_range('F', **{**args, 'debt': 41.})
    assert changed.review_id.equals(result.review_id)
    assert changed.decision_id.iloc[0] != result.decision_id.iloc[0]
    assert changed.loc['base', 'action'] == 'review'
    beta.iloc[0] = 8.
    assert review.inputs['beta']['A'] == 1.


def test_fitted_review_excludes_future_data_and_backdated_releases() -> None:
    pytest.importorskip('factorlasso')
    from tests.synthetic_data import make_factor_driven_panel

    cf, navs, levels, rates = make_factor_driven_panel()
    end = pd.Timestamp('2016-12-31')
    navs = navs.assign(received_at=navs.date, rights='common', currency='USD', fee_basis='net')
    kwargs = dict(valuation_date=end, cutoff=end, benchmark=levels.Equity, benchmark_id='Equity',
                  premia=pd.Series(.05, index=levels.columns), premia_as_of=end, admission=.25, seed=9)
    early = matf.freeze_matf_review(cf[cf.date <= end], navs[navs.date <= end],
                                    levels.loc[:end], rates.loc[:end], **kwargs)
    revision = navs.iloc[:1].assign(nav=999., revised_at=end + pd.Timedelta(days=5))
    later = matf.freeze_matf_review(cf, pd.concat([navs, revision]), levels, rates, **kwargs)
    assert early == later
    details = early.inputs['covariance_receipt']['results'][end.isoformat()]
    assert details['provider_version'] == early.inputs['factorlasso_version']
    assert pd.Timestamp(details['last_observation']) == levels.loc[:end].index[-1] < end
    assert details['validated'] and details['scale'] == 3
    assert len(details['result_id']) == len(details['input_id']) == 64
    assert details['model_id'] == 'matf_ewma' and details['min_eigenvalue'] >= -1e-12
    assert early.inputs['beta_source'] == 'fitted'
    assert early.inputs['admitted_alpha'] == pytest.approx(.25 * early.inputs['raw_alpha'])
    mark = navs.loc[(navs.fund == 'Fund 2') & (navs.date == end), 'nav'].item()
    cases = dict(low=.9 * mark, base=mark, high=1.1 * mark)
    terms = dict(**cases, owner='Valuation', deadline=end + pd.Timedelta(days=10),
                 evidence='Confirm operating performance')
    price = early.valuation_range('Fund 2', **terms)
    pd.testing.assert_frame_equal(price, later.valuation_range('Fund 2', **terms))
    refit = early.refit_sensitivity('Fund 2', **cases)
    assert refit.at['base', 'refit_alpha'] == pytest.approx(price.at['base', 'matf_alpha'])
    assert refit.theta.nunique() > 1
    # Even if the most recent released ledger is September, December is the scenario endpoint.
    previous = pd.Timestamp('2016-09-30')
    stale = matf.freeze_matf_review(cf[cf.date <= previous], navs[navs.date <= previous],
                                   levels, rates, **kwargs)
    carried = stale.valuation_range('Fund 2', **terms)
    assert carried.mark_date.eq(previous).all()
    assert carried.valuation_date.eq(end).all()
    full = matf.estimate_matf_alpha(cf, navs, levels, rates)
    assert not np.allclose(full.betas.beta, list(early.inputs['beta'].values()))


def test_late_revision_does_not_require_relabelling_original_cash() -> None:
    cash, marks, kw = example()
    late = cash.tail(1).assign(received_at=kw['deadline'], amount=19.)
    expected = matf.valuation_range(cash, marks, **kw)
    combined = pd.concat([cash, late])
    pd.testing.assert_frame_equal(matf.valuation_range(combined, marks, **kw), expected)
    updated, _ = matf.as_of_ledger(combined, marks, cutoff=kw['deadline'],
                                   valuation_date=kw['valuation_date'])
    assert updated.amount.tolist() == [-100., 19.]
