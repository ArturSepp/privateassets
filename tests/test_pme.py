"""Tests for the classical single-benchmark PME measures."""

# packages
import numpy as np
import pandas as pd
import pytest
# qis / project
from privateassets.matf import (
    cap_weighted_aggregates,
    cf_with_terminal_for_vintage,
    compute_vintage_stats,
    direct_alpha,
    ks_pme,
    long_nickels_pme,
    load_cash_flows,
    load_navs,
    vintage_direct_alpha,
    xirr,
)
from tests.synthetic_data import make_cash_flows


def test_xirr_recovers_a_known_rate():
    """A doubling over one calendar year is a 100% IRR, on an ACT/365.25 count.

    2020 is a leap year, so the horizon is 366/365.25 years and the exact answer
    is 2**(365.25/366) - 1. Pinning the day count is the point of the test: the
    convention is stated, not implied.
    """
    dates = pd.Series([pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    amounts = pd.Series([-100.0, 200.0])
    expected = 2.0 ** (365.25 / 366.0) - 1.0
    assert xirr(dates, amounts) == pytest.approx(expected, rel=1e-6)
    assert expected == pytest.approx(0.99716, abs=1e-5)


def test_xirr_matches_compounded_growth():
    """A 3x over exactly 4 years is 3**0.25 - 1."""
    dates = pd.Series([pd.Timestamp('2010-01-01'), pd.Timestamp('2014-01-01')])
    amounts = pd.Series([-1.0, 3.0])
    expected = 3.0 ** (365.25 / (4 * 365.25 + 1)) - 1.0
    assert xirr(dates, amounts) == pytest.approx(expected, rel=1e-3)


def test_xirr_returns_nan_when_no_sign_change():
    """All-positive flows have no internal rate of return."""
    dates = pd.Series([pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    assert np.isnan(xirr(dates, pd.Series([100.0, 200.0])))


def test_xirr_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match='must align'):
        xirr(pd.Series([pd.Timestamp('2020-01-01')]), pd.Series([1.0, 2.0]))


def test_ks_pme_is_one_when_the_fund_tracks_the_benchmark():
    """A fund earning exactly the benchmark return has a PME of 1."""
    bench = pd.Series([100.0, 200.0],
                      index=[pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    dates = pd.Series([pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    amounts = pd.Series([-100.0, 200.0])
    pme = ks_pme(dates, amounts, rvpi_nav=0.0,
                 rvpi_date=pd.Timestamp('2021-01-01'), bench_idx=bench)
    assert pme == pytest.approx(1.0)


def test_ks_pme_above_one_when_the_fund_beats_the_benchmark():
    bench = pd.Series([100.0, 200.0],
                      index=[pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    dates = pd.Series([pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    pme = ks_pme(dates, pd.Series([-100.0, 300.0]), rvpi_nav=0.0,
                 rvpi_date=pd.Timestamp('2021-01-01'), bench_idx=bench)
    assert pme == pytest.approx(1.5)


def test_direct_alpha_is_zero_when_the_fund_tracks_the_benchmark():
    """Deflating by the benchmark leaves flows that net to zero at alpha = 0."""
    idx = pd.date_range('2015-12-31', periods=21, freq='QE')
    bench = pd.Series(100.0 * 1.02 ** np.arange(21), index=idx)
    dates = pd.Series([idx[0], idx[-1]])
    amounts = pd.Series([-100.0, 100.0 * float(bench.iloc[-1] / bench.iloc[0])])
    assert direct_alpha(dates, amounts, 0.0, idx[-1], bench) == pytest.approx(0.0, abs=1e-6)


def test_long_nickels_flags_a_negative_shadow_position():
    """Distributions outrunning the benchmark drive the shadow units negative."""
    idx = pd.date_range('2015-12-31', periods=9, freq='QE')
    bench = pd.Series(100.0 * 1.001 ** np.arange(9), index=idx)
    dates = pd.Series([idx[0], idx[2]])
    result = long_nickels_pme(dates, pd.Series([-10.0, 500.0]), 5.0, idx[-1], bench)
    assert result['shadow_negative'] is True
    assert np.isnan(result['ln_pme'])


def test_vintage_stats_multiples_are_internally_consistent():
    """TVPI is DPI plus RVPI, by construction."""
    cf, navs = make_cash_flows()
    stats = compute_vintage_stats(cf, navs)
    assert len(stats) == cf['fund'].nunique()
    assert np.allclose(stats['TVPI'], stats['DPI'] + stats['RVPI'])
    assert (stats['contributions'] > 0).all()


def test_vintage_stats_rejects_a_malformed_frame():
    with pytest.raises(ValueError, match='missing columns'):
        compute_vintage_stats(pd.DataFrame({'fund': ['a']}), pd.DataFrame())


def test_cap_weighted_aggregates_applies_the_dpi_gate():
    """The unrealised fund is excluded, so the mature count is one short."""
    cf, navs = make_cash_flows()
    stats = compute_vintage_stats(cf, navs)
    stats['KS_PME_BENCH'] = 1.2
    stats['Direct_Alpha_BENCH'] = 0.03
    agg = cap_weighted_aggregates(stats, ['BENCH'], dpi_threshold=0.8)
    assert agg.loc[0, 'n_mature_vintages'] == int((stats['DPI'] > 0.8).sum())
    assert agg.loc[0, 'cap_wtd_KS_PME'] == pytest.approx(1.2)


def test_cap_weighted_aggregates_rejects_a_missing_benchmark():
    cf, navs = make_cash_flows()
    stats = compute_vintage_stats(cf, navs)
    with pytest.raises(ValueError, match='missing columns'):
        cap_weighted_aggregates(stats, ['ABSENT'])


def test_terminal_date_is_appended_once():
    cf, navs = make_cash_flows()
    fund = cf['fund'].iloc[0]
    cf_g, rvpi_nav, rvpi_date, dates = cf_with_terminal_for_vintage(
        cf[cf['fund'] == fund], navs[navs['fund'] == fund])
    assert len(dates) == len(cf_g) + 1
    assert dates[-1] >= rvpi_date
    assert rvpi_nav > 0.0


def test_vintage_direct_alpha_matches_direct_alpha_on_a_benchmark_deflator():
    """The generalised solver reduces to Direct Alpha when the deflator is one index.

    This is the reduction that licenses calling the multi-factor measure a
    generalisation rather than a different statistic.
    """
    cf, navs = make_cash_flows()
    fund = cf['fund'].iloc[0]
    cf_g = cf[cf['fund'] == fund]
    nav_g = navs[navs['fund'] == fund]
    cf_v, rvpi_nav, rvpi_date, dates = cf_with_terminal_for_vintage(cf_g, nav_g)

    idx = pd.date_range('2000-12-31', '2026-12-31', freq='QE')
    bench = pd.Series(100.0 * 1.015 ** np.arange(len(idx)), index=idx)

    terminal = dates[-1]
    i_terminal = bench.asof(terminal)
    deflators = np.array([i_terminal / bench.asof(d) for d in dates])
    # The deflator convention is the reciprocal of the Direct Alpha scaling.
    generalised = vintage_direct_alpha(cf_v, rvpi_nav, dates, 1.0 / deflators)

    classical = direct_alpha(cf_v['date'], cf_v['amount'], rvpi_nav, rvpi_date, bench)
    assert generalised == pytest.approx(classical, abs=1e-4)


def test_vintage_direct_alpha_returns_nan_on_a_missing_deflator():
    """A single missing deflator invalidates the vintage rather than dropping a flow.

    Silently deleting a cash flow from the present value and solving on the
    survivors returns a number that looks like an alpha and is not one.
    """
    cf, navs = make_cash_flows()
    fund = cf['fund'].iloc[0]
    cf_v, rvpi_nav, _, dates = cf_with_terminal_for_vintage(
        cf[cf['fund'] == fund], navs[navs['fund'] == fund])
    deflators = np.ones(len(dates))
    deflators[3] = np.nan
    assert np.isnan(vintage_direct_alpha(cf_v, rvpi_nav, dates, deflators))


def test_vintage_direct_alpha_rejects_misaligned_deflators():
    cf, navs = make_cash_flows()
    fund = cf['fund'].iloc[0]
    cf_v, rvpi_nav, _, dates = cf_with_terminal_for_vintage(
        cf[cf['fund'] == fund], navs[navs['fund'] == fund])
    with pytest.raises(ValueError, match='must align'):
        vintage_direct_alpha(cf_v, rvpi_nav, dates, np.ones(len(dates) - 1))


def test_benchmark_measures_reject_misaligned_inputs():
    """Dates and amounts of different lengths raise rather than truncating.

    Silently zipping to the shorter of the two drops cash flows from the measure
    and returns a number that looks valid.
    """
    bench = pd.Series([100.0, 200.0],
                      index=[pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    dates = pd.Series([pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')])
    amounts = pd.Series([-100.0])
    for measure in (ks_pme, direct_alpha, long_nickels_pme):
        with pytest.raises(ValueError, match='must align'):
            measure(dates, amounts, 0.0, pd.Timestamp('2021-01-01'), bench)


def _ledger() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range('2020-12-31', periods=3, freq='YE')
    cf = pd.DataFrame(dict(fund='A', vintage_label='A', date=dates[[0, 2]],
                           amount=[-100., 20.], kind=['contribution', 'distribution']))
    nav = pd.DataFrame(dict(fund=['A'], vintage_label=['A'], date=[dates[1]], nav=[100.]))
    return cf, nav


def test_complete_flat_index_prices_all_calls() -> None:
    dates = pd.Series(pd.date_range('2020-12-31', periods=3, freq='YE'))
    args = dates, pd.Series([-80., -20., 110.]), 0., dates.iloc[-1], pd.Series(100., index=dates)
    assert ks_pme(*args) == pytest.approx(1.1)
    growth = (np.sqrt(20**2 + 4 * 80 * 110) - 20) / 160
    assert direct_alpha(*args) == pytest.approx(growth ** (365.25 / 365) - 1, abs=1e-8)
    assert long_nickels_pme(*args)['shadow_negative'] is True


@pytest.mark.parametrize('bad', [None, 0., -1., np.nan, np.inf])
def test_late_index_invalidates_whole_vintage(bad: float | None) -> None:
    dates = pd.Series(pd.date_range('2020-12-31', periods=3, freq='YE'))
    bench = pd.Series(100., index=dates)
    if bad is None:
        bench = bench.iloc[1:]
    else:
        bench.iloc[1] = bad
    args = dates, pd.Series([-80., -20., 110.]), 0., dates.iloc[-1], bench
    assert np.isnan(ks_pme(*args))
    assert np.isnan(direct_alpha(*args))
    shadow = long_nickels_pme(*args)
    assert np.isnan(shadow['ln_pme']) and np.isnan(shadow['shadow_nav'])
    assert shadow['shadow_negative'] is False


def test_bad_quote_is_distinct_from_nontrading_day() -> None:
    cf, nav = _ledger()
    terminal = cf.date.max()
    close = pd.Series(100., index=[cf.date.min(), terminal - pd.Timedelta(days=3)])
    args = cf.date, cf.amount, 80., terminal
    with pytest.raises(ValueError, match='unique'):
        ks_pme(*args, pd.concat([close, close]))
    assert ks_pme(*args, close, max_quote_age_days=3) == pytest.approx(1.)
    assert np.isnan(ks_pme(*args, close, max_quote_age_days=2))
    assert np.isnan(direct_alpha(*args, close, max_quote_age_days=2))
    assert np.isnan(long_nickels_pme(*args, close, max_quote_age_days=2)['shadow_nav'])
    later = terminal + pd.Timedelta(days=1)
    assert np.isnan(ks_pme(cf.date, cf.amount, 80., later, close, max_quote_age_days=3))


def test_distribution_after_last_nav() -> None:
    cf, nav = _ledger()
    stale = compute_vintage_stats(cf, nav).iloc[0]
    assert np.isnan(stale.TVPI) and np.isnan(stale.calc_net_IRR)
    assert stale.DPI == .2 and stale.last_nav_date == nav.date.iloc[0]
    assert stale.terminal_status == 'stale_nav' and stale.reported_nav == 100.
    assert np.isnan(cf_with_terminal_for_vintage(cf, nav)[1])
    flat = pd.Series(100., index=cf.date)
    assert np.isnan(ks_pme(cf.date, cf.amount, 100., nav.date.iloc[0], flat))
    fresh = compute_vintage_stats(cf, nav.assign(date=cf.date.max(), nav=80.)).iloc[0]
    assert fresh.TVPI == 1. and fresh.calc_net_IRR == pytest.approx(0., abs=1e-8)


def test_missing_zero_and_liquidated_are_distinct() -> None:
    cf, nav = _ledger()
    unknown = compute_vintage_stats(cf, nav.iloc[:0]).iloc[0]
    assert np.isnan(unknown.TVPI) and pd.isna(unknown.last_nav_date)
    zero = compute_vintage_stats(cf, nav.assign(date=cf.date.max(), nav=0.)).iloc[0]
    assert zero.TVPI == .2 and zero.terminal_status == 'zero_nav'
    loss = compute_vintage_stats(cf.iloc[:1], nav.assign(nav=0., status='liquidated')).iloc[0]
    assert loss.TVPI == 0. and np.isnan(loss.calc_net_IRR) and loss.terminal_status == 'liquidated'


def test_terminal_receipt_exactly_once() -> None:
    cf, nav = _ledger()
    mark = nav.assign(date=cf.date.max(), nav=80.)
    booked = pd.concat([cf, cf.iloc[-1:].assign(amount=80., kind='terminal_receipt')])
    assert cf_with_terminal_for_vintage(booked, mark)[1] == 0.
    stats = compute_vintage_stats(booked, nav.iloc[:0]).iloc[0]
    assert stats.TVPI == 1. and stats.terminal_status == 'settled'
    with pytest.raises(ValueError, match='duplicate'):
        compute_vintage_stats(cf, pd.concat([mark, mark]))
    with pytest.raises(ValueError, match='vintage'):
        compute_vintage_stats(cf, mark.assign(vintage_label='other'))


def test_benchmark_batch_records_excluded_call_and_quote_dates() -> None:
    cf, nav = _ledger()
    bench = pd.Series(100., index=cf.date.iloc[1:])
    row = compute_vintage_stats(cf, nav.assign(date=cf.date.max(), nav=80.),
                                benchmarks={'M': bench}).iloc[0]
    assert np.isnan(row.KS_PME_M) and np.isnan(row.Direct_Alpha_M)
    assert row.reason_M == 'missing_quote' and row.failed_date_M == cf.date.min()
    assert row.excluded_call_M == 100. and pd.isna(row.quote_dates_M[0])
    assert row.quote_dates_M[-1] == cf.date.max()


def test_coverage_counts_policy_and_numerical_exclusions_once() -> None:
    stats = pd.DataFrame(dict(contributions=[50., 30., 20.], DPI=[1., .800001, 1.],
                              KS_PME_M=[1., 2., np.inf], Direct_Alpha_M=[.1, .2, .4]))
    agg = cap_weighted_aggregates(stats, ['M']).iloc[0]
    assert agg.n_mature_vintages == 2 and agg.total_contributions == 80.
    assert agg.n_excluded == 1 and agg.excluded_contributions == 20.
    assert agg.capital_coverage == .8 and agg.n_KS_PME == 2 and agg.n_Direct_Alpha == 3
    assert agg.cap_wtd_Direct_Alpha == pytest.approx(.1375)
    empty = cap_weighted_aggregates(stats.assign(DPI=.8), ['M']).iloc[0]
    assert empty.capital_coverage == 0. and np.isnan(empty.cap_wtd_KS_PME)
    assert empty.n_excluded == empty.n_policy == 3


@pytest.mark.parametrize('reader, field', [(load_cash_flows, 'Cash Flow Amount'),
                                            (load_navs, 'Net Asset Value Amount')])
def test_workbook_rejects_populated_rows_with_bad_dates(reader, field, monkeypatch) -> None:
    workbook = pd.DataFrame({'Fund Name': ['A'], 'Date': ['bad'], field: [1.]})
    monkeypatch.setattr(pd, 'read_excel', lambda *args, **kwargs: workbook.copy())
    with pytest.raises(ValueError, match='row 2'):
        reader('unused.xlsx')
    workbook['Date'] = '2020-01-01'
    workbook[field] = np.inf
    with pytest.raises(ValueError, match='row 2'):
        reader('unused.xlsx')


def test_empty_benchmark_cannot_price_any_flow() -> None:
    cf, _ = _ledger()
    assert np.isnan(ks_pme(cf.date, cf.amount, 80., cf.date.max(), pd.Series(dtype=float,
                                                                           index=pd.DatetimeIndex([]))))


def test_duplicate_receipts_and_pre_settlement_nav_are_not_prices() -> None:
    cf, nav = _ledger()
    mark = nav.assign(date=cf.date.max(), nav=80.)
    receipt = cf.iloc[-1:].assign(amount=80., kind='terminal_receipt')
    with pytest.raises(ValueError, match='terminal_receipt'):
        compute_vintage_stats(pd.concat([cf, receipt, receipt]), mark.iloc[:0])
    with pytest.raises(ValueError, match='post_settlement'):
        compute_vintage_stats(cf, mark.assign(status='pre_settlement'))


def test_holiday_close_and_same_day_gross_calls_are_order_independent() -> None:
    cf, nav = _ledger()
    call = cf.iloc[-1:].assign(amount=-10., kind='contribution')
    data = pd.concat([cf, call])
    mark = nav.assign(date=cf.date.max(), nav=90.)
    index = pd.Series(100., index=[cf.date.min(), cf.date.max() - pd.Timedelta(days=2)])
    for ledger in (data, data.iloc[::-1]):
        row = compute_vintage_stats(ledger, mark, benchmarks={'T': index}, max_quote_age_days=3).iloc[0]
        assert row.KS_PME_T == 1. and row.quote_ages_days_T[-1] == 2
        assert row.contributions == 110. and row.distributions == 20.
