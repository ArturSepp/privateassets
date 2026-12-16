"""
privateassets.matf._pme — classical PME measures and cash-flow containers.

Single-benchmark Public Market Equivalent measures: KS-PME (Kaplan-Schoar 2005),
Direct Alpha (Gredil-Griffiths-Stucke 2014), and Long-Nickels. Plus XIRR,
per-vintage statistics, capital-weighted aggregation, and the cash-flow and NAV
readers the estimator consumes.

All measures take a benchmark index level series and a tidy cash-flow frame. No
input data ships with the package. See DATA_README.md.
"""

# packages
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from scipy.optimize import brentq
from typing import Callable, Dict, List, Optional, Tuple, Union

# qis / project
from privateassets.matf._ledger import coverage, terminal, validated_ledger

# Column names of the tidy cash-flow and NAV frames every function here consumes.
CF_COLUMNS = ['fund', 'vintage_label', 'date', 'amount', 'kind']
NAV_COLUMNS = ['fund', 'vintage_label', 'date', 'nav']


def _canonical_fund_name(s: str) -> str:
    """collapse whitespace and normalise the legal suffix of a fund name."""
    s = ' '.join(str(s).strip().split())
    return s.replace(', LP', ', L.P.')


def _short_label(fund_name: str) -> str:
    """drop the legal suffix to give a compact vintage label."""
    return fund_name.replace(', L.P.', '').strip()


def _workbook_rows(df: pd.DataFrame, fund: str, date: str, amount: str, is_nav: bool) -> pd.DataFrame:
    """retain missing marks and reject partially unreadable ledger entries at source."""
    df = df.replace(r'^\s*$', np.nan, regex=True).dropna(subset=[fund, date, amount], how='all').copy()
    dates = pd.to_datetime(df[date], errors='coerce')
    values = pd.to_numeric(df[amount], errors='coerce').astype(float)
    invalid = df[fund].isna() | dates.isna() | (~np.isfinite(values) & df[amount].notna())
    invalid |= (values < 0.) if is_nav else values.isna()
    if 'event_id' in df:
        invalid |= df.event_id.notna() & df.duplicated([fund, 'event_id'])
    if invalid.any():
        i = df.index[invalid][0]
        raise ValueError(f"row {i + 2}: invalid or duplicate entry for {df.at[i, fund]!r}, "
                         f"{date}={df.at[i, date]!r}, {amount}={df.at[i, amount]!r}")
    df[date] = dates
    df[amount] = values
    return df


def load_cash_flows(path: Union[str, Path],
                    sheet: str = 'Fund Net Cash Flows',  # workbook sheet holding dated LP cash flows
                    fund_col: str = 'Fund Name',  # column carrying the fund identifier
                    date_col: str = 'Date',  # column carrying the cash-flow date
                    amount_col: str = 'Cash Flow Amount',  # signed amount, contributions negative
                    canonicalizer: Optional[Callable[[str], str]] = None,  # default: _canonical_fund_name
                    labeler: Optional[Callable[[str], str]] = None,  # default: _short_label
                    ) -> pd.DataFrame:
    """read a cash-flow workbook into the tidy long frame the measures consume.

    Args:
        path: workbook to read.
        sheet: sheet name holding the cash flows.
        fund_col: column carrying the fund identifier.
        date_col: column carrying the cash-flow date.
        amount_col: column carrying the signed amount. Contributions are negative
            (LP outflow) and distributions positive (LP inflow).
        canonicalizer: maps a raw fund name to its canonical form.
        labeler: maps a canonical fund name to a compact vintage label.

    Returns:
        DataFrame with columns ``CF_COLUMNS``, sorted by fund then date.

    Raises:
        ValueError: if a required column is absent from the sheet.
    """
    canon = canonicalizer if canonicalizer is not None else _canonical_fund_name
    label = labeler if labeler is not None else _short_label
    df = pd.read_excel(path, sheet_name=sheet, keep_default_na=False)
    missing = [c for c in (fund_col, date_col, amount_col) if c not in df.columns]
    if missing:
        raise ValueError(f"sheet {sheet!r} of {path} is missing columns {missing}; "
                         f"got {list(df.columns)}")
    df = _workbook_rows(df, fund_col, date_col, amount_col, False)
    df['fund'] = df[fund_col].apply(canon)
    df['vintage_label'] = df['fund'].apply(label)
    df['date'] = df[date_col]
    df['amount'] = df[amount_col].astype(float)
    df['kind'] = np.where(df['amount'] < 0, 'contribution', 'distribution')
    return df[CF_COLUMNS].sort_values(['fund', 'date']).reset_index(drop=True)


def load_navs(path: Union[str, Path],
              sheet: str = 'Fund Net Asset Values',  # workbook sheet holding reported NAVs
              fund_col: str = 'Fund Name',  # column carrying the fund identifier
              date_col: str = 'Date',  # column carrying the NAV observation date
              nav_col: str = 'Net Asset Value Amount',  # column carrying the reported NAV
              canonicalizer: Optional[Callable[[str], str]] = None,  # default: _canonical_fund_name
              labeler: Optional[Callable[[str], str]] = None,  # default: _short_label
              ) -> pd.DataFrame:
    """read a NAV workbook into the tidy long frame the measures consume.

    Args:
        path: workbook to read.
        sheet: sheet name holding the NAVs.
        fund_col: column carrying the fund identifier.
        date_col: column carrying the NAV observation date.
        nav_col: column carrying the reported NAV.
        canonicalizer: maps a raw fund name to its canonical form.
        labeler: maps a canonical fund name to a compact vintage label.

    Returns:
        DataFrame with columns ``NAV_COLUMNS``, sorted by fund then date.

    Raises:
        ValueError: if a required column is absent from the sheet.
    """
    canon = canonicalizer if canonicalizer is not None else _canonical_fund_name
    label = labeler if labeler is not None else _short_label
    df = pd.read_excel(path, sheet_name=sheet, keep_default_na=False)
    missing = [c for c in (fund_col, date_col, nav_col) if c not in df.columns]
    if missing:
        raise ValueError(f"sheet {sheet!r} of {path} is missing columns {missing}; "
                         f"got {list(df.columns)}")
    df = _workbook_rows(df, fund_col, date_col, nav_col, True)
    df['fund'] = df[fund_col].apply(canon)
    df['vintage_label'] = df['fund'].apply(label)
    df['date'] = df[date_col]
    df['nav'] = df[nav_col].astype(float)
    return df[NAV_COLUMNS].sort_values(['fund', 'date']).reset_index(drop=True)


def xirr(dates: pd.Series,
         amounts: pd.Series,
         lo: float = -0.5,  # lower bracket for the annualised rate
         hi: float = 5.0,  # upper bracket for the annualised rate
         ) -> float:
    """internal rate of return of dated cash flows, by bracketed root finding.

    Solves ``Σ_t a_t (1 + r)^{-h_t} = 0`` for r, where h_t is the ACT/365.25 year
    fraction from the first date. Brackets on ``[lo, hi]``; if the net present
    value does not change sign there, scans for any sign change before bracketing.

    Args:
        dates: cash-flow dates, ascending.
        amounts: signed cash-flow amounts aligned to ``dates``.
        lo: lower bracket for the annualised rate.
        hi: upper bracket for the annualised rate.

    Returns:
        The annualised rate, or NaN if no root can be bracketed.

    Raises:
        ValueError: if ``dates`` and ``amounts`` differ in length.
    """
    if len(dates) != len(amounts):
        raise ValueError(f"dates and amounts must align, got {len(dates)} and {len(amounts)}")
    if len(dates) == 0:
        return float('nan')
    t0 = pd.Timestamp(pd.Series(dates).iloc[0])
    yfrac = (pd.to_datetime(pd.Series(dates).reset_index(drop=True)) - t0).dt.days.values / 365.25
    amt = np.asarray(amounts, dtype=float)

    def npv(r: float) -> float:
        return float(np.sum(amt / (1.0 + r) ** yfrac))

    try:
        if npv(lo) * npv(hi) < 0:
            return brentq(npv, lo, hi, xtol=1e-8, maxiter=200)
        scan_rs = np.concatenate([
            np.linspace(-0.5, 0, 21)[1:-1],
            np.linspace(0, 1.0, 41),
            np.linspace(1.0, 5.0, 17)[1:],
        ])
        scan_npvs = np.array([npv(r) for r in scan_rs])
        sign_changes = np.where(np.diff(np.sign(scan_npvs)) != 0)[0]
        if len(sign_changes) == 0:
            return float('nan')
        i = sign_changes[0]
        return brentq(npv, float(scan_rs[i]), float(scan_rs[i + 1]), xtol=1e-8, maxiter=200)
    except (ValueError, RuntimeError):
        return float('nan')


@dataclass(frozen=True)
class _Comparison:
    """one common quote selection and eligibility decision for all classical measures."""

    dates: pd.DatetimeIndex
    amounts: np.ndarray
    nav: float
    quotes: pd.DatetimeIndex
    levels: np.ndarray
    reason: str
    failure: int | None

    def price(self, measures: tuple[str, ...]) -> dict:
        result = dict(ks=np.nan, alpha=np.nan, ln_pme=np.nan, shadow_nav=np.nan, shadow_negative=False)
        if self.reason != 'priced':
            return result
        levels = self.levels[:-1]
        grown = self.amounts * (self.levels[-1] / levels)
        if 'ks' in measures:
            calls = -grown[grown < 0].sum()
            if calls > 0:
                result['ks'] = float((grown[grown > 0].sum() + self.nav) / calls)
        if 'alpha' in measures:
            result['alpha'] = xirr(pd.Series(self.dates), pd.Series(np.append(grown, self.nav)))
        if 'shadow' in measures:
            # Detect a short position at the end of each simultaneous settlement.
            # Keep gross cash legs intact for multiples and for dated pricing.
            units = np.cumsum(-self.amounts / levels)[~self.dates[:-1].duplicated(keep='last')]
            negative = np.flatnonzero(units < 0)
            result['shadow_negative'] = bool(len(negative))
            if len(units):
                shadow = float(units[negative[0] if len(negative) else -1] * self.levels[-1])
                result['shadow_nav'] = shadow
                if shadow > 0:
                    result['ln_pme'] = self.nav / shadow
        return result

    def report(self, label: str) -> dict:
        values = self.price(('ks', 'alpha', 'shadow'))
        i = self.failure
        call = -min(self.amounts[i], 0.) if i is not None and i < len(self.amounts) else 0.
        shadow = self.reason
        if shadow == 'priced' and not np.isfinite(values['ln_pme']):
            shadow = 'negative_shadow' if values['shadow_negative'] else 'zero_shadow'
        return {f'KS_PME_{label}': values['ks'], f'Direct_Alpha_{label}': values['alpha'],
                f'LN_PME_{label}': values['ln_pme'], f'shadow_negative_{label}': values['shadow_negative'],
                f'reason_{label}': self.reason, f'ln_reason_{label}': shadow,
                f'alpha_reason_{label}': ('no_root' if self.reason == 'priced'
                                          and not np.isfinite(values['alpha']) else self.reason),
                f'failed_date_{label}': self.dates[i] if i is not None else pd.NaT,
                f'excluded_call_{label}': call, f'quote_dates_{label}': tuple(self.quotes),
                f'quote_ages_days_{label}': tuple((self.dates - self.quotes).days)}


def _comparison(cf_dates: pd.Series, cf_amounts: pd.Series, nav: float, nav_date: pd.Timestamp,
                benchmark: pd.Series, max_age: int | None) -> _Comparison:
    """choose the actual prior quote, including invalid observations that Series.asof skips."""
    if len(cf_dates) != len(cf_amounts):
        raise ValueError("cf_dates and cf_amounts must align")
    if max_age is not None and (isinstance(max_age, bool) or not isinstance(max_age, (int, np.integer))
                                or max_age < 0):
        raise ValueError("max_quote_age_days must be a nonnegative integer or None")
    if (not isinstance(benchmark.index, pd.DatetimeIndex) or benchmark.index.hasnans
            or not benchmark.index.is_unique):
        raise ValueError("benchmark must have a unique DatetimeIndex with no missing dates")
    dates = pd.DatetimeIndex(cf_dates)
    amounts = np.asarray(cf_amounts, dtype=float)
    if dates.hasnans or not np.isfinite(amounts).all():
        raise ValueError("cash-flow dates and amounts must be present and finite")
    order = np.argsort(dates, kind='stable')
    dates, amounts = dates[order], amounts[order]
    nav_date = pd.Timestamp(nav_date)
    cutoff = max(dates[-1], nav_date) if len(dates) else nav_date
    dates = dates.append(pd.DatetimeIndex([cutoff]))
    bench = benchmark.sort_index()
    indices = bench.index.get_indexer(dates, method='pad')
    quotes = bench.index.take(indices, fill_value=pd.NaT)
    levels = bench.reindex(quotes).to_numpy(dtype=float, na_value=np.nan)
    reason, failure = 'priced', None
    if not np.isfinite(nav) or pd.isna(nav_date):
        reason, failure = 'missing_nav', len(amounts)
    elif nav_date < cutoff:
        reason, failure = 'stale_nav', len(amounts)
    elif nav < 0:
        raise ValueError("residual NAV must be nonnegative")
    else:
        stale = (dates - quotes).days > max_age if max_age is not None else np.zeros(len(dates), bool)
        bad = np.flatnonzero(~np.isfinite(levels) | (levels <= 0) | stale)
        if len(bad):
            failure = int(bad[0])
            reason = ('missing_quote' if indices[failure] < 0 else
                      'stale_quote' if stale[failure] else 'invalid_quote')
    return _Comparison(dates, amounts, nav, quotes, levels, reason, failure)


def ks_pme(cf_dates: pd.Series,
           cf_amounts: pd.Series,
           rvpi_nav: float,  # residual NAV at rvpi_date, 0.0 if fully realised
           rvpi_date: pd.Timestamp,
           bench_idx: pd.Series,  # benchmark total-return index level, indexed by date
           *,
           max_quote_age_days: int | None = None,  # prior close limit, calendar days
           ) -> float:
    """Kaplan-Schoar PME: benchmark-discounted wealth multiple.

    ``PME = (Σ FV(distributions) + residual NAV) / Σ FV(contributions)`` where
    ``FV(a_t) = a_t I(T) / I(t)``. A value above 1.0 means the fund beat the
    benchmark on a wealth-multiple basis.

    Args:
        cf_dates: cash-flow dates.
        cf_amounts: signed cash-flow amounts, contributions negative.
        rvpi_nav: residual NAV carried at ``rvpi_date``.
        rvpi_date: date of the residual NAV.
        bench_idx: benchmark index levels. Looked up with ``asof``, so a level is
            not required on every cash-flow date.
        max_quote_age_days: reject older quotes. None leaves quote age unrestricted.

    Returns:
        The PME ratio, or NaN if the benchmark has no level at the terminal date
        or contributions are zero.
    """
    comparison = _comparison(cf_dates, cf_amounts, rvpi_nav, rvpi_date, bench_idx, max_quote_age_days)
    return comparison.price(('ks',))['ks']


def direct_alpha(cf_dates: pd.Series,
                 cf_amounts: pd.Series,
                 rvpi_nav: float,  # residual NAV at rvpi_date
                 rvpi_date: pd.Timestamp,
                 bench_idx: pd.Series,  # benchmark total-return index level
                 *,
                 max_quote_age_days: int | None = None,  # prior close limit, calendar days
                 ) -> float:
    """Direct Alpha (Gredil-Griffiths-Stucke 2014): annualised excess return.

    The IRR of cash flows scaled by ``I(T)/I(t)``, with the residual NAV added at
    T. Interprets as the geometric annualised excess over the benchmark,
    ``(1 + r_fund)/(1 + r_bench) - 1``.

    Args:
        cf_dates: cash-flow dates.
        cf_amounts: signed cash-flow amounts, contributions negative.
        rvpi_nav: residual NAV carried at ``rvpi_date``.
        rvpi_date: date of the residual NAV.
        bench_idx: benchmark index levels, looked up with ``asof``.
        max_quote_age_days: reject older quotes. None leaves quote age unrestricted.

    Returns:
        The annualised excess return, or NaN if it cannot be bracketed.
    """
    comparison = _comparison(cf_dates, cf_amounts, rvpi_nav, rvpi_date, bench_idx, max_quote_age_days)
    return comparison.price(('alpha',))['alpha']


def long_nickels_pme(cf_dates: pd.Series,
                     cf_amounts: pd.Series,
                     rvpi_nav: float,  # residual NAV at rvpi_date
                     rvpi_date: pd.Timestamp,
                     bench_idx: pd.Series,  # benchmark total-return index level
                     *,
                     max_quote_age_days: int | None = None,  # prior close limit, calendar days
                     ) -> Dict[str, Union[float, bool]]:
    """Long-Nickels PME: residual NAV against a shadow benchmark position.

    Each contribution buys benchmark units at ``I(t)`` and each distribution
    sells them. The measure compares the fund's residual NAV to the value of the
    shadow position at T.

    The shadow position goes negative when distributions outrun the benchmark,
    which is the known degenerate case of this measure. It is reported rather
    than hidden, through ``shadow_negative``.

    Args:
        cf_dates: cash-flow dates.
        cf_amounts: signed cash-flow amounts, contributions negative.
        rvpi_nav: residual NAV carried at ``rvpi_date``.
        rvpi_date: date of the residual NAV.
        bench_idx: benchmark index levels, looked up with ``asof``.
        max_quote_age_days: reject older quotes. None leaves quote age unrestricted.

    Returns:
        Dict with ``ln_pme``, ``shadow_nav`` and ``shadow_negative``. ``ln_pme``
        is NaN when the shadow position is not strictly positive.
    """
    comparison = _comparison(cf_dates, cf_amounts, rvpi_nav, rvpi_date, bench_idx, max_quote_age_days)
    values = comparison.price(('shadow',))
    return {k: values[k] for k in ('ln_pme', 'shadow_nav', 'shadow_negative')}


def compute_vintage_stats(cf: pd.DataFrame,
                          navs: pd.DataFrame,
                          labeler: Optional[Callable[[str], str]] = None,  # default: _short_label
                          *,
                          benchmarks: dict[str, pd.Series] | None = None,  # labelled total return indices
                          max_quote_age_days: int | None = None,  # maximum prior-close age
                          ) -> pd.DataFrame:
    """per-vintage cash-flow statistics, computed without a benchmark.

    Args:
        cf: tidy cash-flow frame with columns ``CF_COLUMNS``.
        navs: tidy NAV frame with columns ``NAV_COLUMNS``.
        labeler: maps a fund name to its vintage label.
        benchmarks: optionally price the same ledger against each named index.
        max_quote_age_days: maximum calendar age of a prior close, None for no limit.

    Returns:
        One row per fund carrying DPI, RVPI, TVPI, the net IRR computed with the
        last reported NAV as a synthetic terminal distribution, and the vintage
        year taken from the first capital call.

    Raises:
        ValueError: if ``cf`` is missing a required column.
    """
    missing = [c for c in CF_COLUMNS if c not in cf.columns]
    if missing:
        raise ValueError(f"cf is missing columns {missing}; got {list(cf.columns)}")
    label = labeler if labeler is not None else _short_label
    cf, navs = validated_ledger(cf, navs)
    rows = []
    for fund, g in cf.groupby('fund', sort=False):
        g = g.sort_values('date', kind='stable')
        contrib = -g.loc[g['amount'] < 0, 'amount'].sum()
        distrib = g.loc[g['amount'] > 0, 'amount'].sum()

        mark = terminal(g, navs[navs['fund'] == fund])
        rvpi_nav = mark.residual
        net_irr = np.nan
        if np.isfinite(rvpi_nav):
            net_irr = xirr(pd.concat([g.date, pd.Series([mark.cutoff])], ignore_index=True),
                           pd.concat([g.amount, pd.Series([rvpi_nav])], ignore_index=True))
        comparisons = {}
        for name, index in (benchmarks or {}).items():
            comparison = _comparison(g.date, g.amount, rvpi_nav, mark.cutoff, index, max_quote_age_days)
            comparisons.update(comparison.report(name))
            comparisons[f'quote_age_checked_{name}'] = max_quote_age_days is not None
            if not np.isfinite(rvpi_nav):
                for reason in ('reason', 'alpha_reason', 'ln_reason'):
                    comparisons[f'{reason}_{name}'] = mark.status

        rows.append({
            'fund': fund,
            'vintage_label': label(fund),
            'first_call': g.loc[g['amount'] < 0, 'date'].min(),
            **mark.fields(),
            **comparisons,
            'max_quote_age_days': max_quote_age_days,
            'contributions': contrib,
            'distributions': distrib,
            'DPI': distrib / contrib if contrib > 0 else np.nan,
            'RVPI': rvpi_nav / contrib if contrib > 0 else np.nan,
            'TVPI': (distrib + rvpi_nav) / contrib if contrib > 0 else np.nan,
            'calc_net_IRR': net_irr,
            'life_years': (g['date'].max() - g['date'].min()).days / 365.25,
        })

    df = pd.DataFrame(rows).sort_values('first_call').reset_index(drop=True)
    df['vintage_year'] = df['first_call'].dt.year
    return df


def cap_weighted_aggregates(stats: pd.DataFrame,
                            bench_labels: List[str],
                            dpi_threshold: float = 0.8,  # a vintage enters the aggregate above this DPI
                            ) -> pd.DataFrame:
    """capital-weighted KS-PME and Direct Alpha over the mature vintages.

    Maturity is a DPI gate, because an unrealised vintage carries a PME that is
    an appraisal rather than a realisation. Weights are contributions.

    Args:
        stats: frame carrying ``contributions``, ``DPI``, and one
            ``KS_PME_<label>`` and ``Direct_Alpha_<label>`` column per benchmark.
        bench_labels: benchmark labels to aggregate.
        dpi_threshold: a vintage enters the aggregate when its DPI exceeds this.

    Returns:
        One row per benchmark with the vintage count, total contributions, and
        both capital-weighted measures. The common columns intersect the paired
        KS and Direct Alpha samples across all requested benchmarks. Optional
        Long–Nickels coverage is reported independently of this intersection.

    Raises:
        ValueError: if a benchmark's columns are absent from ``stats``.
    """
    rows = []
    capital = stats['contributions'].astype(float)
    policy = np.isfinite(stats.DPI) & (stats.DPI > dpi_threshold) & (capital > 0)
    terminal_ok = np.isfinite(stats['rvpi_nav']) if 'rvpi_nav' in stats else True
    pairs = {}
    common = pd.Series(True, index=stats.index)
    for lbl in bench_labels:
        ks_col, da_col = f'KS_PME_{lbl}', f'Direct_Alpha_{lbl}'
        missing = [c for c in (ks_col, da_col) if c not in stats.columns]
        if missing:
            raise ValueError(f"stats is missing columns {missing} for benchmark {lbl!r}")
        ks = np.isfinite(stats[ks_col]) & terminal_ok
        da = np.isfinite(stats[da_col]) & terminal_ok
        pairs[lbl] = ks, da
        common &= ks & da
    shared = coverage(capital, common, policy)
    take = common & policy
    shared_weights = capital[take]

    def weighted(column: str) -> float:
        if not shared['total_contributions']:
            return float('nan')
        return float(np.average(stats.loc[take, column], weights=shared_weights))

    for lbl in bench_labels:
        ks_col, da_col = f'KS_PME_{lbl}', f'Direct_Alpha_{lbl}'
        ks, da = pairs[lbl]
        ln_col = f'LN_PME_{lbl}'
        ln = (coverage(capital, np.isfinite(stats[ln_col]) & terminal_ok, policy)
              if ln_col in stats else {})
        valid = stats[policy & ks & da]
        w = valid['contributions']
        total_w = w.sum()
        rows.append({
            'benchmark': lbl,
            'common_n_eligible': shared['n_eligible'],
            'common_contributions': shared['total_contributions'],
            'common_capital_coverage': shared['capital_coverage'],
            'common_cap_wtd_KS_PME': weighted(ks_col),
            'common_cap_wtd_Direct_Alpha': weighted(da_col),
            'n_LN_PME': ln.get('n_eligible', np.nan),
            'LN_PME_coverage': ln.get('capital_coverage', np.nan),
            'n_mature_vintages': len(valid),
            **coverage(capital, ks & da, policy),
            'n_KS_PME': int((policy & ks).sum()),
            'n_Direct_Alpha': int((policy & da).sum()),
            'KS_PME_coverage': coverage(capital, ks, policy)['capital_coverage'],
            'Direct_Alpha_coverage': coverage(capital, da, policy)['capital_coverage'],
            'cap_wtd_KS_PME': (valid[ks_col] * w).sum() / total_w if total_w > 0 else float('nan'),
            'cap_wtd_Direct_Alpha': (valid[da_col] * w).sum() / total_w if total_w > 0 else float('nan'),
        })
    return pd.DataFrame(rows)


def cf_with_terminal_for_vintage(cf_g: pd.DataFrame,
                                 nav_g: pd.DataFrame,
                                 ) -> Tuple[pd.DataFrame, float, pd.Timestamp, List[pd.Timestamp]]:
    """append the terminal NAV date to one vintage's cash-flow dates.

    Every deflator-based measure evaluates on the cash-flow dates plus a terminal
    date carrying the residual NAV. This builds that date list once so the
    deflator and the alpha solver see the same grid.

    Args:
        cf_g: one vintage's rows from a tidy cash-flow frame.
        nav_g: the same vintage's rows from a tidy NAV frame.

    Returns:
        Tuple of the date-sorted cash-flow frame, the residual NAV, the residual
        NAV date, and the cash-flow dates with the terminal date appended.
    """
    cf_g, nav_g = validated_ledger(cf_g, nav_g)
    for key in ('fund', 'vintage_label'):
        ids = [frame[key] for frame in (cf_g, nav_g) if key in frame and len(frame)]
        if ids and pd.concat(ids).nunique() > 1:
            raise ValueError("expected one fund and vintage per terminal calculation")
    cf_g = cf_g.sort_values('date', kind='stable')
    mark = terminal(cf_g, nav_g)
    return cf_g, mark.residual, mark.date, [*cf_g.date, mark.cutoff]


def vintage_direct_alpha(cf_v: pd.DataFrame,
                         rvpi_nav: float,  # residual NAV, appended as the terminal flow
                         cf_dates: List[pd.Timestamp],
                         deflators: np.ndarray,  # deflator value at each date in cf_dates
                         ) -> float:
    """Direct Alpha of one vintage against an arbitrary deflator path.

    Generalises :func:`direct_alpha` from a single benchmark index to any
    deflator, which is what makes the multi-factor measure possible: pass the
    MATF deflator and the same root-finding step returns the multi-factor alpha.

    Solves ``Σ_t (a_t / R_t) exp(-a h_t) = 0`` for the continuously-compounded
    alpha a, then returns ``exp(a) - 1``.

    Args:
        cf_v: one vintage's cash flows, carrying an ``amount`` column.
        rvpi_nav: residual NAV, appended as the terminal flow.
        cf_dates: cash-flow dates with the terminal date appended.
        deflators: deflator value at each date in ``cf_dates``.

    Returns:
        The annualised alpha, or NaN if any deflator is missing or not positive,
        or if the root cannot be bracketed on ``[-1, 1]`` in log terms.

    Raises:
        ValueError: if the amounts and deflators do not align.
    """
    amts = np.concatenate([cf_v['amount'].values, [rvpi_nav]])
    if len(amts) != len(deflators):
        raise ValueError(f"amounts and deflators must align, "
                         f"got {len(amts)} and {len(deflators)}")
    if len(amts) != len(cf_dates):
        raise ValueError(f"amounts and cf_dates must align, "
                         f"got {len(amts)} and {len(cf_dates)}")
    deflators = np.asarray(deflators, dtype=float)
    if not (np.isfinite(deflators) & (deflators > 0)).all() or not np.isfinite(amts).all():
        return float('nan')
    deflated = amts / deflators

    t0 = cf_dates[0]
    hs = np.array([(pd.Timestamp(t) - pd.Timestamp(t0)).days / 365.25 for t in cf_dates])

    def npv_da(da_log: float) -> float:
        return float(np.sum(deflated * np.exp(-da_log * hs)))

    try:
        if npv_da(-1.0) * npv_da(1.0) < 0:
            da_log = brentq(npv_da, -1.0, 1.0, xtol=1e-8, maxiter=200)
            return float(np.exp(da_log) - 1.0)
    except (ValueError, RuntimeError):
        pass
    return float('nan')
