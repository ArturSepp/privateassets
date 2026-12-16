"""Point-in-time selection, terminal switching values and mark sensitivities."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import fsum

import numpy as np
import pandas as pd

from privateassets.matf._ledger import validated_ledger
from privateassets.matf._pme import _comparison, vintage_direct_alpha


def break_even_nav(dates: Sequence, amounts: Sequence[float], deflators: Sequence[float],
                   *, hurdle: float = 0.) -> float:
    """solve the terminal NAV for zero discounted value at an annual excess hurdle.

    Args:
        dates: ascending settlement dates followed by the terminal date, repeated if needed.
        amounts: signed investor cash flows, excluding the residual NAV.
        deflators: positive benchmark growth levels on every date including the terminal.
        hurdle: effective annual excess return in decimal units, ACT/365.25.

    Returns:
        Signed NAV in ledger currency. A negative value means distributions
        already cover the hurdle. No IRR root selection is involved.
    """
    grid = pd.DatetimeIndex(dates)
    cash = np.asarray(amounts, dtype=float)
    growth = np.asarray(deflators, dtype=float)
    if not np.isfinite(hurdle) or hurdle <= -1:
        raise ValueError("hurdle must be finite and greater than -1")
    if (len(grid) < 2 or cash.shape != (len(grid) - 1,) or growth.shape != (len(grid),)
            or not grid.is_monotonic_increasing or grid.hasnans or not np.isfinite(cash).all()
            or not np.isfinite(growth).all() or (growth <= 0).any()):
        raise ValueError("require aligned, ordered cash and terminal dates and positive finite deflators")
    years = (grid[-1] - grid[:-1]).days.to_numpy() / 365.25
    with np.errstate(over='raise', invalid='raise'):
        future = cash * (growth[-1] / growth[:-1]) * np.exp(years * np.log1p(hurdle))
    return -fsum(future)


def _available(frame: pd.DataFrame, cutoff: pd.Timestamp, valuation_date: pd.Timestamp,
               *, marks: bool) -> pd.DataFrame:
    """filter releases before grouping, so an unavailable revision cannot erase its predecessor."""
    data = frame.copy()
    data['date'] = pd.to_datetime(data.date, errors='raise')
    if marks and 'received_at' not in data:
        raise ValueError("marks require received_at to establish when they were available")
    received = pd.to_datetime(data.get('received_at', data.date), format='mixed')
    if not marks:
        # Concatenating a later release can introduce this column on an older cash ledger.
        received = received.fillna(data.date)
    revised = pd.to_datetime(data.get('revised_at', received), format='mixed').fillna(received)
    if received.isna().any() or data.date.isna().any():
        raise ValueError("date and received_at must be known")
    data['received_at'] = received
    data['revised_at'] = revised
    data = data.loc[(received <= cutoff) & (revised <= cutoff)]
    if not marks and 'event_id' not in data:
        if data.revised_at.ne(data.received_at).any() and 'revised_at' in frame:
            raise ValueError("revised cash flows require event_id")
        data = data.loc[data.date <= valuation_date]
        return data.sort_values('date', kind='stable').reset_index(drop=True)
    key = ['fund', 'date'] if marks else ['fund', 'event_id']
    if marks:
        key += [name for name in ('rights', 'currency', 'fee_basis') if name in data]
    if data[key].isna().any().any() or data.duplicated(key + ['revised_at', 'received_at']).any():
        raise ValueError(f"ambiguous revision for {key}")
    ordered = data.sort_values(['revised_at', 'received_at'], kind='stable')
    # A known correction can move settlement out of this period. Never resurrect the original row.
    latest = ordered.drop_duplicates(key, keep='last')
    return latest.loc[latest.date <= valuation_date].sort_values('date', kind='stable').reset_index(drop=True)


def as_of_ledger(cf: pd.DataFrame, navs: pd.DataFrame, *, cutoff: pd.Timestamp,
                 valuation_date: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """select the latest available event and mark revisions for a historical decision.

    Args:
        cf: signed tidy ledger. Use stable event_id for revisions. Without
            received_at a cash flow is assumed known on its settlement date.
        navs: tidy NAV observations with received_at and optional revised_at.
        cutoff: inclusive decision timestamp, in the same time zone as the ledger.
        valuation_date: inclusive economic date, no later than the decision.

    Returns:
        Copies of eligible cash flows and NAVs, preserving original marks and times.
    """
    cutoff, valuation_date = pd.Timestamp(cutoff), pd.Timestamp(valuation_date)
    if pd.isna(cutoff) or pd.isna(valuation_date) or valuation_date > cutoff:
        raise ValueError("valuation_date must be known and no later than cutoff")
    cash = _available(cf, cutoff, valuation_date, marks=False)
    marks = _available(navs, cutoff, valuation_date, marks=True)
    if cash.empty or marks.empty:
        raise ValueError("no cash flows or marks available at the review cutoff")
    for key in ('rights', 'currency', 'fee_basis'):
        parts = [x[['fund', key]] for x in (marks, cash) if key in x]
        if parts:
            identities = pd.concat(parts)
            if identities[key].isna().any() or identities.groupby('fund')[key].nunique().gt(1).any():
                raise ValueError(f"ambiguous {key} for the same interest")
    return validated_ledger(cash, marks)


def valuation_range(cf: pd.DataFrame, navs: pd.DataFrame, *,
                    cutoff: pd.Timestamp, valuation_date: pd.Timestamp,
                    benchmark: pd.Series, matf_levels: pd.Series,
                    low: float, base: float, high: float,
                    owner: str, deadline: pd.Timestamp, evidence: str,
                    hurdle: float = 0., debt: float = 0., advance_rate: float = 0.,
                    operations: float = 0., repricing: float = 0., financing: float = 0., fx: float = 0.,
                    units: float = 1., subscriptions: float = 0., redemptions: float = 0.,
                    max_quote_age_days: int | None = None) -> pd.DataFrame:
    """reprice one interest on three residual NAVs with the same frozen benchmark paths.

    Args:
        cf: signed cash flows for an interest still held at the valuation date.
        navs: received NAVs labelled by rights, currency and fee_basis.
        cutoff: inclusive information timestamp.
        valuation_date: terminal settlement date used in every case.
        benchmark: total-return index levels, matched at or before each flow.
        matf_levels: frozen MATF growth levels on the exact flow and valuation dates.
        low: downside residual in ledger currency.
        base: supported residual used for dealing transfers.
        high: upside residual.
        owner: reviewer responsible for resolving uncertainty.
        deadline: next evidence or dealing deadline.
        evidence: information needed to resolve the decision.
        hurdle: effective annual excess hurdle, decimal ACT/365.25.
        debt: drawn balance in the same currency.
        advance_rate: lendable fraction of each residual.
        operations: signed operational change since the reported mark.
        repricing: signed change from prices or discount rates.
        financing: signed financing change excluding ledger flows.
        fx: signed currency effect.
        units: outstanding units before dealing.
        subscriptions: incoming units transacted at the case price.
        redemptions: outgoing units transacted at the case price.
        max_quote_age_days: optional maximum age of the conventional index quote.

    Returns:
        Scenario rows. A case qualifies when its MATF hurdle and collateral
        tests both pass. The direct benchmark is a separate comparator.
        Transfers are in currency before fees at fixed unit counts.
    """
    cash, marks = as_of_ledger(cf, navs, cutoff=cutoff, valuation_date=valuation_date)
    if cash.fund.nunique() != 1 or set(marks.fund) != set(cash.fund):
        raise ValueError("valuation_range requires exactly one matching interest")
    if 'kind' in cash and cash.kind.eq('terminal_receipt').any():
        raise ValueError("a settled interest cannot be repriced as a residual")
    last = marks.iloc[-1]
    if not {'rights', 'currency', 'fee_basis'} <= set(marks) or not np.isfinite(last.nav):
        raise ValueError("a reported NAV with rights, currency and fee_basis is required")
    if last.get('status', 'post_settlement') != 'post_settlement':
        raise ValueError("use a post_settlement mark for an open interest")
    inputs = [low, base, high, debt, advance_rate, operations, repricing, financing, fx,
              units, subscriptions, redemptions]
    if (not np.isfinite(inputs).all() or not 0 <= low <= base <= high or not 0 <= advance_rate <= 1
            or min(debt, subscriptions, redemptions) < 0 or units <= 0 or redemptions > units):
        raise ValueError("invalid NAV range, collateral terms or unit counts")
    end, due = pd.Timestamp(valuation_date), pd.Timestamp(deadline)
    if pd.isna(due) or due < pd.Timestamp(cutoff) or not owner.strip() or not evidence.strip():
        raise ValueError("specify an owner, a future deadline and the evidence needed")
    paid = -cash.amount.clip(upper=0).sum()
    if paid <= 0:
        raise ValueError("a positive contribution is required")
    dist = cash.amount.clip(lower=0).sum()
    interim = cash.loc[cash.date > last.date, 'amount']
    calls, payouts = -interim.clip(upper=0).sum(), interim.clip(lower=0).sum()
    provisional = last.nav + calls - payouts
    bridge = provisional + operations + repricing + financing + fx
    comp = _comparison(cash.date, cash.amount, base, end, benchmark, max_quote_age_days)
    if comp.reason != 'priced':
        raise ValueError(f"benchmark {comp.reason} at {comp.dates[comp.failure]}")
    dates = comp.dates
    if not matf_levels.index.is_unique:
        raise ValueError("MATF levels need one observation per date")
    pathway = matf_levels.reindex(dates).to_numpy(dtype=float)
    direct = break_even_nav(dates, cash.amount, comp.levels, hurdle=hurdle)
    switch = break_even_nav(dates, cash.amount, pathway, hurdle=hurdle)
    rows = []
    for case, nav in (('low', low), ('base', base), ('high', high)):
        price = (base - nav) / units
        incoming, redeeming = price * subscriptions, -price * redemptions
        headroom = advance_rate * nav - debt
        if np.isclose(advance_rate * nav, debt, rtol=1e-12, atol=1e-12):
            headroom = 0.
        shortfall = nav < switch and not np.isclose(nav, switch, rtol=1e-12, atol=1e-12)
        failures = [name for name, flag in [('hurdle', shortfall), ('collateral', headroom < 0)] if flag]
        rows.append(dict(case=case, fund=last.fund, cutoff=pd.Timestamp(cutoff), valuation_date=end,
                         rights=last.rights, currency=last.currency, fee_basis=last.fee_basis,
                         mark_date=last.date, received_at=last.received_at, revised_at=last.revised_at,
                         reported_nav=last.nav, calls=calls, distributions=payouts, cash_only_nav=provisional,
                         operations=operations, repricing=repricing, financing=financing, fx=fx,
                         unexplained=nav - bridge, nav=nav, TVPI=(dist + nav) / paid,
                         direct_alpha=replace(comp, nav=nav).price(('alpha',))['alpha'],
                         matf_alpha=vintage_direct_alpha(cash, nav, dates, pathway),
                         direct_switch=direct, matf_switch=switch, hurdle=hurdle,
                         debt=debt, advance_rate=advance_rate, units=units, subscriptions=subscriptions,
                         redemptions=redemptions, max_quote_age_days=max_quote_age_days,
                         collateral_headroom=headroom, action='review' if failures else 'passes',
                         reason=', '.join(failures) or 'hurdle and collateral met',
                         incoming_transfer=incoming, redeeming_transfer=redeeming,
                         continuing_transfer=-incoming - redeeming, owner=owner, deadline=due,
                         evidence=evidence))
    result = pd.DataFrame(rows).set_index('case')
    result['decision_changes'] = result.action.nunique() > 1
    return result


def maturity_comparison(stats: pd.DataFrame, *, measure: str = 'matf_alpha') -> pd.DataFrame:
    """compare capital weights under explicit maturity rules and realised-share weights.

    Args:
        stats: per-interest contributions, distributions, rvpi_nav and annual returns.
        measure: column of annual decimal returns.

    Returns:
        Policy rows with coverage, excluded loss counts and weighted annual alpha.
        A write-off counts as a loss even when its IRR has no finite root.
    """
    paid, dist, nav = stats.contributions, stats.distributions, stats.rvpi_nav
    if (not np.isfinite(paid).all() or not np.isfinite(dist).all() or (paid < 0).any()
            or (dist < 0).any() or (nav < 0).any()):
        raise ValueError("expected nonnegative gross amounts")
    eligible = (paid > 0) & np.isfinite(nav) & np.isfinite(stats[measure])
    loss = (dist + nav < paid) & np.isfinite(nav)
    realised = dist.div((nav + dist).where(nav + dist > 0)).fillna(0.)
    rows = []
    for name, mask, weights in (
        ('all', eligible, paid),
        ('dpi', eligible & (dist > .8 * paid), paid),
        ('low_residual', eligible & (nav < .1 * paid), paid),
        ('realised_share', eligible & (realised > 0), paid * realised),
    ):
        w = weights[mask]
        rows.append(dict(policy=name, count=int(mask.sum()), covered_capital=paid[mask].sum(),
                         excluded_capital=paid[~mask].sum(), excluded_losses=int((~mask & loss).sum()),
                         unpriced_losses=int((~eligible & loss).sum()),
                         alpha=np.average(stats.loc[mask, measure], weights=w) if w.sum() > 0 else np.nan))
    return pd.DataFrame(rows).set_index('policy')
