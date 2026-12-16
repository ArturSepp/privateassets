"""Shared checks and settlement rules for dated fund ledgers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def validated_ledger(cf: pd.DataFrame, navs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """validate amounts, identifiers and dates without netting same-day cash flows."""
    cf, navs = cf.copy(), navs.copy()
    if navs.empty:
        navs = navs.reindex(columns=navs.columns.union(['fund', 'vintage_label', 'date', 'nav']))
    for frame, field in ((cf, 'amount'), (navs, 'nav')):
        if field not in frame or 'date' not in frame:
            raise ValueError(f"missing columns date or {field}")
        dates = pd.to_datetime(frame['date'], errors='coerce')
        values = pd.to_numeric(frame[field], errors='coerce').astype(float)
        bad = ~np.isfinite(values)
        if field == 'nav':
            bad = (bad & frame[field].notna()) | (values < 0)
        if dates.isna().any() or bad.any():
            raise ValueError(f"invalid date or {field} at rows {frame.index[dates.isna() | bad].tolist()}")
        frame['date'], frame[field] = dates, values
        for key in ('fund', 'vintage_label'):
            if key in frame and frame[key].isna().any():
                raise ValueError(f"missing {key} on a populated row")
        if 'event_id' in frame:
            keys = [k for k in ('fund', 'vintage_label', 'event_id') if k in frame]
            if frame.loc[frame.event_id.notna()].duplicated(keys).any():
                raise ValueError("duplicate event_id within interest")
    if 'kind' in cf:
        for kind, wrong in (('contribution', cf.amount > 0), ('distribution', cf.amount < 0)):
            conflict = cf.kind.eq(kind) & wrong
            if conflict.any():
                raise ValueError(f"invalid {kind} sign at rows {cf.index[conflict].tolist()}")
    identities = [frame[['fund', 'vintage_label']] for frame in (cf, navs)
                  if not frame.empty and {'fund', 'vintage_label'} <= set(frame)]
    if identities and pd.concat(identities).drop_duplicates().apply(lambda col: col.duplicated().any()).any():
        raise ValueError("ambiguous fund and vintage_label mapping, aggregate explicitly before pricing")
    keys = [k for k in ('fund', 'vintage_label', 'date') if k in navs]
    if navs.duplicated(keys).any():
        raise ValueError("duplicate NAV for the same interest and date")
    return cf, navs


@dataclass(frozen=True)
class Terminal:
    """original observation and residual eligible for use in the return calculation."""

    date: pd.Timestamp
    reported: float
    last_flow: pd.Timestamp
    status: str
    residual: float

    @property
    def cutoff(self) -> pd.Timestamp:
        return max(self.last_flow, self.date)

    def fields(self) -> dict:
        source = 'ledger' if self.status == 'settled' else ('absent' if pd.isna(self.date) else 'nav')
        return dict(last_cf=self.last_flow, last_nav_date=self.date, reported_nav=self.reported,
                    terminal_source=source,
                    cutoff=self.cutoff, terminal_status=self.status, rvpi_nav=self.residual)


def terminal(cf: pd.DataFrame, navs: pd.DataFrame) -> Terminal:
    """resolve a single interest on post-settlement marks or explicitly booked receipts."""
    last_flow = cf['date'].max()
    last = navs.sort_values('date').iloc[-1] if len(navs) else None
    date = last['date'] if last is not None else pd.NaT
    value = float(last['nav']) if last is not None else np.nan
    status = last.get('status', 'post_settlement') if last is not None else None
    if 'kind' in cf and cf.kind.eq('terminal_receipt').any():
        receipts = cf.loc[cf.kind == 'terminal_receipt']
        if len(receipts) > 1 and ('fund' in cf or 'vintage_label' in cf):
            raise ValueError("duplicate terminal_receipt for one interest")
        if (receipts.amount < 0).any() or receipts.date.max() != last_flow or date > last_flow:
            raise ValueError("terminal_receipt must settle the ledger at the last cash date")
        if date == last_flow and value > 0 and not np.isclose(receipts.amount.sum(), value):
            raise ValueError("terminal_receipt conflicts with reported NAV")
        return Terminal(date, value, last_flow, 'settled', 0.)
    if pd.isna(value):
        return Terminal(date, value, last_flow, 'missing_nav', np.nan)
    if pd.isna(status):
        raise ValueError("unknown NAV timing, specify post_settlement or liquidated")
    if status == 'liquidated' and value != 0.:
        raise ValueError("liquidated requires an explicit zero residual")
    if date < last_flow:
        return Terminal(date, value, last_flow, 'stale_nav', np.nan)
    if date == last_flow and status not in ('post_settlement', 'liquidated'):
        raise ValueError("same-day NAV must be post_settlement or liquidated")
    label = 'liquidated' if status == 'liquidated' else ('zero_nav' if value == 0 else 'reported')
    return Terminal(date, value, last_flow, label, value)


def coverage(capital: pd.Series, priced: pd.Series, policy: pd.Series) -> dict:
    """reconcile eligible, unpriced and policy-excluded capital exactly once."""
    if not np.isfinite(capital).all() or (capital < 0).any():
        raise ValueError("contributions must be finite and nonnegative")
    included = priced & policy
    total = float(capital.sum())
    covered = float(capital[included].sum())
    return dict(n_total=len(capital), n_priced=int(priced.sum()), n_eligible=int(included.sum()),
                n_policy=int((~policy).sum()), n_unpriced=int((policy & ~priced).sum()),
                n_excluded=int((~included).sum()), universe_contributions=total,
                total_contributions=covered, excluded_contributions=float(capital[~included].sum()),
                policy_contributions=float(capital[~policy].sum()),
                unpriced_contributions=float(capital[policy & ~priced].sum()),
                capital_coverage=covered / total if total else 0.)
