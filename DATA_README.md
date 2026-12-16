# Data — licensed, never committed

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-06-28](https://github.com/ArturSepp/privateassets/commit/37e8fee827a5d5630398cbf20dfdb3b5df876181)*

Implemented in [privateassets](https://github.com/ArturSepp/privateassets).
Software citation: [CITATION.cff](https://github.com/ArturSepp/privateassets/blob/main/CITATION.cff).

**No data files are stored in this repository, and none may be added.** Every
input is obtained under licence and read from a path you supply. `data/` is
git-ignored in full.

The rule is that code is public and data is not. Before committing anything,
confirm it contains no vendor or LP records, and no intermediate file from which
they could be reconstructed. That includes calibrated constants: a coefficient
estimated on licensed data is a result, not a parameter, and does not belong in
a default argument.

| Source | Granularity | Publication status |
|---|---|---|
| Commercial cohort cash-flow datasets | Strategy x vintage cohorts | Aggregated derived results publishable under the vendor's attribution and pre-publication review terms |
| Commercial fund-level cash-flow datasets | Named fund level | Per-licence; confirm publication terms before use |
| Direct LP cash flows received under NDA | Fund level | Internal only, never publishable |
| Proprietary factor levels and rate series | — | Internal only, never publishable |

Vendor contract terms, pricing, and the status of any commercial negotiation are
not recorded in this repository.

## Input shapes

The readers in `privateassets.matf` take sheet and column names as arguments and
raise `ValueError` naming any column they cannot find. Adapt them to your own
schema rather than renaming your files.

- **Cash flows** — one row per dated flow, carrying a fund identifier, a date, and
  a signed amount. Contributions are negative and distributions positive.
- **NAVs** — one row per reported NAV, carrying a fund identifier, a date, and the
  NAV.
- **Factor levels** — a daily panel of tradable factor index levels. Excess of the
  risk-free rate, because the deflator adds the risk-free leg separately.
- **Risk-free rate** — a quarterly simple yield on a quarter-end grid.
- **Pooled-cohort extract** — one row per strategy group, IRR percentile band,
  vintage year and period end, carrying per-period paid-in capital and
  distributions and the residual valuation level, as a percent of committed
  capital or in currency. `load_cohort_extract` takes the column names as
  arguments and scales percent columns to fractions.

## Pricing checks and exclusions

Use a unique fund and vintage pairing. Keep signed ledger entries separate even
on the same day. A call of 100 and a distribution of 30 produce two entries,
−100 and +30. The cohort reader accepts blank, `NA` and `N/A` flow fields as
zero by default. Gross contributions and distributions must be finite and
nonnegative. Correct unsupported reversals at source and keep the audit trail.
Malformed dates, invalid amounts and duplicate event identifiers raise errors.

Treat NAV as a post-settlement mark. A later cash flow makes the mark stale.
A missing mark leaves DPI available but suppresses residual-based measures.
Report zero explicitly for a write-off or a closed fund. A NAV row with
`status="liquidated"` requires a zero residual. A ledger with its final residual
already paid must identify that entry with `kind="terminal_receipt"`. Reconcile
each interest before pooling. A conflicting same-day mark is an error.

Pass `benchmarks={"Market": index}` to `compute_vintage_stats` to audit matched
quote dates, ages and the first failure. Use `max_quote_age_days` to limit prior
closes in calendar days. The default leaves age unrestricted and reports it.
Missing, zero, negative or nonfinite required quotes invalidate the comparison.
For instance, a missing first call quote on flows −80, −20, +110 prevents a
price. A complete flat benchmark gives 1.10×. Simultaneous settlements affect
the Long–Nickels balance together. Its `ln_reason_<label>` distinguishes a
negative shadow account from an unavailable quote. A booked terminal receipt
settles the residual once, including when reconstructing NAV returns.

Use time-ordered, unique daily factor observations and simple quarterly rates
greater than −1. The default factor close limit is four calendar days. Set
`max_close_age_days` for your calendar. The last completed quarter at or before
each payment determines its price. Rates ending on the origin date are outside
the holding period. A missing required quarter leaves the affected return unknown.

Core MATF pricing takes `beta` and `sigma_by_period` together. Each key is an
unzoned quarter end. Supply a FactorLasso DataFrame in quarterly units with
both axes in beta order. The optional `attrs["as_of"]` must be no later than
the key. A declared `last_observation` must be at or before that as-of date.
Set `units` to `"quarterly"` and `validated` to boolean true when providing
these attributes. Accepted `status` values are `ok`, `valid`, `validated`,
`ready` and `success`. Verify units and cutoff at export when metadata is
absent. Automatic estimation requires the factors extra. The result stores
per-date matrix hashes and declared provider identifiers in
`provenance["covariance_receipt"]`. Each vintage reports `market_cutoff` and
`partial_quarter`. A missing final quote leaves both adjacent returns unknown.

FactorLasso builds the full dated path, including causal demeaning, frequency
conversion and review dates. Each automatic receipt includes the native and
review frequencies, sample window, overlap counts, validation status, provider
version and input and result identifiers. Keep these fields with the original
export. A date in burn-in has diagnostics only. Pricing never replaces a
missing matrix with a full-history estimate. The horizontal time scale of
`rolling_factor_covar` is the return frequency. Its historical `span_months`
argument counts observations on that grid, monthly by default.

Inspect `vintage_alpha` and `provenance["coverage"]` before quoting MATF alpha.
For classical comparisons, `cap_weighted_aggregates` uses the same paired sample
for both measures. A vintage must have finite results and DPI strictly above the
threshold. Capital coverage divides included contributions by all contributions.
Policy exclusions take precedence over pricing failures for reconciliation.
Zero eligible capital gives zero coverage and unavailable weighted returns.


Use the `common_` columns to compare benchmarks on the same interests.
The regular columns retain each benchmark's own paired sample. Long–Nickels
coverage is separate.

For a dated review, identify revised cash flows by `event_id`. A cash row
without a receipt timestamp is assumed known at settlement. Marks require
`received_at`. Archive `FrozenReview.record` with the scenario table and
`table.attrs["decision_record"]` from `FrozenReview.valuation_range`. The
`review_id` identifies the model and its inputs. The `decision_id` also covers
the valuation cases, debt, dealing terms and actions. A CSV retains the two
identifiers but omits DataFrame attributes. Keep these records private.
