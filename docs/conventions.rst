.. meta::
   :description: Conventions of privateassets: excess log factor returns, point-in-time covariance,
      quarterly deflator units, ACT/365.25 day counts and one reporting frequency per panel.

Conventions
===========

Author: `Artur Sepp <https://github.com/ArturSepp>`_ / First recorded:
`2026-09-08 <https://github.com/ArturSepp/privateassets/commit/e9092d6160951fab1a7ccc814d994200bcdd4e48>`_.

Implemented in `privateassets <https://github.com/ArturSepp/privateassets>`_.
Software citation: `CITATION.cff <https://github.com/ArturSepp/privateassets/blob/main/CITATION.cff>`_.

- Factor inputs are **excess** log returns. The risk-free rate enters the
  deflator once, through its own term.
- Covariance is **point-in-time**: the matrix at a quarter end uses only returns
  observed by that date. ``test_rolling_covariance_is_point_in_time`` enforces it.
- Deflator matrices are in **quarterly** units and scale by the horizon in
  quarters.
- Day counts are ACT/365.25 throughout.
- A cash-flow date before the factor panel starts returns NaN. It is not pinned
  to the first quarter end.
- FactorLasso estimates covariances with a default span of 60 months.
  At each review it centres observed returns on their current weighted mean
  and corrects for estimating it. Each factor needs two observed returns.
  PrivateAssets uses supplied ``sigma_by_period`` matrices without rescaling.
  The deflator consumes quarterly matrices in factor order. The supplied
  path must cover each required payment close after the first estimate.
- Missing benchmark levels, stale NAVs and missing required quarterly
  factors or rates invalidate affected prices. Same-day marks are
  post-settlement. The default maximum factor close age is four days.
- One panel, one reporting frequency. Every return spans exactly one period,
  and nothing is forward-filled or interpolated.
