.. meta::
   :description: API reference of privateassets: the public analytics surface of privateassets.matf,
      with signatures and docstrings.

API reference
=============

Author: `Artur Sepp <https://github.com/ArturSepp>`_ / First recorded:
`2026-08-23 <https://github.com/ArturSepp/privateassets/commit/09b9d8b927190680ba40b6c07834ab8f714bfae4>`_.

Implemented in `privateassets <https://github.com/ArturSepp/privateassets>`_.
Software citation: `CITATION.cff <https://github.com/ArturSepp/privateassets/blob/main/CITATION.cff>`_.

The public analytics surface is exported by :mod:`privateassets.matf`.

Quarterly strategy calibration
------------------------------

The development version 0.13.0 adds four functions. Use
``calibration_sample`` to select the first return window of each eligible
fund through an economic cutoff. A mapping from cutoff to review date
lets ``calibrate_strategies`` run a single review or repeat it over time.
The caller supplies the joint model and the separate index covariance
path. Install the ``factors`` extra for estimation.

``lag_sum_loading`` regresses quarterly simple returns on excess log
returns and their calendar lags. The standard error includes all slope
covariances. ``residual_alpha`` compounds the weighted mean log return
relative to the factor deflator. Its standard error is on the annual
log scale, conditional on the fitted loadings. An economic cutoff cannot
recover earlier revisions of a ledger or historical publication dates.

Members
-------

.. automodule:: privateassets.matf
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:
