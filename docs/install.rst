.. meta::
   :description: Install privateassets from PyPI and run the offline KS-PME quickstart. Add the
      optional factors extra to fit shrinkage factor loadings.

.. _installation:

Install privateassets for private equity PME in Python
======================================================

Author: `Artur Sepp <https://github.com/ArturSepp>`_ / First recorded:
`2026-08-23 <https://github.com/ArturSepp/privateassets/commit/09b9d8b927190680ba40b6c07834ab8f714bfae4>`_.

Implemented in `privateassets <https://github.com/ArturSepp/privateassets>`_.
Software citation: `CITATION.cff <https://github.com/ArturSepp/privateassets/blob/main/CITATION.cff>`_.

Install the core package from PyPI:

.. code-block:: console

   pip install privateassets

Try the :doc:`offline KS-PME quickstart <quickstart>` to check the installation with two
synthetic cash flows. The core package supports KS-PME, Direct Alpha and deflator pricing
with supplied factor exposures and dated quarterly matrices.

PrivateAssets 0.13.0 requires Python 3.11.5 or newer. Older releases retain
their published Python requirements.

.. _install-factors:

Optional factor estimation
--------------------------

Install the ``factors`` extra for automatic covariance estimation, KN16 moment
calibration or sign-constrained shrinkage estimates of fund exposures.

.. code-block:: console

   pip install "privateassets[factors]"

For the development version, run ``pip install ".[factors]"`` from the
PrivateAssets repository root. The extra requires ``factorlasso>=2.1.0``.
The development lock selects QIS 6.6.1 and FactorLasso 2.2.1 from PyPI.

For workflows that fit a model outside PrivateAssets and pass its loadings as
``beta``, the opt-in ``downstream`` dependency group locks FactorModels 0.10.0.
Neither the core install nor the ``factors`` extra installs FactorModels.

With a core installation, pass both ``beta`` and ``sigma_by_period`` for MATF pricing.
Classical PME calculations remain available in core. Historical releases
retain their licences. Package and dependency notices remain separate.

The reviewed Windows core and factors environments also include native libraries
and headers subject to the GCC Runtime Library Exception, Microsoft Visual C++
redistributable terms and NVIDIA CUDA header terms bundled with Numba. CPU
calculations do not require a CUDA backend or runtime. The packaged
``THIRD_PARTY_NOTICES.md`` retains identified OpenBLAS and LAPACK notices. This
review does not certify other versions, platforms or redistribution of an entire
environment.
