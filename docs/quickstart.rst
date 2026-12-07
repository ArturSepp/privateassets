.. meta::
   :description: Run a Kaplan–Schoar public market equivalent (KS-PME) calculation in Python.
      Use two synthetic cash flows and a benchmark to see why a multiple of 1.00 means a match.

.. _five-minute-quickstart:

.. _offline-pme-quickstart:

Calculate Kaplan–Schoar PME in Python with a cash-flow example
==============================================================

Author: `Artur Sepp <https://github.com/ArturSepp>`_ / First recorded:
`2026-09-08 <https://github.com/ArturSepp/privateassets/commit/e9092d6160951fab1a7ccc814d994200bcdd4e48>`_.

Implemented in `privateassets <https://github.com/ArturSepp/privateassets>`_.
Software citation: `CITATION.cff <https://github.com/ArturSepp/privateassets/blob/main/CITATION.cff>`_.

On 1 January 2020 an investor contributes 100. On 1 January 2021 the fund distributes 110,
with zero residual net asset value (NAV). Over the same dates the benchmark index rises from
100 to 110. Investing the contribution in the benchmark would also have produced 110, so
the Kaplan–Schoar public market equivalent (KS-PME) is **110 / 110 = 1.00**. This
dimensionless multiple means the fund matched the benchmark over the two cash-flow dates.

Run this calculation with :doc:`the core package <install>`. Contributions are negative and
distributions positive from the investor’s perspective.

.. literalinclude:: ../examples/first_success.py
   :language: python
   :start-at: dates = pd.Series
   :end-before: if not np.isfinite
   :dedent: 4
   :prepend: import pandas as pd
             from privateassets.matf import ks_pme
   :append: print(f"{pme:.2f}")

The example prints ``1.00`` using only synthetic inputs.

Reproducible released workflow
------------------------------

The tested support floor for this CPU workflow is **privateassets 0.7.1** on Python 3.12.
This is a verified floor, not the historical introduction version. Install core without extras;
save the existing package-owned script and run it outside synchronized folders:

.. code-block:: powershell

   python -m pip install "privateassets==0.7.1"
   python -c "from importlib.metadata import version; import privateassets as p; print(version('privateassets')); print(p.__file__)"
   Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/ArturSepp/PrivateAssets/871c7f330fbbf86d496a8f716db57b4c17cd0fa6/examples/first_success.py' -OutFile first_success.py
   python first_success.py

Installation and saving the script need internet; execution is offline. Measure installation
separately from execution and allow any first Numba compilation to finish. There is no universal
time-to-first-result promise.

The MIT core consumes qis. The optional ``factors`` extra adds FactorLasso; it is not needed
for this path. Preserve its separate dependency/licence boundary when choosing later workflows.
`Stable documentation <https://privateassets.readthedocs.io/en/stable/>`_ is the release channel;
`latest <https://privateassets.readthedocs.io/en/latest/>`_ follows main and may describe unreleased
changes. Check the build's source version rather than inferring it from a stable alias.

Run the canonical example
-------------------------

Install the core package as described in :doc:`install`. The deterministic
example below calculates PME on synthetic cash flows without files, network
access, or optional extras.

From a source checkout, run:

.. code-block:: console

   python examples/first_success.py

The script prints the installed package version followed by
``core PME calculation succeeded``. The ``examples/`` directory is not shipped
in the wheel; wheel users can copy the complete script below.

.. literalinclude:: ../examples/first_success.py
   :language: python

Read :doc:`conventions` before applying the :doc:`workflows` to empirical inputs.
