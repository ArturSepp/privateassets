.. meta::
   :description: Benchmark private equity and private credit cash flows in Python. Calculate
      public market equivalents, Direct Alpha and multi-factor alpha from fund reporting.

.. _privateassets:

Private equity benchmarking in Python: PME and multi-factor alpha
=================================================================

Author: `Artur Sepp <https://github.com/ArturSepp>`_ / First recorded:
`2026-08-23 <https://github.com/ArturSepp/privateassets/commit/09b9d8b927190680ba40b6c07834ab8f714bfae4>`_.

Implemented in `privateassets <https://github.com/ArturSepp/privateassets>`_.
Software citation: `CITATION.cff <https://github.com/ArturSepp/privateassets/blob/main/CITATION.cff>`_.

A public market equivalent (PME) compares a private fund’s cash flows with the outcome of
investing in a public benchmark on the same dates. With ``privateassets`` you can benchmark
private equity and private credit funds against one index or estimate their exposure to
several factors.

* :doc:`Calculate Kaplan–Schoar PME on two sample cash flows <quickstart>`.
* :ref:`Estimate multi-factor alpha from fund cash flows and net asset values (NAVs) <multi-factor-alpha-example>`.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   install
   quickstart
   conventions
   workflows
   api
