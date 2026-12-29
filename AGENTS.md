## Python environment (mandatory)

- On this Windows workspace, always use **uv-managed Python 3.12** to create or repair
  environments, including build and test environments. Never use a Codex runtime, system
  Python, the `py` launcher or a bare `python` command as the base interpreter.
- In PowerShell set
  `$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'`.
  If missing, run `uv python install 3.12` and recheck. If uv is off PATH, use
  `C:\Python\ArturSepp312\Scripts\uv.exe`. Stop if the managed runtime is unavailable.
- Keep environments under `C:\Python`. Never create, use or install into an environment in
  OneDrive. Report any existing OneDrive environment for removal.
- If the environment is missing, run `& $base -m venv C:\Python\PrivateAssets312` before
  invoking any setup helper that requires the environment to exist.
- For repairs, back up `pyvenv.cfg` and the launchers. Preserve installed packages. For a
  standard Python 3.12 venv run `& $base -m venv --upgrade --without-pip C:\Python\PrivateAssets312`.
  For a uv-created 3.12 environment (`uv =` in `pyvenv.cfg`), update only `home` to the
  directory returned by `Split-Path -Parent $base`. Preserve uv's launchers and settings.
- After creation or repair, run the environment's `Scripts\python.exe` with
  `-I -B -c "import encodings, sys; print(sys.version, sys.prefix, sys.base_prefix)"`.
  Verify Python 3.12, the intended environment and the managed base directory before proceeding.
- Use `C:\Python\PrivateAssets312\Scripts\python.exe` for Python, tests, lint and package installation.
  Before any uv project command, set `$env:UV_PROJECT_ENVIRONMENT = 'C:\Python\PrivateAssets312'`
  in the same shell. Never let uv create a checkout-local `.venv`. For `uv pip`, pass
  `--python C:\Python\PrivateAssets312\Scripts\python.exe`.
- Run standard portfolio tasks through
  `& "$env:USERPROFILE\OneDrive\analytics\my_github\ArturSepp\scripts\repo_governance\Invoke-Repo.ps1" -Task verify`.
  Use `-Task check` or `-Task test` for a narrower run. The launcher selects this repository's
  external interpreter and routes generated state to C:.

<!-- BEGIN PRIVATE CI -->
## Local verification and private CI

- Run focused checks locally while editing. Before an authorised push, run the repository's
  local verification (use `Invoke-Repo.ps1 -Task verify` where registered). Batch related,
  verified commits into one push per milestone. Keep unrelated changes separate.
- The $12 monthly GitHub Free compute allowance is shared across each billing owner's
  private repositories. Keep paid usage at $0 with the spending limit enabled.
  Keep standard public CI intact. It does not consume this allowance.
- Before triggering private CI, check the owner's remaining allowance against the estimated
  cost of all jobs, using recent runtimes and accounting for runs in flight.
  Reserve room for required checks. Defer optional runs if usage is unknown. When the
  remaining allowance cannot cover a run, continue locally and report CI as pending
  until the allowance resets.
- Check the exact commit for queued, running or successful checks before dispatching.
  Avoid duplicate runs and empty trigger commits. Diagnose failures locally and retry
  only affected jobs when possible. Retry a billing failure only after the block clears.
- Preserve required PR, packaging and release checks. Report local results separately
  from hosted CI. Never bypass checks, enable paid usage or change repository visibility
  to work around a limit.
<!-- END PRIVATE CI -->

<!-- BEGIN ENVIRONMENT REUSE -->
## Environment reuse and cleanup on Windows

- Reuse `C:\Python\PrivateAssets312` across branches, worktrees, tests, examples,
  documentation and retries. Check `sys.prefix` and the imported source path. Never
  repoint a shared editable install to another checkout. Use a fresh process or output
  directory for repeat runs. Do not create persistent environments per stage or task.
- Preserve explicitly required paper, production, candidate and rollback environments.
  Historical run instructions do not authorise recreating them. Never replace a missing
  production environment with a different version. Follow its qualification procedure.
- For a required clean install, use approved inputs locally or in an existing CI job.
  Locally use at most one temporary `C:\Python\PrivateAssetsCheck312`. Run independent profiles
  sequentially from empty installs. Keep all existing test and isolation requirements.
  Never nest environments or accumulate package copies inside an existing environment.
- If the temporary path is occupied, report it and stop that check. Never choose another
  name or clear a pre-existing path. Set `UV_PROJECT_ENVIRONMENT` to the exact target
  and use its explicit interpreter. Save versions, artifact hashes and results before cleanup.
- In `finally` restore prior settings and remove only the temporary installation created by
  this run, including on failure. First verify ownership, the resolved absolute path, absence
  of links or junctions that could redirect deletion, and that no process is using it.
  Preserve shared caches. Removing any pre-existing environment needs explicit approval.
- Compare `C:\Python` before and after installation or release work. Report any residue.
  A completed check leaves no new temporary environment, package tree or build directory.
<!-- END ENVIRONMENT REUSE -->

<!-- BEGIN LOCAL RUNNERS -->
## Local Python runners (mandatory)

- Every local runner, including research scripts, backtests, diagnostics, examples and
  paper replication scripts, must define `class Locals(Enum)` and `run_local(local: Locals)`.
  This applies in every directory, even for a single case. Keep any additional parameters.
- The `if __name__ == '__main__':` guard must contain only a direct call to
  `run_local(local=Locals.<CASE>)` with an explicit enum member. Preserve the user's selected
  case and settings when editing. Put any run-all logic inside the dispatcher.
- Never replace `Locals` or `run_local` with `main()`, wrap the local entry point in `main()`,
  or route it through a command-line parser. If a CLI is needed, keep it separate and
  have it call `run_local(local=...)`.
<!-- END LOCAL RUNNERS -->

# privateassets — repository conventions

`privateassets` is a public library for private-asset return analytics. It is a
sibling of `optimalportfolios`, not a child: it depends on `qis`, optionally on
`factorlasso`, and imports nothing from `optimalportfolios`.
It does not import `factormodels` either, by the owner's decision of 27 December 2026. A
workflow that needs a FactorModels fit installs both packages and passes loadings as
`beta`; the FactorModels handbook page "Consume a completed model" shows the call.

## OSS documentation standard

- Before creating or substantively revising reader-facing documentation, read the
  [shared OSS documentation standard](https://github.com/ArturSepp/ArturSepp/blob/main/docs/documentation_standard.md).
  It owns the common layout, author/date attribution, portable Markdown mathematics,
  references, reproducible figures, and review requirements.
- Apply this repository's API, docstring, data, build, and validation conventions alongside
  that guide. Keep package-specific procedures here or in the local documentation supplement;
  update common rules in the shared guide instead of maintaining another copy.
- Linking the standard does not mark legacy pages migrated or reviewed. Preserve explicit
  pending work and record checks actually performed.
- Keep site pages in native RST. Every human-authored reader page, including the README,
  contribution guide and data guide, uses the linked Artur Sepp author/date header followed by
  the repository and software-citation block shown in `docs/api.rst`. Use the canonical
  `https://github.com/ArturSepp/privateassets` repository and its `blob/main/CITATION.cff` link;
  Markdown guides express the same links in Markdown.
- Each First recorded date uses that page's earliest verified committer date and links its full
  commit SHA, following renames and earlier source formats. Confirm that the commit contains
  the source. A new uncommitted page keeps the author-only byline until commit evidence exists.

## Build and test

```bash
uv sync --locked --group test
uv run --no-sync pytest                          # core: optional factor tests skip
uv sync --locked --group test --extra factors
uv run --no-sync pytest                          # full: reaches the loading fit
uv run --locked --only-group lint ruff check src/privateassets tests examples docs/conf.py
```

Both dependency profiles must pass before a change lands. On Windows run clean local profiles sequentially using the temporary path above. CI runs the pair on Linux
3.11–3.14 and authoritative Windows/macOS 3.12 cells, and asserts whether
`factorlasso` is importable: a failed optional install otherwise degrades silently
into a green run over two thirds of the suite, which is what happened for several
weeks before 0.6.1.

Line length remains 110 as a per-repository choice. Ruff selects the stack baseline
`E`, `F`, and `W`; `I` remains deliberately absent. Do not reflow the package to
match a sibling.

Tests live in `tests/`. Test data is generated by `tests/synthetic_data.py`, never
downloaded. That module imports
numpy and pandas only, never the library under test, and is frozen once goldens
pin to it.

## Paper workspace policy (PrivateAssets override)

- Keep the entire `papers/` directory local and ignored, including its policy
  and index documents. Never force-add files from this directory.
- Use `paper/`, `drafts/`, `presentations/`, `private/`, `replication/` and
  `agents/` under each `papers/<paper_id>/` workspace.
- All paper input data stays ignored, preserving DATA_README.md. Do not move or
  publish root `data/`, `projects/`, LP records or licensed-data estimates.
- Paper-specific agent reports and prior-art audits belong in ignored
  `papers/<paper_id>/agents/`, overriding the generated shared core's root-only
  location. Repository-wide records remain in root `agents/`.
- Paper tests belong in `replication/tests/`; existing package tests stay in
  root `tests/`. Generated state belongs outside OneDrive and the checkout.
- Run the publication checker against the actual Git index before committing;
  its `--worktree` mode previews unstaged work. Verify both distribution archives.

## Layout

```
src/privateassets/      PUBLIC package. Estimator core only.
  matf/                 the method: PME measures, deflator, panel MLE
tests/                  pytest suite and the synthetic panel
papers/                 PRIVATE, git-ignored. Paper workspaces with a venue.
data/                   PRIVATE, git-ignored. Licensed inputs.
outputs/                git-ignored. Generated artifacts.
projects/               PRIVATE, git-ignored. Mandate engagements, working papers and research projects.
```

`projects/` and `data/` sit inside the working tree for convenience and are
excluded by `.gitignore`. They are not part of the published package.

If `projects/` carries its own git repository, keep it out of the parent's index.
A nested private repository inside a public working tree is one `git add -f` away
from a disclosure.

## Rules

- **Code is public, data is not.** No vendor or LP record, and no file from which
  one could be reconstructed, enters the tracked tree. This includes constants
  estimated on licensed data.
- **State the convention.** Return frequency, annualisation factor, day count and
  excess-versus-total must be explicit on every result.
- Prefer an enforced invariant to a written convention. The four enforcement
  tests in `tests/test_public_api.py` each caught a real defect.

## Conventions

- Imports grouped `# packages` then `# qis / project`. Scientific stack first.
  This is incompatible with isort, so ruff's `I` rule is not selected.
- Type-hint every signature. Keyword arguments one per line with a trailing
  comment giving units or semantics.
- Validate at the top of the function with `raise ValueError(f"... got {x!r}")`.
- Google-style docstrings: one-line lower-case summary, then `Args` / `Returns` /
  `Raises`. The mathematics goes in the docstring in symbol form.
- A change to a public signature needs a `CHANGELOG.md` entry and a version bump.
- A release must agree across `pyproject.toml`, `CITATION.cff` and
  `src/privateassets/__init__.py`.
- Repository examples define a `Locals` enum and a `run_local(local=...)` dispatcher, with
  one explicit enum selection in the `__main__` guard.

<!-- ===== SHARED AGENT CORE (consumer variant) — begin =====
     Generated from SHARED_AGENT_CORE.md in the maintainer's project knowledge. Do not hand-edit
     between these markers — propose the change to the maintainer instead. Variants: builder
     (qis) / consumer / standalone. Centred EW variance from agent core v1.9.
     Last synced 2026-12-29, agent core v1.8; scoped PrivateAssets amendment -->

## Domain invariants

Not inferable from any single file, and the source of numerically wrong code that runs clean:

- **EW variances follow one convention.** Centre on the weighted mean at the estimation
  date, normalise the weights by their actual sum and divide the weighted sum of squares
  by `W - Q / W`. The rule covers a variance, a covariance and the residual variance that
  enters a covariance `B F B' + D` built with the same fitted loadings: the loadings
  already carry the noise that the fit absorbed, so a deduction for fitted slopes counts
  it twice. A divisor `W - h` with the weighted hat trace, or an effective-dof divisor,
  estimates the error variance for standard errors and GLS weights only. The centred
  estimate equals `pandas.ewm().var()` and `.cov()`. Subtracting `qis.compute_ewm(x)` from
  `x` and then taking a second moment understates a variance by `(N-1)^2 / (N (N+1))` and
  is not used. Betas and correlations do not depend on the level.
- For demeaned EW estimates in QIS use `qis.compute_ewm_covar_tensor` or
  `qis.compute_ewm_vol` with `mean_adj_type=qis.MeanAdjType.EWMA`, or
  `qis.estimate_rolling_ewma_covar(demean=True)`.
- **No look-ahead, anywhere in a backtest path.** A weight decided at *t* is applied over
  *[t, t+1]*. Estimation is point-in-time: `MeanAdjType.INSAMPLE` subtracts a full-sample mean
  and is therefore forward-looking — correct for a descriptive exhibit, wrong inside a backtest.
- **Return convention is stated, never implied** — `qis.to_returns(..., is_log_returns=...)`.
  Annualisation follows from the frequency; never silently switch convention, frequency, or
  annualisation factor.
- **Sharpe has three explicitly labelled conventions** in `qis`; excess variants need
  `PerfParams.rates_data`. State which one a number uses.
- **`qis.BootstrapType.STATIONARY` wraps circularly from qis 5.1.0.** Any result resampled under
  an earlier version does not reproduce.
- One convention per concept across the stack. If two packages disagree, that is a bug to
  report, not a difference to accommodate.

## Use the stack before you write it

This package consumes `qis` (analytics, backtesting, reporting); `factorlasso` (factor
covariance) enters only via the optional `factors` extra. Reimplementing a capability they
export is a defect, not a convenience. Triggers — stop and check the export list before
writing: backtest, rebalance, turnover, drawdown, Sharpe, volatility target, bootstrap,
resample, unsmooth, covariance, correlation, regime, factsheet, tracking error, realised
tracking error, information ratio, benchmark beta, marginal contribution, risk contribution.

- **The hard stop:** a `for` loop over dates accumulating a position, a weight or a P&L is
  `qis.backtest_model_portfolio`. The hand-rolled version gets drift adjustment wrong — `qis`
  holds *units* between rebalancings, not weights.
- **Never hand-roll `d' Σ d`, a beta ratio, or a TE decomposition.** Ex-ante tracking error,
  factor exposures, benchmark beta and marginal TE come from `qis.RiskModel` (a plain
  `{date: covar}` dict constructs a covariance-only model); realised ex-post TE is
  `qis.compute_ewma_realised_tracking_error` (EWMA series), and whole-sample TE/IR scalars are
  `qis.compute_te_ir_errors`.
- **Never invent a symbol.** Set `$py` to the repository’s Python executable.
  List all declared exports, including names loaded on demand, with
  `& $py -c "import privateassets; print(privateassets.__all__)"`.
  For QIS, use `& $py -c "import qis; print(qis.__all__)"`.
  `qis.api.CORE_API` documents the core subset. Check keywords with `help(qis.<symbol>)`.
  Report missing symbols before writing code that depends on them.
- **If you genuinely must reimplement**, name the rejected stack symbol and why, in a comment on
  the line above the definition — that turns a silent divergence into a reviewable decision.
- Never introduce `quantstats`, `pyfolio`, `empyrical`, `ffn`, `bt`, or an ad-hoc statistics
  layer.

## Verification loop

- Plan → patch → verify. Name the verification command and its result when proposing a patch.
- A second pass is mandatory where a plausible patch can be numerically wrong and still run
  clean: estimation windows, the unsmoothing path, interpolation of infrequent returns,
  annualisation, anything resampled. Verify against a reference computed a different way, and
  say which.
- Prove a new test fails before trusting that it passes: reintroduce the defect, watch it fail,
  restore.

## Escalation and scope

- Stop and propose before proceeding when a change would exceed roughly five files, alter a
  public signature, or touch a numerical path.
- Never change numerical results, random seeds, or computed values unless the change is the
  request.
- A public-signature change carries a `CHANGELOG.md` entry and a version bump in the same
  change. Removing a keyword argument from a function taking `**kwargs` is a silent break — the
  caller's keyword is swallowed and nothing raises. Treat it as breaking.
- Do not refactor beyond the requested scope. Propose the wider change; do not perform it.

## Concurrent sessions

More than one agent or session may work on this checkout at the same time, so a file can change
between your read of it and your write.

- Re-read a file from disk immediately before editing it. Never write a file from an earlier
  read: a whole-file write from a stale copy silently reverts another session's work.
- Prefer minimal anchored edits over whole-file replacement. If the on-disk content is not what
  you expected, stop and reconcile your change onto the current content rather than overwrite.

## Agent-generated artifacts

All agent-generated roadmaps, execution plans, audits, reports, handoffs, and other working
outputs live under the repository-root `agents/` directory, which is local and ignored by Git.
Never create `ROADMAP_*.md`, `Claude outputs/`, `Codex outputs/`, or similar agent-output
artifacts at the repository root. Name feature roadmaps `agents/ROADMAP_<feature>.md`. An
execution request names the file and stage. A stage is complete when its stated verification
command passes; its out-of-scope list is binding.

<!-- ===== SHARED AGENT CORE — end ===== -->
