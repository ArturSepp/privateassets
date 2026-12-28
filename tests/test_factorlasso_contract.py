"""PrivateAssets is a consumer of FactorLasso estimates."""
import ast
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from privateassets.matf import kn16_sdf_params, rolling_factor_covar
from tests.synthetic_data import make_factor_levels


def nonprovider_calls(source: str) -> list[int]:
    """catch direct, imported and assigned estimator aliases without importing optional packages."""
    tree = ast.parse(source)
    estimators = {'cov', 'corr', 'corrcoef', 'estimate_rolling_ewma_covar', 'compute_ewm_covar_tensor',
                  'compute_ewm_covar', 'compute_hac_covariance', 'estimate_residual_correlation'}
    modules = {a.asname or a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
               for a in node.names if a.name == 'factorlasso'}
    factories = {a.asname or a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                 and node.module == 'privateassets.matf._factorlasso' for a in node.names
                 if a.name == 'provider'}
    if any(isinstance(node, ast.FunctionDef) and node.name == 'provider' for node in tree.body):
        factories.add('provider')

    def provider_call(node: ast.expr) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in factories

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and provider_call(node.value):
            modules.update(t.id for t in node.targets if isinstance(t, ast.Name))
    violations = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] != 'factorlasso'
                and any(a.name in estimators for a in node.names)):
            violations.append(node.lineno)
        if isinstance(node, ast.Attribute) and node.attr in estimators:
            owner = node.value
            if not (isinstance(owner, ast.Name) and owner.id in modules or provider_call(owner)):
                violations.append(node.lineno)
        if isinstance(node, ast.keyword) and node.arg == 'cov_type':
            violations.append(node.lineno)
    return violations


def test_estimator_aliases() -> None:
    assert nonprovider_calls('from qis import compute_ewm_covar as c; c(x)') == [1]
    assert nonprovider_calls('import numpy as n; c = n.cov; c(x)') == [1]
    assert nonprovider_calls('from statsmodels.api import OLS; OLS(y, x).fit(cov_type="HAC")') == [1]
    assert not nonprovider_calls('import factorlasso as fl; fl.compute_hac_covariance(x)')


def test_no_private_covariance_estimator() -> None:
    root = Path(__file__).resolve().parents[1] / 'src' / 'privateassets'
    assert not [(file.name, line) for file in root.rglob('*.py')
                for line in nonprovider_calls(file.read_text(encoding='utf-8-sig'))]


def test_no_local_fallback_when_provider_is_absent() -> None:
    with patch.dict(sys.modules, {'factorlasso': None}):
        with pytest.raises(ImportError, match='factors'):
            rolling_factor_covar(make_factor_levels())
        with pytest.raises(ImportError, match='factors'):
            kn16_sdf_params(pd.Series([.1, .2]), pd.Series([0., 0.]))


def test_legacy_provider_is_rejected_before_automatic_pricing() -> None:
    from types import SimpleNamespace

    old = SimpleNamespace(compute_ewm=None, compute_ewm_covar=None, compute_hac_covariance=None)
    with patch.dict(sys.modules, {'factorlasso': old}):
        with pytest.raises(ImportError, match=r'2\.1\.0'):
            rolling_factor_covar(make_factor_levels())


def test_provider_rejects_the_previous_dated_estimator() -> None:
    """The 2.0 API has all the entry points but still uses the old variance convention."""
    fl = pytest.importorskip('factorlasso')
    with patch.object(fl, '__version__', '2.0.0'):
        with pytest.raises(ImportError, match=r'2\.1\.0'):
            rolling_factor_covar(make_factor_levels())


def test_quarterly_covariance_matches_monthly_closes() -> None:
    """Check all four factors from the first quarter, including weekend quarter ends."""
    pytest.importorskip('factorlasso')
    levels = make_factor_levels(start='2010-12-31', end='2014-12-31')
    returns = np.log(levels.resample('ME').last()).diff().iloc[1:]
    expected = returns.ewm(span=60).cov() * 3
    actual = rolling_factor_covar(levels)
    assert sorted(actual) == list(returns.index[returns.index.is_quarter_end])
    for date, matrix in actual.items():
        np.testing.assert_allclose(matrix, expected.loc[date], rtol=1e-10, atol=1e-15)


def test_provider_called_and_invalid_result_rejected() -> None:
    fl = pytest.importorskip('factorlasso')
    levels = make_factor_levels().iloc[:, :1]
    original = fl.estimate_rolling_factor_covariance

    def corrupt(data, request):
        result = original(data, request)
        next(iter(result.matrices.values())).attrs['validated'] = False
        return result

    with patch.object(fl, 'estimate_rolling_factor_covariance', side_effect=corrupt):
        with pytest.raises(ValueError, match='covariance'):
            rolling_factor_covar(levels)
    with patch.object(fl, 'estimate_sample_covariance', wraps=fl.estimate_sample_covariance) as sample:
        _, _, variance = kn16_sdf_params(pd.Series([.1, .2, .3]), pd.Series([0.] * 3))
        assert variance == pytest.approx(.04)
        assert sample.call_args.kwargs == {'periods_per_year': 4, 'units': 'annual'}


def test_missing_month_reaches_factorlasso_as_missing() -> None:
    fl = pytest.importorskip('factorlasso')
    levels = make_factor_levels(start='2010-12-31', end='2014-12-31').iloc[:, :1]
    missing = pd.Timestamp('2012-06-30')
    levels = levels.loc[levels.index.to_period('M') != missing.to_period('M')]
    with patch.object(fl, 'estimate_rolling_factor_covariance',
                      wraps=fl.estimate_rolling_factor_covariance) as export:
        result = rolling_factor_covar(levels)
        assert export.call_count == 1
        data, spec = export.call_args.args
        pd.testing.assert_frame_equal(data, levels)
        assert spec.units == 'quarterly' and spec.factor_order == tuple(levels)
    actual = fl.estimate_rolling_factor_covariance(levels, spec)
    assert actual.matrices[max(result)].attrs['coverage'] == [46]
    for date, matrix in actual.matrices.items():
        np.testing.assert_array_equal(matrix.values, result[date])


def test_automatic_path_requires_full_provider_receipt() -> None:
    fl = pytest.importorskip('factorlasso')
    levels = make_factor_levels().iloc[:, :1]
    original = fl.estimate_rolling_factor_covariance

    def incomplete(data, request):
        response = original(data, request)
        del next(iter(response.matrices.values())).attrs['result_id']
        return response

    with patch.object(fl, 'estimate_rolling_factor_covariance', side_effect=incomplete):
        with pytest.raises(ValueError, match='covariance'):
            rolling_factor_covar(levels)


def test_no_raw_estimation_calls_in_consumer() -> None:
    root = Path(__file__).resolve().parents[1] / 'src' / 'privateassets'
    banned = {'compute_ewm', 'compute_ewm_covar', 'compute_hac_covariance', 'estimate_residual_correlation'}
    assert not [(f.name, node.lineno) for f in root.rglob('*.py')
                for node in ast.walk(ast.parse(f.read_text(encoding='utf-8-sig')))
                if isinstance(node, ast.Attribute) and node.attr in banned]


def test_supplied_export_integrity_is_checked_without_provider() -> None:
    from privateassets.matf._factorlasso import supplied_path

    date = pd.Timestamp('2020-03-31')
    x = pd.DataFrame([[.04]], index=['x'], columns=['x'])
    x.attrs.update(matrix_sha256='0' * 64, validated=True, status='ready')
    with patch.dict(sys.modules, {'factorlasso': None}):
        with pytest.raises(ValueError, match='fingerprint'):
            supplied_path({date: x}, x.index)
