"""Validate covariance inputs and request estimates only from the optional FactorLasso provider."""
from __future__ import annotations

from hashlib import sha256
from types import ModuleType

import numpy as np
import pandas as pd


def provider() -> ModuleType:
    """keep the core importable with no estimation dependency."""
    try:
        import factorlasso
    except ImportError as exc:
        raise ImportError("covariance estimation requires privateassets[factors]. "
                          "For core MATF pricing supply beta and dated sigma_by_period.") from exc
    required = ('CovarianceRequest', 'estimate_rolling_factor_covariance',
                'estimate_sample_covariance', 'estimate_covariance_scenarios',
                'estimate_influence_covariance')
    # Earlier providers expose the same functions but use a different variance convention.
    version = getattr(factorlasso, '__version__', '0.0.0').partition('+')[0].partition('.post')[0]
    if not all(hasattr(factorlasso, name) for name in required) or np.lib.NumpyVersion(version) < '2.1.0':
        raise ImportError("upgrade privateassets[factors] to use FactorLasso >= 2.1.0")
    return factorlasso


def checked(matrix: np.ndarray, size: int) -> np.ndarray:
    """validate the provider contract, without modifying the matrix."""
    values = np.asarray(matrix, dtype=float)
    if values.shape != (size, size) or not np.isfinite(values).all():
        raise ValueError(f"expected a finite covariance of shape {(size, size)}, got {values.shape}")
    if not np.allclose(values, values.T, atol=1e-12, rtol=1e-10) or (values.diagonal() < 0).any():
        raise ValueError("covariance must be symmetric with nonnegative variances")
    return values.copy()


def _fingerprint(values: np.ndarray) -> str:
    return sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest()


def checked_export(matrix: pd.DataFrame, labels: pd.Index, units: str) -> np.ndarray:
    """validate a direct response from the installed provider, including untimed inference."""
    if not isinstance(matrix, pd.DataFrame):
        raise ValueError("expected labelled covariance")
    attrs = matrix.attrs
    if (not matrix.index.equals(labels) or not matrix.columns.equals(labels)
            or attrs.get('provider_version') != provider().__version__ or attrs.get('units') != units
            or attrs.get('validated') is not True or attrs.get('status') != 'ready'
            or attrs.get('warmup_status') != 'ready' or attrs.get('order') != list(labels)
            or not attrs.get('input_id') or not attrs.get('result_id')
            or attrs.get('matrix_sha256') != _fingerprint(matrix.values)):
        raise ValueError("invalid or incomplete provider covariance export")
    return checked(matrix.values, len(labels))


def validate_matrix(matrix: pd.DataFrame, labels: pd.Index, date: pd.Timestamp,
                    *, units: str) -> np.ndarray:
    """check a dated provider export against the requested axes, horizon and information set."""
    if pd.isna(date) or date.tz is not None or not labels.is_unique:
        raise ValueError("covariance requires a known unzoned date and unique labels")
    if (not isinstance(matrix, pd.DataFrame) or not matrix.index.equals(labels)
            or not matrix.columns.equals(labels)):
        raise ValueError(f"covariance axes and labels at {date} must match {list(labels)!r} in order")
    if matrix.attrs.get('units', units) != units:
        raise ValueError(f"supplied covariance must use {units} units")
    attrs = matrix.attrs
    if 'matrix_sha256' in attrs and attrs['matrix_sha256'] != _fingerprint(matrix.values):
        raise ValueError(f"covariance fingerprint mismatch at {date}")
    validated = attrs.get('validated', True)
    if not isinstance(validated, (bool, np.bool_)) or not validated:
        raise ValueError(f"provider rejected covariance at {date}")
    if 'status' in attrs and attrs['status'] not in ('ok', 'valid', 'validated', 'ready', 'success'):
        raise ValueError(f"unavailable covariance at {date}: {attrs['status']!r}")
    as_of = pd.Timestamp(attrs.get('as_of', date))
    available = pd.Timestamp(attrs.get('available_through', as_of))
    last = pd.Timestamp(attrs.get('last_observation', available))
    if (pd.isna(as_of) or as_of.tz is not None or pd.isna(available)
            or available.tz is not None or available > as_of
            or attrs.get('warmup_status', 'ready') != 'ready'
            or ('order' in attrs and list(attrs['order']) != list(labels))):
        raise ValueError(f"inconsistent covariance metadata at {date}")
    if as_of > date or pd.isna(last) or last.tz is not None or last > available:
        raise ValueError(f"covariance at {date} uses future or undated observations")
    return checked(matrix.values, len(labels))


def supplied_path(matrices: dict[pd.Timestamp, pd.DataFrame],
                  factors: pd.Index) -> dict[pd.Timestamp, np.ndarray]:
    """accept only quarterly, point-in-time matrices with the requested factor labels."""
    result = {}
    for key, matrix in matrices.items():
        date = pd.Timestamp(key)
        if (pd.isna(date) or not date.is_quarter_end or date.tz is not None
                or date != date.normalize() or date in result):
            raise ValueError(f"expected unique unzoned quarter ends, got {key!r}")
        result[date] = validate_matrix(matrix, factors, date, units='quarterly')
    return result


def sample_moments(data: pd.DataFrame, *, periods_per_year: float | None = None) -> pd.DataFrame:
    """request a labelled descriptive sample moment in the units required by pricing."""
    units = 'annual' if periods_per_year is not None else 'native'
    result = provider().estimate_sample_covariance(
        data, periods_per_year=periods_per_year if periods_per_year is not None else 1., units=units)
    checked_export(result, data.columns, units)
    if not result.attrs.get('descriptive'):
        raise ValueError("expected a descriptive covariance")
    return result


def request_path(levels: pd.DataFrame, span: int, *, returns_freq: str = 'ME',
                 review_freq: str = 'QE', demean: bool = True, cutoff: pd.Timestamp | None = None,
                 max_age: int | None = None) -> tuple[dict, dict]:
    """request one complete provider path. Keep the provider's observation dates and metadata."""
    fl = provider()
    if levels.empty or not isinstance(levels.index, pd.DatetimeIndex):
        raise ValueError("expected nonempty levels on a DatetimeIndex")
    end = levels.index[-1] if cutoff is None else pd.Timestamp(cutoff)
    spec = fl.CovarianceRequest(
        cutoff=end, available_through=end, factor_order=tuple(levels.columns),
        window_start=levels.index[0], return_frequency=returns_freq, review_frequency=review_freq,
        span=span, demean=demean, units='quarterly', convention='log excess',
        currency=levels.attrs.get('currency', 'unspecified'), model_id='matf_ewma',
        max_close_age_days=max_age)
    response = fl.estimate_rolling_factor_covariance(levels, spec)
    if response.request != spec:
        raise ValueError("covariance response does not match the request")
    matrices = {}
    diagnostics = response.diagnostics
    if set(response.matrices) != {k for k, row in diagnostics.items() if row['status'] == 'ready'}:
        raise ValueError("inconsistent covariance dates")
    for date, row in diagnostics.items():
        if date > end or row.get('status') not in ('ready', 'burn_in'):
            raise ValueError(f"unavailable covariance at {date}")
        if row['status'] == 'burn_in':
            continue
        frame = response.matrices[date]
        checked_export(frame, levels.columns, spec.units)
        attrs = frame.attrs
        if (attrs != row
                or attrs.get('model_id') != spec.model_id or attrs.get('currency') != spec.currency
                or attrs.get('frequency') != returns_freq or attrs.get('review_frequency') != review_freq
                or attrs.get('convention') != spec.convention or attrs.get('span') != span
                or attrs.get('demean') != demean
                or attrs.get('as_of') != date.isoformat()
                or not attrs.get('last_observation') or not attrs.get('coverage')):
            raise ValueError(f"incomplete or inconsistent covariance receipt at {date}")
        matrices[date] = validate_matrix(frame, levels.columns, date, units='quarterly')
    return matrices, diagnostics


def covariance_receipt(matrices: dict, diagnostics: dict, factors: pd.Index, automatic: bool) -> dict:
    """retain provider identities without attributing the installed version to external inputs."""
    results = {}
    for date, attrs in sorted(diagnostics.items()):
        row = {}
        for key in ('result_id', 'input_id', 'provider_version', 'status', 'model_id',
                    'scenario', 'currency', 'warmup_status', 'convention', 'frequency',
                    'review_frequency', 'missing_policy'):
            if key in attrs:
                row[key] = str(attrs[key])
        for key in ('as_of', 'last_observation', 'available_through', 'window_start'):
            if attrs.get(key) is not None:
                row[key] = pd.Timestamp(attrs[key]).isoformat()
        if date in matrices:
            row['matrix_sha256'] = _fingerprint(matrices[date])
        row['validated'] = bool(attrs['validated']) if 'validated' in attrs else None
        if automatic:
            for key in ('input_rows', 'min_eigenvalue', 'coverage', 'overlap', 'scale', 'span',
                        'min_periods', 'demean', 'max_close_age_days'):
                if key in attrs:
                    row[key] = attrs[key]
        results[date.isoformat()] = row
    return dict(results=results, factors=list(factors), units='quarterly',
                first_result=min(matrices).isoformat() if matrices else None,
                last_result=max(matrices).isoformat() if matrices else None,
                count=len(matrices), source='factorlasso' if automatic else 'supplied')
