# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Forecaster API backed by BigQuery's managed ``AI.FORECAST`` (TimesFM) service.

Mirrors the ``timesfm3.TimesFM3Forecaster`` interface without requiring local
PyTorch/MLX weights or accelerators. Usage is governed by the Google Cloud Terms
of Service (https://cloud.google.com/product-terms).
"""

from __future__ import annotations

import dataclasses
import datetime
import io
import logging
import math
from numbers import Integral
import re
import threading
from typing import Any, Iterator, Sequence
import uuid

import numpy as np

_LOGGER = logging.getLogger(__name__)

_MODEL_NAME = "TimesFM 3.0"
_MIN_HISTORY_POINTS = 3
_SIGMA_THRESHOLD = 1e-7
_EPOCH_SQL = "TIMESTAMP '2000-01-01 00:00:00 UTC'"
# Well below BigQuery's 1 MB SQL query text limit.
_DEFAULT_INLINE_MAX_BYTES = 256_000
_DEFAULT_TEMP_TABLE_TTL_SECONDS = 3600
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_BIGQUERY_INSTALL_HINT = 'pip install "timesfm[bigquery]"'


def _import_bigquery() -> Any:
  """Lazily imports ``google.cloud.bigquery`` with an actionable error."""
  try:
    from google.cloud import bigquery
  except ImportError as exc:
    raise ImportError(
      "The BigQuery backend requires optional dependencies. "
      f"Install them with: {_BIGQUERY_INSTALL_HINT}"
    ) from exc
  return bigquery


def _import_pyarrow() -> tuple[Any, Any]:
  """Lazily imports ``pyarrow`` and ``pyarrow.parquet`` for Parquet uploads."""
  try:
    import pyarrow as pa
    import pyarrow.parquet as pq
  except ImportError as exc:
    raise ImportError(
      "Large-batch BigQuery uploads require pyarrow. "
      f"Install optional dependencies with: {_BIGQUERY_INSTALL_HINT}"
    ) from exc
  return pa, pq


@dataclasses.dataclass(frozen=True)
class ForecastOutput:
  """Structured output of a forecast on a single time series.

  The first three fields match ``timesfm3.ForecastOutput`` for drop-in
  compatibility. Because BigQuery ``AI.FORECAST`` returns a single (potentially
  asymmetric) prediction interval rather than the 9-decile quantile array,
  ``quantiles`` is always ``None`` and the interval bounds are exposed on
  ``prediction_interval_lower_bound`` and ``prediction_interval_upper_bound``.
  Output arrays use ``np.float64`` (matching BigQuery ``FLOAT64``), whereas the
  local PyTorch and MLX backends return ``np.float32``.
  """

  ts_id: str | None = None
  forecast: np.ndarray | None = None
  quantiles: np.ndarray | None = None
  confidence_level: float | None = None
  prediction_interval_lower_bound: np.ndarray | None = None
  prediction_interval_upper_bound: np.ndarray | None = None


def _validate_confidence_level(confidence_level: float) -> float:
  if isinstance(confidence_level, bool) or not isinstance(
    confidence_level, (int, float)
  ):
    raise ValueError(
      f"confidence_level must be a float in [0, 1), got {confidence_level!r}."
    )
  val = float(confidence_level)
  if not math.isfinite(val) or val < 0.0 or val >= 1.0:
    raise ValueError(f"confidence_level must be in [0, 1), got {val!r}.")
  return val


def _to_2d_float_array(arr: Any, name: str) -> tuple[np.ndarray, bool]:
  """Converts a 1D or 2D array-like input to a float64 2D array and ``was_1d``."""
  out = np.asarray(arr, dtype=np.float64)
  if out.ndim == 1:
    was_1d = True
    out = out[np.newaxis, :]
  elif out.ndim == 2:
    was_1d = False
  else:
    raise ValueError(
      f"{name} must be 1D (time,) or 2D (channels, time), got shape {out.shape}."
    )
  if out.shape[0] == 0:
    raise ValueError(f"{name} must have at least one channel, got {out.shape}.")
  if np.isinf(out).any():
    raise ValueError(f"{name} contains infinite values, which are unsupported.")
  return out.copy(), was_1d


def _leading_all_nan_count(arr2d: np.ndarray) -> int:
  """Returns the number of leading timesteps where all rows are NaN."""
  if arr2d.shape[1] == 0:
    return 0
  all_nan = np.isnan(arr2d).all(axis=0)
  if all_nan.all():
    return arr2d.shape[1]
  return int(np.argmax(~all_nan))


def _linear_interpolate_rows(arr2d: np.ndarray, name: str) -> np.ndarray:
  """Linearly interpolates NaN values independently along each row."""
  nan_mask = np.isnan(arr2d)
  if not nan_mask.any():
    return arr2d
  result = arr2d.copy()
  for r in range(result.shape[0]):
    row_nans = nan_mask[r]
    if not row_nans.any():
      continue
    valid_mask = ~row_nans
    if not valid_mask.any():
      raise ValueError(f"{name} channel {r} contains only NaN values.")
    valid_idx = valid_mask.nonzero()[0]
    result[r, row_nans] = np.interp(
      row_nans.nonzero()[0], valid_idx, result[r, valid_idx]
    )
  return result


def _znorm_stats(arr: np.ndarray) -> tuple[float, float]:
  """Returns ``(mean, std)`` for z-normalization, ignoring NaNs."""
  mu = float(np.nanmean(arr))
  sigma = float(np.nanstd(arr))
  if not math.isfinite(mu):
    mu = 0.0
  if not math.isfinite(sigma) or sigma < _SIGMA_THRESHOLD:
    sigma = 1.0
  return mu, sigma


def _is_nonnegative(arr2d: np.ndarray) -> np.ndarray:
  """Returns a per-row boolean mask indicating all finite values are >= 0."""
  result = np.zeros(arr2d.shape[0], dtype=bool)
  for r in range(arr2d.shape[0]):
    valid = arr2d[r][~np.isnan(arr2d[r])]
    result[r] = valid.size > 0 and bool(np.all(valid >= 0.0))
  return result


def _format_sql_float(val: float | None) -> str:
  if val is None or math.isnan(val):
    return "NULL"
  return repr(float(val))


def _validate_covariate_list(
  cov_list: Sequence[np.ndarray | None] | None,
  num_series: int,
  name: str,
) -> tuple[list[np.ndarray | None], int]:
  """Validates covariate list length and consistent channel count."""
  if cov_list is None:
    return [None] * num_series, 0
  if len(cov_list) != num_series:
    raise ValueError(
      f"{name} must have length {num_series} to match contexts, got {len(cov_list)}."
    )
  if all(item is None for item in cov_list):
    return [None] * num_series, 0
  if any(item is None for item in cov_list):
    raise ValueError(
      f"{name} must either be provided for every series in the batch or omitted "
      "(all None); BigQuery AI.FORECAST uses a single schema per batch query."
    )
  converted = [
    _to_2d_float_array(item, f"{name}[{i}]")[0] for i, item in enumerate(cov_list)
  ]
  num_channels = converted[0].shape[0]
  for i, arr in enumerate(converted):
    if arr.shape[0] != num_channels:
      raise ValueError(
        f"All entries in {name} must have the same number of channels, "
        f"but {name}[0] has {num_channels} and {name}[{i}] has {arr.shape[0]}."
      )
  return converted, num_channels


def _build_column_names(
  num_targets: int, num_past_cov: int, num_future_cov: int
) -> tuple[list[str], list[str], list[str]]:
  target_cols = [f"target_{i}" for i in range(num_targets)]
  past_cols = [f"past_cov_{i}" for i in range(num_past_cov)]
  future_cols = [f"future_cov_{i}" for i in range(num_future_cov)]
  return target_cols, past_cols, future_cols


def _build_inline_source_sql(
  contexts: Sequence[np.ndarray],
  past_covs: Sequence[np.ndarray | None],
  future_covs: Sequence[np.ndarray | None],
  horizon: int,
  target_cols: Sequence[str],
  past_cols: Sequence[str],
  future_cols: Sequence[str],
  max_bytes: int,
) -> str | None:
  """Builds an inline ``UNNEST(ARRAY<STRUCT<...>>[...])`` subquery.

  Returns ``None`` as soon as the rendered SQL exceeds ``max_bytes`` so callers
  can switch to a temporary table upload without formatting the full payload.
  """
  value_cols = [*target_cols, *past_cols, *future_cols]
  struct_fields = ", ".join(
    ["ts_id INT64", "step INT64"] + [f"{c} FLOAT64" for c in value_cols]
  )
  select_cols = ", ".join(value_cols)
  prefix = (
    "SELECT ts_id, "
    f"TIMESTAMP_ADD({_EPOCH_SQL}, INTERVAL step DAY) AS ts, "
    f"{select_cols} "
    f"FROM UNNEST(ARRAY<STRUCT<{struct_fields}>>["
  )
  suffix = "])"
  running_bytes = len(prefix) + len(suffix)
  if running_bytes > max_bytes:
    return None

  has_future = bool(future_cols)
  # Even "(0, 0, 0)" needs two parentheses, one byte per field and
  # two bytes per separator. Avoid rendering a doomed inline prefix
  # before staging large batches as Parquet.
  rows = sum(ctx.shape[1] for ctx in contexts)
  if has_future:
    rows += len(contexts) * horizon
  min_row_bytes = 6 + 3 * len(value_cols)
  if running_bytes + rows * min_row_bytes + 2 * max(rows - 1, 0) > max_bytes:
    return None

  tuples: list[str] = []
  for sid, ctx in enumerate(contexts):
    hist_len = ctx.shape[1]
    total_len = hist_len + horizon if has_future else hist_len
    po = past_covs[sid]
    pf = future_covs[sid]
    for step in range(total_len):
      parts = [str(sid), str(step)]
      if step < hist_len:
        for r in range(len(target_cols)):
          parts.append(_format_sql_float(float(ctx[r, step])))
        for r in range(len(past_cols)):
          assert po is not None
          parts.append(_format_sql_float(float(po[r, step])))
      else:
        parts.extend(["NULL"] * (len(target_cols) + len(past_cols)))
      for r in range(len(future_cols)):
        assert pf is not None
        parts.append(_format_sql_float(float(pf[r, step])))
      row_sql = "(" + ", ".join(parts) + ")"
      running_bytes += len(row_sql) + (2 if tuples else 0)
      if running_bytes > max_bytes:
        return None
      tuples.append(row_sql)

  return prefix + ", ".join(tuples) + suffix


def _build_parquet_buffer(
  contexts: Sequence[np.ndarray],
  past_covs: Sequence[np.ndarray | None],
  future_covs: Sequence[np.ndarray | None],
  horizon: int,
  target_cols: Sequence[str],
  past_cols: Sequence[str],
  future_cols: Sequence[str],
) -> io.BytesIO:
  """Serializes all batch series into an in-memory Parquet buffer."""
  pa, pq = _import_pyarrow()
  has_future = bool(future_cols)
  ts_id_chunks: list[np.ndarray] = []
  step_chunks: list[np.ndarray] = []
  target_chunks: list[list[np.ndarray]] = [[] for _ in target_cols]
  past_chunks: list[list[np.ndarray]] = [[] for _ in past_cols]
  future_chunks: list[list[np.ndarray]] = [[] for _ in future_cols]

  for sid, ctx in enumerate(contexts):
    hist_len = ctx.shape[1]
    total_len = hist_len + horizon if has_future else hist_len
    ts_id_chunks.append(np.full(total_len, sid, dtype=np.int64))
    step_chunks.append(np.arange(total_len, dtype=np.int64))

    for r in range(len(target_cols)):
      col = ctx[r]
      if has_future:
        col = np.concatenate([col, np.full(horizon, np.nan, dtype=np.float64)])
      target_chunks[r].append(col)

    po = past_covs[sid]
    for r in range(len(past_cols)):
      assert po is not None
      col = po[r]
      if has_future:
        col = np.concatenate([col, np.full(horizon, np.nan, dtype=np.float64)])
      past_chunks[r].append(col)

    pf = future_covs[sid]
    for r in range(len(future_cols)):
      assert pf is not None
      future_chunks[r].append(pf[r])

  # from_pandas=True converts np.nan into Parquet null (BigQuery SQL NULL).
  arrays: list[Any] = [
    pa.array(np.concatenate(ts_id_chunks), type=pa.int64()),
    pa.array(np.concatenate(step_chunks), type=pa.int64()),
  ]
  names = ["ts_id", "step"]
  for r, name in enumerate(target_cols):
    arrays.append(
      pa.array(
        np.concatenate(target_chunks[r]), type=pa.float64(), from_pandas=True
      )
    )
    names.append(name)
  for r, name in enumerate(past_cols):
    arrays.append(
      pa.array(
        np.concatenate(past_chunks[r]), type=pa.float64(), from_pandas=True
      )
    )
    names.append(name)
  for r, name in enumerate(future_cols):
    arrays.append(
      pa.array(
        np.concatenate(future_chunks[r]), type=pa.float64(), from_pandas=True
      )
    )
    names.append(name)

  buf = io.BytesIO()
  pq.write_table(pa.Table.from_arrays(arrays, names=names), buf)
  buf.seek(0)
  return buf


def _build_forecast_sql(
  source_sql: str,
  *,
  horizon: int,
  confidence_level: float,
  context_window: int | None,
  target_cols: Sequence[str],
  past_cols: Sequence[str],
  future_cols: Sequence[str],
) -> str:
  """Builds the ``SELECT ... FROM AI.FORECAST(...)`` query."""
  use_multivariate = len(target_cols) > 1 or bool(past_cols) or bool(future_cols)

  args = [
    f"({source_sql})",
    "timestamp_col => 'ts'",
  ]
  if use_multivariate:
    targets_literal = ", ".join(f"'{c}'" for c in target_cols)
    args.append(f"target_cols => [{targets_literal}]")
  else:
    args.append(f"data_col => '{target_cols[0]}'")

  args.extend(
    [
      f"model => '{_MODEL_NAME}'",
      "id_cols => ['ts_id']",
      f"horizon => {horizon}",
      f"confidence_level => {repr(float(confidence_level))}",
    ]
  )
  if context_window is not None:
    args.append(f"context_window => {int(context_window)}")
  if past_cols:
    past_literal = ", ".join(f"'{c}'" for c in past_cols)
    args.append(f"past_covariate_cols => [{past_literal}]")
  if future_cols:
    future_literal = ", ".join(f"'{c}'" for c in future_cols)
    args.append(f"future_covariate_cols => [{future_literal}]")

  if use_multivariate:
    select_exprs = [
      "ts_id",
      "ts AS forecast_timestamp",
      "time_series_type",
      "ai_forecast_status",
    ]
    for col in target_cols:
      select_exprs.extend(
        [
          f"{col}.value AS {col}_value",
          f"{col}.prediction_interval_lower_bound AS {col}_lb",
          f"{col}.prediction_interval_upper_bound AS {col}_ub",
        ]
      )
  else:
    select_exprs = [
      "ts_id",
      "forecast_timestamp",
      "'forecast' AS time_series_type",
      "ai_forecast_status",
      "forecast_value AS target_0_value",
      "prediction_interval_lower_bound AS target_0_lb",
      "prediction_interval_upper_bound AS target_0_ub",
    ]

  joined_select = ",\n  ".join(select_exprs)
  joined_args = ",\n    ".join(args)
  where_clause = (
    "WHERE time_series_type IS DISTINCT FROM 'history'\n"
    "  OR COALESCE(ai_forecast_status, '') != ''\n"
    if use_multivariate
    else ""
  )
  return (
    f"SELECT\n  {joined_select}\n"
    f"FROM AI.FORECAST(\n    {joined_args}\n)\n"
    f"{where_clause}"
    "ORDER BY ts_id, forecast_timestamp"
  )


class TimesFM3Forecaster:
  """TimesFM 3.0 forecaster backed by BigQuery ``AI.FORECAST``.

  Example:
    ```python
    import numpy as np
    from timesfm3.bigquery import TimesFM3Forecaster

    forecaster = TimesFM3Forecaster(project="my-gcp-project", location="US")
    history = np.sin(np.linspace(0, 20, 128)).astype(np.float32)
    out = forecaster.predict(history, horizon=24, confidence_level=0.8)
    print(out.forecast.shape)  # (24,)
    print(out.prediction_interval_lower_bound.shape)  # (24,)
    ```
  """

  def __init__(
    self,
    project: str | None = None,
    location: str | None = None,
    *,
    confidence_level: float = 0.95,
    context_window: int | None = None,
    temp_dataset: str | None = None,
    inline_max_bytes: int = _DEFAULT_INLINE_MAX_BYTES,
    temp_table_ttl_seconds: int = _DEFAULT_TEMP_TABLE_TTL_SECONDS,
    query_timeout: float | None = None,
    client: Any | None = None,
  ):
    """Initializes the BigQuery-backed TimesFM 3.0 forecaster.

    Args:
      project: Google Cloud project ID for running BigQuery jobs.
      location: BigQuery processing location (e.g. ``"US"``, ``"EU"``).
      confidence_level: Default prediction interval confidence level in
        ``[0, 1)``.
      context_window: Optional explicit ``context_window`` passed to
        ``AI.FORECAST``.
      temp_dataset: Optional dataset ID for staging large batches as temporary
        tables. Defaults to BigQuery's anonymous dataset.
      inline_max_bytes: Maximum SQL size (bytes) sent inline via ``UNNEST``
        before falling back to a temporary Parquet table upload.
      temp_table_ttl_seconds: TTL in seconds for temporary staging tables.
      query_timeout: Optional timeout in seconds for BigQuery job completion.
      client: Optional pre-configured ``google.cloud.bigquery.Client``.
    """
    self.project = project
    self.location = location
    self.confidence_level = _validate_confidence_level(confidence_level)
    if context_window is not None:
      if (
        isinstance(context_window, bool)
        or not isinstance(context_window, Integral)
        or context_window <= 0
      ):
        raise ValueError(
          f"context_window must be a positive integer, got {context_window!r}."
        )
    self.context_window = context_window
    if temp_dataset is not None and not _DATASET_ID_RE.match(temp_dataset):
      raise ValueError(f"Invalid temp_dataset identifier: {temp_dataset!r}")
    self.temp_dataset = temp_dataset
    if (
      isinstance(inline_max_bytes, bool)
      or not isinstance(inline_max_bytes, Integral)
      or inline_max_bytes < 0
    ):
      raise ValueError(
        "inline_max_bytes must be a non-negative integer, got "
        f"{inline_max_bytes!r}."
      )
    self.inline_max_bytes = int(inline_max_bytes)
    if (
      isinstance(temp_table_ttl_seconds, bool)
      or not isinstance(temp_table_ttl_seconds, Integral)
      or temp_table_ttl_seconds <= 0
    ):
      raise ValueError(
        "temp_table_ttl_seconds must be a positive integer, got "
        f"{temp_table_ttl_seconds!r}."
      )
    self.temp_table_ttl_seconds = int(temp_table_ttl_seconds)
    self.query_timeout = query_timeout

    if client is None:
      bigquery = _import_bigquery()
      self._client = bigquery.Client(project=project, location=location)
    else:
      self._client = client
    self._anon_dataset_lock = threading.Lock()
    self._anon_dataset_ref: Any | None = None

  def predict(
    self,
    context: np.ndarray,
    horizon: int,
    past_only_covariates: np.ndarray | None = None,
    past_future_covariates: np.ndarray | None = None,
    ts_id: str | None = None,
    return_quantiles: bool = False,
    use_symmetric_averaging: bool = False,
    make_positive: bool = False,
    sort_quantiles: bool = True,
    use_znorm: bool = False,
    padding_mode: str = "none",
    confidence_level: float | None = None,
  ) -> ForecastOutput:
    """Runs ``AI.FORECAST`` on a single univariate or multivariate series."""
    results = list(
      self.predict_batch(
        contexts=[context],
        horizon=horizon,
        past_only_covariates=(
          None if past_only_covariates is None else [past_only_covariates]
        ),
        past_future_covariates=(
          None if past_future_covariates is None else [past_future_covariates]
        ),
        ts_ids=[ts_id] if ts_id is not None else None,
        return_quantiles=return_quantiles,
        use_symmetric_averaging=use_symmetric_averaging,
        make_positive=make_positive,
        sort_quantiles=sort_quantiles,
        use_znorm=use_znorm,
        padding_mode=padding_mode,
        confidence_level=confidence_level,
      )
    )
    return results[0]

  def predict_batch(
    self,
    contexts: Sequence[np.ndarray],
    horizon: int,
    past_only_covariates: Sequence[np.ndarray | None] | None = None,
    past_future_covariates: Sequence[np.ndarray | None] | None = None,
    ts_ids: Sequence[str] | None = None,
    return_quantiles: bool = False,
    use_symmetric_averaging: bool = False,
    make_positive: bool = False,
    sort_quantiles: bool = True,
    use_znorm: bool = False,
    padding_mode: str = "none",
    confidence_level: float | None = None,
  ) -> Iterator[ForecastOutput]:
    """Runs ``AI.FORECAST`` on a batch of series in a single BigQuery query.

    Each context is a 1D ``(T,)`` or 2D ``(num_targets, T)`` array. A 1D input
    yields ``forecast`` of shape ``(horizon,)``; a 2D input yields
    ``(num_targets, horizon)``, matching the PyTorch and MLX backends.

    Args:
      contexts: Sequence of 1D ``(T,)`` or 2D ``(num_targets, T)`` arrays. All
        series in the batch must have the same ``num_targets`` and at least 3
        historical points after stripping leading all-NaN steps.
      horizon: Number of future steps to forecast (positive integer).
      past_only_covariates: Optional parallel sequence of 1D ``(T,)`` or 2D
        ``(num_past_cov, T)`` numeric arrays.
      past_future_covariates: Optional parallel sequence of 1D
        ``(T + horizon,)`` or 2D ``(num_future_cov, T + horizon)`` numeric
        arrays.
      ts_ids: Optional parallel sequence of series identifiers echoed onto each
        returned ``ForecastOutput``.
      return_quantiles: Unsupported on the BigQuery backend; passing ``True``
        raises ``NotImplementedError``. Use ``confidence_level`` and read
        ``prediction_interval_lower_bound`` /
        ``prediction_interval_upper_bound`` instead.
      use_symmetric_averaging: If ``True``, sends both ``x`` and ``-x`` in the
        same BigQuery batch and averages ``(f(x) - f(-x)) / 2`` client-side
        (swapping lower/upper bounds for ``-x``).
      make_positive: If ``True``, clips forecasts and interval bounds at ``0.0``
        for each target variate whose historical context is nonnegative.
      sort_quantiles: Accepted for API compatibility with the local
        ``TimesFM3Forecaster``; unused because ``return_quantiles`` is not
        supported.
      use_znorm: If ``True``, z-normalizes each channel client-side before
        querying BigQuery and rescales the forecast and bounds back.
      padding_mode: Only ``"none"`` is supported; BigQuery manages internal
        patch padding server-side.
      confidence_level: Optional per-call override for the prediction interval
        confidence level in ``[0, 1)``.

    Returns:
      An iterator yielding one ``ForecastOutput`` per input series, in order.
    """
    del sort_quantiles  # Unused while return_quantiles is unsupported.

    if return_quantiles:
      raise NotImplementedError(
        "The BigQuery backend does not currently support "
        "return_quantiles=True because BigQuery AI.FORECAST returns a single "
        "prediction interval (lower/upper bound) rather than the 9-decile "
        "quantile array. Pass return_quantiles=False and read "
        "prediction_interval_lower_bound and "
        "prediction_interval_upper_bound (controlled by confidence_level)."
      )
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon <= 0:
      raise ValueError(f"horizon must be a positive integer, got {horizon!r}.")
    horizon_int = int(horizon)
    if padding_mode == "edge":
      raise NotImplementedError(
        "padding_mode='edge' is not supported by the BigQuery backend; "
        "BigQuery manages internal patch padding server-side."
      )
    if padding_mode != "none":
      raise ValueError(f"Unknown padding_mode: {padding_mode!r}.")

    eff_confidence = (
      self.confidence_level
      if confidence_level is None
      else _validate_confidence_level(confidence_level)
    )

    num_original_ts = len(contexts)
    if ts_ids is not None and len(ts_ids) != num_original_ts:
      raise ValueError(
        f"ts_ids must have length {num_original_ts} to match contexts, "
        f"got {len(ts_ids)}."
      )
    original_ts_ids: list[str | None] = (
      list(ts_ids) if ts_ids is not None else [None] * num_original_ts
    )

    po_raw, num_past_cov = _validate_covariate_list(
      past_only_covariates, num_original_ts, "past_only_covariates"
    )
    pf_raw, num_future_cov = _validate_covariate_list(
      past_future_covariates, num_original_ts, "past_future_covariates"
    )

    if num_original_ts == 0:
      return iter(())

    contexts_2d: list[np.ndarray] = []
    was_1d_flags: list[bool] = []
    po_2d: list[np.ndarray | None] = []
    pf_2d: list[np.ndarray | None] = []

    for idx, ctx in enumerate(contexts):
      arr, was_1d = _to_2d_float_array(ctx, f"contexts[{idx}]")
      orig_len = arr.shape[1]

      po = po_raw[idx]
      if po is not None and po.shape[1] != orig_len:
        raise ValueError(
          f"past_only_covariates[{idx}] has length {po.shape[1]}, expected "
          f"{orig_len} to match contexts[{idx}]."
        )
      pf = pf_raw[idx]
      if pf is not None and pf.shape[1] != orig_len + horizon_int:
        raise ValueError(
          f"past_future_covariates[{idx}] has length {pf.shape[1]}, expected "
          f"{orig_len + horizon_int} (context length {orig_len} + horizon "
          f"{horizon_int})."
        )

      # Strip leading all-NaN steps jointly so covariates stay time-aligned.
      lead = _leading_all_nan_count(arr)
      if lead > 0:
        arr = arr[:, lead:]
        if po is not None:
          po = po[:, lead:]
        if pf is not None:
          pf = pf[:, lead:]

      if arr.shape[1] < _MIN_HISTORY_POINTS:
        raise ValueError(
          f"contexts[{idx}] has {arr.shape[1]} valid timesteps after "
          f"stripping leading NaNs; BigQuery AI.FORECAST requires at least "
          f"{_MIN_HISTORY_POINTS}."
        )

      arr = _linear_interpolate_rows(arr, f"contexts[{idx}]")
      if po is not None:
        po = _linear_interpolate_rows(po, f"past_only_covariates[{idx}]")
      if pf is not None:
        pf = _linear_interpolate_rows(pf, f"past_future_covariates[{idx}]")

      contexts_2d.append(arr)
      was_1d_flags.append(was_1d)
      po_2d.append(po)
      pf_2d.append(pf)

    num_targets = contexts_2d[0].shape[0]
    for idx, ctx in enumerate(contexts_2d):
      if ctx.shape[0] != num_targets:
        raise ValueError(
          "All contexts must have the same number of target variates, but "
          f"contexts[0] has {num_targets} and contexts[{idx}] has "
          f"{ctx.shape[0]}."
        )

    original_nonneg = [_is_nonnegative(ctx) for ctx in contexts_2d]

    znorm_stats: list[list[tuple[float, float]]] = []
    if use_znorm:
      normed_ctx: list[np.ndarray] = []
      normed_po: list[np.ndarray | None] = []
      normed_pf: list[np.ndarray | None] = []
      for idx, ctx in enumerate(contexts_2d):
        stats: list[tuple[float, float]] = []
        ctx_n = ctx.copy()
        for r in range(num_targets):
          mu, sigma = _znorm_stats(ctx[r])
          stats.append((mu, sigma))
          ctx_n[r] = (ctx[r] - mu) / sigma
        znorm_stats.append(stats)
        normed_ctx.append(ctx_n)

        po = po_2d[idx]
        if po is not None:
          po_n = po.copy()
          for r in range(num_past_cov):
            mu, sigma = _znorm_stats(po[r])
            po_n[r] = (po[r] - mu) / sigma
          normed_po.append(po_n)
        else:
          normed_po.append(None)

        pf = pf_2d[idx]
        if pf is not None:
          pf_n = pf.copy()
          for r in range(num_future_cov):
            mu, sigma = _znorm_stats(pf[r])
            pf_n[r] = (pf[r] - mu) / sigma
          normed_pf.append(pf_n)
        else:
          normed_pf.append(None)

      contexts_2d = normed_ctx
      po_2d = normed_po
      pf_2d = normed_pf

    if use_symmetric_averaging:
      sym_ctx: list[np.ndarray] = []
      sym_po: list[np.ndarray | None] = []
      sym_pf: list[np.ndarray | None] = []
      for idx, ctx in enumerate(contexts_2d):
        sym_ctx.extend([ctx, -ctx])
        po = po_2d[idx]
        sym_po.extend([po, None if po is None else -po])
        pf = pf_2d[idx]
        sym_pf.extend([pf, None if pf is None else -pf])
      contexts_2d = sym_ctx
      po_2d = sym_po
      pf_2d = sym_pf

    # Shape: (num_sent, num_targets, horizon, 3); last axis is [lb, med, ub].
    raw_outputs = self._execute_forecast(
      contexts=contexts_2d,
      past_covs=po_2d,
      future_covs=pf_2d,
      horizon=horizon_int,
      confidence_level=eff_confidence,
      num_targets=num_targets,
      num_past_cov=num_past_cov,
      num_future_cov=num_future_cov,
      original_ts_ids=original_ts_ids,
      symmetric=use_symmetric_averaging,
    )

    if use_symmetric_averaging:
      ys_pos = raw_outputs[0::2]
      ys_neg = raw_outputs[1::2]
      # Negating swaps lower and upper bounds, matching [lb, med, ub][::-1].
      raw_outputs = (ys_pos - ys_neg[..., ::-1]) / 2.0

    if use_znorm:
      for i in range(num_original_ts):
        for r in range(num_targets):
          mu, sigma = znorm_stats[i][r]
          raw_outputs[i, r] = raw_outputs[i, r] * sigma + mu

    if make_positive:
      for i in range(num_original_ts):
        for r in range(num_targets):
          if original_nonneg[i][r]:
            raw_outputs[i, r] = np.maximum(raw_outputs[i, r], 0.0)

    def _iter_outputs() -> Iterator[ForecastOutput]:
      for i in range(num_original_ts):
        item = raw_outputs[i, 0] if was_1d_flags[i] else raw_outputs[i]
        yield ForecastOutput(
          ts_id=original_ts_ids[i],
          forecast=item[..., 1].copy(),
          quantiles=None,
          confidence_level=eff_confidence,
          prediction_interval_lower_bound=item[..., 0].copy(),
          prediction_interval_upper_bound=item[..., 2].copy(),
        )

    return _iter_outputs()

  def _resolve_temp_dataset(self, bigquery: Any) -> Any:
    """Returns the ``DatasetReference`` used for temporary staging tables."""
    if self.temp_dataset is not None:
      return bigquery.DatasetReference.from_string(
        self.temp_dataset, default_project=self._client.project
      )
    if self._anon_dataset_ref is not None:
      return self._anon_dataset_ref
    with self._anon_dataset_lock:
      if self._anon_dataset_ref is None:
        job = self._client.query("SELECT 1", location=self.location)
        job.result(timeout=self.query_timeout)
        dest = job.destination
        if dest is None:
          raise RuntimeError(
            "Could not determine BigQuery anonymous dataset for temporary "
            "table upload. Pass temp_dataset='my_dataset' explicitly."
          )
        self._anon_dataset_ref = bigquery.DatasetReference(
          dest.project, dest.dataset_id
        )
    return self._anon_dataset_ref

  def _upload_temp_table(
    self,
    contexts: Sequence[np.ndarray],
    past_covs: Sequence[np.ndarray | None],
    future_covs: Sequence[np.ndarray | None],
    horizon: int,
    target_cols: Sequence[str],
    past_cols: Sequence[str],
    future_cols: Sequence[str],
  ) -> Any:
    """Uploads batch data as Parquet into an expiring temporary table."""
    bigquery = _import_bigquery()
    parquet_buf = _build_parquet_buffer(
      contexts,
      past_covs,
      future_covs,
      horizon,
      target_cols,
      past_cols,
      future_cols,
    )
    dataset_ref = self._resolve_temp_dataset(bigquery)
    table_id = f"timesfm3_tmp_{uuid.uuid4().hex}"
    table_ref = bigquery.TableReference(dataset_ref, table_id)

    schema = [
      bigquery.SchemaField("ts_id", "INT64"),
      bigquery.SchemaField("step", "INT64"),
    ] + [
      bigquery.SchemaField(col, "FLOAT64")
      for col in (*target_cols, *past_cols, *future_cols)
    ]
    table = bigquery.Table(table_ref, schema=schema)
    table.expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
      seconds=self.temp_table_ttl_seconds
    )
    self._client.create_table(table)

    try:
      job_config = bigquery.LoadJobConfig(
        schema=schema,
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
      )
      load_job = self._client.load_table_from_file(
        parquet_buf,
        destination=table_ref,
        location=self.location,
        job_config=job_config,
      )
      load_job.result(timeout=self.query_timeout)
    except BaseException:
      try:
        self._client.delete_table(table_ref, not_found_ok=True)
      except Exception as cleanup_exc:  # noqa: BLE001 - do not mask load error
        _LOGGER.warning(
          "Failed to delete temporary BigQuery table %s after load error: %s",
          table_ref,
          cleanup_exc,
        )
      raise
    return table_ref

  def _execute_forecast(
    self,
    *,
    contexts: Sequence[np.ndarray],
    past_covs: Sequence[np.ndarray | None],
    future_covs: Sequence[np.ndarray | None],
    horizon: int,
    confidence_level: float,
    num_targets: int,
    num_past_cov: int,
    num_future_cov: int,
    original_ts_ids: Sequence[str | None],
    symmetric: bool,
  ) -> np.ndarray:
    """Runs the BigQuery ``AI.FORECAST`` query and parses results."""
    target_cols, past_cols, future_cols = _build_column_names(
      num_targets, num_past_cov, num_future_cov
    )
    source_sql = _build_inline_source_sql(
      contexts=contexts,
      past_covs=past_covs,
      future_covs=future_covs,
      horizon=horizon,
      target_cols=target_cols,
      past_cols=past_cols,
      future_cols=future_cols,
      max_bytes=self.inline_max_bytes,
    )

    temp_table_ref = None
    try:
      if source_sql is None:
        temp_table_ref = self._upload_temp_table(
          contexts=contexts,
          past_covs=past_covs,
          future_covs=future_covs,
          horizon=horizon,
          target_cols=target_cols,
          past_cols=past_cols,
          future_cols=future_cols,
        )
        fq_table = (
          f"`{temp_table_ref.project}."
          f"{temp_table_ref.dataset_id}."
          f"{temp_table_ref.table_id}`"
        )
        value_cols = ", ".join((*target_cols, *past_cols, *future_cols))
        source_sql = (
          "SELECT ts_id, "
          f"TIMESTAMP_ADD({_EPOCH_SQL}, INTERVAL step DAY) AS ts, "
          f"{value_cols} FROM {fq_table}"
        )

      sql = _build_forecast_sql(
        source_sql,
        horizon=horizon,
        confidence_level=confidence_level,
        context_window=self.context_window,
        target_cols=target_cols,
        past_cols=past_cols,
        future_cols=future_cols,
      )
      query_job = self._client.query(sql, location=self.location)
      rows = list(query_job.result(timeout=self.query_timeout))
    finally:
      if temp_table_ref is not None:
        try:
          self._client.delete_table(temp_table_ref, not_found_ok=True)
        except Exception as exc:  # noqa: BLE001 - do not mask query failures
          _LOGGER.warning(
            "Failed to delete temporary BigQuery table %s: %s",
            temp_table_ref,
            exc,
          )

    num_sent = len(contexts)
    grouped: list[list[Any]] = [[] for _ in range(num_sent)]
    for row in rows:
      sid = int(row["ts_id"])
      if sid < 0 or sid >= num_sent:
        raise RuntimeError(f"Unexpected ts_id {sid} in AI.FORECAST output.")
      status = row["ai_forecast_status"]
      if status:
        orig_idx = sid // 2 if symmetric else sid
        label = original_ts_ids[orig_idx]
        display = f"{label!r}" if label is not None else f"index {orig_idx}"
        raise RuntimeError(
          f"BigQuery AI.FORECAST failed for series {display}: {status}"
        )
      if row["time_series_type"] == "history":
        continue
      grouped[sid].append(row)

    outputs = np.empty((num_sent, num_targets, horizon, 3), dtype=np.float64)
    for sid, series_rows in enumerate(grouped):
      if len(series_rows) != horizon:
        orig_idx = sid // 2 if symmetric else sid
        label = original_ts_ids[orig_idx]
        display = f"{label!r}" if label is not None else f"index {orig_idx}"
        raise RuntimeError(
          f"Expected {horizon} forecast rows for series {display}, "
          f"got {len(series_rows)}."
        )
      for step, row in enumerate(series_rows):
        for r, col in enumerate(target_cols):
          lb = row[f"{col}_lb"]
          val = row[f"{col}_value"]
          ub = row[f"{col}_ub"]
          outputs[sid, r, step, 0] = np.nan if lb is None else float(lb)
          outputs[sid, r, step, 1] = np.nan if val is None else float(val)
          outputs[sid, r, step, 2] = np.nan if ub is None else float(ub)
    return outputs
