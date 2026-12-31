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

"""Unit tests for the BigQuery ``AI.FORECAST`` TimesFM 3.0 backend."""

from __future__ import annotations

import dataclasses
import datetime
import importlib.util
import inspect
import io
import sys
import types
import unittest
from unittest import mock

import numpy as np

from . import ForecastOutput, TimesFM3Forecaster
from . import timesfm3_forecaster as bq_mod

_HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None


@dataclasses.dataclass
class _FakeDatasetRef:
  project: str
  dataset_id: str

  @classmethod
  def from_string(cls, dataset_id: str, default_project: str | None = None):
    if "." in dataset_id:
      proj, ds = dataset_id.split(".", 1)
      return cls(proj, ds)
    if default_project is None:
      raise ValueError("default_project required")
    return cls(default_project, dataset_id)


@dataclasses.dataclass
class _FakeTableRef:
  dataset_ref: _FakeDatasetRef
  table_id: str

  @property
  def project(self) -> str:
    return self.dataset_ref.project

  @property
  def dataset_id(self) -> str:
    return self.dataset_ref.dataset_id


class _FakeTable:
  def __init__(self, table_ref, schema=None):
    self.table_ref = table_ref
    self.schema = schema
    self.expires = None


@dataclasses.dataclass
class _FakeSchemaField:
  name: str
  field_type: str


class _FakeLoadJobConfig:
  def __init__(self, **kwargs):
    self.kwargs = kwargs


class _FakeJob:
  def __init__(self, rows=None, destination=None, error=None):
    self._rows = rows or []
    self.destination = destination
    self._error = error
    self.timeouts = []

  def result(self, timeout=None):
    self.timeouts.append(timeout)
    if self._error is not None:
      raise self._error
    return self._rows


def _make_fake_bigquery_module():
  mod = types.SimpleNamespace()
  mod.DatasetReference = _FakeDatasetRef
  mod.TableReference = _FakeTableRef
  mod.Table = _FakeTable
  mod.SchemaField = _FakeSchemaField
  mod.LoadJobConfig = _FakeLoadJobConfig
  mod.SourceFormat = types.SimpleNamespace(PARQUET="PARQUET")
  mod.WriteDisposition = types.SimpleNamespace(WRITE_TRUNCATE="WRITE_TRUNCATE")
  return mod


class _FakeClient:
  def __init__(self, project="test-project", rows_by_call=None, anon_dest=None):
    self.project = project
    self.queries: list[tuple[str, str | None]] = []
    self.created_tables: list[_FakeTable] = []
    self.loaded_parquet: list[tuple[bytes, object, str | None, object]] = []
    self.deleted_tables: list[tuple[object, bool]] = []
    self._rows_by_call = list(rows_by_call or [])
    self._anon_dest = anon_dest
    self.query_error: Exception | None = None
    self.load_call_error: Exception | None = None
    self.load_result_error: Exception | None = None

  def query(self, sql: str, location: str | None = None):
    self.queries.append((sql, location))
    if sql == "SELECT 1":
      return _FakeJob(rows=[], destination=self._anon_dest)
    if self.query_error is not None:
      return _FakeJob(error=self.query_error)
    rows = self._rows_by_call.pop(0) if self._rows_by_call else []
    return _FakeJob(rows=rows)

  def create_table(self, table):
    self.created_tables.append(table)
    return table

  def load_table_from_file(
    self, file_obj, destination=None, location=None, job_config=None
  ):
    if self.load_call_error is not None:
      raise self.load_call_error
    self.loaded_parquet.append((file_obj.read(), destination, location, job_config))
    return _FakeJob(error=self.load_result_error)

  def delete_table(self, table_ref, not_found_ok=False):
    self.deleted_tables.append((table_ref, not_found_ok))


def _univariate_rows(sid: int, values, lbs, ubs, status: str = ""):
  return [
    {
      "ts_id": sid,
      "forecast_timestamp": datetime.datetime(
        2000, 1, 10 + i, tzinfo=datetime.timezone.utc
      ),
      "time_series_type": "forecast",
      "ai_forecast_status": status,
      "target_0_value": v,
      "target_0_lb": lb,
      "target_0_ub": ub,
    }
    for i, (v, lb, ub) in enumerate(zip(values, lbs, ubs))
  ]


class TimesFM3BigQueryForecasterTest(unittest.TestCase):
  def test_predict_signature_matches_torch_and_mlx_order(self):
    expected_prefix = [
      "self",
      "context",
      "horizon",
      "past_only_covariates",
      "past_future_covariates",
      "ts_id",
      "return_quantiles",
      "use_symmetric_averaging",
      "make_positive",
      "sort_quantiles",
      "use_znorm",
      "padding_mode",
    ]
    params = list(inspect.signature(TimesFM3Forecaster.predict).parameters)
    self.assertEqual(params[: len(expected_prefix)], expected_prefix)

  def test_inline_budget_skips_impossible_payloads_and_accepts_exact_fit(self):
    kwargs = dict(
      contexts=[np.arange(6.0).reshape(1, 6)],
      past_covs=[None],
      future_covs=[np.ones((1, 8))],
      horizon=2,
      target_cols=["target"],
      past_cols=[],
      future_cols=["feature"],
    )
    build = bq_mod._build_inline_source_sql
    sql = build(max_bytes=4096, **kwargs)
    size = len(sql.encode("utf-8"))
    self.assertEqual(build(max_bytes=size, **kwargs), sql)
    self.assertIsNone(build(max_bytes=size - 1, **kwargs))

    kwargs["contexts"] = [np.ones((1, 4096))]
    kwargs["future_covs"] = [np.ones((1, 4098))]
    with mock.patch.object(bq_mod, "_format_sql_float") as render:
      render.return_value = "1.0"
      self.assertIsNone(build(max_bytes=4096, **kwargs))
      render.assert_not_called()

  def test_univariate_predict_inline_sql(self):
    rows = _univariate_rows(
      0, [10.0, 11.0, 12.0], [8.0, 9.0, 10.0], [13.0, 14.0, 15.0]
    )
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(
      project="test-project",
      location="US",
      confidence_level=0.8,
      client=client,
    )

    out = forecaster.predict(
      np.array([1.0, 2.0, 3.0, 4.0]),
      horizon=np.int64(3),  # type: ignore[arg-type]
      ts_id="series'; DROP TABLE x; --",
    )

    self.assertIsInstance(out, ForecastOutput)
    self.assertEqual(out.ts_id, "series'; DROP TABLE x; --")
    self.assertIsNone(out.quantiles)
    self.assertEqual(out.confidence_level, 0.8)
    np.testing.assert_allclose(out.forecast, [10.0, 11.0, 12.0])
    np.testing.assert_allclose(out.prediction_interval_lower_bound, [8.0, 9.0, 10.0])
    np.testing.assert_allclose(out.prediction_interval_upper_bound, [13.0, 14.0, 15.0])

    self.assertEqual(len(client.queries), 1)
    sql, location = client.queries[0]
    self.assertEqual(location, "US")
    self.assertIn("data_col => 'target_0'", sql)
    self.assertNotIn("target_cols =>", sql)
    self.assertIn("model => 'TimesFM 3.0'", sql)
    self.assertIn("horizon => 3", sql)
    self.assertIn("confidence_level => 0.8", sql)
    self.assertNotIn("WHERE time_series_type", sql)
    # User ts_id strings are never interpolated into SQL.
    self.assertNotIn("DROP TABLE", sql)

  def test_preserves_per_series_output_rank(self):
    rows = _univariate_rows(0, [5.0, 6.0], [4.0, 5.0], [6.0, 7.0]) + _univariate_rows(
      1, [7.0, 8.0], [6.0, 7.0], [8.0, 9.0]
    )
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    outputs = list(
      forecaster.predict_batch(
        [np.array([1.0, 2.0, 3.0]), np.array([[1.0, 2.0, 3.0]])],
        horizon=2,
      )
    )
    self.assertEqual(outputs[0].forecast.shape, (2,))
    self.assertEqual(outputs[0].prediction_interval_lower_bound.shape, (2,))
    self.assertEqual(outputs[1].forecast.shape, (1, 2))
    self.assertEqual(outputs[1].prediction_interval_lower_bound.shape, (1, 2))
    self.assertEqual(outputs[1].prediction_interval_upper_bound.shape, (1, 2))

  def test_predict_batch_multiple_series_single_query(self):
    rows = _univariate_rows(0, [1.0, 2.0], [0.5, 1.5], [1.5, 2.5]) + _univariate_rows(
      1, [10.0, 20.0], [9.0, 18.0], [11.0, 22.0]
    )
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    outputs = list(
      forecaster.predict_batch(
        contexts=[np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0, 7.0])],
        horizon=2,
        ts_ids=["a", "b"],
      )
    )
    self.assertEqual(len(client.queries), 1)
    self.assertEqual([o.ts_id for o in outputs], ["a", "b"])
    np.testing.assert_allclose(outputs[0].forecast, [1.0, 2.0])
    np.testing.assert_allclose(outputs[1].forecast, [10.0, 20.0])

  def test_multivariate_with_past_and_future_covariates(self):
    rows = [
      {
        "ts_id": 0,
        "forecast_timestamp": datetime.datetime(
          2000, 1, 5 + i, tzinfo=datetime.timezone.utc
        ),
        "time_series_type": "forecast",
        "ai_forecast_status": "",
        "target_0_value": 10.0 + i,
        "target_0_lb": 8.0 + i,
        "target_0_ub": 12.0 + i,
        "target_1_value": 100.0 + i,
        "target_1_lb": 90.0 + i,
        "target_1_ub": 115.0 + i,
      }
      for i in range(2)
    ]
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client, context_window=64)

    ctx = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
    po = np.array([[0.1, 0.2, 0.3, 0.4]])
    pf = np.array([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]])

    out = forecaster.predict(
      ctx,
      horizon=2,
      past_only_covariates=po,
      past_future_covariates=pf,
      confidence_level=0.9,
    )

    self.assertEqual(out.forecast.shape, (2, 2))
    self.assertEqual(out.confidence_level, 0.9)
    np.testing.assert_allclose(out.forecast, [[10.0, 11.0], [100.0, 101.0]])
    np.testing.assert_allclose(
      out.prediction_interval_lower_bound, [[8.0, 9.0], [90.0, 91.0]]
    )
    np.testing.assert_allclose(
      out.prediction_interval_upper_bound, [[12.0, 13.0], [115.0, 116.0]]
    )

    sql, _ = client.queries[0]
    self.assertIn("target_cols => ['target_0', 'target_1']", sql)
    self.assertIn("past_covariate_cols => ['past_cov_0']", sql)
    self.assertIn("future_covariate_cols => ['future_cov_0']", sql)
    self.assertIn("context_window => 64", sql)
    self.assertIn("horizon => 2", sql)
    self.assertIn("confidence_level => 0.9", sql)
    self.assertIn(
      "WHERE time_series_type IS DISTINCT FROM 'history'\n"
      "  OR COALESCE(ai_forecast_status, '') != ''",
      sql,
    )
    # Future rows (steps 4 and 5) must mask targets and past covariates to NULL.
    self.assertIn("(0, 4, NULL, NULL, NULL, 1.0)", sql)
    self.assertIn("(0, 5, NULL, NULL, NULL, 0.0)", sql)

  def test_single_target_with_covariates_uses_target_cols(self):
    rows = [
      {
        "ts_id": 0,
        "forecast_timestamp": datetime.datetime(
          2000, 1, 4, tzinfo=datetime.timezone.utc
        ),
        "time_series_type": "forecast",
        "ai_forecast_status": "",
        "target_0_value": 7.0,
        "target_0_lb": 5.0,
        "target_0_ub": 9.0,
      }
    ]
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    out = forecaster.predict(
      np.array([1.0, 2.0, 3.0]),
      horizon=1,
      past_only_covariates=np.array([0.5, 0.6, 0.7]),
    )
    self.assertEqual(out.forecast.shape, (1,))
    sql, _ = client.queries[0]
    self.assertIn("target_cols => ['target_0']", sql)
    self.assertNotIn("data_col =>", sql)

  def test_return_quantiles_raises_immediately(self):
    client = _FakeClient()
    forecaster = TimesFM3Forecaster(client=client)
    with self.assertRaises(NotImplementedError):
      forecaster.predict_batch(
        [np.array([1.0, 2.0, 3.0])], horizon=2, return_quantiles=True
      )
    self.assertEqual(client.queries, [])

  def test_padding_mode_validation(self):
    forecaster = TimesFM3Forecaster(client=_FakeClient())
    with self.assertRaises(NotImplementedError):
      forecaster.predict(np.array([1.0, 2.0, 3.0]), horizon=1, padding_mode="edge")
    with self.assertRaises(ValueError):
      forecaster.predict(np.array([1.0, 2.0, 3.0]), horizon=1, padding_mode="bad")

  def test_use_znorm_rescales_forecast_and_bounds(self):
    # Input has mean=10, std=2; mock BQ returns normalized [0.0, 1.0].
    rows = _univariate_rows(0, [0.0, 1.0], [-1.0, 0.0], [1.5, 2.5])
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    ctx = np.array([8.0, 8.0, 12.0, 12.0])
    out = forecaster.predict(ctx, horizon=2, use_znorm=True)

    np.testing.assert_allclose(out.forecast, [10.0, 12.0])
    np.testing.assert_allclose(out.prediction_interval_lower_bound, [8.0, 10.0])
    np.testing.assert_allclose(out.prediction_interval_upper_bound, [13.0, 15.0])
    sql, _ = client.queries[0]
    self.assertIn("(0, 0, -1.0)", sql)
    self.assertIn("(0, 2, 1.0)", sql)

  def test_use_znorm_constant_series_uses_unit_sigma(self):
    rows = _univariate_rows(0, [0.0], [-0.5], [0.5])
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    out = forecaster.predict(np.array([5.0, 5.0, 5.0]), horizon=1, use_znorm=True)
    np.testing.assert_allclose(out.forecast, [5.0])
    np.testing.assert_allclose(out.prediction_interval_lower_bound, [4.5])
    np.testing.assert_allclose(out.prediction_interval_upper_bound, [5.5])

  def test_use_symmetric_averaging_swaps_bounds(self):
    # pos: lb=8, med=10, ub=14; neg: lb=-12, med=-8, ub=-6
    # Expected: lb=(8 - (-6))/2 = 7, med=(10 - (-8))/2 = 9, ub=(14 - (-12))/2 = 13
    rows = _univariate_rows(0, [10.0], [8.0], [14.0]) + _univariate_rows(
      1, [-8.0], [-12.0], [-6.0]
    )
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    out = forecaster.predict(
      np.array([1.0, 2.0, 3.0]), horizon=1, use_symmetric_averaging=True
    )
    np.testing.assert_allclose(out.forecast, [9.0])
    np.testing.assert_allclose(out.prediction_interval_lower_bound, [7.0])
    np.testing.assert_allclose(out.prediction_interval_upper_bound, [13.0])

    sql, _ = client.queries[0]
    self.assertIn("(0, 0, 1.0)", sql)
    self.assertIn("(1, 0, -1.0)", sql)

  def test_make_positive_clips_only_nonnegative_variates(self):
    rows = [
      {
        "ts_id": 0,
        "forecast_timestamp": datetime.datetime(
          2000, 1, 4, tzinfo=datetime.timezone.utc
        ),
        "time_series_type": "forecast",
        "ai_forecast_status": "",
        "target_0_value": -1.0,
        "target_0_lb": -3.0,
        "target_0_ub": 2.0,
        "target_1_value": -2.0,
        "target_1_lb": -4.0,
        "target_1_ub": 1.0,
      }
    ]
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    ctx = np.array([[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0]])
    out = forecaster.predict(ctx, horizon=1, make_positive=True)
    np.testing.assert_allclose(out.forecast, [[0.0], [-2.0]])
    np.testing.assert_allclose(out.prediction_interval_lower_bound, [[0.0], [-4.0]])
    np.testing.assert_allclose(out.prediction_interval_upper_bound, [[2.0], [1.0]])

  def test_leading_nan_stripping_keeps_covariates_aligned(self):
    rows = [
      {
        "ts_id": 0,
        "forecast_timestamp": datetime.datetime(
          2000, 1, 4, tzinfo=datetime.timezone.utc
        ),
        "time_series_type": "forecast",
        "ai_forecast_status": "",
        "target_0_value": 4.0,
        "target_0_lb": 3.0,
        "target_0_ub": 5.0,
      }
    ]
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    ctx = np.array([np.nan, np.nan, 1.0, np.nan, 3.0])
    pf = np.array([99.0, 98.0, 10.0, 20.0, 30.0, 40.0])
    forecaster.predict(ctx, horizon=1, past_future_covariates=pf)

    sql, _ = client.queries[0]
    # Leading 2 NaNs stripped; middle NaN interpolated to 2.0; pf starts at 10.0.
    self.assertIn("(0, 0, 1.0, 10.0)", sql)
    self.assertIn("(0, 1, 2.0, 20.0)", sql)
    self.assertIn("(0, 2, 3.0, 30.0)", sql)
    self.assertIn("(0, 3, NULL, 40.0)", sql)
    self.assertNotIn("99.0", sql)

  def test_soft_error_raises_runtime_error_with_series_label(self):
    rows = [
      {
        "ts_id": 1,
        "forecast_timestamp": None,
        "time_series_type": "forecast",
        "ai_forecast_status": "The time series data is too short.",
        "target_0_value": None,
        "target_0_lb": None,
        "target_0_ub": None,
      }
    ]
    client = _FakeClient(rows_by_call=[rows])
    forecaster = TimesFM3Forecaster(client=client)

    with self.assertRaisesRegex(RuntimeError, r"'bad-series'.*too short"):
      list(
        forecaster.predict_batch(
          [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])],
          horizon=1,
          ts_ids=["ok-series", "bad-series"],
        )
      )

  @unittest.skipUnless(_HAS_PYARROW, "pyarrow is not installed")
  def test_temp_table_fallback_with_explicit_dataset_and_cleanup(self):
    import pyarrow.parquet as pq

    rows = _univariate_rows(0, [5.0, 6.0], [4.0, 5.0], [6.0, 7.0])
    client = _FakeClient(project="my-proj", rows_by_call=[rows])
    fake_bq = _make_fake_bigquery_module()

    forecaster = TimesFM3Forecaster(
      project="my-proj",
      location="US",
      temp_dataset="scratch_ds",
      inline_max_bytes=1,
      client=client,
    )
    with mock.patch.object(bq_mod, "_import_bigquery", return_value=fake_bq):
      out = forecaster.predict(np.array([1.0, 2.0, 3.0]), horizon=2)

    np.testing.assert_allclose(out.forecast, [5.0, 6.0])
    self.assertEqual(len(client.created_tables), 1)
    created = client.created_tables[0]
    self.assertEqual(created.table_ref.project, "my-proj")
    self.assertEqual(created.table_ref.dataset_id, "scratch_ds")
    self.assertIsNotNone(created.expires)
    self.assertEqual(len(client.loaded_parquet), 1)
    raw_bytes, dest, loc, _ = client.loaded_parquet[0]
    self.assertEqual(loc, "US")
    self.assertEqual(dest, created.table_ref)
    table = pq.read_table(io.BytesIO(raw_bytes))
    self.assertEqual(table.column_names, ["ts_id", "step", "target_0"])
    self.assertEqual(table.num_rows, 3)
    self.assertEqual(len(client.deleted_tables), 1)
    self.assertEqual(client.deleted_tables[0], (created.table_ref, True))
    sql, _ = client.queries[0]
    self.assertRegex(sql, r"FROM `my-proj\.scratch_ds\.timesfm3_tmp_[0-9a-f]+`")

  @unittest.skipUnless(_HAS_PYARROW, "pyarrow is not installed")
  def test_temp_table_fallback_discovers_anonymous_dataset_once(self):
    anon = types.SimpleNamespace(project="my-proj", dataset_id="_anon123")
    client = _FakeClient(
      project="my-proj",
      rows_by_call=[
        _univariate_rows(0, [1.0], [0.0], [2.0]),
        _univariate_rows(0, [3.0], [2.0], [4.0]),
      ],
      anon_dest=anon,
    )
    fake_bq = _make_fake_bigquery_module()
    forecaster = TimesFM3Forecaster(inline_max_bytes=1, client=client)

    with mock.patch.object(bq_mod, "_import_bigquery", return_value=fake_bq):
      forecaster.predict(np.array([1.0, 2.0, 3.0]), horizon=1)
      forecaster.predict(np.array([4.0, 5.0, 6.0]), horizon=1)

    select_ones = [q for q, _ in client.queries if q == "SELECT 1"]
    self.assertEqual(len(select_ones), 1)
    self.assertEqual(client.created_tables[0].table_ref.dataset_id, "_anon123")
    self.assertEqual(len(client.deleted_tables), 2)

  @unittest.skipUnless(_HAS_PYARROW, "pyarrow is not installed")
  def test_temp_table_deleted_even_on_query_failure(self):
    client = _FakeClient(project="my-proj")
    client.query_error = RuntimeError("boom")
    fake_bq = _make_fake_bigquery_module()
    forecaster = TimesFM3Forecaster(
      temp_dataset="scratch_ds", inline_max_bytes=1, client=client
    )

    with mock.patch.object(bq_mod, "_import_bigquery", return_value=fake_bq):
      with self.assertRaisesRegex(RuntimeError, "boom"):
        forecaster.predict(np.array([1.0, 2.0, 3.0]), horizon=1)

    self.assertEqual(len(client.deleted_tables), 1)

  @unittest.skipUnless(_HAS_PYARROW, "pyarrow is not installed")
  def test_temp_table_deleted_on_load_failure(self):
    for attr in ("load_call_error", "load_result_error"):
      with self.subTest(failure_point=attr):
        client = _FakeClient(project="my-proj")
        setattr(client, attr, RuntimeError("upload failed"))
        fake_bq = _make_fake_bigquery_module()
        forecaster = TimesFM3Forecaster(
          temp_dataset="scratch_ds", inline_max_bytes=1, client=client
        )

        with mock.patch.object(bq_mod, "_import_bigquery", return_value=fake_bq):
          with self.assertRaisesRegex(RuntimeError, "upload failed"):
            forecaster.predict(np.array([1.0, 2.0, 3.0]), horizon=1)

        self.assertEqual(len(client.created_tables), 1)
        self.assertEqual(
          client.deleted_tables, [(client.created_tables[0].table_ref, True)]
        )

  @unittest.skipUnless(_HAS_PYARROW, "pyarrow is not installed")
  def test_temp_table_parquet_masks_future_targets_and_past_covs(self):
    import pyarrow.parquet as pq

    rows = [
      {
        "ts_id": 0,
        "forecast_timestamp": datetime.datetime(
          2000, 1, 4 + i, tzinfo=datetime.timezone.utc
        ),
        "time_series_type": "forecast",
        "ai_forecast_status": "",
        "target_0_value": 1.0,
        "target_0_lb": 0.0,
        "target_0_ub": 2.0,
      }
      for i in range(2)
    ]
    client = _FakeClient(project="my-proj", rows_by_call=[rows])
    fake_bq = _make_fake_bigquery_module()
    forecaster = TimesFM3Forecaster(
      temp_dataset="other-proj.scratch_ds", inline_max_bytes=1, client=client
    )

    with mock.patch.object(bq_mod, "_import_bigquery", return_value=fake_bq):
      forecaster.predict(
        np.array([1.0, 2.0, 3.0]),
        horizon=2,
        past_only_covariates=np.array([10.0, 20.0, 30.0]),
        past_future_covariates=np.array([0.0, 1.0, 0.0, 1.0, 0.0]),
      )

    raw_bytes, dest, _, _ = client.loaded_parquet[0]
    self.assertEqual((dest.project, dest.dataset_id), ("other-proj", "scratch_ds"))
    table = pq.read_table(io.BytesIO(raw_bytes))
    self.assertEqual(table.num_rows, 5)
    self.assertEqual(table["target_0"].to_pylist(), [1.0, 2.0, 3.0, None, None])
    self.assertEqual(table["past_cov_0"].to_pylist(), [10.0, 20.0, 30.0, None, None])
    self.assertEqual(table["future_cov_0"].to_pylist(), [0.0, 1.0, 0.0, 1.0, 0.0])

  def test_input_and_config_validation(self):
    with self.assertRaises(ValueError):
      TimesFM3Forecaster(confidence_level=1.0, client=_FakeClient())
    with self.assertRaises(ValueError):
      TimesFM3Forecaster(confidence_level=-0.1, client=_FakeClient())
    with self.assertRaises(ValueError):
      TimesFM3Forecaster(context_window=0, client=_FakeClient())
    with self.assertRaises(ValueError):
      TimesFM3Forecaster(temp_dataset="bad`dataset", client=_FakeClient())

    forecaster = TimesFM3Forecaster(client=_FakeClient())
    self.assertEqual(list(forecaster.predict_batch([], horizon=2)), [])

    with self.assertRaises(ValueError):
      forecaster.predict(np.array([1.0, 2.0, 3.0]), horizon=0)
    with self.assertRaises(ValueError):
      forecaster.predict(
        np.array([1.0, 2.0, 3.0]), horizon=1.5  # type: ignore[arg-type]
      )
    with self.assertRaises(ValueError):
      forecaster.predict(
        np.array([1.0, 2.0, 3.0]), horizon=True  # type: ignore[arg-type]
      )
    with self.assertRaises(ValueError):
      forecaster.predict(np.array([1.0, 2.0]), horizon=1)
    with self.assertRaises(ValueError):
      forecaster.predict(np.array([np.nan, np.nan, np.nan]), horizon=1)
    with self.assertRaises(ValueError):
      forecaster.predict(np.array([1.0, np.inf, 3.0]), horizon=1)
    with self.assertRaises(ValueError):
      forecaster.predict(np.zeros((2, 2, 3)), horizon=1)
    with self.assertRaises(ValueError):
      forecaster.predict(np.array(1.0), horizon=1)
    with self.assertRaises(ValueError):
      forecaster.predict_batch([np.ones((1, 4)), np.ones((2, 4))], horizon=1)
    with self.assertRaises(ValueError):
      forecaster.predict_batch(
        [np.ones(4), np.ones(4)],
        horizon=1,
        past_only_covariates=[np.ones(4), None],
      )
    with self.assertRaises(ValueError):
      forecaster.predict(np.ones(4), horizon=2, past_future_covariates=np.ones(5))

  def test_missing_bigquery_dependency_raises_helpful_error(self):
    with mock.patch.dict(
      sys.modules, {"google.cloud": None, "google.cloud.bigquery": None}
    ):
      with self.assertRaisesRegex(ImportError, r"timesfm\[bigquery\]"):
        TimesFM3Forecaster(project="my-proj")


if __name__ == "__main__":
  unittest.main()
