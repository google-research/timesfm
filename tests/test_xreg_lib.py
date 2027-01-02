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

"""Tests for the XReg helpers."""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("sklearn")

from timesfm.utils import xreg_lib


@pytest.mark.parametrize(
  ("shape", "expected_shape"),
  [
    ((0,), (0,)),
    ((3, 0), (4, 0)),
    ((0, 3), (0, 4)),
  ],
)
def test_to_padded_jax_array_preserves_empty_dimensions(shape, expected_shape):
  padded = xreg_lib._to_padded_jax_array(np.empty(shape))

  assert padded.shape == expected_shape


def test_to_padded_jax_array_still_pads_nonempty_dimensions():
  values = np.arange(6).reshape(3, 2)

  padded = xreg_lib._to_padded_jax_array(values)

  assert padded.shape == (4, 2)
  np.testing.assert_array_equal(np.asarray(padded)[:3], values)
  np.testing.assert_array_equal(np.asarray(padded)[3], np.zeros(2))


def test_fit_handles_single_category_without_intercept():
  model = xreg_lib.BatchedInContextXRegLinear(
    targets=[[1.0, 2.0, 3.0]],
    train_lens=[3],
    test_lens=[2],
    train_dynamic_categorical_covariates={"kind": [["same"] * 3]},
    test_dynamic_categorical_covariates={"kind": [["same"] * 2]},
  )

  outputs = model.fit(
    use_intercept=False,
    assert_covariates=True,
    assert_covariate_shapes=True,
  )

  np.testing.assert_array_equal(outputs, np.zeros((1, 2)))


@pytest.mark.parametrize("max_rows_per_col", [1, 10])
def test_fit_preserves_targets_without_predictors_when_subsampling(max_rows_per_col):
  model = xreg_lib.BatchedInContextXRegLinear(
    targets=[[1.0, 2.0, 3.0]],
    train_lens=[3],
    test_lens=[2],
    train_dynamic_categorical_covariates={"kind": [["same"] * 3]},
    test_dynamic_categorical_covariates={"kind": [["same"] * 2]},
  )

  outputs, context, targets, x_train, x_test = model.fit(
    use_intercept=False,
    max_rows_per_col=max_rows_per_col,
    debug_info=True,
    assert_covariates=True,
    assert_covariate_shapes=True,
  )

  np.testing.assert_array_equal(outputs, np.zeros((1, 2)))
  np.testing.assert_array_equal(context, np.zeros((1, 3)))
  np.testing.assert_array_equal(targets, [1.0, 2.0, 3.0, 0.0])
  assert x_train.shape == (4, 0)
  assert x_test.shape == (2, 0)


def test_unnest_and_repeat_vectorized_edge_cases():
  np.testing.assert_array_equal(xreg_lib._unnest([]), np.array([]))
  np.testing.assert_array_equal(xreg_lib._unnest([[1.0, 2.0]]), np.array([1.0, 2.0]))
  np.testing.assert_array_equal(
    xreg_lib._unnest([[1, 2], [3, 4, 5]]), np.array([1, 2, 3, 4, 5])
  )

  np.testing.assert_array_equal(
    xreg_lib._repeat([10, 20], [2, 3]), np.array([10, 10, 20, 20, 20])
  )
  np.testing.assert_array_equal(
    xreg_lib._repeat((x for x in [1, 2]), (c for c in [2, 1])),
    np.array([1, 1, 2]),
  )
  zero_col = np.empty((2, 0), dtype=np.float64)
  rep_zero = xreg_lib._repeat(zero_col, [3, 4])
  assert rep_zero.shape == (7, 0)
  assert rep_zero.dtype == np.float64


def test_static_categorical_zero_width_and_multi_row_repeat():
  model = xreg_lib.BatchedInContextXRegLinear(
    targets=[[1.0, 2.0, 3.0], [4.0, 5.0]],
    train_lens=[3, 2],
    test_lens=[2, 1],
    train_dynamic_numerical_covariates={"d": [[1.0, 2.0, 3.0], [4.0, 5.0]]},
    test_dynamic_numerical_covariates={"d": [[1.0, 2.0], [3.0]]},
    static_categorical_covariates={"s": ["same", "same"]},
  )
  _, x_train, x_test = model.create_covariate_matrix(
    one_hot_encoder_drop="first",
    use_intercept=False,
    assert_covariates=True,
    assert_covariate_shapes=True,
  )
  assert x_train.shape == (5, 1)
  assert x_test.shape == (3, 1)


@pytest.mark.parametrize("ridge", [0.0, 1e-2, 1.0, 10.0])
@pytest.mark.parametrize("use_intercept", [False, True])
def test_fit_matches_closed_form_ridge_and_ols(ridge, use_intercept):
  rng = np.random.default_rng(7)
  train_lens = [17, 29, 13]
  test_lens = [5, 7, 3]
  targets = [rng.normal(size=n).tolist() for n in train_lens]
  train_dn = {f"c{i}": [rng.normal(size=n).tolist() for n in train_lens] for i in range(4)}
  test_dn = {f"c{i}": [rng.normal(size=n).tolist() for n in test_lens] for i in range(4)}

  model = xreg_lib.BatchedInContextXRegLinear(
    targets=targets,
    train_lens=train_lens,
    test_lens=test_lens,
    train_dynamic_numerical_covariates=train_dn,
    test_dynamic_numerical_covariates=test_dn,
  )
  outputs, outputs_ctx, flat_y, x_tr, x_te = model.fit(
    ridge=ridge,
    use_intercept=use_intercept,
    debug_info=True,
    assert_covariates=True,
    assert_covariate_shapes=True,
    force_on_cpu=True,
  )
  outputs_no_debug = model.fit(
    ridge=ridge,
    use_intercept=use_intercept,
    debug_info=False,
    assert_covariates=True,
    assert_covariate_shapes=True,
    force_on_cpu=True,
  )

  # Reference closed-form solution using numpy on the unpadded design matrix.
  flat_targets_np, x_tr_np, x_te_np = model.create_covariate_matrix(
    use_intercept=use_intercept
  )
  ncols = x_tr_np.shape[1]
  gram = x_tr_np.T @ x_tr_np + ridge * np.eye(ncols)
  beta_ref = np.linalg.solve(gram, x_tr_np.T @ flat_targets_np)
  y_te_ref = x_te_np @ beta_ref
  y_tr_ref = x_tr_np @ beta_ref

  offset = 0
  for o_nd, o_d, o_ctx, tlen in zip(
    outputs_no_debug, outputs, outputs_ctx, test_lens
  ):
    np.testing.assert_allclose(o_nd, o_d, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
      o_d, y_te_ref[offset : offset + tlen], rtol=1e-4, atol=1e-4
    )
    offset += tlen

  train_offset = 0
  for o_ctx, trlen in zip(outputs_ctx, train_lens):
    np.testing.assert_allclose(
      o_ctx, y_tr_ref[train_offset : train_offset + trlen], rtol=1e-4, atol=1e-4
    )
    train_offset += trlen
  assert x_tr.shape[0] >= x_tr_np.shape[0]
  assert x_te.shape[0] >= x_te_np.shape[0]
  assert flat_y.shape[0] >= flat_targets_np.shape[0]


def test_fit_rank_deficient_ols_and_tiny_ridge():
  x = np.linspace(-2.0, 3.0, 20)
  # Second covariate is an exact linear multiple of the first.
  model = xreg_lib.BatchedInContextXRegLinear(
    targets=[(2.5 * x + 1.0).tolist()],
    train_lens=[20],
    test_lens=[4],
    train_dynamic_numerical_covariates={"a": [x.tolist()], "b": [(2.0 * x).tolist()]},
    test_dynamic_numerical_covariates={"a": [[0.0, 1.0, 2.0, 3.0]], "b": [[0.0, 2.0, 4.0, 6.0]]},
  )
  out_ols = model.fit(ridge=0.0, force_on_cpu=True)[0]
  out_tiny_ridge = model.fit(ridge=1e-12, force_on_cpu=True)[0]
  np.testing.assert_allclose(out_ols, 2.5 * np.array([0.0, 1.0, 2.0, 3.0]) + 1.0, atol=1e-3)
  assert np.all(np.isfinite(out_tiny_ridge))

