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

"""Tests for the Flax running statistics."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from timesfm.flax import util as flax_util


def _running_sigma(x):
  batch = x.shape[0]
  zeros = jnp.zeros((batch,), dtype=jnp.float32)
  mask = jnp.zeros_like(x, dtype=bool)
  _, (_, _, sigma) = flax_util.update_running_stats(zeros, zeros, zeros, x, mask)
  return sigma


def test_running_stats_match_numpy():
  rng = np.random.default_rng(0)
  x = jnp.asarray(rng.normal(size=(3, 16)), dtype=jnp.float32)
  sigma = _running_sigma(x)
  np.testing.assert_allclose(np.asarray(sigma), x.std(axis=-1), rtol=1e-5)


def test_constant_input_has_zero_sigma():
  x = jnp.full((2, 8), 0.5, dtype=jnp.float32)
  assert float(_running_sigma(x).min()) == 0.0


def test_constant_input_gradient_is_finite():
  """sqrt at zero variance: forward 0.0, gradient finite (not NaN)."""
  x = jnp.full((2, 8), 0.5, dtype=jnp.float32)
  grad = jax.grad(lambda z: _running_sigma(z).sum())(x)
  grad = np.asarray(grad)
  assert np.isfinite(grad).all(), grad
