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

"""Tests for Flax layer building blocks."""

import numpy as np
import pytest

nnx = pytest.importorskip("flax.nnx")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def _build_mha(
  *,
  use_rotary_position_embeddings: bool,
  qk_norm: str,
  seed: int = 42,
):
  from timesfm.flax.transformer import MultiHeadAttention

  mha = MultiHeadAttention(
    num_heads=4,
    in_features=16,
    use_rotary_position_embeddings=use_rotary_position_embeddings,
    qk_norm=qk_norm,
    rngs=nnx.Rngs(seed),
  )
  if mha.query_ln is not None:
    mha.query_ln.scale = nnx.Param(jnp.ones_like(mha.query_ln.scale))
  if mha.key_ln is not None:
    mha.key_ln.scale = nnx.Param(jnp.ones_like(mha.key_ln.scale))
  return mha


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("qk_norm", ["none", "rms"])
def test_multi_head_attention_default_patch_mask_matches_explicit_zeros(
  batch_size,
  use_rope,
  qk_norm,
):
  mha = _build_mha(use_rotary_position_embeddings=use_rope, qk_norm=qk_norm)
  n_patches = 5
  x = jax.random.normal(
    jax.random.PRNGKey(0),
    (batch_size, n_patches, 16),
    dtype=jnp.float32,
  )
  explicit_mask = jnp.zeros((batch_size, n_patches), dtype=jnp.bool)

  out_default, cache_default = mha(x, patch_mask=None)
  out_explicit, cache_explicit = mha(x, patch_mask=explicit_mask)

  assert cache_default is None
  assert cache_explicit is None
  assert out_default.shape == (batch_size, n_patches, 16)
  assert jnp.all(jnp.isfinite(out_default))
  np.testing.assert_allclose(out_default, out_explicit, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("use_rope", [True, False])
def test_multi_head_attention_default_patch_mask_with_decode_cache(
  batch_size,
  use_rope,
):
  from timesfm.flax.util import DecodeCache

  mha = _build_mha(use_rotary_position_embeddings=use_rope, qk_norm="rms")
  cache_len = 6
  head_dim = 4
  num_heads = 4

  def make_cache():
    return DecodeCache(
      next_index=jnp.zeros((batch_size,), dtype=jnp.int32),
      num_masked=jnp.zeros((batch_size,), dtype=jnp.int32),
      key=jnp.zeros((batch_size, cache_len, num_heads, head_dim), dtype=jnp.float32),
      value=jnp.zeros((batch_size, cache_len, num_heads, head_dim), dtype=jnp.float32),
    )

  prefill = jax.random.normal(
    jax.random.PRNGKey(1),
    (batch_size, 3, 16),
    dtype=jnp.float32,
  )
  step = jax.random.normal(
    jax.random.PRNGKey(2),
    (batch_size, 2, 16),
    dtype=jnp.float32,
  )

  cache_default = make_cache()
  out_default_1, cache_default = mha(prefill, decode_cache=cache_default)
  out_default_2, cache_default = mha(step, decode_cache=cache_default)

  cache_explicit = make_cache()
  out_explicit_1, cache_explicit = mha(
    prefill,
    decode_cache=cache_explicit,
    patch_mask=jnp.zeros((batch_size, 3), dtype=jnp.bool),
  )
  out_explicit_2, cache_explicit = mha(
    step,
    decode_cache=cache_explicit,
    patch_mask=jnp.zeros((batch_size, 2), dtype=jnp.bool),
  )

  np.testing.assert_allclose(out_default_1, out_explicit_1, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(out_default_2, out_explicit_2, rtol=1e-6, atol=1e-6)
  np.testing.assert_array_equal(cache_default.next_index, cache_explicit.next_index)
  np.testing.assert_array_equal(cache_default.num_masked, cache_explicit.num_masked)
  np.testing.assert_allclose(
    cache_default.key, cache_explicit.key, rtol=1e-6, atol=1e-6
  )
  np.testing.assert_allclose(
    cache_default.value, cache_explicit.value, rtol=1e-6, atol=1e-6
  )
