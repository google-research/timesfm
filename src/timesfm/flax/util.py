# Copyright 2025 Google LLC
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

"""Flax utility functions for TimesFM layers."""

import dataclasses
import functools
import jax
import jax.numpy as jnp
import jaxtyping

Float = jaxtyping.Float
Array = jaxtyping.Array
Bool = jaxtyping.Bool
Integer = jaxtyping.Integer

_TOLERANCE = 1e-6


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=False)
class DecodeCache:
  """Cache for decoding."""

  next_index: Integer[Array, "b"]
  num_masked: Integer[Array, "b"]
  key: Float[Array, "b n h d"]
  value: Float[Array, "b n h d"]


def _safe_sqrt(var):
  """``jnp.sqrt`` whose gradient is finite where ``var`` is zero.

  ``jnp.std`` has the same infinite derivative at a zero variance, so the
  variance is computed first and its root guarded instead. The forward value
  stays exactly 0.0.
  """
  positive = var > 0
  return jnp.where(
      positive,
      jnp.sqrt(jnp.where(positive, var, jnp.ones_like(var))),
      jnp.zeros_like(var),
  )


@jax.jit
def update_running_stats(
  n: Float[Array, "b"],
  mu: Float[Array, "b"],
  sigma: Float[Array, "b"],
  x: Float[Array, "b p"],
  mask: Bool[Array, "b p"],
) -> tuple[
  tuple[Float[Array, "b"], Float[Array, "b"], Float[Array, "b"]],
  tuple[Float[Array, "b"], Float[Array, "b"], Float[Array, "b"]],
]:
  """Updates the running stats."""
  is_legit = jnp.logical_not(mask)
  inc_n = jnp.sum(is_legit.astype(jnp.float32), axis=-1, keepdims=False)
  inc_mu = jnp.where(
    inc_n == 0, 0.0, jnp.mean(x, axis=-1, keepdims=False, where=is_legit)
  )
  inc_var = jnp.where(
    inc_n == 0,
    0.0,
    jnp.sum(((x - inc_mu[..., None]) ** 2) * is_legit, axis=-1)
    / jnp.where(inc_n == 0, 1.0, inc_n),
  )
  inc_sigma = _safe_sqrt(inc_var)
  new_n = n + inc_n
  new_mu = jnp.where(new_n == 0, 0.0, (n * mu + inc_mu * inc_n) / new_n)
  new_var = jnp.where(
    new_n == 0,
    0.0,
    (
      n * sigma * sigma
      + inc_n * inc_sigma * inc_sigma
      + n * (mu - new_mu) * (mu - new_mu)
      + inc_n * (inc_mu - new_mu) * (inc_mu - new_mu)
    )
    / new_n,
  )
  new_sigma = _safe_sqrt(new_var)
  return (w := (new_n, new_mu, new_sigma), w)


def scan_along_axis(f, init, xs, axis: int, **kwargs):
  """Scans along an axis."""
  moved_xs = jax.tree_util.tree_map(lambda x: jnp.moveaxis(x, axis, 0), xs)
  carry, moved_ys = jax.lax.scan(f, init, moved_xs, **kwargs)
  return (
    carry,
    jax.tree_util.tree_map(lambda x: jnp.moveaxis(x, 0, axis), moved_ys),
  )


@functools.partial(jax.jit, static_argnames=("reverse",))
def revin(
  x: Float[Array, "b ..."],
  mu: Float[Array, "b ..."],
  sigma: Float[Array, "b ..."],
  reverse: bool = False,
):
  """Reversible per-instance normalization."""
  if len(mu.shape) == len(x.shape) - 1:
    mu = mu[..., None]
    sigma = sigma[..., None]
  elif len(mu.shape) == len(x.shape) - 2:
    mu = mu[..., None, None]
    sigma = sigma[..., None, None]
  safe_sigma = jnp.where(sigma < _TOLERANCE, 1.0, sigma)
  if reverse:
    return x * safe_sigma + mu
  else:
    return (x - mu) / safe_sigma
