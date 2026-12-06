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

"""Tests that KV-cache decoding compiles cleanly without graph breaks."""

import numpy as np
import pytest
import torch
from torch import nn

from timesfm import ForecastConfig
from timesfm.configs import TransformerConfig
from timesfm.timesfm_2p5.timesfm_2p5_torch import (
  TimesFM_2p5_200M_torch,
  TimesFM_2p5_200M_torch_module,
)
from timesfm.torch import util
from timesfm.torch.transformer import Transformer


class _TinyTransformerStack(nn.Module):
  """Minimal multi-layer Transformer stack mirroring TimesFM's cache flow."""

  def __init__(self, num_layers: int, fuse_qkv: bool):
    super().__init__()
    cfg = TransformerConfig(
      model_dims=16,
      hidden_dims=32,
      num_heads=4,
      attention_norm="rms",
      feedforward_norm="rms",
      qk_norm="rms",
      use_bias=False,
      use_rotary_position_embeddings=True,
      ff_activation="swish",
      fuse_qkv=fuse_qkv,
    )
    self.layers = nn.ModuleList([Transformer(cfg) for _ in range(num_layers)])
    for name, param in self.named_parameters():
      if name.endswith("scale"):
        nn.init.ones_(param)

  def forward(
    self,
    x: torch.Tensor,
    patch_mask: torch.Tensor,
    decode_caches: list[util.DecodeCache],
  ) -> tuple[torch.Tensor, list[util.DecodeCache]]:
    new_caches = []
    for layer, cache in zip(self.layers, decode_caches):
      x, new_cache = layer(x, patch_mask, cache)
      new_caches.append(new_cache)
    return x, new_caches


def _make_caches(
  num_layers: int,
  batch_size: int,
  cache_len: int,
  num_heads: int,
  head_dim: int,
  initial_next_index: int = 0,
) -> list[util.DecodeCache]:
  return [
    util.DecodeCache(
      next_index=torch.full((batch_size,), initial_next_index, dtype=torch.int32),
      num_masked=torch.zeros(batch_size, dtype=torch.int32),
      key=torch.zeros(batch_size, cache_len, num_heads, head_dim),
      value=torch.zeros(batch_size, cache_len, num_heads, head_dim),
    )
    for _ in range(num_layers)
  ]


def _clone_caches(caches: list[util.DecodeCache]) -> list[util.DecodeCache]:
  return [
    util.DecodeCache(
      next_index=c.next_index.clone(),
      num_masked=c.num_masked.clone(),
      key=c.key.clone(),
      value=c.value.clone(),
    )
    for c in caches
  ]


def test_explain_prefill_and_decode_have_zero_graph_breaks():
  torch.manual_seed(0)
  model = TimesFM_2p5_200M_torch_module()
  model.eval()
  batch_size = 2
  cache_len = 8

  # Prefill phase (n_patches=4, next_index=0).
  torch._dynamo.reset()
  prefill_caches = _make_caches(model.x, batch_size, cache_len, model.h, model.hd, 0)
  prefill_inputs = torch.randn(batch_size, 4, model.p)
  prefill_masks = torch.zeros(batch_size, 4, model.p, dtype=torch.bool)
  with torch.no_grad():
    prefill_exp = torch._dynamo.explain(model.forward)(
      prefill_inputs, prefill_masks, prefill_caches
    )
  assert prefill_exp.graph_count == 1
  assert prefill_exp.graph_break_count == 0

  # Autoregressive decode step (n_patches=1, non-zero next_index=4).
  torch._dynamo.reset()
  step_caches = _make_caches(model.x, batch_size, cache_len, model.h, model.hd, 4)
  step_inputs = torch.randn(batch_size, 1, model.p)
  step_masks = torch.zeros(batch_size, 1, model.p, dtype=torch.bool)
  with torch.no_grad():
    step_exp = torch._dynamo.explain(model.forward)(
      step_inputs, step_masks, step_caches
    )
  assert step_exp.graph_count == 1
  assert step_exp.graph_break_count == 0


@pytest.mark.parametrize("fuse_qkv", [True, False])
@pytest.mark.parametrize("initial_next_index", [0, 2])
def test_fullgraph_compile_prefill_and_multistep_decode_matches_eager(
  fuse_qkv,
  initial_next_index,
):
  torch.manual_seed(0)
  stack = _TinyTransformerStack(num_layers=2, fuse_qkv=fuse_qkv)
  stack.eval()

  torch._dynamo.reset()
  compiled_forward = torch.compile(stack.forward, fullgraph=True)

  batch_size = 2
  cache_len = 10
  eager_caches = _make_caches(2, batch_size, cache_len, 4, 4, initial_next_index)
  compiled_caches = _clone_caches(eager_caches)

  steps = [
    (
      torch.randn(batch_size, 3, 16),
      torch.tensor([[True, False, False], [True, True, False]]),
    ),
    (
      torch.randn(batch_size, 1, 16),
      torch.zeros(batch_size, 1, dtype=torch.bool),
    ),
    (
      torch.randn(batch_size, 2, 16),
      torch.zeros(batch_size, 2, dtype=torch.bool),
    ),
  ]

  with torch.no_grad():
    for x, mask in steps:
      out_eager, eager_caches = stack.forward(x, mask, eager_caches)
      out_compiled, compiled_caches = compiled_forward(x, mask, compiled_caches)
      torch.testing.assert_close(out_compiled, out_eager, rtol=1e-5, atol=1e-5)
      for c_eager, c_comp in zip(eager_caches, compiled_caches):
        torch.testing.assert_close(c_comp.next_index, c_eager.next_index)
        torch.testing.assert_close(c_comp.num_masked, c_eager.num_masked)
        torch.testing.assert_close(c_comp.key, c_eager.key, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(c_comp.value, c_eager.value, rtol=1e-5, atol=1e-5)


def test_timesfm_2p5_fullgraph_compile_ar_decode_matches_eager():
  torch.manual_seed(0)
  eager = TimesFM_2p5_200M_torch(torch_compile=False)
  eager.model.eval()
  compiled = TimesFM_2p5_200M_torch(torch_compile=False)
  compiled.model.load_state_dict(eager.model.state_dict())
  compiled.model.eval()

  torch._dynamo.reset()
  compiled.model.forward = torch.compile(compiled.model.forward, fullgraph=True)

  fc = ForecastConfig(
    max_context=64,
    max_horizon=256,
    per_core_batch_size=2,
    normalize_inputs=True,
    force_flip_invariance=True,
  )
  eager.compile(fc)
  compiled.compile(fc)

  rng = np.random.default_rng(7)
  inputs = [
    rng.normal(size=64).astype(np.float32),
    rng.normal(size=40).astype(np.float32),
  ]

  # horizon=256 forces prefill + autoregressive decode beyond output_patch_len=128.
  eager_pt, eager_q = eager.forecast(256, inputs)
  compiled_pt, compiled_q = compiled.forecast(256, inputs)

  np.testing.assert_allclose(compiled_pt, eager_pt, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(compiled_q, eager_q, rtol=1e-5, atol=1e-5)
