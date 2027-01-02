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
"""Tests for optimized TimesFM 2.5 PyTorch transformer layers (RoPE, RMSNorm, MHA)."""

import pytest
import torch

from timesfm import configs
from timesfm.torch import normalization, transformer, util


def test_rmsnorm_parity_and_no_input_mutation():
  torch.manual_seed(0)
  norm = normalization.RMSNorm(num_features=64, epsilon=1e-6)
  with torch.no_grad():
    norm.scale.copy_(torch.randn(64))
  x = torch.randn(2, 8, 64, requires_grad=True)
  grad_out = norm(x)
  x_eval = x.detach().clone()
  x_orig = x_eval.clone()

  with torch.no_grad():
    eval_out = norm(x_eval)
    custom_scale = torch.randn(64)
    scaled_out = norm(x_eval, scale=custom_scale)

  torch.testing.assert_close(eval_out, grad_out.detach(), rtol=1e-6, atol=1e-6)
  torch.testing.assert_close(x_eval, x_orig, rtol=0, atol=0)
  expected_scaled = (
    x_eval
    * torch.rsqrt(torch.mean(x_eval.square(), dim=-1, keepdim=True) + 1e-6)
    * (norm.scale * custom_scale)
  )
  torch.testing.assert_close(scaled_out, expected_scaled, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_rope_precomputed_cos_sin_and_inference_match_reference(dtype):
  torch.manual_seed(0)
  rope = transformer.RotaryPositionalEmbedding(embedding_dims=16).to(dtype=dtype)
  x = torch.randn(2, 6, 4, 16, dtype=dtype)
  position = torch.tensor(
    [[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]], dtype=torch.int32
  )

  # Exact formula from original RotaryPositionalEmbedding
  half = 8
  fraction = 2 * torch.arange(0, half, device=x.device) / 16
  ts = (10000.0**fraction).to(dtype=dtype)
  sinusoid = position[..., None, None].to(dtype) / ts[None, None, None, :]
  sin_ref = torch.sin(sinusoid)
  cos_ref = torch.cos(sinusoid)
  a, b = torch.chunk(x, 2, dim=-1)
  expected = torch.cat([a * cos_ref - b * sin_ref, b * cos_ref + a * sin_ref], dim=-1)

  grad_out = rope(x, position=position)
  with torch.no_grad():
    eval_out = rope(x, position=position)
    cos_sin = rope.compute_cos_sin(position, rank=4)
    precomp_out = rope(x, cos_sin=cos_sin)

  tol = 1e-5 if dtype != torch.bfloat16 else 2e-2
  torch.testing.assert_close(eval_out, expected, rtol=tol, atol=tol)
  torch.testing.assert_close(precomp_out, expected, rtol=tol, atol=tol)
  torch.testing.assert_close(grad_out, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("fuse_qkv", [False, True])
@pytest.mark.parametrize("use_per_dim_scale", [False, True])
@pytest.mark.parametrize("use_rope", [False, True])
def test_mha_matches_unfused_reference_with_and_without_cache(
  fuse_qkv, use_per_dim_scale, use_rope
):
  torch.manual_seed(0)
  mha = transformer.MultiHeadAttention(
    num_heads=4,
    in_features=64,
    use_per_dim_scale=use_per_dim_scale,
    use_rotary_position_embeddings=use_rope,
    fuse_qkv=fuse_qkv,
  )
  with torch.no_grad():
    for p in mha.parameters():
      p.normal_(std=0.1)
  mha.eval()

  x = torch.randn(2, 8, 64)
  patch_mask = torch.zeros(2, 8, dtype=torch.bool)
  patch_mask[1, :3] = True

  with torch.no_grad():
    out, _ = mha(x, patch_mask=patch_mask)

    # Unfused step-by-step reference
    if fuse_qkv:
      q, k, v = torch.chunk(mha.qkv_proj(x), 3, dim=-1)
      q = q.view(2, 8, 4, 16)
      k = k.view(2, 8, 4, 16)
      v = v.view(2, 8, 4, 16)
    else:
      q = mha.query(x).view(2, 8, 4, 16)
      k = mha.key(x).view(2, 8, 4, 16)
      v = mha.value(x).view(2, 8, 4, 16)

    num_masked = torch.sum(patch_mask.to(torch.int32), dim=-1)
    if use_rope:
      pos = torch.arange(8)[None, :] - num_masked[:, None]
      q = mha.rotary_position_embedding(q, pos)
      k = mha.rotary_position_embedding(k, pos)
    q = mha.query_ln(q)
    k = mha.key_ln(k)
    if use_per_dim_scale:
      q = mha.per_dim_scale(q)
    kv_idx = torch.arange(8)[None, None, None, :]
    q_idx = torch.arange(8)[None, None, :, None]
    mask = (q_idx >= kv_idx) & (kv_idx >= num_masked[:, None, None, None])
    attn_out = transformer._torch_dot_product_attention(q, k, v, mask=mask)
    ref = mha.out(attn_out.reshape(2, 8, 64))

  torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

  # Also test cached decode step
  if fuse_qkv:
    cache = util.DecodeCache(
      next_index=torch.zeros(2, dtype=torch.int32),
      num_masked=torch.zeros(2, dtype=torch.int32),
      key=torch.zeros(2, 12, 4, 16),
      value=torch.zeros(2, 12, 4, 16),
    )
    with torch.no_grad():
      _, new_cache = mha(x, patch_mask=patch_mask, decode_cache=cache)
      step_out, new_cache2 = mha(
        torch.randn(2, 4, 64),
        patch_mask=torch.zeros(2, 4, dtype=torch.bool),
        decode_cache=new_cache,
      )
    assert step_out.shape == (2, 4, 64)
    assert new_cache2.next_index[0].item() == 12


def test_state_dict_keys_unchanged():
  cfg = configs.TransformerConfig(
    model_dims=64,
    hidden_dims=64,
    num_heads=4,
    attention_norm="rms",
    feedforward_norm="rms",
    qk_norm="rms",
    use_bias=False,
    use_rotary_position_embeddings=True,
    ff_activation="swish",
    fuse_qkv=True,
  )
  layer = transformer.Transformer(cfg)
  keys = set(layer.state_dict().keys())
  assert "attn.query_ln.scale" in keys
  assert "attn.key_ln.scale" in keys
  assert "attn.per_dim_scale.per_dim_scale" in keys
  assert not any("inv_timescale" in k or "timescale" in k for k in keys)


def test_unmasked_causal_sdpa_matches_explicit_mask():
  torch.manual_seed(0)
  mha = transformer.MultiHeadAttention(
    num_heads=4,
    in_features=64,
    use_per_dim_scale=True,
    use_rotary_position_embeddings=True,
    fuse_qkv=True,
  )
  with torch.no_grad():
    for p in mha.parameters():
      p.normal_(std=0.1)
  mha.eval()
  x = torch.randn(2, 8, 64)
  unmasked = torch.zeros(2, 8, dtype=torch.bool)

  with torch.no_grad():
    fast_out, _ = mha(x, patch_mask=unmasked)
    q = mha.qkv_proj(x)
    q, k, v = torch.chunk(q, 3, dim=-1)
    q = q.view(2, 8, 4, 16)
    k = k.view(2, 8, 4, 16)
    v = v.view(2, 8, 4, 16)
    pos = torch.arange(8, dtype=torch.float32)[None, :]
    cos_sin = mha.rotary_position_embedding.compute_cos_sin(
      pos, rank=4, dtype=q.dtype
    )
    q = mha.query_ln(
      mha.rotary_position_embedding(q, cos_sin=cos_sin),
      scale=mha.per_dim_scale.scale_factor(),
    )
    k = mha.key_ln(mha.rotary_position_embedding(k, cos_sin=cos_sin))
    explicit_mask = transformer.make_attn_mask(
      query_length=8, num_all_masked_kv=torch.zeros(2, dtype=torch.int32)
    )
    ref = mha.out(
      transformer._torch_dot_product_attention(
        q, k, v, mask=explicit_mask
      ).reshape(2, 8, 64)
    )
  torch.testing.assert_close(fast_out, ref, rtol=1e-5, atol=1e-5)


def test_transformer_bfloat16_autocast_parity():
  torch.manual_seed(0)
  cfg = configs.TransformerConfig(
    model_dims=64,
    hidden_dims=128,
    num_heads=4,
    attention_norm="rms",
    feedforward_norm="rms",
    qk_norm="rms",
    use_bias=False,
    use_rotary_position_embeddings=True,
    ff_activation="swish",
    fuse_qkv=True,
  )
  layer = transformer.Transformer(cfg).eval()
  x = torch.randn(2, 8, 64)
  patch_mask = torch.zeros(2, 8, dtype=torch.bool)
  patch_mask[1, :2] = True

  with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    out, _ = layer(x, patch_mask)
    unmasked_out, _ = layer(x, torch.zeros(2, 8, dtype=torch.bool))

  assert out.shape == x.shape
  assert unmasked_out.shape == x.shape
  assert torch.isfinite(out).all()
  assert torch.isfinite(unmasked_out).all()

