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

"""Tests for TimesFM3 PyTorch transformer layers."""

import unittest

import torch

from . import configs
from . import transformer as torch_trans
from . import util as torch_util


class MaskTest(unittest.TestCase):
  def test_make_attn_mask_causal(self):
    query_len = 4
    num_masked = torch.tensor([1])
    mask = torch_trans.make_attn_mask(
      query_length=query_len, num_all_masked_kv=num_masked, causal=True
    )
    # Shape: (1, 1, 4, 4)
    self.assertEqual(mask.shape, (1, 1, 4, 4))
    # Position 0 KV is masked (index 0 < 1)
    self.assertFalse(mask[0, 0, 0, 0].item())
    # Position (1, 1): query=1 >= kv=1 and kv=1 >= 1 => True
    self.assertTrue(mask[0, 0, 1, 1].item())
    # Position (1, 2): causal mask (1 < 2) => False
    self.assertFalse(mask[0, 0, 1, 2].item())

  def test_make_segment_mask(self):
    segment_ids = torch.tensor([[0, 0, 1, 1]])
    mask = torch_trans.make_segment_mask(segment_ids)
    self.assertEqual(mask.shape, (1, 1, 4, 4))
    self.assertTrue(mask[0, 0, 0, 1].item())
    self.assertFalse(mask[0, 0, 0, 2].item())


class RotaryEmbeddingTest(unittest.TestCase):
  def test_rope_forward(self):
    rope = torch_trans.RotaryPositionalEmbedding(embedding_dims=16)
    x = torch.randn(2, 8, 16)
    out = rope(x)
    self.assertEqual(out.shape, (2, 8, 16))

  def test_rope_preserves_low_precision_dtype(self):
    for dtype in (torch.bfloat16, torch.float16):
      for shape in ((2, 4, 16), (2, 4, 2, 16)):
        with self.subTest(dtype=dtype, shape=shape):
          rope = torch_trans.RotaryPositionalEmbedding(embedding_dims=16)
          x = torch.randn(shape).to(dtype)
          expected = rope(x.float()).to(dtype)
          out = rope(x)
          self.assertEqual(out.dtype, dtype)
          torch.testing.assert_close(out, expected)

  def test_rope_with_position(self):
    rope = torch_trans.RotaryPositionalEmbedding(embedding_dims=16)
    x = torch.randn(2, 4, 16)
    positions = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]])
    out = rope(x, position=positions)
    self.assertEqual(out.shape, (2, 4, 16))

  def test_rope_inference_and_precomputed_cos_sin_match_grad_path(self):
    torch.manual_seed(0)
    rope = torch_trans.RotaryPositionalEmbedding(embedding_dims=16)
    positions = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=torch.int32)
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
      with self.subTest(dtype=dtype):
        x = torch.randn(2, 4, 2, 16, dtype=dtype)
        expected = rope(x, position=positions)
        with torch.no_grad():
          actual_grad_off = rope(x, position=positions)
          cos_sin = rope.compute_cos_sin(positions, rank=4)
          actual_precomputed = rope(x, cos_sin=cos_sin)
        tol = 1e-6 if dtype in (torch.float32, torch.float64) else 0.0
        torch.testing.assert_close(
          actual_grad_off, expected, rtol=tol, atol=tol
        )
        torch.testing.assert_close(
          actual_precomputed, expected, rtol=tol, atol=tol
        )

  def test_make_attn_mask_non_causal_bounds_unwritten_cache_slots(self):
    num_masked = torch.tensor([1, 0], dtype=torch.int32)
    offset = torch.tensor([2, 1], dtype=torch.int32)
    mask = torch_trans.make_attn_mask(
      query_length=2,
      num_all_masked_kv=num_masked,
      query_index_offset=offset,
      kv_length=8,
      causal=False,
    )
    self.assertEqual(mask.shape, (2, 1, 2, 8))
    # Batch 0: valid KV indices are [1, 4) -> slots 0 and 4..7 must be False.
    expected_b0 = torch.tensor([False, True, True, True, False, False, False, False])
    # Batch 1: valid KV indices are [0, 3) -> slots 3..7 must be False.
    expected_b1 = torch.tensor([True, True, True, False, False, False, False, False])
    torch.testing.assert_close(mask[0, 0, 0], expected_b0)
    torch.testing.assert_close(mask[1, 0, 0], expected_b1)


class MultiHeadAttentionTest(unittest.TestCase):
  def test_mha_forward_and_cache(self):
    mha = torch_trans.MultiHeadAttention(
      num_heads=4,
      in_features=64,
      qk_norm="rms",
      use_bias=False,
      use_sdpa=True,
    )
    b, n, d = 2, 8, 64
    x = torch.randn(b, n, d)
    patch_mask = torch.zeros(b, n, dtype=torch.bool)

    # Full forward pass
    out, cache, _ = mha(x, patch_mask=patch_mask)
    self.assertEqual(out.shape, (b, n, d))
    self.assertIsNone(cache)

    # Decode mode with cache
    decode_cache = torch_util.DecodeCache(
      next_index=torch.zeros(b, dtype=torch.int32),
      num_front_masked=torch.zeros(b, dtype=torch.int32),
      key=torch.zeros(b, 16, 4, 16),
      value=torch.zeros(b, 16, 4, 16),
    )
    q_x = torch.randn(b, 1, d)
    q_mask = torch.zeros(b, 1, dtype=torch.bool)
    out_step, updated_cache, _ = mha(q_x, patch_mask=q_mask, decode_cache=decode_cache)
    self.assertEqual(out_step.shape, (b, 1, d))
    self.assertIsNotNone(updated_cache)
    self.assertEqual(updated_cache.next_index[0].item(), 1)

  def test_mha_low_precision(self):
    for dtype in (torch.bfloat16, torch.float16):
      for use_sdpa in (False, True):
        for use_rope in (False, True):
          with self.subTest(dtype=dtype, sdpa=use_sdpa, rope=use_rope):
            mha = torch_trans.MultiHeadAttention(
              num_heads=2,
              in_features=16,
              use_rotary_position_embeddings=use_rope,
              use_sdpa=use_sdpa,
            ).to(dtype=dtype)
            x = torch.randn(2, 4, 16).to(dtype)
            out, _, _ = mha(x)
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(torch.isfinite(out).all())

  def test_mha_decode_heterogeneous_batch(self):
    """Verifies that heterogeneous sequence offsets within a batch do not corrupt KV cache."""
    torch.manual_seed(42)
    heads, d, hd, cache_len = 4, 64, 16, 16
    mha = torch_trans.MultiHeadAttention(
      num_heads=heads,
      in_features=d,
      causal_attention=True,
      use_rotary_position_embeddings=True,
      qk_norm="rms",
      use_bias=False,
      use_sdpa=True,
    )
    mha.eval()

    # Sequence A has next_index = 1, Sequence B has next_index = 3
    cache_a = torch_util.DecodeCache(
      next_index=torch.tensor([1], dtype=torch.int32),
      num_front_masked=torch.zeros(1, dtype=torch.int32),
      key=torch.randn(1, cache_len, heads, hd),
      value=torch.randn(1, cache_len, heads, hd),
    )
    cache_b = torch_util.DecodeCache(
      next_index=torch.tensor([3], dtype=torch.int32),
      num_front_masked=torch.zeros(1, dtype=torch.int32),
      key=torch.randn(1, cache_len, heads, hd),
      value=torch.randn(1, cache_len, heads, hd),
    )

    q_a = torch.randn(1, 1, d)
    q_b = torch.randn(1, 1, d)
    mask_1 = torch.zeros(1, 1, dtype=torch.bool)
    mask_2 = torch.zeros(2, 1, dtype=torch.bool)

    # Independent forward passes
    out_a, updated_cache_a, _ = mha(q_a, patch_mask=mask_1, decode_cache=cache_a)
    out_b, updated_cache_b, _ = mha(q_b, patch_mask=mask_1, decode_cache=cache_b)

    # Batched forward pass
    batched_cache = torch_util.DecodeCache(
      next_index=torch.tensor([1, 3], dtype=torch.int32),
      num_front_masked=torch.zeros(2, dtype=torch.int32),
      key=torch.cat([cache_a.key, cache_b.key], dim=0),
      value=torch.cat([cache_a.value, cache_b.value], dim=0),
    )
    q_batched = torch.cat([q_a, q_b], dim=0)
    out_batched, updated_batched_cache, _ = mha(
      q_batched, patch_mask=mask_2, decode_cache=batched_cache
    )

    # Batched outputs and caches must match independent outputs and caches
    torch.testing.assert_close(out_batched[0:1], out_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_batched[1:2], out_b, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
      updated_batched_cache.key[0:1], updated_cache_a.key, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
      updated_batched_cache.key[1:2], updated_cache_b.key, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
      updated_batched_cache.value[0:1], updated_cache_a.value, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
      updated_batched_cache.value[1:2], updated_cache_b.value, rtol=1e-5, atol=1e-5
    )


class SinglePositionAttentionTest(unittest.TestCase):
  """single_position_forward must equal full attention over one key."""

  def _check(self, use_sdpa, v_norm, rescale_logits):
    torch.manual_seed(0)
    mha = torch_trans.MultiHeadAttention(
      num_heads=4,
      in_features=64,
      use_rotary_position_embeddings=True,
      causal_attention=False,
      v_norm=v_norm,
      use_sdpa=use_sdpa,
      rescale_logits=rescale_logits,
    ).double()
    x = torch.randn(10, 1, 64, dtype=torch.float64)
    patch_mask = torch.zeros(10, 1, dtype=torch.bool)
    patch_mask[3, 0] = True
    with torch.no_grad():
      ref, _, _ = mha(x, patch_mask=patch_mask)
      fast = mha.single_position_forward(x)
    self.assertEqual(fast.shape, ref.shape)

    # Softmax over one key is exactly 1.0, so unmasked rows match bit for bit.
    unmasked = ~patch_mask[:, 0]
    torch.testing.assert_close(fast[unmasked], ref[unmasked], rtol=0, atol=0)

    # Masked row. The manual path still gives the single key weight 1.0, and
    # the fast path matches it. SDPA returns a different value for a fully
    # masked row; that value is never read downstream (see
    # SingleVariateFastPathTest in model_test.py), so it is not compared here.
    if not use_sdpa:
      torch.testing.assert_close(fast[3], ref[3], rtol=0, atol=0)

  def test_matches_full_attention(self):
    for use_sdpa in (True, False):
      for v_norm in ("none", "rms"):
        for rescale_logits in (True, False):
          with self.subTest(use_sdpa=use_sdpa, v_norm=v_norm, rescale=rescale_logits):
            self._check(use_sdpa, v_norm, rescale_logits)


class MixingTransformerTest(unittest.TestCase):
  def test_mixing_transformer_forward(self):
    cfg = configs.TransformerConfig(
      model_dims=64,
      hidden_dims=64,
      num_heads=4,
      attention_norm="rms",
      feedforward_norm="rms",
      qk_norm="rms",
      use_rope_seq=True,
      use_rope_var=True,
      use_bias=False,
      ff_activation="relu",
      deterministic=True,
      use_sdpa=True,
    )
    layer = torch_trans.MixingTransformer(config=cfg, use_variate_attention=True)
    b, v, n, d = 2, 3, 8, 64
    inputs = torch.randn(b, v, n, d)
    patch_mask = torch.zeros(b, v, n, dtype=torch.bool)

    out, cache, _ = layer(inputs, patch_mask=patch_mask)
    self.assertEqual(out.shape, (b, v, n, d))
    self.assertIsNone(cache)


class StackedMixingTransformerTest(unittest.TestCase):
  def test_stacked_transformer(self):
    sub_cfg = configs.TransformerConfig(
      model_dims=64,
      hidden_dims=64,
      num_heads=4,
      attention_norm="rms",
      feedforward_norm="rms",
      qk_norm="rms",
      use_rope_seq=True,
      use_rope_var=True,
      use_bias=False,
      ff_activation="relu",
      deterministic=True,
      use_sdpa=True,
    )
    stack_cfg = configs.StackedTransformersConfig(
      num_layers=2,
      use_remat=False,
      transformer=sub_cfg,
    )
    stack = torch_trans.StackedMixingTransformer(
      config=stack_cfg, use_variate_attention=True
    )
    b, v, n, d = 2, 2, 4, 64
    inputs = torch.randn(b, v, n, d)
    patch_mask = torch.zeros(b, v, n, dtype=torch.bool)

    out, _, _ = stack(inputs, patch_mask=patch_mask)
    self.assertEqual(out.shape, (b, v, n, d))

  def test_stacked_hoisted_path_matches_layer_by_layer_reference(self):
    for use_sdpa in (True, False):
      for use_rope_var in (False, True):
        for v in (1, 4):
          for masked in (False, True):
            with self.subTest(
              use_sdpa=use_sdpa, use_rope_var=use_rope_var, v=v, masked=masked
            ):
              torch.manual_seed(0)
              sub_cfg = configs.TransformerConfig(
                model_dims=32,
                hidden_dims=32,
                num_heads=4,
                attention_norm="rms",
                feedforward_norm="rms",
                qk_norm="rms",
                use_rope_seq=True,
                use_rope_var=use_rope_var,
                use_bias=False,
                ff_activation="relu",
                deterministic=True,
                use_sdpa=use_sdpa,
              )
              stack_cfg = configs.StackedTransformersConfig(
                num_layers=3, use_remat=False, transformer=sub_cfg
              )
              stack = torch_trans.StackedMixingTransformer(
                config=stack_cfg, use_variate_attention=True
              )
              stack.eval()
              b, n, d = 2, 6, 32
              x = torch.randn(b, v, n, d)
              patch_mask = torch.zeros(b, v, n, dtype=torch.bool)
              if masked:
                patch_mask[0, :, :2] = True
              with torch.no_grad():
                hoisted_out, _, hoisted_masks = stack(x, patch_mask=patch_mask)
                # Reference: invoke each layer directly without cross-layer hoisting.
                ref_out = x
                ref_masks = []
                for layer in stack.layers:
                  ref_out, _, ref_mask = layer(ref_out, patch_mask)
                  ref_masks.append(ref_mask)
              torch.testing.assert_close(hoisted_out, ref_out, rtol=1e-5, atol=1e-5)
              for hm, rm in zip(hoisted_masks, ref_masks):
                torch.testing.assert_close(hm, rm)


if __name__ == "__main__":
  unittest.main()
