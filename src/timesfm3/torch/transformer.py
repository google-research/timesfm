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

"""Transformer layers for TimesFM3 PyTorch (inference only).

Port of the Flax MixingTransformer architecture:
  - RotaryPositionalEmbedding
  - MultiHeadAttention (with KV-cache support)
  - MixingTransformer (sequential seq + variate attention + FFN)
  - StackedMixingTransformer (nn.ModuleList of MixingTransformer)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from . import configs, normalization, util


def make_attn_mask(
  query_length: int,
  num_all_masked_kv: torch.Tensor | None,
  query_index_offset: torch.Tensor | None = None,
  kv_length: int = 0,
  causal: bool = True,
) -> torch.Tensor:
  """Makes attention mask. True = attend, False = mask.

  Args:
    query_length: Number of query positions.
    num_all_masked_kv: Shape (b,). Number of leading masked KV positions, or
      None when no leading KV positions are masked.
    query_index_offset: Shape (b,). Offset for query indices (decode mode).
    kv_length: Length of KV sequence. Defaults to query_length.
    causal: Whether to apply causal masking.

  Returns:
    Boolean mask of shape (b, 1, query_length, kv_length). True = attend.
  """
  if kv_length == 0:
    kv_length = query_length

  if num_all_masked_kv is not None:
    device = num_all_masked_kv.device
  elif query_index_offset is not None:
    device = query_index_offset.device
  else:
    device = torch.device("cpu")

  kv_index = torch.arange(kv_length, device=device).view(1, 1, 1, -1)
  if num_all_masked_kv is not None:
    mask = kv_index >= num_all_masked_kv.view(-1, 1, 1, 1)
  else:
    mask = None

  if query_index_offset is not None:
    max_kv = query_index_offset.view(-1, 1, 1, 1) + query_length
    valid_kv = kv_index < max_kv
    mask = valid_kv if mask is None else (mask & valid_kv)

  if causal:
    q_index = torch.arange(query_length, device=device).view(1, 1, -1, 1)
    if query_index_offset is not None:
      q_index = q_index + query_index_offset.view(-1, 1, 1, 1)
    causal_mask = q_index >= kv_index
    return causal_mask if mask is None else (causal_mask & mask)
  if mask is None:
    return torch.ones((1, 1, query_length, kv_length), dtype=torch.bool)
  return mask.expand(-1, 1, query_length, kv_length)


def make_segment_mask(
  segment_ids: torch.Tensor,
) -> torch.Tensor:
  """Makes a segment mask from segment ids.

  Args:
    segment_ids: Shape (b, seq_length).

  Returns:
    Boolean mask of shape (b, 1, seq_length, seq_length).
  """
  return (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)


class RotaryPositionalEmbedding(nn.Module):
  """Rotary positional embedding (RoPE).

  Stateless module — no learnable parameters.
  Supports 3D (b, n, d) and 4D (b, n, h, hd) inputs.
  """

  def __init__(
    self,
    embedding_dims: int,
    min_timescale: int = 1,
    max_timescale: int = 10000,
  ):
    super().__init__()
    self.embedding_dims = embedding_dims
    self.min_timescale = min_timescale
    self.max_timescale = max_timescale

    half_dim = embedding_dims // 2
    fraction = 2.0 * torch.arange(half_dim, dtype=torch.float32) / embedding_dims
    timescale = min_timescale * (max_timescale / min_timescale) ** fraction
    self.register_buffer("timescale", timescale, persistent=False)
    self.register_buffer("inv_timescale", 1.0 / timescale, persistent=False)

  def compute_cos_sin(
    self,
    position: torch.Tensor,
    rank: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes float32 (cos, sin) tables for the given positions."""
    inv_ts = self.inv_timescale.to(position.device)
    if rank == 4:
      # (b, n) -> (b, n, 1, 1) for broadcasting with (b, n, h, hd)
      pos = position.unsqueeze(-1).unsqueeze(-1)
      ts = inv_ts.view(1, 1, 1, -1)
    elif rank == 3:
      pos = position.unsqueeze(-1)
      ts = inv_ts.view(1, 1, -1)
    else:
      raise ValueError("Inputs must be of rank 3 or 4.")
    sinusoid_inp = pos.float() * ts
    return torch.cos(sinusoid_inp), torch.sin(sinusoid_inp)

  def apply_cos_sin(
    self,
    inputs: torch.Tensor,
    cos_val: torch.Tensor,
    sin_val: torch.Tensor,
  ) -> torch.Tensor:
    """Applies precomputed (cos, sin) rotation factors to inputs."""
    orig_dtype = inputs.dtype
    first_half, second_half = inputs.chunk(2, dim=-1)
    if orig_dtype != torch.float32:
      fh = first_half.float()
      sh = second_half.float()
      if not torch.is_grad_enabled():
        out = torch.empty(
          inputs.shape, dtype=torch.float32, device=inputs.device
        )
        half = self.embedding_dims // 2
        out_first = out[..., :half]
        out_second = out[..., half:]
        torch.mul(fh, cos_val, out=out_first)
        out_first.addcmul_(sh, sin_val, value=-1.0)
        torch.mul(sh, cos_val, out=out_second)
        out_second.addcmul_(fh, sin_val)
        # Compute rotation angles in float32, but keep Q/K in the input dtype
        # so attention can combine them with the value projection.
        return out.to(orig_dtype)
      first_part = fh * cos_val - sh * sin_val
      second_part = sh * cos_val + fh * sin_val
      return torch.cat([first_part, second_part], dim=-1).to(orig_dtype)
    if not torch.is_grad_enabled():
      out = torch.empty_like(inputs, memory_format=torch.contiguous_format)
      half = self.embedding_dims // 2
      out_first = out[..., :half]
      out_second = out[..., half:]
      torch.mul(first_half, cos_val, out=out_first)
      out_first.addcmul_(second_half, sin_val, value=-1.0)
      torch.mul(second_half, cos_val, out=out_second)
      out_second.addcmul_(first_half, sin_val)
      return out
    first_part = first_half * cos_val - second_half * sin_val
    second_part = second_half * cos_val + first_half * sin_val
    return torch.cat([first_part, second_part], dim=-1)

  def forward(
    self,
    inputs: torch.Tensor,
    position: torch.Tensor | None = None,
    *,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
  ) -> torch.Tensor:
    """Applies rotary positional embeddings.

    Args:
      inputs: Shape (b, n, d) or (b, n, h, hd).
      position: Shape (b, n) or (1, n). If None, uses arange(n).
      cos_sin: Optional precomputed (cos, sin) tuple from compute_cos_sin().

    Returns:
      Tensor with same shape as inputs, with RoPE applied.
    """
    if self.embedding_dims != inputs.shape[-1]:
      raise ValueError(
        "The embedding dims of the rotary position embedding "
        "must match the hidden dimension of the inputs."
      )
    if inputs.dim() not in (3, 4):
      raise ValueError("Inputs must be of rank 3 or 4.")

    if cos_sin is None:
      if position is None:
        seq_length = inputs.shape[1]
        position = torch.arange(
          seq_length, device=inputs.device, dtype=torch.float32
        ).unsqueeze(0)
      cos_val, sin_val = self.compute_cos_sin(position, rank=inputs.dim())
    else:
      cos_val, sin_val = cos_sin
    return self.apply_cos_sin(inputs, cos_val, sin_val)


class MultiHeadAttention(nn.Module):
  """Multi-head attention with RoPE, QK-norm, PerDimScale, and KV-cache.

  This matches the Flax MultiHeadAttention exactly, including the
  pre-multiplication of query by sqrt(head_dim) which cancels with the
  standard 1/sqrt(d) scaling in dot-product attention.
  """

  def __init__(
    self,
    num_heads: int,
    in_features: int,
    use_per_dim_scale: bool = True,
    use_rotary_position_embeddings: bool = True,
    causal_attention: bool = True,
    use_bias: bool = False,
    qk_norm: str = "rms",
    v_norm: str = "none",
    use_sdpa: bool = False,
    rescale_logits: bool = False,
  ):
    super().__init__()
    self.num_heads = num_heads
    self.in_features = in_features
    self.causal_attention = causal_attention
    self.head_dim = in_features // num_heads
    self.use_sdpa = use_sdpa
    # rescale_logits=False → MEA=True behaviour: Q is pre-multiplied by √d,
    #   no internal division. Matches Flax
    #   memory_efficient_attention(rescale_logits=False).
    # rescale_logits=True  → MEA=False behaviour: Q*√d is passed but divided
    #   by √d internally, so they cancel (net scale = 1.0). Matches Flax
    #   nn.dot_product_attention.
    self.rescale_logits = rescale_logits

    # Q, K, V projections: Linear(in, heads*hd)
    # We'll reshape the output to (b, n, heads, hd)
    self.query_proj = nn.Linear(in_features, in_features, bias=use_bias)
    self.key_proj = nn.Linear(in_features, in_features, bias=use_bias)
    self.value_proj = nn.Linear(in_features, in_features, bias=use_bias)

    # Output projection
    self.out_proj = nn.Linear(in_features, in_features, bias=use_bias)

    # QK normalization
    if qk_norm == "rms":
      self.query_ln = nn.RMSNorm(self.head_dim)
      self.key_ln = nn.RMSNorm(self.head_dim)
    else:
      self.query_ln = None
      self.key_ln = None

    # V normalization
    if v_norm == "rms":
      self.value_ln = nn.RMSNorm(self.head_dim, elementwise_affine=False)
    else:
      self.value_ln = None

    # RoPE
    if use_rotary_position_embeddings:
      self.rotary_position_embedding = RotaryPositionalEmbedding(
        embedding_dims=self.head_dim
      )
    else:
      self.rotary_position_embedding = None

    # PerDimScale
    if use_per_dim_scale:
      self.per_dim_scale = normalization.PerDimScale(num_dims=self.head_dim)
    else:
      self.per_dim_scale = None

  def forward(
    self,
    inputs_q: torch.Tensor,
    *,
    segment_ids: torch.Tensor | None = None,
    segment_pos: torch.Tensor | None = None,
    decode_cache: util.DecodeCache | None = None,
    patch_mask: torch.Tensor | None = None,
    precomputed_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    precomputed_attn_mask: torch.Tensor | None = None,
    is_fully_unmasked: bool = False,
  ) -> tuple[torch.Tensor, util.DecodeCache | None, torch.Tensor]:
    """Applies multi-head attention.

    Args:
      inputs_q: Shape (b, n, d).
      segment_ids: Shape (b, n). Optional segment IDs for masking.
      segment_pos: Shape (b, n). Optional positions for RoPE.
      decode_cache: Optional KV cache for autoregressive decoding.
      patch_mask: Shape (b, n). True = masked patch.
      precomputed_cos_sin: Optional precomputed (cos, sin) RoPE factors shared
        across Q/K and layers.
      precomputed_attn_mask: Optional precomputed attention mask shared across
        layers when decode_cache is None.
      is_fully_unmasked: When True (with decode_cache and segment_ids None),
        skips explicit mask tensors in SDPA/manual attention.

    Returns:
      Tuple of (output, updated_cache, attn_mask).
      - output: Shape (b, n, d).
      - updated_cache: Updated DecodeCache or None.
      - attn_mask: The attention mask used.
    """
    batch_size, n_patches, _ = inputs_q.shape
    device = inputs_q.device

    if patch_mask is None and precomputed_attn_mask is None:
      patch_mask = torch.zeros(batch_size, n_patches, dtype=torch.bool, device=device)

    # Project Q, K, V and reshape to (b, n, h, hd)
    query = self.query_proj(inputs_q).view(
      batch_size, n_patches, self.num_heads, self.head_dim
    )
    key = self.key_proj(inputs_q).view(
      batch_size, n_patches, self.num_heads, self.head_dim
    )
    value = self.value_proj(inputs_q).view(
      batch_size, n_patches, self.num_heads, self.head_dim
    )

    if decode_cache is not None:
      num_front_masked = decode_cache.num_front_masked
      next_index = decode_cache.next_index
    else:
      num_front_masked = None
      next_index = None

    # Apply RoPE, computing (cos, sin) at most once for both Q and K.
    if self.rotary_position_embedding is not None:
      cos_sin = precomputed_cos_sin
      if cos_sin is None:
        if segment_pos is None:
          pos = torch.arange(n_patches, device=device, dtype=torch.float32).unsqueeze(
            0
          )
          if next_index is not None:
            pos = pos + next_index.unsqueeze(-1)
        else:
          pos = segment_pos
        cos_sin = self.rotary_position_embedding.compute_cos_sin(pos, rank=4)
      query = self.rotary_position_embedding(query, cos_sin=cos_sin)
      key = self.rotary_position_embedding(key, cos_sin=cos_sin)

    # QK normalization. When both query RMSNorm and PerDimScale are present,
    # fold the 1D PerDimScale vector (and manual-path sqrt(head_dim) factor)
    # into the RMSNorm weight so the 4D query tensor is scaled in one pass.
    if isinstance(self.query_ln, nn.RMSNorm) and self.per_dim_scale is not None:
      q_scale = self.per_dim_scale.scale_factor()
      if not self.use_sdpa:
        q_scale = q_scale * math.sqrt(self.head_dim)
      q_eps = (
        torch.finfo(query.dtype).eps
        if self.query_ln.eps is None
        else self.query_ln.eps
      )
      query = F.rms_norm(
        query,
        (self.head_dim,),
        self.query_ln.weight * q_scale,
        q_eps,
      )
    else:
      if self.query_ln is not None:
        query = self.query_ln(query)
      if self.per_dim_scale is not None:
        query = self.per_dim_scale(query)

    if self.key_ln is not None:
      key = self.key_ln(key)

    # V normalization
    if self.value_ln is not None:
      value = self.value_ln(value)

    use_unmasked_kernel = False
    if decode_cache is not None:
      # Cached decoding: update cache with new K, V
      cache_size = decode_cache.key.shape[1]
      if torch.all(next_index == next_index[0]):
        idx = next_index[0].item()
        decode_cache.key[:, idx : idx + n_patches, :, :] = key
        decode_cache.value[:, idx : idx + n_patches, :, :] = value
      else:
        for b_idx in range(batch_size):
          idx_b = next_index[b_idx].item()
          decode_cache.key[b_idx, idx_b : idx_b + n_patches, :, :] = key[b_idx]
          decode_cache.value[b_idx, idx_b : idx_b + n_patches, :, :] = value[b_idx]
      key = decode_cache.key
      value = decode_cache.value

      decode_cache = util.DecodeCache(
        next_index=next_index + n_patches,
        num_front_masked=num_front_masked,
        key=key,
        value=value,
      )

      attn_mask = make_attn_mask(
        query_length=n_patches,
        num_all_masked_kv=num_front_masked,
        query_index_offset=next_index,
        kv_length=cache_size,
        causal=self.causal_attention,
      )
    else:
      if precomputed_attn_mask is not None:
        attn_mask = precomputed_attn_mask
      else:
        if self.causal_attention:
          attn_mask = make_attn_mask(
            query_length=n_patches,
            num_all_masked_kv=None,
            causal=True,
          ) & (~patch_mask[:, None, None, :])
        else:
          attn_mask = (~patch_mask[:, None, None, :]).expand(
            batch_size, 1, n_patches, n_patches
          )
        if segment_ids is not None:
          attn_mask = attn_mask & make_segment_mask(segment_ids)
      use_unmasked_kernel = is_fully_unmasked and segment_ids is None

    # Transpose for attention: (b, n, h, d) -> (b, h, n, d)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    if self.use_sdpa:
      # --- F.scaled_dot_product_attention path (PyTorch >= 2.1) ---
      # SDPA computes: softmax(Q @ K^T * scale) @ V.
      if self.rescale_logits:
        # MEA=False equivalent: Flax passes Q*√d to nn.dot_product_attention
        # which divides by √d internally → net scale = 1.0.
        attn_scale = 1.0
      else:
        # MEA=True equivalent: Flax passes Q*√d with rescale_logits=False
        # → no internal division → net scale = √d.
        attn_scale = math.sqrt(self.head_dim)
      if use_unmasked_kernel:
        x = F.scaled_dot_product_attention(
          query,
          key,
          value,
          is_causal=self.causal_attention,
          scale=attn_scale,
        )
      else:
        x = F.scaled_dot_product_attention(
          query,
          key,
          value,
          attn_mask=attn_mask,
          scale=attn_scale,
        )
    else:
      # --- Manual attention path ---
      attn_logits = torch.matmul(query, key.transpose(-2, -1))
      mask_bias = max(-1e9, torch.finfo(attn_logits.dtype).min)
      if use_unmasked_kernel and self.causal_attention:
        causal_mask = torch.ones(
          (n_patches, n_patches), dtype=torch.bool, device=device
        ).triu(diagonal=1)
        attn_logits = attn_logits.masked_fill(causal_mask, mask_bias)
      elif not use_unmasked_kernel:
        # Convert mask: True=attend -> keep, False=mask -> -1e9 (or dtype min
        # for float16, matching Flax MEA bias) with broadcasting over heads.
        attn_logits = attn_logits.masked_fill(~attn_mask, mask_bias)
      attn_weights = F.softmax(attn_logits, dim=-1)
      x = torch.matmul(attn_weights.to(value.dtype), value)

    # Transpose back: (b, h, n, d) -> (b, n, h, d)
    x = x.transpose(1, 2).contiguous()

    # Reshape and project: (b, n, h, d) -> (b, n, h*d)
    x = x.view(batch_size, n_patches, self.in_features)

    out = self.out_proj(x)
    return out, decode_cache, attn_mask

  def single_position_forward(self, inputs_q: torch.Tensor) -> torch.Tensor:
    """Attention over a length-1 sequence without a KV cache.

    Softmax over a single key is exactly 1, so the output is the (optionally
    normalized) value projection. Q/K projections, RoPE, QK-norm, PerDimScale
    and the attention kernel do not change the result and are skipped.

    Args:
      inputs_q: Shape (b, 1, d).

    Returns:
      Shape (b, 1, d).
    """
    value = self.value_proj(inputs_q)
    if self.value_ln is not None:
      batch_size = inputs_q.shape[0]
      value = self.value_ln(
        value.view(batch_size, 1, self.num_heads, self.head_dim)
      ).view(batch_size, 1, self.in_features)
    return self.out_proj(value)


class MixingTransformer(nn.Module):
  """Transformer with sequential sequence and variate attention.

  Attention is applied first across the sequence dimension 'n', then
  across the variate dimension 'v' for inputs of shape 'b v n d'.

  Architecture per layer:
    1. Sequence attention: pre_ln -> reshape(bv,n,d) -> MHA -> post_ln +
    residual
    2. Variate attention: pre_ln -> reshape(bn,v,d) -> MHA -> post_ln + residual
    3. FFN: pre_ln -> ff0 -> activation -> ff1 -> post_ln + residual
  """

  def __init__(
    self,
    config: configs.TransformerConfig,
    use_variate_attention: bool = True,
  ):
    super().__init__()
    self.config = config
    self.use_variate_attention = use_variate_attention
    # Tests turn this off to compare against the full attention kernel.
    self._single_variate_fast_path = True

    # Sequence attention norms + module
    self.pre_seq_attn_ln = nn.RMSNorm(config.model_dims)
    self.post_seq_attn_ln = nn.RMSNorm(config.model_dims)
    # rescale_logits mirrors Flax: use_memory_efficient_attention=True →
    #   MEA=True (rescale_logits=False, scale=√d);
    #   use_memory_efficient_attention=False → MEA=False (rescale_logits=True,
    #   net scale=1.0).
    rescale_logits = not getattr(config, "use_memory_efficient_attention", False)
    self.seq_attn = MultiHeadAttention(
      num_heads=config.num_heads,
      in_features=config.model_dims,
      use_per_dim_scale=True,
      use_rotary_position_embeddings=config.use_rope_seq,
      qk_norm=config.qk_norm,
      v_norm=getattr(config, "v_norm", "none"),
      causal_attention=getattr(config, "causal_attention", True),
      use_bias=config.use_bias,
      use_sdpa=config.use_sdpa,
      rescale_logits=rescale_logits,
    )

    # Variate attention norms + module
    if use_variate_attention:
      self.pre_var_attn_ln = nn.RMSNorm(config.model_dims)
      self.post_var_attn_ln = nn.RMSNorm(config.model_dims)
      self.var_attn = MultiHeadAttention(
        num_heads=config.num_heads,
        in_features=config.model_dims,
        use_per_dim_scale=True,
        use_rotary_position_embeddings=config.use_rope_var,
        qk_norm=config.qk_norm,
        v_norm=getattr(config, "v_norm", "none"),
        causal_attention=False,
        use_bias=config.use_bias,
        use_sdpa=config.use_sdpa,
        rescale_logits=rescale_logits,
      )

    # FFN norms + layers
    self.pre_ff_ln = nn.RMSNorm(config.model_dims)
    self.post_ff_ln = nn.RMSNorm(config.model_dims)
    self.ff0 = nn.Linear(config.model_dims, config.hidden_dims, bias=config.use_bias)
    self.ff1 = nn.Linear(config.hidden_dims, config.model_dims, bias=config.use_bias)
    self.activation = util.get_activation_fn(config.ff_activation)

  def forward(
    self,
    input_embeddings: torch.Tensor,
    patch_mask: torch.Tensor,
    segment_ids: torch.Tensor | None = None,
    segment_pos: torch.Tensor | None = None,
    decode_cache: util.DecodeCache | None = None,
    var_segment_pos: torch.Tensor | None = None,
    *,
    seq_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    seq_attn_mask: torch.Tensor | None = None,
    var_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    var_attn_mask: torch.Tensor | None = None,
    is_fully_unmasked: bool = False,
  ) -> tuple[torch.Tensor, util.DecodeCache | None, torch.Tensor]:
    """Forward pass.

    Args:
      input_embeddings: Shape (b, v, n, d).
      patch_mask: Shape (b, v, n). True = masked.
      segment_ids: Shape (b, n). Optional.
      segment_pos: Shape (b, n). Optional.
      decode_cache: Optional KV cache.
      var_segment_pos: Shape (b*n, v). Optional variate positions.
      seq_cos_sin: Optional hoisted (cos, sin) tables for sequence RoPE.
      seq_attn_mask: Optional hoisted sequence attention mask.
      var_cos_sin: Optional hoisted (cos, sin) tables for variate RoPE.
      var_attn_mask: Optional hoisted variate attention mask.
      is_fully_unmasked: Whether patch_mask is known to be all False.

    Returns:
      (output_embeddings, updated_cache, seq_attn_mask).
    """
    b, v, n, d = input_embeddings.shape

    # --- Sequence Attention ---
    seq_attn_in = self.pre_seq_attn_ln(input_embeddings)
    # (b, v, n, d) -> (b*v, n, d)
    seq_attn_in_flat = seq_attn_in.reshape(b * v, n, d)
    patch_mask_flat = patch_mask.reshape(b * v, n)

    # Broadcast segment_ids/pos across variates
    seq_seg_ids_flat = None
    if segment_ids is not None:
      seg_ids_bvn = segment_ids.unsqueeze(1).expand(b, v, n)
      seq_seg_ids_flat = seg_ids_bvn.reshape(b * v, n)

    seq_seg_pos_flat = None
    if segment_pos is not None and seq_cos_sin is None:
      seg_pos_bvn = segment_pos.unsqueeze(1).expand(b, v, n)
      seq_seg_pos_flat = seg_pos_bvn.reshape(b * v, n)

    seq_attn_out_flat, decode_cache, seq_attn_mask = self.seq_attn(
      seq_attn_in_flat,
      segment_ids=seq_seg_ids_flat,
      segment_pos=seq_seg_pos_flat,
      decode_cache=decode_cache,
      patch_mask=patch_mask_flat,
      precomputed_cos_sin=seq_cos_sin,
      precomputed_attn_mask=seq_attn_mask,
      is_fully_unmasked=is_fully_unmasked,
    )
    seq_attn_out = seq_attn_out_flat.view(b, v, n, d)
    h1 = self.post_seq_attn_ln(seq_attn_out) + input_embeddings

    # --- Variate Attention ---
    if self.use_variate_attention and v == 1 and self._single_variate_fast_path:
      # One variate: attention over a single key is the value projection.
      # (b, 1, n, d) -> (b*n, 1, d) is a pure view, no permute needed.
      var_attn_in = self.pre_var_attn_ln(h1).reshape(b * n, 1, d)
      var_attn_out = self.var_attn.single_position_forward(var_attn_in)
      h2 = self.post_var_attn_ln(var_attn_out.view(b, v, n, d)) + h1
    elif self.use_variate_attention:
      var_attn_in = self.pre_var_attn_ln(h1)
      # (b, v, n, d) -> (b*n, v, d)
      var_attn_in_flat = var_attn_in.permute(0, 2, 1, 3).reshape(b * n, v, d)
      # Mask: (b, v, n) -> (b, n, v) -> (b*n, v)
      var_patch_mask = patch_mask.permute(0, 2, 1).reshape(b * n, v)

      var_attn_out_flat, _, _ = self.var_attn(
        var_attn_in_flat,
        segment_pos=None if var_cos_sin is not None else var_segment_pos,
        decode_cache=None,
        patch_mask=var_patch_mask,
        precomputed_cos_sin=var_cos_sin,
        precomputed_attn_mask=var_attn_mask,
        is_fully_unmasked=is_fully_unmasked,
      )
      # Apply post_var_attn_ln on contiguous (b, n, v, d) before permuting back
      # to (b, v, n, d) so RMSNorm reads contiguous rows along d.
      var_attn_out = self.post_var_attn_ln(
        var_attn_out_flat.view(b, n, v, d)
      ).permute(0, 2, 1, 3)
      h2 = var_attn_out + h1
    else:
      h2 = h1

    # --- FeedForward ---
    ff_out = self.ff1(self.activation(self.ff0(self.pre_ff_ln(h2))))
    output_embeddings = self.post_ff_ln(ff_out) + h2

    return output_embeddings, decode_cache, seq_attn_mask


class StackedMixingTransformer(nn.Module):
  """Stacked MixingTransformer layers."""

  def __init__(
    self,
    config: configs.StackedTransformersConfig,
    use_variate_attention: bool = True,
  ):
    super().__init__()
    self.config = config
    self.layers = nn.ModuleList(
      [
        MixingTransformer(
          config=config.transformer,
          use_variate_attention=use_variate_attention,
        )
        for _ in range(config.num_layers)
      ]
    )

  def forward(
    self,
    input_embeddings: torch.Tensor,
    patch_mask: torch.Tensor,
    segment_ids: torch.Tensor | None = None,
    segment_pos: torch.Tensor | None = None,
    decode_cache: list[util.DecodeCache] | None = None,
    var_segment_pos: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, list[util.DecodeCache] | None, list[torch.Tensor]]:
    """Forward pass through all layers.

    Args:
      input_embeddings: Shape (b, v, n, d).
      patch_mask: Shape (b, v, n).
      segment_ids: Shape (b, n). Optional.
      segment_pos: Shape (b, n). Optional.
      decode_cache: List of DecodeCache (one per layer), or None.
      var_segment_pos: Shape (b*n, v). Optional.

    Returns:
      (output_embeddings, updated_caches, attn_masks).
    """
    num_layers = len(self.layers)
    if decode_cache is None:
      decode_cache = [None] * num_layers  # pyrefly: ignore[bad-assignment]
      has_any_cache = False
    else:
      has_any_cache = any(c is not None for c in decode_cache)

    seq_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
    seq_attn_mask: torch.Tensor | None = None
    var_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
    var_attn_mask: torch.Tensor | None = None
    is_fully_unmasked = False

    if num_layers > 0 and not has_any_cache:
      b, v, n, _ = input_embeddings.shape
      device = input_embeddings.device
      first_layer = self.layers[0]
      is_fully_unmasked = not bool(patch_mask.any())

      # Hoist sequence attention mask once across all layers.
      causal_seq = first_layer.seq_attn.causal_attention
      same_causal = all(
        layer.seq_attn.causal_attention == causal_seq for layer in self.layers
      )
      if same_causal:
        if is_fully_unmasked:
          if causal_seq:
            seq_attn_mask = torch.tril(
              torch.ones((1, 1, n, n), dtype=torch.bool, device=device)
            ).expand(b * v, 1, n, n)
          else:
            seq_attn_mask = torch.ones(
              (1, 1, n, n), dtype=torch.bool, device=device
            ).expand(b * v, 1, n, n)
        else:
          seq_patch_mask_flat = patch_mask.reshape(b * v, n)
          if causal_seq:
            seq_attn_mask = make_attn_mask(
              query_length=n,
              num_all_masked_kv=None,
              causal=True,
            ) & (~seq_patch_mask_flat[:, None, None, :])
          else:
            seq_attn_mask = (~seq_patch_mask_flat[:, None, None, :]).expand(
              b * v, 1, n, n
            )
        if segment_ids is not None:
          seq_seg_ids_flat = (
            segment_ids.unsqueeze(1).expand(b, v, n).reshape(b * v, n)
          )
          seq_attn_mask = seq_attn_mask & make_segment_mask(seq_seg_ids_flat)

      # Hoist sequence RoPE (cos, sin) once across all layers.
      seq_rope0 = first_layer.seq_attn.rotary_position_embedding
      if seq_rope0 is not None and all(
        layer.seq_attn.rotary_position_embedding is not None
        and layer.seq_attn.head_dim == first_layer.seq_attn.head_dim
        for layer in self.layers
      ):
        if segment_pos is not None:
          seq_pos = segment_pos.unsqueeze(1).expand(b, v, n).reshape(b * v, n)
        else:
          seq_pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0)
        seq_cos_sin = seq_rope0.compute_cos_sin(seq_pos, rank=4)

      # Hoist variate attention mask and RoPE once across all layers when v > 1.
      if (
        first_layer.use_variate_attention
        and v > 1
        and all(layer.use_variate_attention for layer in self.layers)
      ):
        if is_fully_unmasked:
          var_attn_mask = torch.ones(
            (1, 1, v, v), dtype=torch.bool, device=device
          ).expand(b * n, 1, v, v)
        else:
          var_patch_mask = patch_mask.permute(0, 2, 1).reshape(b * n, v)
          var_attn_mask = (~var_patch_mask[:, None, None, :]).expand(
            b * n, 1, v, v
          )
        var_rope0 = first_layer.var_attn.rotary_position_embedding
        if var_rope0 is not None and all(
          layer.var_attn.rotary_position_embedding is not None
          and layer.var_attn.head_dim == first_layer.var_attn.head_dim
          for layer in self.layers
        ):
          var_pos = (
            var_segment_pos
            if var_segment_pos is not None
            else torch.arange(v, device=device, dtype=torch.float32).unsqueeze(0)
          )
          var_cos_sin = var_rope0.compute_cos_sin(var_pos, rank=4)

    output = input_embeddings
    new_caches = []
    attn_masks = []

    for i, layer in enumerate(self.layers):
      output, layer_cache, layer_mask = layer(
        output,
        patch_mask,
        segment_ids,
        segment_pos,
        decode_cache[i],  # pyrefly: ignore[unsupported-operation]
        var_segment_pos,
        seq_cos_sin=seq_cos_sin,
        seq_attn_mask=seq_attn_mask,
        var_cos_sin=var_cos_sin,
        var_attn_mask=var_attn_mask,
        is_fully_unmasked=is_fully_unmasked,
      )
      new_caches.append(layer_cache)
      attn_masks.append(layer_mask)

    return output, new_caches, attn_masks
