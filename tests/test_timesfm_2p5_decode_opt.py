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
"""Tests for TimesFM 2.5 PyTorch decode output-head and flip-invariance paths."""

import numpy as np
import pytest
import torch

from timesfm import configs
from timesfm.timesfm_2p5 import timesfm_2p5_torch
from timesfm.torch import util as torch_util


def _make_model():
  torch.manual_seed(0)
  tfm = timesfm_2p5_torch.TimesFM_2p5_200M_torch(torch_compile=False)
  tfm.model.to(tfm.model.device)
  tfm.model.eval()
  return tfm


def _reference_decode(mod, horizon, inputs, masks):
  """Exact pre-optimization decode loop for parity verification."""
  with torch.no_grad():
    batch_size, context = inputs.shape[0], inputs.shape[1]
    num_decode_steps = (horizon - 1) // mod.o
    num_input_patches = context // mod.p
    decode_cache_size = num_input_patches + num_decode_steps * mod.m

    patched_inputs = torch.reshape(inputs, (batch_size, -1, mod.p))
    patched_masks = torch.reshape(masks, (batch_size, -1, mod.p))

    n = torch.zeros(batch_size, device=inputs.device)
    mu = torch.zeros(batch_size, device=inputs.device)
    sigma = torch.zeros(batch_size, device=inputs.device)
    patch_mu, patch_sigma = [], []
    for i in range(num_input_patches):
      (n, mu, sigma), _ = torch_util.update_running_stats(
        n, mu, sigma, patched_inputs[:, i], patched_masks[:, i]
      )
      patch_mu.append(mu)
      patch_sigma.append(sigma)
    last_n, last_mu, last_sigma = n, mu, sigma
    context_mu = torch.stack(patch_mu, dim=1)
    context_sigma = torch.stack(patch_sigma, dim=1)

    decode_caches = [
      torch_util.DecodeCache(
        next_index=torch.zeros(batch_size, dtype=torch.int32, device=inputs.device),
        num_masked=torch.zeros(batch_size, dtype=torch.int32, device=inputs.device),
        key=torch.zeros(
          batch_size, decode_cache_size, mod.h, mod.hd, device=inputs.device
        ),
        value=torch.zeros(
          batch_size, decode_cache_size, mod.h, mod.hd, device=inputs.device
        ),
      )
      for _ in range(mod.x)
    ]

    normed_inputs = timesfm_2p5_torch.revin(
      patched_inputs, context_mu, context_sigma, reverse=False
    )
    normed_inputs = torch.where(patched_masks, 0.0, normed_inputs)
    (_, _, normed_outputs, normed_quantile_spread), decode_caches = mod(
      normed_inputs, patched_masks, decode_caches
    )
    renormed_outputs = torch.reshape(
      timesfm_2p5_torch.revin(normed_outputs, context_mu, context_sigma, reverse=True),
      (batch_size, -1, mod.o, mod.q),
    )
    renormed_quantile_spread = torch.reshape(
      timesfm_2p5_torch.revin(
        normed_quantile_spread, context_mu, context_sigma, reverse=True
      ),
      (batch_size, -1, mod.os, mod.q),
    )[:, -1, ...]

    ar_outputs = []
    last_renormed_output = renormed_outputs[:, -1, :, mod.aridx]
    for _ in range(num_decode_steps):
      new_patched_input = torch.reshape(
        last_renormed_output, (batch_size, mod.m, mod.p)
      )
      new_mask = torch.zeros_like(new_patched_input, dtype=torch.bool)
      n, mu, sigma = last_n, last_mu, last_sigma
      new_mus, new_sigmas = [], []
      for i in range(mod.m):
        (n, mu, sigma), _ = torch_util.update_running_stats(
          n, mu, sigma, new_patched_input[:, i], new_mask[:, i]
        )
        new_mus.append(mu)
        new_sigmas.append(sigma)
      last_n, last_mu, last_sigma = n, mu, sigma
      new_mu = torch.stack(new_mus, dim=1)
      new_sigma = torch.stack(new_sigmas, dim=1)
      new_normed_input = timesfm_2p5_torch.revin(
        new_patched_input, new_mu, new_sigma, reverse=False
      )
      (_, _, new_normed_output, _), decode_caches = mod(
        new_normed_input, new_mask, decode_caches
      )
      new_renormed_output = torch.reshape(
        timesfm_2p5_torch.revin(new_normed_output, new_mu, new_sigma, reverse=True),
        (batch_size, mod.m, mod.o, mod.q),
      )
      ar_outputs.append(new_renormed_output[:, -1, ...])
      last_renormed_output = new_renormed_output[:, -1, :, mod.aridx]

    ar_renormed_outputs = (
      torch.stack(ar_outputs, dim=1) if num_decode_steps > 0 else None
    )
  return renormed_outputs, renormed_quantile_spread, ar_renormed_outputs


def _reference_compiled_decode(tfm, fc, horizon, inputs_np, masks_np):
  """Exact pre-optimization _compiled_decode for parity checks."""
  inputs = torch.from_numpy(np.array(inputs_np)).to(tfm.model.device).to(torch.float32)
  masks = torch.from_numpy(np.array(masks_np)).to(tfm.model.device).to(torch.bool)
  batch_size = inputs.shape[0]
  is_positive = (
    torch.all(inputs >= 0, dim=-1, keepdim=True) if fc.infer_is_positive else None
  )

  def flip_q(x):
    return torch.cat([x[..., :1], torch.flip(x[..., 1:], dims=(-1,))], dim=-1)

  pf_outputs, quantile_spreads, ar_outputs = _reference_decode(
    tfm.model, fc.max_horizon, inputs, masks
  )
  to_cat = [pf_outputs[:, -1, ...]]
  if ar_outputs is not None:
    to_cat.append(ar_outputs.reshape(batch_size, -1, tfm.model.q))
  full_forecast = torch.cat(to_cat, dim=1)

  if fc.force_flip_invariance:
    f_pf, f_qs, f_ar = _reference_decode(tfm.model, fc.max_horizon, -inputs, masks)
    f_qs = flip_q(f_qs)
    f_pf = flip_q(f_pf)
    f_to_cat = [f_pf[:, -1, ...]]
    if f_ar is not None:
      f_to_cat.append(flip_q(f_ar.reshape(batch_size, -1, tfm.model.q)))
    f_full = torch.cat(f_to_cat, dim=1)
    quantile_spreads = (quantile_spreads - f_qs) / 2
    pf_outputs = (pf_outputs - f_pf) / 2
    full_forecast = (full_forecast - f_full) / 2

  if fc.use_continuous_quantile_head:
    for q_idx in [1, 2, 3, 4, 6, 7, 8, 9]:
      full_forecast[:, :, q_idx] = (
        quantile_spreads[:, : fc.max_horizon, q_idx]
        - quantile_spreads[:, : fc.max_horizon, 5]
        + full_forecast[:, : fc.max_horizon, 5]
      )
  full_forecast = full_forecast[:, :horizon, :]

  if fc.return_backcast:
    full_backcast = pf_outputs[:, :-1, : tfm.model.p, :].reshape(
      batch_size, -1, tfm.model.q
    )
    full_forecast = torch.cat([full_backcast, full_forecast], dim=1)

  if fc.fix_quantile_crossing:
    for i in [4, 3, 2, 1]:
      full_forecast[:, :, i] = torch.where(
        full_forecast[:, :, i] < full_forecast[:, :, i + 1],
        full_forecast[:, :, i],
        full_forecast[:, :, i + 1],
      )
    for i in [6, 7, 8, 9]:
      full_forecast[:, :, i] = torch.where(
        full_forecast[:, :, i] > full_forecast[:, :, i - 1],
        full_forecast[:, :, i],
        full_forecast[:, :, i - 1],
      )

  if is_positive is not None:
    full_forecast = torch.where(
      is_positive[..., None],
      torch.maximum(full_forecast, torch.zeros_like(full_forecast)),
      full_forecast,
    )

  full_np = full_forecast.detach().cpu().numpy()
  return full_np[..., 5], full_np[..., list(range(10))]


def test_direct_decode_matches_reference_with_default_flags():
  tfm = _make_model()
  torch.manual_seed(1)
  inputs = torch.randn(2, 128)
  masks = torch.zeros(2, 128, dtype=torch.bool)
  masks[1, :40] = True  # left-padded second series

  ref_pf, ref_qs, ref_ar = _reference_decode(tfm.model, 256, inputs, masks)
  opt_pf, opt_qs, opt_ar = tfm.model.decode(256, inputs, masks)

  assert opt_pf.shape == ref_pf.shape
  assert opt_qs.shape == ref_qs.shape
  assert opt_ar.shape == ref_ar.shape
  torch.testing.assert_close(opt_pf, ref_pf, rtol=1e-5, atol=1e-5)
  torch.testing.assert_close(opt_qs, ref_qs, rtol=1e-5, atol=1e-5)
  torch.testing.assert_close(opt_ar, ref_ar, rtol=1e-4, atol=1e-4)


def test_skips_unused_quantile_head_during_decode():
  tfm = _make_model()
  torch.manual_seed(2)
  inputs = torch.randn(2, 128)
  masks = torch.zeros(2, 128, dtype=torch.bool)

  q_calls = []
  p_calls = []
  hq = tfm.model.output_projection_quantiles.register_forward_hook(
    lambda m, inp, out: q_calls.append(inp[0].shape)
  )
  hp = tfm.model.output_projection_point.register_forward_hook(
    lambda m, inp, out: p_calls.append(inp[0].shape)
  )
  try:
    with torch.no_grad():
      pf, qs, ar = tfm.model.decode(
        256, inputs, masks, compute_quantile_spread=False, return_backcast=False
      )
    assert q_calls == []
    # 1 prefill + 1 AR step, each projecting only 1 patch instead of 4.
    assert p_calls == [torch.Size([2, 1, 1280]), torch.Size([2, 1, 1280])]
    assert pf.shape == (2, 128, 10)
    assert qs is None
    assert ar.shape == (2, 1, 128, 10)
  finally:
    hq.remove()
    hp.remove()


@pytest.mark.parametrize("force_flip_invariance", [False, True])
@pytest.mark.parametrize("use_continuous_quantile_head", [False, True])
@pytest.mark.parametrize("return_backcast", [False, True])
@pytest.mark.parametrize("fix_quantile_crossing", [False, True])
def test_compiled_decode_matches_reference_across_flag_combinations(
  force_flip_invariance,
  use_continuous_quantile_head,
  return_backcast,
  fix_quantile_crossing,
):
  tfm = _make_model()
  fc = configs.ForecastConfig(
    max_context=128,
    max_horizon=256,
    force_flip_invariance=force_flip_invariance,
    use_continuous_quantile_head=use_continuous_quantile_head,
    return_backcast=return_backcast,
    fix_quantile_crossing=fix_quantile_crossing,
    infer_is_positive=True,
  )
  tfm.compile(fc)

  rng = np.random.RandomState(42)
  inputs = rng.standard_normal((2, 128)).astype(np.float32)
  inputs[0] = np.abs(inputs[0])  # nonnegative series to exercise infer_is_positive
  masks = np.zeros((2, 128), dtype=bool)
  masks[1, :36] = True

  ref_pt, ref_q = _reference_compiled_decode(tfm, fc, 200, inputs, masks)
  opt_pt, opt_q = tfm.compiled_decode(200, inputs, masks)

  np.testing.assert_allclose(opt_pt, ref_pt, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(opt_q, ref_q, rtol=1e-4, atol=1e-4)
  if fix_quantile_crossing:
    # Quantile channels are indices 1..9 (index 0 is the separate point head).
    assert np.all(np.diff(opt_q[..., 1:], axis=-1) >= -1e-6)
