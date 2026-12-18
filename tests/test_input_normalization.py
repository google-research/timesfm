from types import SimpleNamespace

import numpy as np
import pytest
import torch

from timesfm import ForecastConfig
from timesfm.timesfm_2p5 import timesfm_2p5_torch


@pytest.mark.parametrize("magnitude", [1.0, 5e19])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_large_input_normalization(monkeypatch, magnitude, device):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("CUDA is not available")
  # Exercise the compiled-decode wrapper without downloading model weights.
  def decode(horizon, inputs, masks):
    torch.testing.assert_close(
        inputs.mean(dim=-1), torch.zeros(1, device=device), atol=1e-6, rtol=0,
    )
    torch.testing.assert_close(inputs.std(dim=-1), torch.ones(1, device=device))
    return torch.ones(1, 1, 128, 10, device=device), None, None

  monkeypatch.setattr(
      timesfm_2p5_torch, "TimesFM_2p5_200M_torch_module",
      lambda: SimpleNamespace(
          p=32, o=128, os=1024, q=10, device=device, device_count=1,
          config=SimpleNamespace(context_limit=16384), decode=decode,
      ),
  )
  model = timesfm_2p5_torch.TimesFM_2p5_200M_torch(torch_compile=False)
  model.compile(ForecastConfig(
      max_context=32, max_horizon=128, normalize_inputs=True,
      use_continuous_quantile_head=False, force_flip_invariance=False,
      infer_is_positive=False, fix_quantile_crossing=False,
  ))
  inputs = np.tile(np.array([1, 2, 3, 4], dtype=np.float32), 8)[None] * magnitude
  _, forecast = model.compiled_decode(1, inputs, np.zeros_like(inputs, dtype=bool))
  reference = inputs.astype(np.float64)
  expected = reference.mean() + reference.std(ddof=1)
  np.testing.assert_allclose(forecast, expected, rtol=1e-5)


def _patch_torch_model(monkeypatch, decode_fn, forecast_config):
  monkeypatch.setattr(
      timesfm_2p5_torch,
      "TimesFM_2p5_200M_torch_module",
      lambda: SimpleNamespace(
          p=32,
          o=128,
          os=1024,
          q=10,
          device="cpu",
          device_count=1,
          config=SimpleNamespace(context_limit=16384),
          decode=decode_fn,
      ),
  )
  model = timesfm_2p5_torch.TimesFM_2p5_200M_torch(torch_compile=False)
  model.compile(forecast_config)
  return model


@pytest.mark.parametrize("length", [1, 32, 37, 64])
def test_padded_constant_series_normalization(monkeypatch, length):
  def decode(horizon, inputs, masks):
    torch.testing.assert_close(inputs, torch.zeros_like(inputs))
    return torch.full((1, 1, 128, 10), 100.0), None, None

  model = _patch_torch_model(
      monkeypatch,
      decode,
      ForecastConfig(
          max_context=128,
          max_horizon=128,
          normalize_inputs=True,
          use_continuous_quantile_head=False,
          force_flip_invariance=False,
          infer_is_positive=False,
          fix_quantile_crossing=False,
      ),
  )
  series = np.full(length, 1e6, dtype=np.float32)
  point, quantiles = model.forecast(128, [series])
  np.testing.assert_allclose(point, 1e6 + 100.0, rtol=1e-6, atol=0)
  np.testing.assert_allclose(quantiles, 1e6 + 100.0, rtol=1e-6, atol=0)


@pytest.mark.parametrize("max_context", [32, 128])
def test_padded_nonconstant_normalization_ignores_padding(
    monkeypatch, max_context
):
  raw = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

  def decode(horizon, inputs, masks):
    torch.testing.assert_close(
        inputs[masks], torch.zeros(int(masks.sum().item()))
    )
    valid = inputs[~masks]
    torch.testing.assert_close(valid.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(valid.std(), torch.tensor(1.0), atol=1e-6, rtol=0)
    return torch.ones(1, 1, 128, 10), None, None

  model = _patch_torch_model(
      monkeypatch,
      decode,
      ForecastConfig(
          max_context=max_context,
          max_horizon=128,
          normalize_inputs=True,
          use_continuous_quantile_head=False,
          force_flip_invariance=False,
          infer_is_positive=False,
          fix_quantile_crossing=False,
      ),
  )
  point, quantiles = model.forecast(128, [raw])
  ref = raw.astype(np.float64)
  expected = ref.mean() + ref.std(ddof=1)
  np.testing.assert_allclose(point, expected, rtol=1e-5)
  np.testing.assert_allclose(quantiles, expected, rtol=1e-5)


def test_masked_sentinels_and_all_masked_inputs(monkeypatch):
  def decode(horizon, inputs, masks):
    assert torch.all(torch.isfinite(inputs))
    torch.testing.assert_close(
        inputs[masks], torch.zeros(int(masks.sum().item()))
    )
    return torch.full((3, 1, 128, 10), -2.0), None, None

  model = _patch_torch_model(
      monkeypatch,
      decode,
      ForecastConfig(
          max_context=32,
          max_horizon=128,
          per_core_batch_size=3,
          normalize_inputs=True,
          use_continuous_quantile_head=False,
          force_flip_invariance=False,
          infer_is_positive=True,
          fix_quantile_crossing=False,
      ),
  )
  inputs = np.zeros((3, 32), dtype=np.float32)
  masks = np.ones((3, 32), dtype=bool)
  # Row 0: positive unmasked tail with negative/NaN masked sentinels.
  inputs[0, :28] = np.nan
  inputs[0, 0] = -999.0
  inputs[0, 28:] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
  masks[0, 28:] = False
  # Row 1: negative unmasked tail (should not be clamped at 0).
  inputs[1, 30:] = np.array([-5.0, -3.0], dtype=np.float32)
  masks[1, 30:] = False
  # Row 2: fully masked row with arbitrary masked values.
  inputs[2, :] = -123.0

  point, _ = model.compiled_decode(1, inputs, masks)
  assert np.all(np.isfinite(point))
  row0_ref = inputs[0, 28:].astype(np.float64)
  expected_row0 = max(0.0, row0_ref.mean() - 2.0 * row0_ref.std(ddof=1))
  row1_ref = inputs[1, 30:].astype(np.float64)
  expected_row1 = row1_ref.mean() - 2.0 * row1_ref.std(ddof=1)
  np.testing.assert_allclose(point[0, 0], expected_row0, atol=1e-5)
  np.testing.assert_allclose(point[1, 0], expected_row1, rtol=1e-5)
  np.testing.assert_allclose(point[2, 0], 0.0, atol=1e-6)


def test_flax_padded_input_normalization(monkeypatch):
  jnp = pytest.importorskip("jax.numpy")
  from timesfm.timesfm_2p5 import timesfm_2p5_flax

  raw_const = np.full(37, 1e6, dtype=np.float32)
  raw_var = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

  def compiled_decode(horizon, inputs, masks):
    in_np = np.asarray(inputs)[0]
    mask_np = np.asarray(masks)[0]
    np.testing.assert_allclose(in_np[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(in_np[1, mask_np[1]], 0.0, atol=1e-6)
    valid = in_np[1, ~mask_np[1]]
    np.testing.assert_allclose(valid.mean(), 0.0, atol=1e-6)
    np.testing.assert_allclose(valid.std(ddof=0), 1.0, atol=1e-6)
    return jnp.full((1, 2, 1, 128, 10), 100.0), jnp.ones((1, 2, 1024, 10)), None

  monkeypatch.setattr(
      timesfm_2p5_flax,
      "TimesFM_2p5_200M_flax_module",
      lambda: SimpleNamespace(
          p=32,
          o=128,
          os=1024,
          num_devices=1,
          config=SimpleNamespace(context_limit=16384),
          compile=lambda **kwargs: None,
          compiled_decode=compiled_decode,
      ),
  )
  model = timesfm_2p5_flax.TimesFM_2p5_200M_flax()
  model.compile(
      ForecastConfig(
          max_context=128,
          max_horizon=128,
          per_core_batch_size=2,
          normalize_inputs=True,
          use_continuous_quantile_head=False,
          force_flip_invariance=False,
          infer_is_positive=False,
          fix_quantile_crossing=False,
      ),
      dryrun=False,
  )
  point, quantiles = model.forecast(128, [raw_const, raw_var])
  ref_var = raw_var.astype(np.float64)
  expected_var = ref_var.mean() + 100.0 * ref_var.std(ddof=0)
  np.testing.assert_allclose(point[0], 1e6 + 100.0, rtol=1e-6)
  np.testing.assert_allclose(quantiles[0], 1e6 + 100.0, rtol=1e-6)
  np.testing.assert_allclose(point[1], expected_var, rtol=1e-5)
  np.testing.assert_allclose(quantiles[1], expected_var, rtol=1e-5)


def test_flax_masked_sentinels_and_all_masked(monkeypatch):
  jnp = pytest.importorskip("jax.numpy")
  from timesfm.timesfm_2p5 import timesfm_2p5_flax

  def compiled_decode(horizon, inputs, masks):
    in_np = np.asarray(inputs)[0]
    mask_np = np.asarray(masks)[0]
    assert np.all(np.isfinite(in_np))
    np.testing.assert_allclose(in_np[mask_np], 0.0, atol=1e-6)
    return jnp.full((1, 2, 1, 128, 10), -2.0), jnp.zeros((1, 2, 1024, 10)), None

  monkeypatch.setattr(
      timesfm_2p5_flax,
      "TimesFM_2p5_200M_flax_module",
      lambda: SimpleNamespace(
          p=32,
          o=128,
          os=1024,
          num_devices=1,
          config=SimpleNamespace(context_limit=16384),
          compile=lambda **kwargs: None,
          compiled_decode=compiled_decode,
      ),
  )
  model = timesfm_2p5_flax.TimesFM_2p5_200M_flax()
  model.compile(
      ForecastConfig(
          max_context=32,
          max_horizon=128,
          per_core_batch_size=2,
          normalize_inputs=True,
          use_continuous_quantile_head=False,
          force_flip_invariance=False,
          infer_is_positive=True,
          fix_quantile_crossing=False,
      ),
      dryrun=False,
  )
  inputs = np.zeros((2, 32), dtype=np.float32)
  masks = np.ones((2, 32), dtype=bool)
  inputs[0, :28] = np.nan
  inputs[0, 0] = -999.0
  inputs[0, 28:] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
  masks[0, 28:] = False
  inputs[1, :] = -123.0

  point, _ = model.compiled_decode(1, inputs, masks)
  assert np.all(np.isfinite(point))
  row0_ref = inputs[0, 28:].astype(np.float64)
  expected_row0 = max(0.0, row0_ref.mean() - 2.0 * row0_ref.std(ddof=0))
  np.testing.assert_allclose(point[0, 0], expected_row0, atol=1e-5)
  np.testing.assert_allclose(point[1, 0], 0.0, atol=1e-6)
