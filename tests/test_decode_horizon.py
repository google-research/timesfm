"""Tests for bounded autoregressive decoding in TimesFM 2.5."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from timesfm import ForecastConfig
from timesfm.timesfm_2p5 import timesfm_2p5_torch


@pytest.mark.parametrize("horizon", [12, 128, 129, 512])
@pytest.mark.parametrize("continuous", [False, True])
def test_decode_only_requested_patches(monkeypatch, horizon, continuous):
  calls = []

  def decode(length, inputs, masks, *, cache_horizon=0):
    steps = (length - 1) // 128
    calls.append((steps, cache_horizon))
    prefill = torch.zeros(1, 2, 128, 10)
    spreads = torch.zeros(1, 1024, 10)
    ar = torch.zeros(1, steps, 128, 10) if steps else None
    return prefill, spreads, ar

  monkeypatch.setattr(
      timesfm_2p5_torch, "TimesFM_2p5_200M_torch_module",
      lambda: SimpleNamespace(
          p=32, o=128, os=1024, q=10, device="cpu", device_count=1,
          config=SimpleNamespace(context_limit=16384), decode=decode,
      ),
  )
  model = timesfm_2p5_torch.TimesFM_2p5_200M_torch(torch_compile=False)
  model.compile(ForecastConfig(
      max_context=64, max_horizon=512, force_flip_invariance=True,
      use_continuous_quantile_head=continuous, return_backcast=True,
  ))
  point, quantiles = model.forecast(horizon, [np.arange(64)])
  assert calls == [((horizon - 1) // 128, 512)] * 2
  assert point.shape == (1, 32 + horizon)
  assert quantiles.shape == (1, 32 + horizon, 10)
