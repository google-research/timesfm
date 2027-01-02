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

"""Normalization layers for TimesFM."""

import torch
from torch import nn


class RMSNorm(nn.Module):
  """RMS normalization.

  The scale is initialized to zeros on purpose: a freshly constructed layer
  outputs zeros, so at init the residual connection carries the signal.
  Loading a checkpoint overwrites the scale. See
  `test_zero_scale_produces_zeros` in tests/test_torch_layers.py.
  """

  def __init__(
      self,
      num_features: int,
      *,
      epsilon: float = 1e-6,
  ):
    super().__init__()
    self.scale = nn.Parameter(torch.zeros(num_features))
    self.num_features = num_features
    self.epsilon = epsilon

  def forward(
    self,
    inputs: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
  ) -> torch.Tensor:
    var = torch.mean(inputs.square(), dim=-1, keepdim=True)
    eff_scale = self.scale if scale is None else self.scale * scale
    normed_inputs = inputs * torch.rsqrt(var + self.epsilon)
    if (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and normed_inputs.dtype == eff_scale.dtype
    ):
      normed_inputs.mul_(eff_scale)
      return normed_inputs
    return normed_inputs * eff_scale
