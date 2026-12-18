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

"""TimesFM3 API.

The PyTorch backend lives in ``timesfm3.torch``, the MLX (Apple Silicon) backend in
``timesfm3.mlx``, and the managed BigQuery ``AI.FORECAST`` backend in ``timesfm3.bigquery``. For
backward compatibility the PyTorch API is also re-exported at the top level
(``from timesfm3 import TimesFM3Forecaster``); these names are resolved lazily so that importing
``timesfm3`` — or ``timesfm3.mlx`` / ``timesfm3.bigquery`` — does not require PyTorch to be
installed.
"""

_TORCH_EXPORTS = frozenset(
  {
    "ForecastDiagnostics",
    "ForecastOutput",
    "ModelConfig",
    "ResidualBlockConfig",
    "StackedTransformersConfig",
    "TimesFM3Evaluator",
    "TimesFM3Forecaster",
    "TimesFM3Torch",
    "TransformerConfig",
    "forecast_confidence_diagnostics",
    "_ModelConfig",
  }
)

__all__ = [
  "ForecastOutput",
  "ModelConfig",
  "ResidualBlockConfig",
  "StackedTransformersConfig",
  "TimesFM3Evaluator",
  "TimesFM3Forecaster",
  "TimesFM3Torch",
  "TransformerConfig",
  "_ModelConfig",
]


_TORCH_INSTALL_HINT = 'pip install "timesfm[torch]"'


def __getattr__(name):  # PEP 562: lazily re-export the torch backend at the top level
  if name in _TORCH_EXPORTS:
    try:
      from . import torch as _torch_backend
    except ImportError as exc:
      # The torch backend is optional, so a missing PyTorch is a missing
      # attribute rather than an error to raise out of the probe: `hasattr`
      # and `getattr(name, default)` are how callers check for a backend
      # before choosing a fallback, and they must not crash at the check.
      # The install hint stays in the message so the failure still explains
      # itself when it is read.
      raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}: the optional torch"
        f" backend could not be imported ({exc!r}). Install the optional"
        f" backend with: {_TORCH_INSTALL_HINT}",
        name=name,
      ) from exc
    return getattr(_torch_backend, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
