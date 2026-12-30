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

"""Tests that importing the Flax TimesFM 2.5 wrapper does not eagerly allocate weights.

``TimesFM_2p5_200M_flax`` is imported eagerly by ``timesfm.__init__`` whenever the
optional ``timesfm[flax]`` dependencies are installed. Initializing a 200M-parameter
``TimesFM_2p5_200M_flax_module`` at class definition time would allocate ~925 MB of
JAX arrays on every ``import timesfm`` and leak that class-level model even after
``TimesFM_2p5_200M_flax.__init__`` creates an instance-level ``self.model``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip("jax", reason="requires the [flax] extra")
pytest.importorskip("flax", reason="requires the [flax] extra")
pytest.importorskip("einshape", reason="requires the [flax] extra")
pytest.importorskip("orbax.checkpoint", reason="requires the [flax] extra")

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _run_python(snippet: str) -> subprocess.CompletedProcess[str]:
  """Runs ``snippet`` in a fresh Python process with ``src/`` on ``PYTHONPATH``."""
  env = dict(os.environ)
  env["PYTHONPATH"] = os.pathsep.join(
    part for part in (str(_SRC_DIR), env.get("PYTHONPATH")) if part
  )
  return subprocess.run(
    [sys.executable, "-c", textwrap.dedent(snippet)],
    capture_output=True,
    text=True,
    env=env,
    check=False,
  )


def test_class_does_not_define_eager_model_attribute():
  from timesfm.timesfm_2p5 import timesfm_2p5_flax

  cls = timesfm_2p5_flax.TimesFM_2p5_200M_flax
  assert "model" not in cls.__dict__
  assert "model" in cls.__annotations__


def test_import_timesfm_does_not_allocate_flax_model_weights():
  result = _run_python(
    """
    import jax
    import timesfm

    cls = timesfm.TimesFM_2p5_200M_flax
    assert "model" not in cls.__dict__, "class attribute 'model' should not be eagerly instantiated"
    live_bytes = sum(arr.nbytes for arr in jax.live_arrays())
    assert live_bytes < 1024 * 1024, f"expected < 1 MB on import, got {live_bytes} bytes"
    """
  )
  assert result.returncode == 0, result.stderr


def test_init_creates_instance_model_without_setting_class_attribute():
  from timesfm.timesfm_2p5 import timesfm_2p5_flax

  sentinel_model = object()
  with mock.patch.object(
    timesfm_2p5_flax,
    "TimesFM_2p5_200M_flax_module",
    return_value=sentinel_model,
  ) as mock_module:
    wrapper = timesfm_2p5_flax.TimesFM_2p5_200M_flax(custom_kwarg="value")

  mock_module.assert_called_once_with()
  assert wrapper.model is sentinel_model
  assert "model" not in timesfm_2p5_flax.TimesFM_2p5_200M_flax.__dict__


def test_from_pretrained_local_dir_creates_single_model_instance(tmp_path):
  from timesfm.timesfm_2p5 import timesfm_2p5_flax

  sentinel_model = object()
  with (
    mock.patch.object(
      timesfm_2p5_flax,
      "TimesFM_2p5_200M_flax_module",
      return_value=sentinel_model,
    ) as mock_module,
    mock.patch.object(
      timesfm_2p5_flax.TimesFM_2p5_200M_flax,
      "load_checkpoint",
    ) as mock_load,
  ):
    wrapper = timesfm_2p5_flax.TimesFM_2p5_200M_flax.from_pretrained(str(tmp_path))

  mock_module.assert_called_once_with()
  mock_load.assert_called_once_with(str(tmp_path))
  assert wrapper.model is sentinel_model
  assert "model" not in timesfm_2p5_flax.TimesFM_2p5_200M_flax.__dict__
