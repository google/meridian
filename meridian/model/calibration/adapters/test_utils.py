# Copyright 2026 The Meridian Authors.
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

"""Shared test helpers for Meridian GeoX calibration tests."""

from __future__ import annotations

import enum
import sys
import types
from typing import Any, TYPE_CHECKING
from unittest import mock


class DummyTimeGranularity(enum.Enum):
  DAILY = 1
  WEEKLY = 2


DUMMY_GRANULARITY_SPECS = types.MappingProxyType({
    DummyTimeGranularity.DAILY: types.SimpleNamespace(interval_days=1),
    DummyTimeGranularity.WEEKLY: types.SimpleNamespace(interval_days=7),
})

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top
  # pylint: disable=g-bad-import-order
  from meridian_geox import api as geox_api
  # pylint: enable=g-import-not-at-top
  # pylint: enable=g-bad-import-order

  HAS_GEOX = True
else:  # pylint: disable=unreachable
  try:
    # pylint: disable=g-import-not-at-top
    # pylint: disable=g-bad-import-order
    from meridian_geox import api as geox_api
    # pylint: enable=g-import-not-at-top
    # pylint: enable=g-bad-import-order

    HAS_GEOX = True
  except ImportError:

    class DummyContainer:

      def __init__(self, **kwargs):
        for k, v in kwargs.items():
          setattr(self, k, v)

    class _DummyAnalysisConfig(DummyContainer):
      design = None

    class _DummyDesign(DummyContainer):
      design_config = None

    class _DummyDesignConfig(DummyContainer):
      time_granularity = None

    # pylint: disable=invalid-name
    class GeoxApiModuleSpec:
      """Mock spec for the `meridian_geox.api` module."""

      Estimate = DummyContainer
      DescriptiveMetrics = DummyContainer
      AnalysisMetrics = DummyContainer
      AnalysisConfig = _DummyAnalysisConfig
      AnalysisResult = DummyContainer
      DesignConfig = _DummyDesignConfig
      Design = _DummyDesign
      TimeGranularity = DummyTimeGranularity
      GRANULARITY_SPECS = DUMMY_GRANULARITY_SPECS

    # pylint: enable=invalid-name

    mock_api = mock.create_autospec(
        GeoxApiModuleSpec, instance=True, spec_set=True
    )
    mock_api.Estimate = DummyContainer
    mock_api.DescriptiveMetrics = DummyContainer
    mock_api.AnalysisMetrics = DummyContainer
    mock_api.AnalysisConfig = _DummyAnalysisConfig
    mock_api.AnalysisResult = DummyContainer
    mock_api.DesignConfig = _DummyDesignConfig
    mock_api.Design = _DummyDesign
    mock_api.TimeGranularity = DummyTimeGranularity
    mock_api.GRANULARITY_SPECS = DUMMY_GRANULARITY_SPECS

    mock_parent = mock.MagicMock()
    mock_parent.api = mock_api

    sys.modules["meridian_geox"] = mock_parent
    sys.modules["meridian_geox.api"] = mock_api
    geox_api = mock_api
    HAS_GEOX = True


def get_time_granularity(granularity_name: str) -> Any:
  """Returns the GeoX TimeGranularity enum value for `granularity_name`."""
  if hasattr(geox_api, "GRANULARITY_SPECS"):
    return getattr(geox_api.TimeGranularity, granularity_name)
  return getattr(DummyTimeGranularity, granularity_name)


def create_design_config(time_granularity: object) -> Any:
  """Creates a mock or fallback GeoX DesignConfig with `time_granularity`."""
  if hasattr(geox_api.DesignConfig, "time_granularity"):
    design_config = mock.create_autospec(
        geox_api.DesignConfig, instance=True, spec_set=True
    )
    design_config.time_granularity = time_granularity
    return design_config
  return types.SimpleNamespace(time_granularity=time_granularity)
