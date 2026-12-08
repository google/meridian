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

"""Declarative calibration periods and their compilation against input data.

`ChannelCalibrationSpec` and `CalibrationSpec` are re-exported by
`meridian.model.spec`, where they are part of the public API (as is `DateRange`,
defined in `meridian.data.time_coordinates`). They live in this module, which
depends only on `meridian.data`, so that both `meridian.model.context` and
`meridian.model.calibration` can compile calibration periods without importing
`meridian.model.spec`, which itself imports `meridian.model.calibration`.
"""

from collections.abc import Sequence
import dataclasses
import datetime
from typing import cast

from meridian.data import time_coordinates
from meridian.data import validator
import numpy as np

__all__ = [
    "CalibrationSpec",
    "ChannelCalibrationSpec",
]


@dataclasses.dataclass(frozen=True)
class ChannelCalibrationSpec:
  """Calibration specification for specific media channels.

  Attributes:
    channels: Sequence of channel names to calibrate.
    date_ranges: Sequence of `DateRange`s during which calibration applies.
  """

  channels: Sequence[str]
  date_ranges: Sequence[time_coordinates.DateRange]

  def __post_init__(self) -> None:
    if isinstance(self.channels, str):
      raise ValueError(
          "`channels` must be a sequence of strings, not a single string."
      )
    if not self.channels:
      raise ValueError("`channels` cannot be empty.")
    if not self.date_ranges:
      raise ValueError("`date_ranges` cannot be empty.")
    object.__setattr__(self, "channels", tuple(self.channels))
    object.__setattr__(self, "date_ranges", tuple(self.date_ranges))


@dataclasses.dataclass(frozen=True)
class CalibrationSpec:
  """Specifies ROI calibration periods for media channels.

  Can be either:
  - A sequence of `DateRange` objects applying globally to all channels.
  - A sequence of `ChannelCalibrationSpec` objects specifying date ranges per
    channel.

  The two forms are mutually exclusive: a single `CalibrationSpec` cannot mix
  global and per-channel entries, because the scope of the resulting
  calibration would be ambiguous.

  Attributes:
    spec: A sequence of `DateRange` (global) or `ChannelCalibrationSpec`
      (per-channel).
  """

  spec: Sequence[time_coordinates.DateRange] | Sequence[ChannelCalibrationSpec]

  def __post_init__(self) -> None:
    if not self.spec:
      raise ValueError("`spec` cannot be empty.")
    spec = tuple(self.spec)
    if not (
        all(isinstance(s, time_coordinates.DateRange) for s in spec)
        or all(isinstance(s, ChannelCalibrationSpec) for s in spec)
    ):
      raise ValueError(
          "`spec` must be either a sequence of `DateRange` (applying globally"
          " to all channels) or a sequence of `ChannelCalibrationSpec`"
          " (per-channel); the two cannot be mixed."
      )
    object.__setattr__(self, "spec", spec)


def compile_calibration_spec(
    calibration: CalibrationSpec,
    dates: Sequence[datetime.date],
    channels: Sequence[str],
    *,
    spec_name: str,
    dim_name: str,
) -> np.ndarray:
  """Compiles a `CalibrationSpec` into a boolean calibration period array.

  Used by `meridian.model.context` and `meridian.model.calibration`; not part
  of the public API (it is omitted from `__all__`).

  Args:
    calibration: The declarative calibration specification.
    dates: The media time coordinates to compile against, in order.
    channels: The channel coordinates to compile against, in order.
    spec_name: The `ModelSpec` attribute being compiled, used in error messages.
    dim_name: The channel dimension being resolved against, used in error
      messages.

  Returns:
    A boolean array of shape `(len(dates), len(channels))`.

  Raises:
    ValueError: If a channel name is absent from `channels`, or a date range
      bound is not one of `dates`.
  """
  entries = calibration.spec
  n_channels = len(channels)

  # `CalibrationSpec.__post_init__` guarantees the sequence is homogeneous and
  # non-empty, so the first element determines the scope of the whole spec.
  # The type checker cannot carry that guarantee across the sequence, hence the
  # casts.
  if isinstance(entries[0], time_coordinates.DateRange):
    global_mask = time_coordinates.compile_date_range_mask(
        cast(Sequence[time_coordinates.DateRange], entries),
        dates,
        spec_name=spec_name,
    )
    return np.tile(global_mask[:, np.newaxis], (1, n_channels))

  # Per-channel scope. A channel that no entry mentions is left *unrestricted*
  # (all `True`), matching the documented meaning of an unset
  # `roi_calibration_period`: "If `None`, all times are used." Defaulting an
  # unmentioned channel to all `False` would instead zero out its aggregated
  # spend, making the denominator of its ROI prior zero.
  compiled = np.zeros((len(dates), n_channels), dtype=bool)
  is_mentioned = np.zeros(n_channels, dtype=bool)
  for entry in cast(Sequence[ChannelCalibrationSpec], entries):
    mask = time_coordinates.compile_date_range_mask(
        entry.date_ranges, dates, spec_name=spec_name
    )
    for index in validator.resolve_name_indices(
        entry.channels, channels, spec_name=spec_name, dim_name=dim_name
    ):
      compiled[:, index] |= mask
      is_mentioned[index] = True
  compiled[:, ~is_mentioned] = True
  return compiled
