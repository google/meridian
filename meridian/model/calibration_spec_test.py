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

import datetime

from absl.testing import absltest
from absl.testing import parameterized
from meridian.data import time_coordinates
from meridian.model import calibration_spec
import numpy as np

_DATES = [datetime.date(2024, 1, d) for d in (1, 8, 15, 22)]
_CHANNELS = ["tv", "search", "social"]


def _range(start=None, end=None) -> time_coordinates.DateRange:
  return time_coordinates.DateRange(start, end)


class ChannelCalibrationSpecTest(absltest.TestCase):

  def test_converts_sequences_to_tuples(self):
    entry = calibration_spec.ChannelCalibrationSpec(
        channels=["tv"], date_ranges=[_range()]
    )
    self.assertEqual(entry.channels, ("tv",))
    self.assertEqual(entry.date_ranges, (_range(),))

  def test_rejects_single_string_channels(self):
    with self.assertRaisesRegex(ValueError, "not a single string"):
      calibration_spec.ChannelCalibrationSpec(
          channels="tv", date_ranges=[_range()]
      )

  def test_rejects_empty_channels(self):
    with self.assertRaisesRegex(ValueError, "`channels` cannot be empty"):
      calibration_spec.ChannelCalibrationSpec(
          channels=[], date_ranges=[_range()]
      )

  def test_rejects_empty_date_ranges(self):
    with self.assertRaisesRegex(ValueError, "`date_ranges` cannot be empty"):
      calibration_spec.ChannelCalibrationSpec(channels=["tv"], date_ranges=[])


class CalibrationSpecTest(absltest.TestCase):

  def test_rejects_empty_spec(self):
    with self.assertRaisesRegex(ValueError, "`spec` cannot be empty"):
      calibration_spec.CalibrationSpec([])

  def test_rejects_mixed_scopes(self):
    with self.assertRaisesRegex(ValueError, "cannot be mixed"):
      calibration_spec.CalibrationSpec([  # pyrefly: ignore[bad-argument-type]
          _range(),
          calibration_spec.ChannelCalibrationSpec(
              channels=["tv"], date_ranges=[_range()]
          ),
      ])


class CompileCalibrationSpecTest(parameterized.TestCase):

  def _compile(self, spec: calibration_spec.CalibrationSpec) -> np.ndarray:
    return calibration_spec.compile_calibration_spec(
        spec,
        _DATES,
        _CHANNELS,
        spec_name="roi_calibration",
        dim_name="media_channels",
    )

  def test_global_ranges_apply_to_every_channel(self):
    compiled = self._compile(
        calibration_spec.CalibrationSpec([
            _range("2024-01-01", "2024-01-01"),
            _range("2024-01-15", None),
        ])
    )
    np.testing.assert_array_equal(
        compiled, np.tile([[True], [False], [True], [True]], (1, 3))
    )

  def test_per_channel_ranges_leave_unmentioned_channels_unrestricted(self):
    compiled = self._compile(
        calibration_spec.CalibrationSpec([
            calibration_spec.ChannelCalibrationSpec(
                channels=["tv"], date_ranges=[_range(None, "2024-01-08")]
            ),
            calibration_spec.ChannelCalibrationSpec(
                channels=["search"], date_ranges=[_range("2024-01-22", None)]
            ),
        ])
    )
    np.testing.assert_array_equal(
        compiled,
        [
            [True, False, True],
            [True, False, True],
            [False, False, True],
            [False, True, True],
        ],
    )

  def test_rejects_unknown_channel(self):
    with self.assertRaisesRegex(
        ValueError, r"`roi_calibration` refers to media_channels.*\['radio'\]"
    ):
      self._compile(
          calibration_spec.CalibrationSpec([
              calibration_spec.ChannelCalibrationSpec(
                  channels=["radio"], date_ranges=[_range()]
              )
          ])
      )

  def test_rejects_bound_between_time_coordinates(self):
    with self.assertRaisesRegex(
        ValueError, "nearest time coordinates are 2024-01-01 and 2024-01-08"
    ):
      self._compile(
          calibration_spec.CalibrationSpec([_range("2024-01-05", None)])
      )


if __name__ == "__main__":
  absltest.main()
