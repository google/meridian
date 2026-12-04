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

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
from meridian import constants as c
from meridian.analysis import multi_model_optimizer
from meridian.analysis import weekly_optimization_grid
import numpy as np
import xarray as xr

_WEEKS = ('2025-01-06', '2025-01-13', '2025-01-20')


def _weekly_grid(
    *,
    media_channels: tuple[str, ...] = (),
    rf_channels: tuple[str, ...] = (),
    multipliers: tuple[float, ...] = (0.5, 1.0, 1.5),
    frequencies: tuple[float, ...] = (np.nan,),
    weeks: tuple[str, ...] = _WEEKS,
    seed: int = 0,
) -> weekly_optimization_grid.WeeklyOptimizationGrid:
  """Returns a weekly grid with random values."""
  rng = np.random.default_rng(seed)
  incremental_outcome = None
  if media_channels:
    incremental_outcome = xr.DataArray(
        rng.uniform(size=(len(media_channels), len(multipliers), len(weeks))),
        coords={
            c.CHANNEL: list(media_channels),
            c.SPEND_MULTIPLIER: list(multipliers),
            c.TIME: list(weeks),
        },
        dims=[c.CHANNEL, c.SPEND_MULTIPLIER, c.TIME],
    )
  rf_incremental_outcome = None
  if rf_channels:
    rf_incremental_outcome = xr.DataArray(
        rng.uniform(size=(len(rf_channels), len(frequencies), len(weeks))),
        coords={
            c.CHANNEL: list(rf_channels),
            c.FREQUENCY: list(frequencies),
            c.TIME: list(weeks),
        },
        dims=[c.CHANNEL, c.FREQUENCY, c.TIME],
    )
  channels = list(media_channels + rf_channels)
  return weekly_optimization_grid.WeeklyOptimizationGrid(
      incremental_outcome=incremental_outcome,
      rf_incremental_outcome=rf_incremental_outcome,
      nonoptimized_spend=xr.DataArray(
          rng.uniform(1.0, 2.0, size=(len(channels), len(weeks))),
          coords={c.CHANNEL: channels, c.TIME: list(weeks)},
          dims=[c.CHANNEL, c.TIME],
      ),
      use_kpi=False,
      use_posterior=True,
      multiplier_step=0.5,
      max_budget_percent_decrease=0.3,
      max_budget_percent_increase=0.3,
      max_constraint_variation=0.3,
      use_optimal_frequency=False,
  )


def _settings(
    grid: weekly_optimization_grid.WeeklyOptimizationGrid,
) -> tuple[bool | float | None, ...]:
  """Returns the settings of a weekly grid, without its arrays."""
  return (
      grid.use_kpi,
      grid.use_posterior,
      grid.multiplier_step,
      grid.max_budget_percent_decrease,
      grid.max_budget_percent_increase,
      grid.max_constraint_variation,
      grid.use_optimal_frequency,
      grid.max_frequency,
  )


def _media_outcome(
    grid: weekly_optimization_grid.WeeklyOptimizationGrid,
) -> xr.DataArray:
  """Returns the incremental outcome of a grid with media channels."""
  assert grid.incremental_outcome is not None
  return grid.incremental_outcome


def _rf_outcome(
    grid: weekly_optimization_grid.WeeklyOptimizationGrid,
) -> xr.DataArray:
  """Returns the RF incremental outcome of a grid with RF channels."""
  assert grid.rf_incremental_outcome is not None
  return grid.rf_incremental_outcome


def _sum_by_channel(
    arrays: list[xr.DataArray], channels: list[str]
) -> xr.DataArray:
  """Sums arrays with xarray alignment, with zeros for missing channels."""
  first, *others = [
      array.reindex({c.CHANNEL: channels}, fill_value=0.0) for array in arrays
  ]
  for array in others:
    first = first + array
  return first


class CombineWeeklyGridsTest(parameterized.TestCase):

  def test_combine_one_grid(self):
    grid = _weekly_grid(media_channels=('tv', 'search'), rf_channels=('yt',))

    parent = multi_model_optimizer.combine_weekly_grids({'France': grid})

    xr.testing.assert_allclose(_media_outcome(parent), _media_outcome(grid))
    xr.testing.assert_allclose(_rf_outcome(parent), _rf_outcome(grid))
    xr.testing.assert_allclose(
        parent.nonoptimized_spend, grid.nonoptimized_spend
    )
    self.assertEqual(_settings(parent), _settings(grid))

  def test_combine_sums_grids_by_channel(self):
    france = _weekly_grid(
        media_channels=('tv', 'search'), rf_channels=('yt',), seed=1
    )
    germany = _weekly_grid(
        media_channels=('search', 'radio'),
        rf_channels=('yt', 'podcast'),
        seed=2,
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )

    self.assertEqual(parent.media_channels, ['tv', 'search', 'radio'])
    self.assertEqual(parent.rf_channels, ['yt', 'podcast'])
    xr.testing.assert_allclose(
        _media_outcome(parent),
        _sum_by_channel(
            [_media_outcome(france), _media_outcome(germany)],
            ['tv', 'search', 'radio'],
        ),
    )
    xr.testing.assert_allclose(
        _rf_outcome(parent),
        _sum_by_channel(
            [_rf_outcome(france), _rf_outcome(germany)], ['yt', 'podcast']
        ),
    )
    xr.testing.assert_allclose(
        parent.nonoptimized_spend,
        _sum_by_channel(
            [france.nonoptimized_spend, germany.nonoptimized_spend],
            ['tv', 'search', 'radio', 'yt', 'podcast'],
        ),
    )

  def test_combine_grid_with_its_copy_doubles_it(self):
    grid = _weekly_grid(media_channels=('tv', 'search'), rf_channels=('yt',))

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': grid, 'France copy': grid}
    )

    xr.testing.assert_allclose(_media_outcome(parent), 2 * _media_outcome(grid))
    xr.testing.assert_allclose(_rf_outcome(parent), 2 * _rf_outcome(grid))
    xr.testing.assert_allclose(
        parent.nonoptimized_spend, 2 * grid.nonoptimized_spend
    )

  def test_combine_media_only_and_rf_only_grids(self):
    france = _weekly_grid(media_channels=('tv',), seed=1)
    germany = _weekly_grid(rf_channels=('yt',), seed=2)

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )

    xr.testing.assert_allclose(_media_outcome(parent), _media_outcome(france))
    xr.testing.assert_allclose(_rf_outcome(parent), _rf_outcome(germany))
    self.assertEqual(parent.channels, ['tv', 'yt'])

  def test_combine_takes_smallest_bounds(self):
    france = dataclasses.replace(
        _weekly_grid(media_channels=('tv',)),
        max_budget_percent_decrease=0.3,
        max_budget_percent_increase=0.5,
        max_constraint_variation=0.2,
    )
    germany = dataclasses.replace(
        _weekly_grid(media_channels=('tv',)),
        max_budget_percent_decrease=0.5,
        max_budget_percent_increase=0.4,
        max_constraint_variation=0.3,
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )

    self.assertEqual(parent.max_budget_percent_decrease, 0.3)
    self.assertEqual(parent.max_budget_percent_increase, 0.4)
    self.assertEqual(parent.max_constraint_variation, 0.2)

  @parameterized.named_parameters(
      ('same', 10.0, 10.0, 10.0),
      ('different', 10.0, 12.0, None),
  )
  def test_combine_max_frequency(
      self,
      max_frequency: float,
      other_max_frequency: float,
      expected: float | None,
  ):
    grid = dataclasses.replace(
        _weekly_grid(rf_channels=('yt',), frequencies=(1.0, 1.1)),
        use_optimal_frequency=True,
    )

    parent = multi_model_optimizer.combine_weekly_grids({
        'France': dataclasses.replace(grid, max_frequency=max_frequency),
        'Germany': dataclasses.replace(grid, max_frequency=other_max_frequency),
    })

    self.assertEqual(parent.max_frequency, expected)

  def test_combine_without_grids_raises(self):
    with self.assertRaisesRegex(
        ValueError, '`weekly_grids` must have at least one model'
    ):
      multi_model_optimizer.combine_weekly_grids({})


if __name__ == '__main__':
  absltest.main()
