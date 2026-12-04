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

"""Combines fitted Meridian models for budget optimization.

Many advertisers fit one model per country, brand or product. This module
combines such models into one parent for budget optimization. The parent's
weekly optimization grid is the sum of the models' weekly optimization grids by
channel.
"""

from collections.abc import Iterable, Mapping, Sequence
import itertools
from typing import TypeAlias

from meridian import constants as c
from meridian.analysis import weekly_optimization_grid
import numpy as np
import xarray as xr

__all__ = [
    'combine_weekly_grids',
]

_WeeklyGrid: TypeAlias = weekly_optimization_grid.WeeklyOptimizationGrid


def combine_weekly_grids(
    weekly_grids: Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid],
) -> weekly_optimization_grid.WeeklyOptimizationGrid:
  """Sums the weekly optimization grids of models into the parent's grid.

  The parent's grid holds, for each channel of any model:

  * `incremental_outcome`: the models' incremental outcome summed at each spend
    multiplier and week.
  * `rf_incremental_outcome`: the models' reach and frequency incremental
    outcome summed at each frequency and week.
  * `nonoptimized_spend`: the models' spend summed in each week.

  Channels are matched by name. A model without a channel contributes zero to
  it. The parent's channels are the models' channels in the order they first
  appear, with impression-based channels before reach and frequency channels.

  A spend multiplier scales every model's spend on a channel by the same
  factor, so each model keeps its historical share of the parent's spend on
  the channel. The parent's incremental outcome at a spend multiplier is
  therefore the sum of the models' incremental outcomes at that multiplier.

  The parent's `max_budget_percent_decrease`, `max_budget_percent_increase` and
  `max_constraint_variation` are the smallest across the grids.

  The grids have no geos, so this function can't check that the models' spend
  doesn't overlap. Combine only grids of models that measure the same outcome
  and don't share spend.

  Args:
    weekly_grids: The weekly optimization grid of each model, by model name. The
      grids must have the same weeks, spend multipliers, `use_kpi`,
      `use_posterior`, `use_optimal_frequency` and reach and frequency candidate
      frequencies.

  Returns:
    The parent's `WeeklyOptimizationGrid`, with the same schema as a model's
    grid.

  Raises:
    ValueError: If `weekly_grids` is empty.
  """
  grids = dict(weekly_grids)
  if not grids:
    raise ValueError('`weekly_grids` must have at least one model.')
  media_channels = _distinct(grid.media_channels for grid in grids.values())
  rf_channels = _distinct(grid.rf_channels for grid in grids.values())
  first_grid = next(iter(grids.values()))
  weeks = first_grid.time

  media_outcomes = {}
  rf_outcomes = {}
  for name, grid in grids.items():
    if grid.incremental_outcome is not None:
      media_outcomes[name] = grid.incremental_outcome
    if grid.rf_incremental_outcome is not None:
      rf_outcomes[name] = grid.rf_incremental_outcome

  incremental_outcome = None
  if media_outcomes:
    incremental_outcome = _sum_by_channel(
        [
            outcome.transpose(c.CHANNEL, c.SPEND_MULTIPLIER, c.TIME).sel(
                {c.TIME: weeks}
            )
            for outcome in media_outcomes.values()
        ],
        media_channels,
    )

  rf_incremental_outcome = None
  if rf_outcomes:
    rf_incremental_outcome = _sum_by_channel(
        [
            outcome.transpose(c.CHANNEL, c.FREQUENCY, c.TIME).sel(
                {c.TIME: weeks}
            )
            for outcome in rf_outcomes.values()
        ],
        rf_channels,
    )

  nonoptimized_spend = _sum_by_channel(
      [
          grid.nonoptimized_spend.sel({c.CHANNEL: grid.channels})
          .transpose(c.CHANNEL, c.TIME)
          .sel({c.TIME: weeks})
          for grid in grids.values()
      ],
      media_channels + rf_channels,
  )

  # The grids with impression-based channels have the same spend multipliers.
  multiplier_step = next(
      (grids[name].multiplier_step for name in media_outcomes),
      first_grid.multiplier_step,
  )
  max_frequencies = {grid.max_frequency for grid in grids.values()}
  max_frequency = max_frequencies.pop() if len(max_frequencies) == 1 else None
  return weekly_optimization_grid.WeeklyOptimizationGrid(
      incremental_outcome=incremental_outcome,
      rf_incremental_outcome=rf_incremental_outcome,
      nonoptimized_spend=nonoptimized_spend,
      use_kpi=first_grid.use_kpi,
      use_posterior=first_grid.use_posterior,
      multiplier_step=multiplier_step,
      max_budget_percent_decrease=min(
          grid.max_budget_percent_decrease for grid in grids.values()
      ),
      max_budget_percent_increase=min(
          grid.max_budget_percent_increase for grid in grids.values()
      ),
      max_constraint_variation=min(
          grid.max_constraint_variation for grid in grids.values()
      ),
      use_optimal_frequency=first_grid.use_optimal_frequency,
      max_frequency=max_frequency,
  )


def _distinct(channel_lists: Iterable[Sequence[str]]) -> list[str]:
  """Returns the distinct channels of the lists, in the order they appear."""
  return list(dict.fromkeys(itertools.chain.from_iterable(channel_lists)))


def _sum_by_channel(
    arrays: Sequence[xr.DataArray], channels: Sequence[str]
) -> xr.DataArray:
  """Sums arrays by channel.

  Args:
    arrays: Arrays with a leading `channel` dimension and the same other
      dimensions and coordinates.
    channels: The channels of the sum, which include the channels of every
      array. An array without a channel contributes zero to it.

  Returns:
    The sum, with `channels` as its `channel` coordinate.
  """
  first = arrays[0]
  rows = {channel: i for i, channel in enumerate(channels)}
  total = np.zeros((len(channels), *first.shape[1:]))
  for array in arrays:
    indices = [rows[channel] for channel in array[c.CHANNEL].values]
    total[indices] += np.asarray(array.values, dtype=np.float64)
  return xr.DataArray(
      total,
      coords={c.CHANNEL: list(channels)}
      | {dim: first[dim].values for dim in first.dims[1:]},
      dims=first.dims,
  )
