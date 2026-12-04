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
channel, at the spend multipliers that all models cover.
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

# Absolute tolerance for comparing the spend multipliers and frequencies of
# different grids. It absorbs floating point error, for example from storing
# the grids.
_GRID_COORDINATE_ATOL = 1e-9


def combine_weekly_grids(
    weekly_grids: Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid],
) -> weekly_optimization_grid.WeeklyOptimizationGrid:
  """Sums the weekly optimization grids of models into the parent's grid.

  The grids are first sliced to the spend multipliers that all grids cover,
  from the largest minimum multiplier to the smallest maximum multiplier, so a
  grid with narrow bounds narrows the parent's grid. The parent's grid then
  holds, for each channel of any model:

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
      grids must have the same weeks, `use_kpi`, `use_posterior`,
      `use_optimal_frequency` and reach and frequency candidate frequencies.
      Their spend multipliers must overlap and be the same where they overlap.

  Returns:
    The parent's `WeeklyOptimizationGrid`, with the same schema as a model's
    grid.

  Raises:
    TypeError: If a grid isn't a `WeeklyOptimizationGrid`.
    ValueError: If `weekly_grids` is empty, if the grids differ as described
      above, or if a channel is a reach and frequency channel in one grid and
      an impression-based channel in another.
  """
  grids = dict(weekly_grids)
  if not grids:
    raise ValueError('`weekly_grids` must have at least one model.')
  _check_grid_types(grids)
  _check_grid_settings(grids)
  _check_grid_weeks(grids)
  media_channels, rf_channels = _parent_channels(grids)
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
    multipliers = _shared_multipliers(media_outcomes)
    incremental_outcome = _sum_by_channel(
        [
            _select_multipliers(outcome, multipliers)
            .transpose(c.CHANNEL, c.SPEND_MULTIPLIER, c.TIME)
            .sel({c.TIME: weeks})
            for outcome in media_outcomes.values()
        ],
        media_channels,
    )

  rf_incremental_outcome = None
  if rf_outcomes:
    frequencies = _shared_frequencies(rf_outcomes)
    rf_incremental_outcome = _sum_by_channel(
        [
            outcome.transpose(c.CHANNEL, c.FREQUENCY, c.TIME)
            .sel({c.TIME: weeks})
            .assign_coords({c.FREQUENCY: frequencies})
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


def _describe_weeks(weeks: Sequence[str]) -> str:
  """Describes a sequence of weeks for error messages."""
  if not weeks:
    return 'no weeks'
  return f'{len(weeks)} weeks from {weeks[0]} to {weeks[-1]}'


def _check_grid_types(grids: Mapping[str, _WeeklyGrid]) -> None:
  """Checks that the grids are `WeeklyOptimizationGrid`s."""
  for name, grid in grids.items():
    if not isinstance(grid, weekly_optimization_grid.WeeklyOptimizationGrid):
      raise TypeError(
          f'The weekly grid of model {name!r} must be a'
          f' `WeeklyOptimizationGrid`, but it is a {type(grid).__name__}.'
      )


def _check_grid_settings(grids: Mapping[str, _WeeklyGrid]) -> None:
  """Checks that the grids have the same outcome and frequency settings."""
  (first_name, first), *others = grids.items()
  for name, grid in others:
    settings = {
        c.USE_KPI: (grid.use_kpi, first.use_kpi),
        c.USE_POSTERIOR: (grid.use_posterior, first.use_posterior),
        'use_optimal_frequency': (
            grid.use_optimal_frequency,
            first.use_optimal_frequency,
        ),
    }
    for setting, (value, first_value) in settings.items():
      if value != first_value:
        raise ValueError(
            f'The weekly grids must have the same `{setting}`, but it is'
            f' {value} for model {name!r} and {first_value} for model'
            f' {first_name!r}.'
        )


def _check_grid_weeks(grids: Mapping[str, _WeeklyGrid]) -> None:
  """Checks that the grids have the same weeks."""
  (first_name, first), *others = grids.items()
  for name, grid in others:
    if grid.time != first.time:
      raise ValueError(
          f'The weekly grids must have the same weeks, but model {name!r} has'
          f' {_describe_weeks(grid.time)} and model {first_name!r} has'
          f' {_describe_weeks(first.time)}.'
      )


def _parent_channels(
    grids: Mapping[str, _WeeklyGrid],
) -> tuple[list[str], list[str]]:
  """Returns the parent's impression-based and reach and frequency channels.

  Args:
    grids: The weekly grid of each model, by model name.

  Returns:
    The impression-based channels and the reach and frequency channels of all
    grids, each in the order they first appear.

  Raises:
    ValueError: If a channel is a reach and frequency channel in one grid and
      an impression-based channel in another.
  """
  media_channels = _distinct(grid.media_channels for grid in grids.values())
  rf_channels = _distinct(grid.rf_channels for grid in grids.values())
  for channel in media_channels:
    if channel in rf_channels:
      rf_model = next(
          name for name, grid in grids.items() if channel in grid.rf_channels
      )
      media_model = next(
          name for name, grid in grids.items() if channel in grid.media_channels
      )
      raise ValueError(
          f'Channel {channel!r} is a reach and frequency channel in model'
          f' {rf_model!r} but an impression-based channel in model'
          f' {media_model!r}. A channel must be a reach and frequency channel'
          ' in all models that have it, or in none.'
      )
  return media_channels, rf_channels


def _distinct(channel_lists: Iterable[Sequence[str]]) -> list[str]:
  """Returns the distinct channels of the lists, in the order they appear."""
  return list(dict.fromkeys(itertools.chain.from_iterable(channel_lists)))


def _shared_multipliers(
    media_outcomes: Mapping[str, xr.DataArray],
) -> np.ndarray:
  """Returns the spend multipliers that all grids cover.

  Args:
    media_outcomes: The incremental outcome of the impression-based channels of
      each grid that has them, by model name.

  Returns:
    The spend multipliers of the grids, from the largest minimum multiplier to
    the smallest maximum multiplier.

  Raises:
    ValueError: If the multipliers of the grids don't overlap, or aren't the
      same where they overlap.
  """
  multipliers = {
      name: outcome[c.SPEND_MULTIPLIER].values
      for name, outcome in media_outcomes.items()
  }
  lower_model = max(multipliers, key=lambda name: multipliers[name].min())
  upper_model = min(multipliers, key=lambda name: multipliers[name].max())
  lower = multipliers[lower_model].min()
  upper = multipliers[upper_model].max()
  if lower > upper + _GRID_COORDINATE_ATOL:
    raise ValueError(
        "The spend multipliers of the weekly grids don't overlap: those of"
        f' model {lower_model!r} start at {lower:g}, but those of model'
        f' {upper_model!r} end at {upper:g}.'
    )
  shared = {
      name: values[_in_range(values, lower, upper)]
      for name, values in multipliers.items()
  }
  (first_name, first), *others = shared.items()
  for name, values in others:
    if values.shape != first.shape or not np.allclose(
        values, first, rtol=0, atol=_GRID_COORDINATE_ATOL
    ):
      raise ValueError(
          f"The spend multipliers of model {name!r} aren't the same as those of"
          f' model {first_name!r} from {lower:g} to {upper:g}. Build the weekly'
          ' grids with the same `multiplier_step`.'
      )
  return first


def _shared_frequencies(
    rf_outcomes: Mapping[str, xr.DataArray],
) -> np.ndarray:
  """Returns the candidate frequencies of the grids.

  Args:
    rf_outcomes: The incremental outcome of the reach and frequency channels of
      each grid that has them, by model name.

  Returns:
    The candidate frequencies of the grids.

  Raises:
    ValueError: If the grids have different candidate frequencies.
  """
  (first_name, first), *others = (
      (name, outcome[c.FREQUENCY].values)
      for name, outcome in rf_outcomes.items()
  )
  for name, values in others:
    if values.shape != first.shape or not np.allclose(
        values, first, rtol=0, atol=_GRID_COORDINATE_ATOL, equal_nan=True
    ):
      raise ValueError(
          'The weekly grids must have the same candidate frequencies for reach'
          f' and frequency channels, but those of model {name!r} differ from'
          f' those of model {first_name!r}. Build the weekly grids with the'
          ' same `max_frequency`.'
      )
  return first


def _in_range(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
  """Returns whether each value is between `lower` and `upper`, inclusive."""
  return (values >= lower - _GRID_COORDINATE_ATOL) & (
      values <= upper + _GRID_COORDINATE_ATOL
  )


def _select_multipliers(
    incremental_outcome: xr.DataArray, multipliers: np.ndarray
) -> xr.DataArray:
  """Selects the shared spend multipliers of a grid's incremental outcome."""
  values = incremental_outcome[c.SPEND_MULTIPLIER].values
  in_range = _in_range(values, multipliers[0], multipliers[-1])
  return incremental_outcome.isel({c.SPEND_MULTIPLIER: in_range}).assign_coords(
      {c.SPEND_MULTIPLIER: multipliers}
  )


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
