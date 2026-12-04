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
import warnings

from meridian import constants as c
from meridian.analysis import analyzer as analyzer_module
from meridian.analysis import optimizer
from meridian.analysis import weekly_optimization_grid
from meridian.analysis.review import checks
from meridian.analysis.review import configs
from meridian.analysis.review import results
import numpy as np
import xarray as xr

__all__ = [
    'MultiModelBudgetOptimizer',
    'combine_weekly_grids',
]

_WeeklyGrid: TypeAlias = weekly_optimization_grid.WeeklyOptimizationGrid

# Absolute tolerance for comparing the spend multipliers and frequencies of
# different grids. It absorbs floating point error, for example from storing
# the grids.
_GRID_COORDINATE_ATOL = 1e-9

# The convergence check cases of the models that can be combined.
_COMBINABLE_CONVERGENCE_CASES = (
    results.ConvergenceCases.CONVERGED,
    results.ConvergenceCases.NOT_FULLY_CONVERGED,
)


class MultiModelBudgetOptimizer:
  """Optimizes one budget across fitted models whose spend doesn't overlap.

  Each model is a child of one parent, for example one model per country of a
  division. The models must be fitted on the same weeks and measure the same
  outcome in the same currency. They must not share spend: spend counted in two
  models is counted twice in the parent. Use `combine_weekly_grids` to sum the
  models' weekly optimization grids into the parent's grid.
  """

  def __init__(self, analyzers: Mapping[str, analyzer_module.Analyzer]):
    """Initializes the optimizer and checks that the models can be combined.

    Warns if two geo-level models share geos and channels, because their spend
    might overlap. Shared geos and channels aren't an error, because models of
    different products can share both without sharing spend.

    Args:
      analyzers: The `Analyzer` of each fitted model, by model name. One model
        is allowed. The models must be fitted on the same weeks, and the models
        with posterior samples must pass the convergence check, with the
        `CONVERGED` or `NOT_FULLY_CONVERGED` case. The models can differ in
        channels, geos, model specs and number of draws.

    Raises:
      TypeError: If an analyzer isn't an `Analyzer`.
      ValueError: If `analyzers` is empty, if an analyzer overrides how
        incremental outcome is computed, if the models are fitted on different
        weeks or set different currency codes, or if a model fails the
        convergence check.
      NotImplementedError: If a model has changepoints.
    """
    self._analyzers = dict(analyzers)
    if not self._analyzers:
      raise ValueError('`analyzers` must have at least one model.')
    for name, analyzer in self._analyzers.items():
      _check_analyzer(name, analyzer)
    _check_training_windows(self._analyzers)
    _check_currencies(self._analyzers)
    for name, analyzer in self._analyzers.items():
      _check_convergence(name, analyzer)
    _warn_if_spend_may_overlap(self._analyzers)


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
  `max_constraint_variation` are the smallest across the grids. Its
  `max_frequency` is the one that the grids with reach and frequency channels
  share, or `None` if they differ or no grid has such channels.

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
  # Only the grids with reach and frequency channels use `max_frequency`.
  max_frequencies = {grids[name].max_frequency for name in rf_outcomes}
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


def _check_analyzer(name: str, analyzer: analyzer_module.Analyzer) -> None:
  """Checks that a model's analyzer is supported.

  Args:
    name: The name of the model.
    analyzer: The analyzer of the model.

  Raises:
    TypeError: If `analyzer` isn't an `Analyzer`.
    ValueError: If `analyzer` overrides how incremental outcome is computed.
    NotImplementedError: If the model has changepoints.
  """
  if not isinstance(analyzer, analyzer_module.Analyzer):
    raise TypeError(
        f'The analyzer of model {name!r} must be an `Analyzer`, but it is a'
        f' {type(analyzer).__name__}.'
    )
  # Weekly optimization grids are computed from the model parameters, so they
  # would ignore such an override.
  if analyzer_module.overrides_incremental_outcome(type(analyzer)):
    raise ValueError(
        f'The analyzer of model {name!r} is a {type(analyzer).__name__}, which'
        ' overrides how incremental outcome is computed. Analyzers that'
        ' override incremental outcome, such as the full-funnel analyzer,'
        " aren't supported yet. Pass an `Analyzer` instead."
    )
  optimizer._raise_if_changepoints(  # pylint: disable=protected-access
      analyzer.model_context.model_spec,
      f'`MultiModelBudgetOptimizer` (model {name!r})',
  )


def _check_training_windows(
    analyzers: Mapping[str, analyzer_module.Analyzer],
) -> None:
  """Checks that the models are fitted on the same weeks."""
  (first_name, first), *others = analyzers.items()
  first_weeks = first.model_context.input_data.time_coordinates.all_dates_str
  for name, analyzer in others:
    weeks = analyzer.model_context.input_data.time_coordinates.all_dates_str
    if weeks != first_weeks:
      description, first_description = _describe_different_weeks(
          weeks, first_weeks
      )
      raise ValueError(
          f'The models must be fitted on the same weeks, but model {name!r} is'
          f' fitted on {description} and model {first_name!r} on'
          f' {first_description}. Refit the models on the same weeks.'
      )


def _check_currencies(
    analyzers: Mapping[str, analyzer_module.Analyzer],
) -> None:
  """Checks that the models don't set different currency codes.

  Warns if some of several models don't set a currency code, because then the
  currencies can't be compared.

  Args:
    analyzers: The analyzer of each model, by model name.

  Raises:
    ValueError: If the models set different currency codes.
  """
  models_by_currency = {}
  models_without_currency = []
  for name, analyzer in analyzers.items():
    currency_code = analyzer.model_context.input_data.currency_code
    if currency_code is None:
      models_without_currency.append(name)
    else:
      models_by_currency.setdefault(currency_code.upper(), []).append(name)
  if len(models_by_currency) > 1:
    currencies = ', '.join(
        f'{currency_code} in models {names}'
        for currency_code, names in models_by_currency.items()
    )
    raise ValueError(
        f'The models must use the same currency, but they use {currencies}.'
        ' Convert spend and revenue to one currency.'
    )
  if models_without_currency and len(analyzers) > 1:
    warnings.warn(
        f"Models {models_without_currency} don't set"
        " `InputData.currency_code`, so it can't be checked that all models"
        ' use the same currency. Make sure that they do.'
    )


def _check_convergence(name: str, analyzer: analyzer_module.Analyzer) -> None:
  """Checks that a model passes the convergence check.

  Args:
    name: The name of the model.
    analyzer: The analyzer of the model. A model without posterior samples isn't
      checked.

  Raises:
    ValueError: If the convergence check case isn't `CONVERGED` or
      `NOT_FULLY_CONVERGED`, for example if the model has too few chains or
      draws to assess convergence.
  """
  if c.POSTERIOR not in analyzer.inference_data.groups():
    return
  result = checks.ConvergenceCheck(
      model_context=analyzer.model_context,
      inference_data=analyzer.inference_data,
      analyzer=analyzer,
      config=configs.ConvergenceConfig(),
  ).run()
  if result.case not in _COMBINABLE_CONVERGENCE_CASES:
    raise ValueError(
        f'Model {name!r} fails the convergence check ({result.case.name}):'
        f' {result.recommendation}'
    )


def _warn_if_spend_may_overlap(
    analyzers: Mapping[str, analyzer_module.Analyzer],
) -> None:
  """Warns if two geo-level models share geos and channels."""
  geo_analyzers = {
      name: analyzer
      for name, analyzer in analyzers.items()
      if not analyzer.model_context.is_national
  }
  for (name, analyzer), (other_name, other) in itertools.combinations(
      geo_analyzers.items(), 2
  ):
    input_data = analyzer.model_context.input_data
    other_input_data = other.model_context.input_data
    shared_geos = set(input_data.geo.values.tolist()) & set(
        other_input_data.geo.values.tolist()
    )
    shared_channels = set(input_data.get_all_paid_channels().tolist()) & set(
        other_input_data.get_all_paid_channels().tolist()
    )
    if shared_geos and shared_channels:
      warnings.warn(
          f'Models {name!r} and {other_name!r} share {len(shared_geos)} geos'
          f' and the channels {sorted(shared_channels)}. If both models count'
          ' the same spend, the parent counts it twice. Combine only models'
          " whose spend doesn't overlap, such as models of different"
          ' countries.'
      )


def _describe_weeks(weeks: Sequence[str]) -> str:
  """Describes a sequence of weeks for error messages."""
  if not weeks:
    return 'no weeks'
  return f'{len(weeks)} weeks from {weeks[0]} to {weeks[-1]}'


def _describe_different_weeks(
    weeks: Sequence[str], other_weeks: Sequence[str]
) -> tuple[str, str]:
  """Describes two different sequences of weeks for error messages.

  If the sequences have the same number of weeks, first week and last week,
  both descriptions add the first week where they differ.

  Args:
    weeks: A sequence of weeks.
    other_weeks: Another sequence of weeks, which differs from `weeks`.

  Returns:
    The descriptions of `weeks` and `other_weeks`.
  """
  description = _describe_weeks(weeks)
  other_description = _describe_weeks(other_weeks)
  if description != other_description:
    return description, other_description
  i = next(
      i
      for i, (week, other_week) in enumerate(zip(weeks, other_weeks))
      if week != other_week
  )
  return (
      f'{description} with {weeks[i]} as week {i + 1}',
      f'{other_description} with {other_weeks[i]} as week {i + 1}',
  )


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
      weeks, first_weeks = _describe_different_weeks(grid.time, first.time)
      raise ValueError(
          f'The weekly grids must have the same weeks, but model {name!r} has'
          f' {weeks} and model {first_name!r} has {first_weeks}.'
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
