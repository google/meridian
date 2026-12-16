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

Many advertisers fit one model per country, brand or product. This module plans
one budget across such models whose spend doesn't overlap. It sums the models'
weekly optimization grids by channel at the spend multipliers that all models
cover, optimizes the budget of the combined parent for any date window, and
splits each channel's optimal spend back to the models by their historical
share of the channel's spend.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import itertools
import math
from typing import Any, TypeAlias
import warnings

import altair as alt
from meridian import constants as c
from meridian.analysis import analyzer as analyzer_module
from meridian.analysis import optimizer
from meridian.analysis import summary_text
from meridian.analysis import weekly_optimization_grid
from meridian.analysis.review import checks
from meridian.analysis.review import configs
from meridian.analysis.review import results
from meridian.common import currency as currency_module
from meridian.common import errors as common_errors
from meridian.data import time_coordinates as tc
from meridian.templates import formatter
import numpy as np
import pandas as pd
import xarray as xr

__all__ = [
    'MultiModelBudgetOptimizer',
    'MultiModelOptimizationResults',
    'combine_weekly_grids',
]

_WeeklyGrid: TypeAlias = weekly_optimization_grid.WeeklyOptimizationGrid
_SpendConstraint: TypeAlias = float | Sequence[float]

# Absolute tolerance for comparing the spend multipliers and frequencies of
# different grids. It absorbs floating point error, for example from storing
# the grids.
_GRID_COORDINATE_ATOL = 1e-9
# How many whole budgets `_whole_budget_that_fits` tries past an endpoint.
_MAX_BUDGET_NUDGES = 10

# The convergence check cases of the models that can be combined.
_COMBINABLE_CONVERGENCE_CASES = (
    results.ConvergenceCases.CONVERGED,
    results.ConvergenceCases.NOT_FULLY_CONVERGED,
)

# The relative spend increase of the marginal ROI, as in `BudgetOptimizer`.
_MROI_SPEND_INCREASE = 0.01

# The data variables of `MultiModelOptimizationResults.allocation_by_model`,
# with `c.OPTIMIZED_INCREMENTAL_OUTCOME`.
_NONOPTIMIZED_SPEND = 'nonoptimized_spend'
_OPTIMIZED_SPEND = 'optimized_spend'
_NONOPTIMIZED_INCREMENTAL_OUTCOME = 'nonoptimized_incremental_outcome'

# The labels of the response curves within and outside the spend constraints,
# as in `OptimizationResults.plot_response_curves`.
_WITHIN_SPEND_CONSTRAINT = 'Within spend constraint'
_OUTSIDE_SPEND_CONSTRAINT = 'Outside spend constraint'


class MultiModelBudgetOptimizer:
  """Optimizes one budget across fitted models whose spend doesn't overlap.

  Each model is a child of one parent, for example one model per country of a
  division. The optimizer sums the models' weekly optimization grids by channel
  at the spend multipliers that all models cover, optimizes the parent's budget
  like `BudgetOptimizer` for any date window, and splits each channel's optimal
  spend back to the models by their historical share of the channel's spend.

  Each model keeps its historical share of every channel, so a model's budget
  changes only because budget moves between channels. The optimizer doesn't
  move budget between models directly.

  The models must be fitted on the same weeks and measure the same outcome in
  the same currency. They must not share spend: spend counted in two models is
  counted twice in the parent.
  """

  def __init__(self, analyzers: Mapping[str, analyzer_module.Analyzer]):
    """Initializes the optimizer and checks that the models can be combined.

    Warns if two geo-level models share geos and channels, because their spend
    might overlap. Shared geos and channels aren't an error, because models of
    different products can share both without sharing spend. Also warns if a
    model hasn't fully converged, because its results may be unreliable, and so
    may the budget optimized across the models.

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
        weeks or set different currency codes, if a model's KPI is revenue and
        another model can't report revenue, if a channel is a reach and
        frequency channel in one model and an impression-based channel in
        another, or if a model fails the convergence check.
      NotImplementedError: If a model has changepoints.
    """
    self._analyzers = dict(analyzers)
    if not self._analyzers:
      raise ValueError('`analyzers` must have at least one model.')
    for name, analyzer in self._analyzers.items():
      _check_analyzer(name, analyzer)
    _check_training_windows(self._analyzers)
    self._currency_code = _check_currencies(self._analyzers)
    _check_outcomes(self._analyzers)
    _check_channel_types({
        name: _paid_channels(analyzer)
        for name, analyzer in self._analyzers.items()
    })
    for name, analyzer in self._analyzers.items():
      _check_convergence(name, analyzer)
    _warn_if_spend_may_overlap(self._analyzers)

  def create_weekly_grids(
      self,
      *,
      use_posterior: bool = True,
      use_kpi: bool = False,
      max_budget_percent_decrease: float = (
          c.MULTI_MODEL_DEFAULT_MAX_BUDGET_PERCENT_DECREASE
      ),
      max_budget_percent_increase: float = (
          c.MULTI_MODEL_DEFAULT_MAX_BUDGET_PERCENT_INCREASE
      ),
      max_constraint_variation: float = (
          c.MULTI_MODEL_DEFAULT_MAX_CONSTRAINT_VARIATION
      ),
      multiplier_step: float = c.MULTI_MODEL_DEFAULT_MULTIPLIER_STEP,
      use_optimal_frequency: bool = c.MULTI_MODEL_DEFAULT_USE_OPTIMAL_FREQUENCY,
      max_frequency: float = c.MULTI_MODEL_DEFAULT_MAX_FREQUENCY,
      batch_size: int = 10,
  ) -> Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid]:
    """Builds the weekly optimization grid of each model.

    The grids are built one model after another by
    `WeeklyOptimizationGrid.create`, with the same arguments, for all weeks of
    the models' training window. Building the grids is the slow part of the
    optimization: build them once, and pass them to `optimize` for any window,
    budget and scenario.

    The arguments mean the same as in `WeeklyOptimizationGrid.create`, with
    different defaults for the bounds, `multiplier_step`,
    `use_optimal_frequency` and `max_frequency`. The spend multipliers are the
    multiples of `multiplier_step` from `(1 - max_budget_percent_decrease) *
    (1 - max_constraint_variation)`, rounded down, to `(1 +
    max_budget_percent_increase) * (1 + max_constraint_variation)`, rounded up.
    So the default grids cover budget decreases and increases of up to 30%,
    with spend constraints of up to 0.3, at spend multipliers from 0.49 to 1.69
    in steps of 0.01, and reach and frequency channels keep their historical
    frequency. Wider bounds, a finer step and optimal frequency are opt-in.

    Args:
      use_posterior: If `True`, the grids use the posterior distribution of the
        models. Otherwise, they use the prior distribution.
      use_kpi: If `True`, the incremental outcome is in KPI units. Otherwise,
        it's revenue, which requires `revenue_per_kpi` for the models whose KPI
        isn't revenue. As in `Analyzer`, if no model has revenue, KPI is used
        with a warning, and if every model's KPI is revenue, revenue is used
        with a warning.
      max_budget_percent_decrease: The largest budget decrease that the grids
        cover, between 0 and 1. Defaults to 0.3.
      max_budget_percent_increase: The largest budget increase that the grids
        cover. Must be non-negative. Defaults to 0.3.
      max_constraint_variation: The largest spend constraint that the grids
        cover. Must be non-negative. It's also the default spend constraint of
        `optimize`, with the lower one capped at 1. Defaults to 0.3.
      multiplier_step: The step between spend multipliers. A smaller step
        interpolates the response curves more accurately, but makes the grids
        larger and slower to build. Defaults to 0.01.
      use_optimal_frequency: If `True`, the grids hold the incremental outcome
        of reach and frequency channels at candidate frequencies, so that each
        channel gets its optimal frequency in any window. Otherwise, reach and
        frequency channels keep their historical frequency. Defaults to
        `False`.
      max_frequency: The largest candidate frequency, greater than 1. Used only
        if `use_optimal_frequency` is `True`. All models get the same candidate
        frequencies, from 1 to `max_frequency` in steps of 0.1. Defaults to
        10.0.
      batch_size: The largest number of spend multipliers or frequencies that
        are computed at once. A smaller batch size uses less memory.

    Returns:
      The weekly optimization grid of each model, by model name.

    Raises:
      NotFittedModelError: If a model has no samples of the requested
        distribution.
      ValueError: If `use_optimal_frequency` is `True` and `max_frequency`
        isn't greater than 1, or if some models report revenue and others
        report KPI.
    """
    # `WeeklyOptimizationGrid.create` checks `max_frequency` only for models
    # with reach and frequency channels, and replaces 0 with each model's own
    # largest frequency, which would give grids that can't be combined.
    if use_optimal_frequency and not max_frequency > 1:
      raise ValueError(
          '`max_frequency` must be greater than 1 when `use_optimal_frequency`'
          f' is `True`. Got {max_frequency}.'
      )
    distribution = c.POSTERIOR if use_posterior else c.PRIOR
    for name, analyzer in self._analyzers.items():
      if distribution not in analyzer.inference_data.groups():
        method = 'sample_posterior' if use_posterior else 'sample_prior'
        raise common_errors.NotFittedModelError(
            f'Model {name!r} has no {distribution} samples. Run `{method}()`'
            ' first.'
        )
    grid_use_kpi = _resolve_use_kpi(self._analyzers, use_kpi=use_kpi)
    return {
        name: weekly_optimization_grid.WeeklyOptimizationGrid.create(
            analyzer,
            use_posterior=use_posterior,
            use_kpi=grid_use_kpi,
            max_budget_percent_decrease=max_budget_percent_decrease,
            max_budget_percent_increase=max_budget_percent_increase,
            max_constraint_variation=max_constraint_variation,
            multiplier_step=multiplier_step,
            batch_size=batch_size,
            use_optimal_frequency=use_optimal_frequency,
            max_frequency=max_frequency if use_optimal_frequency else None,
        )
        for name, analyzer in self._analyzers.items()
    }

  def optimize(
      self,
      *,
      weekly_grids: (
          Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid] | None
      ) = None,
      start_date: tc.Date = None,
      end_date: tc.Date = None,
      fixed_budget: bool = True,
      budget: float | None = None,
      spend_constraint_lower: _SpendConstraint | None = None,
      spend_constraint_upper: _SpendConstraint | None = None,
      target_roi: float | None = None,
      target_mroi: float | None = None,
  ) -> 'MultiModelOptimizationResults':
    """Finds the parent's budget allocation that maximizes its outcome.

    Sums the models' weekly grids into the parent's grid, as
    `combine_weekly_grids` does, and optimizes the parent's budget in the
    window like `BudgetOptimizer.optimize`. Budget, targets and spend
    constraints apply to the parent's channels. Each channel's optimal spend is
    then split back to the models by their share of the channel's spend in the
    window, and each model's incremental outcome is read from its own grid.

    Unlike in `BudgetOptimizer.optimize`, the spend constraints of a flexible
    budget default to the grids' `max_constraint_variation`, as those of a fixed
    budget do, instead of 1. A lower spend constraint of 1 allows a channel's
    spend to drop to 0, but the default grids' smallest spend multiplier is
    above 0, so they don't cover it.

    Reach and frequency channels are at historical frequency or, if the grids
    use optimal frequency, at the one frequency per channel that maximizes the
    parent's incremental outcome in the window. Every model uses that frequency,
    so the models' incremental outcomes add up to the parent's.

    Args:
      weekly_grids: The weekly grid of each model, by model name, from
        `create_weekly_grids`. If `None`, the grids are built with the defaults
        of `create_weekly_grids`. Building the grids is the slow part of the
        optimization, so build them once and pass them to optimize several
        windows, budgets or scenarios.
      start_date: Optional start date of the optimization window, inclusive, in
        _yyyy-mm-dd_ format. Defaults to the first week of the grids.
      end_date: Optional end date of the optimization window, inclusive, in
        _yyyy-mm-dd_ format. Defaults to the last week of the grids.
      fixed_budget: Whether the budget is fixed. If `False`, specify either
        `target_roi` or `target_mroi`.
      budget: The parent's total budget for a fixed budget. Defaults to the
        parent's historical spend in the window.
      spend_constraint_lower: Float, or numeric list with one value per parent
        channel, between 0 and 1. The lower bound of a channel's spend is `(1 -
        spend_constraint_lower)` times its non-optimized spend, which is the
        budget split by the historical spend allocation in the window. Defaults
        to the grids' `max_constraint_variation`, capped at 1, for fixed and
        flexible budgets. A list follows the order of the parent's channels,
        `combine_weekly_grids(weekly_grids).channels`: the impression-based
        channels, then the reach and frequency channels, each in the order in
        which they first appear in the models.
      spend_constraint_upper: Float, or numeric list with one value per parent
        channel, in the order of `spend_constraint_lower`. The upper bound of a
        channel's spend is `(1 + spend_constraint_upper)` times its
        non-optimized spend. Defaults to the grids' `max_constraint_variation`,
        for fixed and flexible budgets.
      target_roi: The parent's total ROI target, for a flexible budget.
      target_mroi: The marginal ROI target of each channel, for a flexible
        budget.

    Returns:
      A `MultiModelOptimizationResults` with the parent's optimized budget
      allocation and its split to the models.

    Raises:
      TypeError: If a weekly grid isn't a `WeeklyOptimizationGrid`.
      NotFittedModelError: If `weekly_grids` is `None` and a model has no
        posterior samples.
      ValueError: If the budget arguments don't match `fixed_budget`, if
        `budget` isn't positive, if a target is negative, if the weekly grids
        aren't of the models or can't be combined, if a date isn't a week of
        the grids, if `start_date` is after `end_date`, if the models have no
        historical spend in the window, if the spend constraints are out of
        range or don't have one value per parent channel, or if the budget or
        spend constraints go beyond the spend multipliers of the grids. Also if
        `weekly_grids` is `None` and some models report revenue and others
        report KPI.
    """
    # Checks the arguments before building the grids, which is slow.
    options = _OptimizationOptions(
        start_date=start_date,
        end_date=end_date,
        fixed_budget=fixed_budget,
        budget=budget,
        spend_constraint_lower=spend_constraint_lower,
        spend_constraint_upper=spend_constraint_upper,
        target_roi=target_roi,
        target_mroi=target_mroi,
        currency_code=self._currency_code,
    )
    if weekly_grids is None:
      _check_options_against_models(self._analyzers, options)
      weekly_grids = self.create_weekly_grids()
    else:
      self._check_weekly_grids(weekly_grids)
    return _optimize_weekly_grids(weekly_grids, options)

  def _check_weekly_grids(
      self, weekly_grids: Mapping[str, _WeeklyGrid]
  ) -> None:
    """Checks that the weekly grids are of the models.

    Args:
      weekly_grids: The weekly grid of each model, by model name.

    Raises:
      TypeError: If a grid isn't a `WeeklyOptimizationGrid`.
      ValueError: If the grids aren't of the models, don't have the models'
        channels and weeks, or have a `use_kpi` that doesn't match the outcome
        that the model reports.
    """
    _check_grid_types(weekly_grids)
    if set(weekly_grids) != set(self._analyzers):
      raise ValueError(
          f'The weekly grids must be of the models {list(self._analyzers)},'
          f' but they are of the models {list(weekly_grids)}. Build the grids'
          ' with `create_weekly_grids`.'
      )
    for name, grid in weekly_grids.items():
      media_channels, rf_channels = _paid_channels(self._analyzers[name])
      if (set(grid.media_channels), set(grid.rf_channels)) != (
          set(media_channels),
          set(rf_channels),
      ):
        if set(grid.channels) == set(media_channels + rf_channels):
          # The same channels, but a channel has another type.
          raise ValueError(
              f'The weekly grid of model {name!r} has the impression-based'
              f' channels {grid.media_channels} and the reach and frequency'
              f' channels {grid.rf_channels}, but the model has the'
              f' impression-based channels {media_channels} and the reach and'
              f' frequency channels {rf_channels}. Build the grids with'
              ' `create_weekly_grids`.'
          )
        raise ValueError(
            f'The weekly grid of model {name!r} has the channels'
            f' {grid.channels}, but the model has the channels'
            f' {media_channels + rf_channels}. Build the grids with'
            ' `create_weekly_grids`.'
        )
      model_context = self._analyzers[name].model_context
      _check_grid_outcome(name, grid, self._analyzers[name])
      weeks = model_context.input_data.time_coordinates.all_dates_str
      if grid.time != weeks:
        grid_description, description = _describe_different_weeks(
            grid.time, weeks
        )
        raise ValueError(
            f'The weekly grid of model {name!r} has {grid_description}, but'
            f' the model is fitted on {description}. Build the grids with'
            ' `create_weekly_grids`.'
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class MultiModelOptimizationResults:
  """The parent's optimized budget allocation and its split to the models.

  The values are means over the posterior or prior draws, read from the models'
  weekly optimization grids, so they have no credible intervals. Reach and
  frequency channels are at historical frequency or, if the grids use optimal
  frequency, at each channel's optimal frequency in the window, under both the
  non-optimized and the optimized budget allocation. With optimal frequency,
  `nonoptimized_data` is therefore like
  `OptimizationResults.nonoptimized_data_with_optimal_freq`, not like
  `OptimizationResults.nonoptimized_data`, which is at historical frequency, and
  the gain of the optimized over the non-optimized allocation excludes the gain
  from optimal frequency. Grids with optimal frequency don't hold the
  incremental outcome at historical frequency.

  Attributes:
    nonoptimized_data: The parent's performance under the non-optimized budget
      allocation, which splits the budget by the historical spend allocation in
      the window. The dataset has the coordinates `channel` and `metric`, whose
      only value is `mean`, the data variables `spend`, `pct_of_spend`,
      `incremental_outcome`, `roi` and `mroi`, and the attributes `start_date`,
      `end_date`, `budget`, `profit`, `total_incremental_outcome`, `total_roi`,
      `is_revenue_kpi` and `use_historical_budget`, as in `OptimizationResults`.
      With optimal frequency, its reach and frequency channels are at the
      window's optimal frequency, as in
      `OptimizationResults.nonoptimized_data_with_optimal_freq`.
    optimized_data: The parent's performance under the optimized budget
      allocation. The dataset has the contents of `nonoptimized_data` and the
      attribute `fixed_budget`, and `target_roi` or `target_mroi` for a flexible
      budget.
    allocation_by_model: The plan split back to each model: its spend and
      incremental outcome by channel. Each model gets its share of the parent's
      spend on each channel in the window, under both the non-optimized and the
      optimized budget allocation. Its incremental outcome is read from its own
      weekly grid at the same spend multiplier, so the models' values add up to
      the parent's. Each model keeps its historical share of every channel, so a
      model's budget changes only because the optimization moves budget between
      channels, not because one model's response curves are better than
      another's. For example, a model whose share of a channel is larger than
      its share of the other channels gains budget when that channel gains
      budget. The dataset has the coordinates `model` and `channel`, and the
      data variables `nonoptimized_spend`, `optimized_spend`,
      `nonoptimized_incremental_outcome` and `optimized_incremental_outcome`. A
      model without a channel has zero spend and incremental outcome on it. A
      model with a channel but without spend on it in the window has zero spend
      on it too, but its incremental outcome is still read from its grid at the
      parent's spend multiplier. That outcome can be positive, for example from
      the carryover of spend before the window, and can differ between the two
      budget allocations. It's part of the parent's incremental outcome, so the
      models' values still add up to the parent's. The dataset's attributes
      `start_date`, `end_date` and `is_revenue_kpi` are those of
      `nonoptimized_data`.
  """

  nonoptimized_data: xr.Dataset
  optimized_data: xr.Dataset
  _allocation_by_model: xr.Dataset
  # The parent's response curves in the window, from
  # `_parent_response_curves`.
  _response_curves: xr.Dataset
  _currency_code: str | None = None

  @property
  def allocation_by_model(self) -> xr.Dataset:
    """The plan split back to each model: its spend and outcome by channel."""
    return self._allocation_by_model

  # TODO: Share the chart helpers of `plot_spend_delta` and
  # `plot_response_curves` with `OptimizationResults` after the launch.
  def plot_spend_delta(self) -> alt.Chart:
    """Plots a bar chart of the change in the parent's spend per channel.

    Returns:
      An Altair bar chart of the optimized minus the non-optimized spend of
      each of the parent's channels, with decreases first.
    """
    delta = (
        (self.optimized_data[c.SPEND] - self.nonoptimized_data[c.SPEND])
        .to_dataframe()
        .reset_index()
    )
    df = pd.concat([
        delta[delta[c.SPEND] < 0].sort_values(c.SPEND),
        delta[delta[c.SPEND] >= 0].sort_values(c.SPEND, ascending=False),
    ]).reset_index(drop=True)
    base = (
        alt.Chart(df)
        .transform_calculate(
            text_value=formatter.compact_number_expr(c.SPEND, 2),
            text_pos='datum.spend < 0 ? 0 : datum.spend',
        )
        .encode(
            x=alt.X(
                f'{c.CHANNEL}:N',
                sort=None,
                axis=alt.Axis(
                    title=None,
                    labelAngle=-45,
                    **formatter.AXIS_CONFIG,  # pyrefly: ignore[bad-argument-type]
                ),
                scale=alt.Scale(padding=c.BAR_SIZE),
            )
        )
    )
    bars = base.mark_bar(
        tooltip=True, size=c.BAR_SIZE, cornerRadiusEnd=c.CORNER_RADIUS
    ).encode(
        y=alt.Y(
            f'{c.SPEND}:Q',
            axis=alt.Axis(
                title=currency_module.get_currency_symbol(self._currency_code),
                domain=False,
                labelExpr=formatter.compact_number_expr(),
                **formatter.AXIS_CONFIG,  # pyrefly: ignore[bad-argument-type]
                **formatter.Y_AXIS_TITLE_CONFIG,  # pyrefly: ignore[bad-argument-type]
            ),
        ),
        color=alt.condition(
            alt.datum.spend > 0, alt.value(c.CYAN_400), alt.value(c.RED_300)
        ),
    )
    text = base.mark_text(
        fontSize=c.AXIS_FONT_SIZE, color=c.GREY_800, baseline='top', dy=-20
    ).encode(text=alt.Text('text_value:N'), y='text_pos:Q')
    return (
        (bars + text)
        .configure_view(stroke=None)
        .properties(
            title=formatter.custom_title_params(
                summary_text.SPEND_DELTA_CHART_TITLE
            ),
            width=formatter.bar_chart_width(len(df) + 2),
            height=400,
        )
        .configure_axis(**formatter.TEXT_CONFIG)
    )

  # TODO: Align the curve range with
  # `OptimizationResults.plot_response_curves`.
  def plot_response_curves(self) -> alt.Chart:
    """Plots the parent's response curves in the window, with spend constraints.

    The curve of each of the parent's channels shows its incremental outcome
    in the window, with points at the non-optimized and the optimized spend.
    The curves of impression-based channels span the spend multipliers of the
    weekly grids, because the parent has no `Analyzer` to compute them. So,
    unlike those of `OptimizationResults.plot_response_curves`, they don't
    span 0 to at least twice the historical spend. The incremental outcome of
    reach and frequency channels is linear in spend, so their curves span from
    0 to twice the historical spend, or further to show the upper spend
    constraint. The curve is dashed outside the spend constraints.

    Returns:
      An Altair chart with one facet for each of the parent's channels.
    """
    if self.optimized_data.attrs[c.IS_REVENUE_KPI]:
      title = summary_text.INC_REVENUE_LABEL
    else:
      title = summary_text.INC_KPI_LABEL
    base = (
        alt.Chart(
            self._response_curves_dataframe(),
            width=c.VEGALITE_FACET_DEFAULT_WIDTH,
        )
        .transform_calculate(
            spend_constraint=(
                'datum.spend_multiplier >= datum.lower_bound &&'
                ' datum.spend_multiplier <= datum.upper_bound ?'
                f' "{_WITHIN_SPEND_CONSTRAINT}" : "{_OUTSIDE_SPEND_CONSTRAINT}"'
            ),
        )
        .encode(
            x=alt.X(
                f'{c.SPEND}:Q',
                title=summary_text.SPEND_LABEL,
                axis=alt.Axis(
                    labelExpr=formatter.compact_number_expr(),
                    **formatter.AXIS_CONFIG,  # pyrefly: ignore[bad-argument-type]
                ),
            ),
            y=alt.Y(
                f'{c.MEAN}:Q',
                title=title,
                axis=alt.Axis(
                    labelExpr=formatter.compact_number_expr(),
                    **formatter.AXIS_CONFIG,  # pyrefly: ignore[bad-argument-type]
                    **formatter.Y_AXIS_TITLE_CONFIG,  # pyrefly: ignore[bad-argument-type]
                ),
            ),
            color=alt.Color(f'{c.CHANNEL}:N', legend=None),
        )
    )
    curve_below_constraint = base.mark_line(
        strokeDash=list(c.STROKE_DASH)
    ).transform_filter(
        # `isValid` keeps the curves' points at a spend multiplier of 0 and
        # drops the non-optimized and optimized spend points, which have none.
        'isValid(datum.spend_multiplier)'
        ' && datum.spend_multiplier <= datum.lower_bound'
    )
    curve_at_constraint_and_above = (
        base.mark_line()
        .encode(
            strokeDash=alt.StrokeDash(
                f'{c.SPEND_CONSTRAINT}:N',
                sort='descending',
                # A fixed scale keeps both legend entries and the dashes
                # outside the spend constraints, even if all of a curve is
                # within them.
                scale=alt.Scale(
                    domain=[
                        _WITHIN_SPEND_CONSTRAINT,
                        _OUTSIDE_SPEND_CONSTRAINT,
                    ],
                    range=[[1, 0], list(c.STROKE_DASH)],
                ),
                legend=alt.Legend(title=None),
            )
        )
        .transform_filter(
            'isValid(datum.spend_multiplier)'
            ' && datum.spend_multiplier >= datum.lower_bound'
        )
    )
    points = (
        base.mark_point(filled=True, opacity=1, size=c.POINT_SIZE, tooltip=True)
        .encode(
            shape=alt.Shape(f'{c.SPEND_LEVEL}:N', legend=alt.Legend(title=None))
        )
        .transform_filter(alt.datum.spend_level)
    )
    return (
        alt.layer(curve_below_constraint, curve_at_constraint_and_above, points)
        .facet(
            facet=alt.Facet(f'{c.CHANNEL}:N', title=None, sort=None), columns=3
        )
        .resolve_scale(y='independent', x='independent')
        .configure_axis(**formatter.TEXT_CONFIG)
    )

  def _response_curves_dataframe(self) -> pd.DataFrame:
    """Returns the data of `plot_response_curves`."""
    # Each channel's curve spans only its own spend multipliers.
    curves = (
        self._response_curves[[c.SPEND, c.INCREMENTAL_OUTCOME]]
        .to_dataframe()
        .reset_index()
        .dropna(subset=[c.INCREMENTAL_OUTCOME])
    )
    dataframes = [curves]
    for label, data in (
        (summary_text.NONOPTIMIZED_SPEND_LABEL, self.nonoptimized_data),
        (summary_text.OPTIMIZED_SPEND_LABEL, self.optimized_data),
    ):
      points = (
          data[[c.SPEND, c.INCREMENTAL_OUTCOME]]
          .sel({c.METRIC: c.MEAN}, drop=True)
          .to_dataframe()
          .reset_index()
      )
      points[c.SPEND_LEVEL] = label
      dataframes.append(points)
    bounds = (
        self._response_curves[[c.LOWER_BOUND, c.UPPER_BOUND]]
        .to_dataframe()
        .reset_index()
    )
    return (
        pd.concat(dataframes)
        .rename(columns={c.INCREMENTAL_OUTCOME: c.MEAN})
        .merge(bounds, on=c.CHANNEL)
    )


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

  Likewise, the parent's reach and frequency incremental outcome at a candidate
  frequency is the sum of the models' incremental outcomes at that frequency.
  So if the grids use optimal frequency, each reach and frequency channel gets
  one optimal frequency in an optimization window, shared by all models, which
  maximizes the parent's incremental outcome rather than each model's. With
  historical frequency, each model's outcome is at its own historical
  frequency.

  The parent's `max_budget_percent_decrease`, `max_budget_percent_increase` and
  `max_constraint_variation` are the smallest across the grids. Its
  `use_optimal_frequency` is the one of the grids with reach and frequency
  channels, and its `max_frequency` is the one that they share, or `None` if
  they differ or no grid has such channels.

  The grids have no geos or currencies, so this function can't check that the
  models' spend doesn't overlap or that the models use the same currency.
  Combine only grids of models that measure the same outcome in the same
  currency and don't share spend.

  Args:
    weekly_grids: The weekly optimization grid of each model, by model name. The
      grids must have the same weeks, `use_kpi` and `use_posterior`, and the
      grids with reach and frequency channels must have the same
      `use_optimal_frequency` and candidate frequencies. The spend multipliers
      of the grids must overlap and be the same where they overlap, so build
      them with the same explicit `multiplier_step`: the default step depends on
      `max_budget_percent_decrease`.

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
    shared = _shared_multipliers(
        media_outcomes,
        {name: grids[name].multiplier_step for name in media_outcomes},
    )
    incremental_outcome = _sum_by_channel(
        (
            outcome.isel({c.SPEND_MULTIPLIER: shared.masks[name]})
            .assign_coords({c.SPEND_MULTIPLIER: shared.multipliers})
            .transpose(c.CHANNEL, c.SPEND_MULTIPLIER, c.TIME)
            .sel({c.TIME: weeks})
            for name, outcome in media_outcomes.items()
        ),
        media_channels,
    )

  rf_incremental_outcome = None
  if rf_outcomes:
    frequencies = _shared_frequencies(rf_outcomes)
    rf_incremental_outcome = _sum_by_channel(
        (
            outcome.transpose(c.CHANNEL, c.FREQUENCY, c.TIME)
            .sel({c.TIME: weeks})
            .assign_coords({c.FREQUENCY: frequencies})
            for outcome in rf_outcomes.values()
        ),
        rf_channels,
    )

  nonoptimized_spend = _sum_by_channel(
      (
          grid.nonoptimized_spend.sel({c.CHANNEL: grid.channels})
          .transpose(c.CHANNEL, c.TIME)
          .sel({c.TIME: weeks})
          for grid in grids.values()
      ),
      media_channels + rf_channels,
  )

  # The grids with impression-based channels have the same spend multipliers.
  multiplier_step = next(
      (grids[name].multiplier_step for name in media_outcomes),
      first_grid.multiplier_step,
  )
  # Only the grids with reach and frequency channels use
  # `use_optimal_frequency` and `max_frequency`.
  use_optimal_frequency = next(
      (grids[name].use_optimal_frequency for name in rf_outcomes),
      first_grid.use_optimal_frequency,
  )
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
      use_optimal_frequency=use_optimal_frequency,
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
) -> str | None:
  """Checks that the models don't set different currency codes.

  Codes are compared ignoring case and surrounding whitespace. Warns if some of
  several models don't set a currency code, or set an empty one, because then
  the currencies can't be compared.

  Args:
    analyzers: The analyzer of each model, by model name.

  Returns:
    The models' currency code, or `None` if no model sets one.

  Raises:
    ValueError: If the models set different currency codes.
  """
  models_by_currency = {}
  models_without_currency = []
  for name, analyzer in analyzers.items():
    currency_code = analyzer.model_context.input_data.currency_code
    # `InputData` accepts codes with surrounding whitespace, and Meridian treats
    # empty codes as unset.
    normalized_code = currency_code.strip().upper() if currency_code else ''
    if normalized_code:
      models_by_currency.setdefault(normalized_code, []).append(name)
    else:
      models_without_currency.append(name)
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
  return next(iter(models_by_currency), None)


def _check_outcomes(analyzers: Mapping[str, analyzer_module.Analyzer]) -> None:
  """Checks that the models can report the same outcome.

  A model whose KPI is revenue always reports revenue, so the other models must
  be able to report revenue too, with `revenue_per_kpi`.

  Args:
    analyzers: The analyzer of each model, by model name.

  Raises:
    ValueError: If a model's KPI is revenue and another model's KPI isn't
      revenue and it has no `revenue_per_kpi`.
  """
  revenue_kpi_models = []
  kpi_only_models = []
  for name, analyzer in analyzers.items():
    input_data = analyzer.model_context.input_data
    if input_data.kpi_type == c.REVENUE:
      revenue_kpi_models.append(name)
    elif input_data.revenue_per_kpi is None:
      kpi_only_models.append(name)
  if revenue_kpi_models and kpi_only_models:
    raise ValueError(
        'The models must be able to report the same outcome, but the KPI of'
        f' models {revenue_kpi_models} is revenue and models'
        f' {kpi_only_models} have no `revenue_per_kpi` to report revenue.'
        f' Provide `revenue_per_kpi` for models {kpi_only_models}.'
    )


def _check_convergence(name: str, analyzer: analyzer_module.Analyzer) -> None:
  """Checks that a model passes the convergence check.

  Warns if the model hasn't fully converged.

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
  if result.case == results.ConvergenceCases.NOT_FULLY_CONVERGED:
    warnings.warn(
        f'Model {name!r} may make the budget optimized across the models'
        f' unreliable. {result.recommendation}'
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


def _resolve_use_kpi(
    analyzers: Mapping[str, analyzer_module.Analyzer], *, use_kpi: bool
) -> bool:
  """Returns whether the models report KPI rather than revenue.

  A model whose KPI is revenue reports revenue. Another model reports revenue
  if `use_kpi` is `False` and it has `revenue_per_kpi`, and KPI otherwise.

  Warns, as `Analyzer` does, if `use_kpi` is `False` and no model has revenue,
  or if `use_kpi` is `True` and every model's KPI is revenue.

  Args:
    analyzers: The analyzer of each model, by model name.
    use_kpi: Whether KPI is requested rather than revenue.

  Returns:
    Whether the models report KPI.

  Raises:
    ValueError: If some models report revenue and others report KPI.
  """
  revenue_models = []
  kpi_models = []
  for name, analyzer in analyzers.items():
    input_data = analyzer.model_context.input_data
    if input_data.kpi_type == c.REVENUE or (
        not use_kpi and input_data.revenue_per_kpi is not None
    ):
      revenue_models.append(name)
    else:
      kpi_models.append(name)
  if revenue_models and kpi_models:
    # `MultiModelBudgetOptimizer` checks that if a model's KPI is revenue, the
    # other models have `revenue_per_kpi`. So with `use_kpi=True`, the models
    # that report KPI could report revenue, and with `use_kpi=False`, no
    # model's KPI is revenue, so all models could report KPI.
    if use_kpi:
      fix = 'Pass `use_kpi=False`'
    else:
      fix = (
          f'Provide `revenue_per_kpi` for models {kpi_models}, or pass'
          ' `use_kpi=True`'
      )
    raise ValueError(
        f'The models must report the same outcome, but models {revenue_models}'
        f' report revenue and models {kpi_models} report KPI. {fix}.'
    )
  if use_kpi and not kpi_models:
    warnings.warn(
        'Setting `use_kpi=True` has no effect when `kpi_type=REVENUE` since in'
        ' this case, KPI is equal to revenue.'
    )
  if kpi_models and not use_kpi:
    warnings.warn(
        'Revenue analysis is not available when `revenue_per_kpi` is unknown.'
        ' Defaulting to KPI analysis.'
    )
  return bool(kpi_models)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _OptimizationOptions:
  """The options of an optimization, other than the weekly grids.

  Except for `currency_code`, which labels the results, the options mean the
  same as the arguments of `MultiModelBudgetOptimizer.optimize`. Creating the
  options checks the budget arguments and builds the scenario, so that they're
  checked once and before any grid is built.

  Attributes:
    start_date: The start date of the window, or `None` for the first week.
    end_date: The end date of the window, or `None` for the last week.
    fixed_budget: Whether the budget is fixed.
    budget: The parent's total budget, or `None` for its historical spend.
    spend_constraint_lower: The lower spend constraint of every channel, or of
      each channel, as in `BudgetOptimizer.optimize`, or `None` for the grids'
      `max_constraint_variation`, capped at 1.
    spend_constraint_upper: The upper spend constraint of every channel, or of
      each channel, as in `BudgetOptimizer.optimize`, or `None` for the grids'
      `max_constraint_variation`.
    target_roi: The parent's total ROI target, or `None`.
    target_mroi: The marginal ROI target, or `None`.
    currency_code: The models' currency code, or `None` if unknown.
    scenario: The optimization scenario.
    scenario_attrs: The attributes of the scenario in the optimized data.
  """

  start_date: tc.Date
  end_date: tc.Date
  fixed_budget: bool
  budget: float | None
  spend_constraint_lower: _SpendConstraint | None
  spend_constraint_upper: _SpendConstraint | None
  target_roi: float | None
  target_mroi: float | None
  currency_code: str | None
  scenario: optimizer.FixedBudgetScenario | optimizer.FlexibleBudgetScenario = (
      dataclasses.field(init=False)
  )
  scenario_attrs: Mapping[str, Any] = dataclasses.field(init=False)

  def __post_init__(self):
    optimizer._validate_budget(  # pylint: disable=protected-access
        fixed_budget=self.fixed_budget,
        budget=self.budget,
        target_roi=self.target_roi,
        target_mroi=self.target_mroi,
    )
    # The scenarios check that the budget and the target are non-negative.
    if self.fixed_budget:
      scenario = optimizer.FixedBudgetScenario(total_budget=self.budget)
      scenario_attrs = {c.FIXED_BUDGET: True}
    elif self.target_roi is not None:
      scenario = optimizer.FlexibleBudgetScenario(
          target_metric=c.ROI, target_value=self.target_roi
      )
      scenario_attrs = {c.FIXED_BUDGET: False, c.TARGET_ROI: self.target_roi}
    else:
      assert self.target_mroi is not None  # Checked by `_validate_budget`.
      scenario = optimizer.FlexibleBudgetScenario(
          target_metric=c.MROI, target_value=self.target_mroi
      )
      scenario_attrs = {c.FIXED_BUDGET: False, c.TARGET_MROI: self.target_mroi}
    object.__setattr__(self, 'scenario', scenario)
    object.__setattr__(self, 'scenario_attrs', scenario_attrs)


def _check_options_against_models(
    analyzers: Mapping[str, analyzer_module.Analyzer],
    options: _OptimizationOptions,
) -> None:
  """Checks the options against the default grids before they're built.

  The default grids of `create_weekly_grids` have all weeks of the models'
  shared training window, the models' paid channels and spend, and known spend
  multipliers. So the options can be checked as `_optimize_weekly_grids` checks
  them, with the same messages, without computing the models.

  Args:
    analyzers: The `Analyzer` of each model, by model name.
    options: The options of the optimization.

  Raises:
    ValueError: If a date isn't a week of the models' training window, if
      `start_date` is after `end_date`, if the models have no historical spend
      in the window, if the spend constraints are out of range or don't have one
      value per parent channel, or if the budget or spend constraints go beyond
      the spend multipliers of the default grids.
  """
  first = next(iter(analyzers.values()))
  weeks = _selected_weeks(
      first.model_context.input_data.time_coordinates.all_dates_str,
      start_date=options.start_date,
      end_date=options.end_date,
  )
  bounds = _bounds_of_default_grids(analyzers, weeks)
  if float(np.sum(bounds.spend)) <= 0:
    raise ValueError(_no_spend_message(weeks))
  spend_constraint_lower, spend_constraint_upper = _spend_constraints(
      options,
      max_constraint_variation=c.MULTI_MODEL_DEFAULT_MAX_CONSTRAINT_VARIATION,
  )
  optimizer._validate_spend_constraints(  # pylint: disable=protected-access
      len(bounds.channels), spend_constraint_lower, spend_constraint_upper
  )
  budget = (
      float(np.sum(bounds.spend)) if options.budget is None else options.budget
  )
  # The grids cover the bounds exactly when no channel is beyond them, as
  # `ChannelsBeyondGridTest` checks.
  if _channels_beyond_grid(
      bounds,
      budget=budget,
      spend_constraint_lower=spend_constraint_lower,
      spend_constraint_upper=spend_constraint_upper,
  ):
    raise ValueError(
        _beyond_grid_message(
            bounds,
            fixed_budget=options.fixed_budget,
            budget=options.budget,
            spend_constraint_lower=spend_constraint_lower,
            spend_constraint_upper=spend_constraint_upper,
        )
    )


# TODO: Share how `WeeklyOptimizationGrid.create` builds the
# spend multipliers after the launch.
def _bounds_of_default_grids(
    analyzers: Mapping[str, analyzer_module.Analyzer], weeks: Sequence[str]
) -> '_GridBounds':
  """Returns the bounds of the parent of the default grids, in a window.

  The parent's spend is summed as `combine_weekly_grids` sums the grids'
  spend, and the spend multipliers are those that
  `WeeklyOptimizationGrid.create` builds for the default arguments of
  `create_weekly_grids`. Neither needs the models to be computed.

  Args:
    analyzers: The `Analyzer` of each model, by model name.
    weeks: The weeks of the window.

  Returns:
    The bounds of the parent of the default grids in the window.
  """
  paid_channels = [_paid_channels(analyzer) for analyzer in analyzers.values()]
  media_channels = _distinct(media for media, _ in paid_channels)
  rf_channels = _distinct(rf for _, rf in paid_channels)
  # A channel is impression-based in all models that have it, or reach and
  # frequency in all of them, as the constructor checks.
  channels = media_channels + rf_channels
  spend = (
      _sum_by_channel(
          (
              # As in `WeeklyOptimizationGrid.create`.
              analyzer.get_aggregated_spend(
                  include_media=analyzer.model_context.n_media_channels > 0,
                  include_rf=analyzer.model_context.n_rf_channels > 0,
                  aggregate_times=False,
              ).transpose(c.CHANNEL, c.TIME)
              for analyzer in analyzers.values()
          ),
          channels,
      )
      .sel({c.TIME: list(weeks)})
      .sum(c.TIME)
      .values
  )
  # As in `WeeklyOptimizationGrid.create`. `DefaultGridBoundsTest` checks
  # that the arguments are those of `create_weekly_grids()`.
  grid_class = weekly_optimization_grid.WeeklyOptimizationGrid
  multipliers = grid_class._spend_multiplier_grid(  # pylint: disable=protected-access
      lower=(1 - c.MULTI_MODEL_DEFAULT_MAX_BUDGET_PERCENT_DECREASE)
      * (1 - c.MULTI_MODEL_DEFAULT_MAX_CONSTRAINT_VARIATION),
      upper=(1 + c.MULTI_MODEL_DEFAULT_MAX_BUDGET_PERCENT_INCREASE)
      * (1 + c.MULTI_MODEL_DEFAULT_MAX_CONSTRAINT_VARIATION),
      multiplier_step=c.MULTI_MODEL_DEFAULT_MULTIPLIER_STEP,
  )
  lowest, highest = float(multipliers[0]), float(multipliers[-1])
  return _GridBounds(
      channels=channels,
      rf_channels=rf_channels,
      spend=spend,
      lowest=lowest,
      highest=highest,
      channel_multipliers={
          channel: (lowest, highest)
          for channel, channel_spend in zip(
              media_channels, spend[: len(media_channels)], strict=True
          )
          if channel_spend != 0
      },
  )


def _no_spend_message(weeks: Sequence[str]) -> str:
  """Returns the error message for a window without historical spend."""
  return (
      f'The models have no historical spend from {weeks[0]} to {weeks[-1]}.'
      ' Choose a window with spend.'
  )


def _spend_constraints(
    options: _OptimizationOptions, *, max_constraint_variation: float
) -> tuple[_SpendConstraint, _SpendConstraint]:
  """Returns the spend constraints, with the grids' defaults for `None`.

  Args:
    options: The options of the optimization.
    max_constraint_variation: The grids' `max_constraint_variation`.

  Returns:
    The lower and upper spend constraints.
  """
  spend_constraint_lower = options.spend_constraint_lower
  if spend_constraint_lower is None:
    # The lower spend constraint can't exceed 1, unlike the grids'
    # `max_constraint_variation`.
    spend_constraint_lower = min(max_constraint_variation, 1.0)
  spend_constraint_upper = options.spend_constraint_upper
  if spend_constraint_upper is None:
    spend_constraint_upper = max_constraint_variation
  return spend_constraint_lower, spend_constraint_upper


def _optimize_weekly_grids(
    weekly_grids: Mapping[str, _WeeklyGrid],
    options: _OptimizationOptions,
) -> MultiModelOptimizationResults:
  """Optimizes the parent's budget and splits it back to the models.

  See `MultiModelBudgetOptimizer.optimize`, which also checks that the grids
  are of its models.

  Args:
    weekly_grids: The weekly optimization grid of each model, by model name.
    options: The options of the optimization, as in
      `MultiModelBudgetOptimizer.optimize`.

  Returns:
    The parent's non-optimized and optimized budget allocations in the window.

  Raises:
    TypeError: If a weekly grid isn't a `WeeklyOptimizationGrid`.
    ValueError: If the weekly grids can't be combined, if a date isn't a week
      of the grids, if the models have no spend in the window, or if the budget
      or spend constraints go beyond the grids.
  """
  parent_grid = combine_weekly_grids(weekly_grids)
  weeks = _selected_weeks(
      parent_grid.time, start_date=options.start_date, end_date=options.end_date
  )
  if float(parent_grid.nonoptimized_spend.sel({c.TIME: weeks}).sum()) <= 0:
    raise ValueError(_no_spend_message(weeks))
  spend_constraint_lower, spend_constraint_upper = _spend_constraints(
      options, max_constraint_variation=parent_grid.max_constraint_variation
  )
  optimization_grid = parent_grid.to_optimization_grid(
      start_date=weeks[0],
      end_date=weeks[-1],
      budget=options.budget,
      spend_constraint_lower=spend_constraint_lower,
      spend_constraint_upper=spend_constraint_upper,
  )
  if optimization_grid is None:
    raise ValueError(
        _beyond_grid_message(
            _GridBounds.of_grid(parent_grid, weeks),
            fixed_budget=options.fixed_budget,
            budget=options.budget,
            spend_constraint_lower=spend_constraint_lower,
            spend_constraint_upper=spend_constraint_upper,
        )
    )
  spend = optimization_grid.optimize(
      scenario=options.scenario,
      spend_constraint_lower=spend_constraint_lower,
      spend_constraint_upper=spend_constraint_upper,
  )
  optimization_results = _split_back(
      weekly_grids,
      parent_grid=parent_grid,
      weeks=weeks,
      optimal_frequency=optimization_grid.optimal_frequency,
      nonoptimized_spend=np.asarray(spend[c.NON_OPTIMIZED].values, dtype=float),
      optimized_spend=np.asarray(spend[c.OPTIMIZED].values, dtype=float),
      spend_bounds=optimizer._get_spend_bounds(  # pylint: disable=protected-access
          n_channels=len(parent_grid.channels),
          spend_constraint_lower=spend_constraint_lower,
          spend_constraint_upper=spend_constraint_upper,
      ),
  )
  # As in `BudgetOptimizer.optimize`.
  use_historical_budget = options.budget is None or bool(
      np.isclose(options.budget, np.sum(optimization_grid.historical_spend))
  )
  optimization_results = dataclasses.replace(
      optimization_results,
      nonoptimized_data=optimization_results.nonoptimized_data.assign_attrs(
          {c.USE_HISTORICAL_BUDGET: use_historical_budget}
      ),
      optimized_data=optimization_results.optimized_data.assign_attrs({
          **options.scenario_attrs,
          c.USE_HISTORICAL_BUDGET: use_historical_budget,
      }),
      _currency_code=options.currency_code,
  )
  if not options.fixed_budget:
    optimizer._raise_warning_if_target_constraints_not_met(  # pylint: disable=protected-access
        target_roi=options.target_roi,
        target_mroi=options.target_mroi,
        optimized_data=optimization_results.optimized_data,
    )
  return optimization_results


def _split_back(
    weekly_grids: Mapping[str, _WeeklyGrid],
    *,
    parent_grid: _WeeklyGrid,
    weeks: Sequence[str],
    optimal_frequency: np.ndarray | None,
    nonoptimized_spend: np.ndarray,
    optimized_spend: np.ndarray,
    spend_bounds: tuple[np.ndarray, np.ndarray],
) -> MultiModelOptimizationResults:
  """Splits the parent's spend back to the models and reads the outcomes.

  The caller adds the attributes of the scenario and the currency code.

  Args:
    weekly_grids: The weekly grid of each model, by model name.
    parent_grid: The parent's weekly grid.
    weeks: The weeks of the optimization window.
    optimal_frequency: The optimal frequency of each of the parent's reach and
      frequency channels in the window, or `None` for historical frequency.
    nonoptimized_spend: The parent's non-optimized spend of each channel.
    optimized_spend: The parent's optimized spend of each channel.
    spend_bounds: The lower and upper bounds of each channel's spend, as
      multiples of its non-optimized spend, for one or all channels.

  Returns:
    The parent's optimized budget allocation and its split to the models.
  """
  channels = parent_grid.channels
  rf_frequency_indices = _rf_frequency_indices(parent_grid, optimal_frequency)
  parent = _WindowGrid.create(parent_grid, weeks, rf_frequency_indices)
  # The models' grids are sliced to the parent's spend multipliers, so that
  # their interpolated incremental outcomes add up to the parent's.
  models = {
      name: _WindowGrid.create(
          _with_multipliers_of(grid, parent_grid), weeks, rf_frequency_indices
      )
      for name, grid in weekly_grids.items()
  }
  historical_spend = parent.channel_spend(channels)
  # Each model's share of the parent's spend on each channel in the window.
  shares = np.stack([
      _divide(model.channel_spend(channels), historical_spend, default=0.0)
      for model in models.values()
  ])
  common_attrs = {
      c.START_DATE: weeks[0],
      c.END_DATE: weeks[-1],
      c.IS_REVENUE_KPI: not parent_grid.use_kpi,
  }
  allocation = {}
  datasets = {}
  for key, spend in (
      (c.NON_OPTIMIZED, nonoptimized_spend),
      (c.OPTIMIZED, optimized_spend),
  ):
    # Channels without spend have no incremental outcome. Neither do channels
    # without historical spend in the window, as in the optimization grid:
    # both are at the spend multiplier 0.
    multipliers = _divide(spend, historical_spend, default=0.0)
    allocation[key] = (
        shares * spend,
        np.stack([
            model.incremental_outcome(channels, multipliers)
            for model in models.values()
        ]),
    )
    datasets[key] = _budget_dataset(
        channels=channels,
        spend=spend,
        incremental_outcome=parent.incremental_outcome(channels, multipliers),
        marginal_roi=parent.marginal_roi(channels, multipliers),
        attrs=common_attrs,
    )
  spend_ratio = _divide(nonoptimized_spend, historical_spend, default=0.0)
  lower_bound, upper_bound = (
      np.broadcast_to(bounds, spend_ratio.shape) * spend_ratio
      for bounds in spend_bounds
  )
  dims = [c.MODEL, c.CHANNEL]
  return MultiModelOptimizationResults(
      nonoptimized_data=datasets[c.NON_OPTIMIZED],
      optimized_data=datasets[c.OPTIMIZED],
      _response_curves=_parent_response_curves(
          parent,
          channels=channels,
          historical_spend=historical_spend,
          lower_bound=lower_bound,
          upper_bound=upper_bound,
      ),
      _allocation_by_model=xr.Dataset(
          data_vars={
              _NONOPTIMIZED_SPEND: (dims, allocation[c.NON_OPTIMIZED][0]),
              _OPTIMIZED_SPEND: (dims, allocation[c.OPTIMIZED][0]),
              _NONOPTIMIZED_INCREMENTAL_OUTCOME: (
                  dims,
                  allocation[c.NON_OPTIMIZED][1],
              ),
              c.OPTIMIZED_INCREMENTAL_OUTCOME: (
                  dims,
                  allocation[c.OPTIMIZED][1],
              ),
          },
          coords={c.MODEL: list(models), c.CHANNEL: channels},
          attrs=common_attrs,
      ),
  )


def _parent_response_curves(
    parent: '_WindowGrid',
    *,
    channels: Sequence[str],
    historical_spend: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
) -> xr.Dataset:
  """Returns the parent's response curves in the window.

  The curves of impression-based channels span the spend multipliers of the
  grid, at a step of about `RESPONSE_CURVE_STEP_SIZE` if the grid's is finer.
  The curves of reach and frequency channels, which are linear in spend, span
  from 0 to the largest upper bound plus `SPEND_CONSTRAINT_PADDING`, or to 2,
  as in `OptimizationResults`.

  Args:
    parent: The parent's weekly grid summed over the window.
    channels: The parent's channels.
    historical_spend: The parent's historical spend of each channel in the
      window.
    lower_bound: The lower bound of each channel's spend, as a multiple of its
      historical spend.
    upper_bound: The upper bound of each channel's spend, as a multiple of its
      historical spend.

  Returns:
    A dataset with the coordinates `channel` and `spend_multiplier`, the data
    variables `spend` and `incremental_outcome` of dimensions `(channel,
    spend_multiplier)`, and `lower_bound` and `upper_bound` of dimension
    `channel`. The spend multipliers are those of all curves, and the
    incremental outcome is NaN at the multipliers outside a channel's curve.
  """
  media_multipliers = _curve_multipliers(parent.multipliers)
  rf_multipliers = np.zeros(0)
  if parent.rf_outcomes:
    rf_multipliers = np.arange(
        0,
        max(float(np.max(upper_bound)) + c.SPEND_CONSTRAINT_PADDING, 2),
        c.RESPONSE_CURVE_STEP_SIZE,
    )
  multipliers = np.union1d(media_multipliers, rf_multipliers)
  incremental_outcome = np.full((len(channels), len(multipliers)), np.nan)
  for i, (channel, spend) in enumerate(
      zip(channels, historical_spend, strict=True)
  ):
    if channel in parent.rf_outcomes:
      in_curve = np.isin(multipliers, rf_multipliers)
      outcome = multipliers[in_curve] * parent.rf_outcomes[channel]
    else:
      in_curve = np.isin(multipliers, media_multipliers)
      outcome = np.interp(
          multipliers[in_curve],
          parent.multipliers,
          parent.media_outcomes[channel],
      )
    # Channels without historical spend in the window have no incremental
    # outcome, as in the optimization grid.
    incremental_outcome[i, in_curve] = outcome if spend > 0 else 0.0
  curve_dims = [c.CHANNEL, c.SPEND_MULTIPLIER]
  return xr.Dataset(
      data_vars={
          c.SPEND: (curve_dims, np.outer(historical_spend, multipliers)),
          c.INCREMENTAL_OUTCOME: (curve_dims, incremental_outcome),
          c.LOWER_BOUND: ([c.CHANNEL], lower_bound),
          c.UPPER_BOUND: ([c.CHANNEL], upper_bound),
      },
      coords={c.CHANNEL: list(channels), c.SPEND_MULTIPLIER: multipliers},
  )


def _curve_multipliers(multipliers: np.ndarray) -> np.ndarray:
  """Returns the spend multipliers of a grid for its response curves.

  Args:
    multipliers: The increasing spend multipliers of a grid.

  Returns:
    The multipliers at a step of about `RESPONSE_CURVE_STEP_SIZE`, including
    the smallest and the largest, or all multipliers if their step isn't finer.
  """
  if multipliers.size < 3:
    return multipliers
  # The tolerance keeps a grid at this step, whose range isn't an exact
  # multiple of it in floating point.
  n_steps = math.ceil(
      (multipliers[-1] - multipliers[0]) / c.RESPONSE_CURVE_STEP_SIZE - 1e-6
  )
  if n_steps + 1 >= multipliers.size:
    return multipliers
  indices = np.round(np.linspace(0, multipliers.size - 1, n_steps + 1))
  return multipliers[np.unique(indices.astype(int))]


def _with_multipliers_of(
    grid: _WeeklyGrid, parent_grid: _WeeklyGrid
) -> _WeeklyGrid:
  """Returns a model's grid sliced to the spend multipliers of the parent."""
  if (
      grid.incremental_outcome is None
      or parent_grid.incremental_outcome is None
  ):
    return grid
  return dataclasses.replace(
      grid,
      incremental_outcome=_select_multipliers(
          grid.incremental_outcome,
          parent_grid.incremental_outcome[c.SPEND_MULTIPLIER].values,
      ),
  )


def _budget_dataset(
    *,
    channels: Sequence[str],
    spend: np.ndarray,
    incremental_outcome: np.ndarray,
    marginal_roi: np.ndarray,
    attrs: Mapping[str, Any],
) -> xr.Dataset:
  """Returns a dataset of performance metrics, as in `OptimizationResults`."""
  budget = float(np.sum(spend))
  total_incremental_outcome = float(np.sum(incremental_outcome))
  metric_dims = [c.CHANNEL, c.METRIC]
  return xr.Dataset(
      data_vars={
          c.SPEND: ([c.CHANNEL], spend),
          c.PCT_OF_SPEND: ([c.CHANNEL], _divide(spend, budget, default=0.0)),
          c.INCREMENTAL_OUTCOME: (
              metric_dims,
              incremental_outcome[:, np.newaxis],
          ),
          c.ROI: (
              metric_dims,
              _divide(incremental_outcome, spend)[:, np.newaxis],
          ),
          c.MROI: (metric_dims, marginal_roi[:, np.newaxis]),
      },
      coords={c.CHANNEL: list(channels), c.METRIC: [c.MEAN]},
      attrs={
          c.BUDGET: budget,
          c.PROFIT: total_incremental_outcome - budget,
          c.TOTAL_INCREMENTAL_OUTCOME: total_incremental_outcome,
          c.TOTAL_ROI: float(_divide(total_incremental_outcome, budget)),
      }
      | dict(attrs),
  )


def _divide(
    numerator: np.ndarray | float,
    denominator: np.ndarray | float,
    *,
    default: float = np.nan,
) -> np.ndarray:
  """Divides arrays elementwise, with `default` where the denominator is 0."""
  numerator, denominator = np.broadcast_arrays(
      np.asarray(numerator, dtype=np.float64),
      np.asarray(denominator, dtype=np.float64),
  )
  return np.divide(
      numerator,
      denominator,
      out=np.full(numerator.shape, default, dtype=np.float64),
      where=denominator != 0,
  )


def _rf_frequency_indices(
    grid: _WeeklyGrid, optimal_frequency: np.ndarray | None
) -> Mapping[str, int]:
  """Returns the index of each RF channel's frequency in the grid.

  Args:
    grid: The parent's weekly grid.
    optimal_frequency: The optimal frequency of each of the grid's reach and
      frequency channels, or `None` for historical frequency.

  Returns:
    The index of each reach and frequency channel's frequency in the grid's
    candidate frequencies, by channel.

  Raises:
    ValueError: If `optimal_frequency` is given for a grid that doesn't use
      optimal frequency or is missing for a grid that does, or if a frequency
      isn't a candidate frequency of the grid.
  """
  if grid.rf_incremental_outcome is None:
    return {}
  if (optimal_frequency is None) == grid.use_optimal_frequency:
    raise ValueError(
        'The optimal frequency must be given if and only if the weekly grid'
        ' uses optimal frequency.'
    )
  if optimal_frequency is None:
    # The grid's only candidate frequency stands for historical frequency.
    return {channel: 0 for channel in grid.rf_channels}
  frequencies = grid.rf_incremental_outcome[c.FREQUENCY].values
  indices = {}
  for channel, frequency in zip(
      grid.rf_channels, optimal_frequency, strict=True
  ):
    index = int(np.argmin(np.abs(frequencies - frequency)))
    if not np.isclose(
        frequencies[index], frequency, rtol=0, atol=_GRID_COORDINATE_ATOL
    ):
      raise ValueError(
          f"The optimal frequency {frequency} of {channel} isn't a candidate"
          ' frequency of the weekly grid.'
      )
    indices[channel] = index
  return indices


def _selected_weeks(
    weeks: Sequence[str], *, start_date: tc.Date, end_date: tc.Date
) -> list[str]:
  """Returns the weeks of an optimization window.

  Args:
    weeks: The weeks of the weekly grids, in order.
    start_date: The start date of the window, or `None` for the first week.
    end_date: The end date of the window, or `None` for the last week.

  Returns:
    The weeks from `start_date` to `end_date`.

  Raises:
    ValueError: If a date isn't one of the weeks, or if `start_date` is after
      `end_date`.
  """
  dates = {}
  for argument, date, default in (
      (c.START_DATE, start_date, weeks[0]),
      (c.END_DATE, end_date, weeks[-1]),
  ):
    dates[argument] = (
        default
        if date is None
        else tc.normalize_date(date).strftime(c.DATE_FORMAT)
    )
    if dates[argument] not in weeks:
      raise ValueError(
          f"`{argument}` {dates[argument]} isn't a week of the weekly grids,"
          f' which have {_describe_weeks(weeks)}.'
      )
  start, end = dates[c.START_DATE], dates[c.END_DATE]
  if start > end:
    raise ValueError(f'`start_date` {start} is after `end_date` {end}.')
  return [week for week in weeks if start <= week <= end]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _GridBounds:
  """The parent's spend in a window, and the spend multipliers of its grid.

  Attributes:
    channels: The parent's channels.
    rf_channels: The parent's reach and frequency channels.
    spend: The parent's historical spend of each channel in the window.
    lowest: The smallest spend multiplier of the grid.
    highest: The largest spend multiplier of the grid.
    channel_multipliers: The smallest and largest spend multiplier with an
      incremental outcome, of each impression-based channel with spend in the
      window, by channel.
  """

  channels: Sequence[str]
  rf_channels: Sequence[str]
  spend: np.ndarray
  lowest: float
  highest: float
  channel_multipliers: Mapping[str, tuple[float, float]]

  @classmethod
  def of_grid(
      cls, grid: _WeeklyGrid, weeks: Sequence[str]
  ) -> '_GridBounds | None':
    """Returns the bounds of a grid in a window.

    Args:
      grid: The parent's weekly grid.
      weeks: The weeks of the window.

    Returns:
      The bounds, or `None` if the grid has no impression-based channels.
    """
    if grid.incremental_outcome is None:
      return None
    multipliers = grid.incremental_outcome[c.SPEND_MULTIPLIER].values
    spend = (
        grid.nonoptimized_spend.sel({c.TIME: list(weeks)}).sum(c.TIME).values
    )
    rf_channels = set(grid.rf_channels)
    channel_multipliers = {}
    for channel, channel_spend in zip(grid.channels, spend, strict=True):
      if channel_spend == 0 or channel in rf_channels:
        continue
      channel_grid_multipliers = (
          grid.incremental_outcome.sel({c.CHANNEL: channel})
          .dropna(dim=c.SPEND_MULTIPLIER, how='all')[c.SPEND_MULTIPLIER]
          .values
      )
      channel_multipliers[channel] = (
          float(channel_grid_multipliers[0]),
          float(channel_grid_multipliers[-1]),
      )
    return cls(
        channels=grid.channels,
        rf_channels=grid.rf_channels,
        spend=spend,
        lowest=float(multipliers.min()),
        highest=float(multipliers.max()),
        channel_multipliers=channel_multipliers,
    )


def _beyond_grid_message(
    bounds: _GridBounds | None,
    *,
    fixed_budget: bool,
    budget: float | None,
    spend_constraint_lower: _SpendConstraint,
    spend_constraint_upper: _SpendConstraint,
) -> str:
  """Describes the budgets and spend constraints that a grid covers.

  Reach and frequency channels are linear in spend, so only impression-based
  channels with historical spend in the window limit the budget and spend
  constraints. The message names each such channel whose lower or upper spend
  bound is beyond the grids, as `OptimizationGrid.check_optimization_bounds`
  does.

  Args:
    bounds: The bounds of the parent's grid in the window, or `None` if it has
      no impression-based channels.
    fixed_budget: Whether the budget is fixed.
    budget: The parent's total budget for a fixed budget, or `None` for the
      historical spend in the window.
    spend_constraint_lower: The lower spend constraint of each channel.
    spend_constraint_upper: The upper spend constraint of each channel.

  Returns:
    The error message.
  """
  fix = (
      ' To go beyond the grids, build them with wider bounds in'
      ' `create_weekly_grids`.'
  )
  if bounds is None:
    return 'The budget or spend constraints go beyond the weekly grids.' + fix
  lowest, highest = bounds.lowest, bounds.highest
  spend = bounds.spend
  historical_budget = float(np.sum(spend))
  is_limiting = ~np.isin(bounds.channels, bounds.rf_channels) & (spend > 0)
  if not is_limiting.any():
    return 'The budget or spend constraints go beyond the weekly grids.' + fix
  lower_bounds, upper_bounds = (
      np.broadcast_to(bounds_, is_limiting.shape)[is_limiting]
      for bounds_ in optimizer._get_spend_bounds(  # pylint: disable=protected-access
          n_channels=len(bounds.channels),
          spend_constraint_lower=spend_constraint_lower,
          spend_constraint_upper=spend_constraint_upper,
      )
  )
  budget_ratio = 1.0 if budget is None else budget / historical_budget
  message = (
      'The budget and spend constraints need'
      f' {float(np.min(lower_bounds)) * budget_ratio:g} to'
      f' {float(np.max(upper_bounds)) * budget_ratio:g} times the'
      ' historical spend of the impression-based channels in the window, but'
      f' the weekly grids cover only {lowest:g} to {highest:g} times.'
  )
  message += _channels_beyond_grid(
      bounds,
      budget=historical_budget if budget is None else budget,
      spend_constraint_lower=spend_constraint_lower,
      spend_constraint_upper=spend_constraint_upper,
  )
  if not fixed_budget:
    return (
        message
        + ' With a flexible budget, the lower and upper spend constraints can'
        f' be at most {_format_rounded_down(1 - lowest)} and'
        f' {_format_rounded_down(highest - 1)}.'
        + fix
    )
  # The ratios of the budget to the historical budget that the grids cover. A
  # lower bound of 0 limits the budget only if the grids don't start at 0.
  lowest_ratio = float(
      np.max(
          _divide(lowest, lower_bounds, default=np.inf if lowest > 0 else 0.0)
      )
  )
  highest_ratio = float(np.min(highest / upper_bounds))
  no_budget = message + ' No budget fits these spend constraints.' + fix
  if not math.isfinite(lowest_ratio):
    return no_budget

  def fits(whole_budget: int) -> bool:
    return not _channels_beyond_grid(
        bounds,
        budget=float(whole_budget),
        spend_constraint_lower=spend_constraint_lower,
        spend_constraint_upper=spend_constraint_upper,
    )

  # A lowest ratio of 0 means that any positive budget fits the lower bounds.
  lowest_budget: int | None = 0
  if lowest_ratio > 0:
    lowest_budget = _whole_budget_that_fits(
        fits, lowest_ratio * historical_budget, inward=1
    )
  highest_budget = _whole_budget_that_fits(
      fits, highest_ratio * historical_budget, inward=-1
  )
  if (
      lowest_budget is None
      or highest_budget is None
      or lowest_budget > highest_budget
  ):
    return no_budget
  if lowest_budget == highest_budget:
    return (
        message
        + ' With these spend constraints, the budget must be'
        f' {lowest_budget:,}.'
        + fix
    )
  if lowest_budget == 0:
    return (
        message
        + ' With these spend constraints, the budget can be at most'
        f' {highest_budget:,}.'
        + fix
    )
  return (
      message
      + ' With these spend constraints, the budget must be from'
      f' {lowest_budget:,} to {highest_budget:,}.'
      + fix
  )


def _whole_budget_that_fits(
    fits: Callable[[int], bool], exact: float, *, inward: int
) -> int | None:
  """Returns a positive whole budget near an exact endpoint that fits the grid.

  The grid's validation rounds the spend bounds, and floating-point error moves
  the exact endpoint, so a whole budget next to it may or may not fit. This
  tries the nearest whole budget if floating-point error alone separates it from
  the endpoint, then the whole budget just inside the endpoint, then nudges
  inward by 1 up to `_MAX_BUDGET_NUDGES` times.

  Args:
    fits: Whether a positive whole budget fits the grid.
    exact: The lowest or highest budget, before rounding to a whole budget.
    inward: 1 for the lowest budget, or -1 for the highest.

  Returns:
    The first whole budget that fits, or `None` if none does.
  """
  inside = math.ceil(exact) if inward > 0 else math.floor(exact)
  candidates = [
      inside + inward * step for step in range(_MAX_BUDGET_NUDGES + 1)
  ]
  nearest = round(exact)
  if nearest != inside and abs(exact - nearest) <= 1e-6 + 64 * math.ulp(exact):
    candidates.insert(0, nearest)
  return next(
      (
          candidate
          for candidate in candidates
          if candidate > 0 and fits(candidate)
      ),
      None,
  )


# Mirrors `WeeklyOptimizationGrid._validate_optimization_bounds`.
# TODO: Share the validation with `WeeklyOptimizationGrid` after
# the launch.
def _channels_beyond_grid(
    bounds: _GridBounds,
    *,
    budget: float,
    spend_constraint_lower: _SpendConstraint,
    spend_constraint_upper: _SpendConstraint,
) -> str:
  """Names each channel whose spend bounds are beyond the grid.

  The channels are checked as `WeeklyOptimizationGrid.to_optimization_grid`
  checks them, with the same rounding, so that the message names exactly the
  channels that fail and the spend amounts in it differ.

  Args:
    bounds: The bounds of the parent's grid in the window.
    budget: The parent's total budget.
    spend_constraint_lower: The lower spend constraint of each channel.
    spend_constraint_upper: The upper spend constraint of each channel.

  Returns:
    One sentence per bound beyond the grid, each starting with a space.
  """
  spend = bounds.spend
  round_factor = optimizer.get_round_factor(budget, gtol=0.0001)
  lower_bounds, upper_bounds = optimizer.get_optimization_bounds(
      n_channels=len(bounds.channels),
      spend=budget * (spend / np.sum(spend)),
      round_factor=round_factor,
      spend_constraint_lower=spend_constraint_lower,
      spend_constraint_upper=spend_constraint_upper,
  )
  sentences = []
  for channel, channel_spend, lower_bound, upper_bound in zip(
      bounds.channels, spend, lower_bounds, upper_bounds, strict=True
  ):
    # Reach and frequency channels and channels without spend aren't limited.
    if channel not in bounds.channel_multipliers:
      continue
    lowest, highest = bounds.channel_multipliers[channel]
    min_spend = float(np.round(lowest * channel_spend, round_factor))
    max_spend = float(np.round(highest * channel_spend, round_factor))
    if lower_bound < min_spend:
      sentences.append(
          f' Lower bound {lower_bound:,.0f} for channel {channel} is below the'
          f' minimum spend of the grids {min_spend:,.0f}.'
      )
    if upper_bound > max_spend:
      sentences.append(
          f' Upper bound {upper_bound:,.0f} for channel {channel} is above the'
          f' maximum spend of the grids {max_spend:,.0f}.'
      )
  return ''.join(sentences)


def _format_rounded_down(value: float, decimals: int = 6) -> str:
  """Formats a value rounded down to `decimals`, without trailing zeros.

  The tolerance keeps floating-point noise, as in `1.69 - 1`, from rounding a
  value down by a whole unit of the last decimal.

  Args:
    value: The value to format.
    decimals: The number of decimals to round down to.

  Returns:
    The formatted value.
  """
  scale = 10**decimals
  rounded = math.floor(value * scale + 1e-6) / scale
  return f'{rounded:.{decimals}f}'.rstrip('0').rstrip('.')


@dataclasses.dataclass(frozen=True, kw_only=True)
class _WindowGrid:
  """A weekly grid summed over the weeks of an optimization window.

  Attributes:
    spend: The historical spend of each channel in the window, by channel.
    multipliers: The spend multipliers of the impression-based channels, which
      is empty if the grid has none.
    media_outcomes: The incremental outcome of each impression-based channel in
      the window at each spend multiplier, by channel.
    rf_outcomes: The incremental outcome of each reach and frequency channel in
      the window at historical spend and the channel's frequency, by channel.
  """

  spend: Mapping[str, float]
  multipliers: np.ndarray
  media_outcomes: Mapping[str, np.ndarray]
  rf_outcomes: Mapping[str, float]

  @classmethod
  def create(
      cls,
      grid: _WeeklyGrid,
      weeks: Sequence[str],
      rf_frequency_indices: Mapping[str, int],
  ) -> '_WindowGrid':
    """Sums a weekly grid over the weeks of a window.

    Args:
      grid: The weekly grid.
      weeks: The weeks of the window.
      rf_frequency_indices: The index of each reach and frequency channel's
        frequency in the grid's candidate frequencies, by channel.

    Returns:
      The grid summed over the weeks.
    """
    # Summing in float64 keeps the models' sums adding up to the parent's,
    # whose grid holds the float64 sum of the models' grids.
    selected = {c.TIME: list(weeks)}
    spend = grid.nonoptimized_spend.sel(selected).astype(np.float64).sum(c.TIME)
    multipliers = np.zeros(0)
    media_outcomes = {}
    if grid.incremental_outcome is not None:
      media_outcome = (
          grid.incremental_outcome.sel(selected)
          .astype(np.float64)
          .sum(c.TIME)
          .transpose(c.CHANNEL, c.SPEND_MULTIPLIER)
      )
      multipliers = media_outcome[c.SPEND_MULTIPLIER].values
      media_outcomes = dict(
          zip(media_outcome[c.CHANNEL].values.tolist(), media_outcome.values)
      )
    rf_outcomes = {}
    if grid.rf_incremental_outcome is not None:
      rf_outcome = (
          grid.rf_incremental_outcome.sel(selected)
          .astype(np.float64)
          .sum(c.TIME)
          .transpose(c.CHANNEL, c.FREQUENCY)
      )
      for channel, outcome in zip(
          rf_outcome[c.CHANNEL].values.tolist(), rf_outcome.values
      ):
        rf_outcomes[channel] = float(outcome[rf_frequency_indices[channel]])
    return cls(
        spend=dict(zip(spend[c.CHANNEL].values.tolist(), spend.values)),
        multipliers=multipliers,
        media_outcomes=media_outcomes,
        rf_outcomes=rf_outcomes,
    )

  def channel_spend(self, channels: Sequence[str]) -> np.ndarray:
    """Returns the spend of the channels, zero for channels it doesn't have."""
    return np.array(
        [self.spend.get(channel, 0.0) for channel in channels], dtype=np.float64
    )

  def incremental_outcome(
      self, channels: Sequence[str], multipliers: np.ndarray
  ) -> np.ndarray:
    """Returns the incremental outcome of the channels at spend multipliers.

    Args:
      channels: The channels.
      multipliers: The spend multiplier of each channel.

    Returns:
      The incremental outcome of each channel: interpolated between the spend
      multipliers of the grid for impression-based channels, linear in the
      spend multiplier for reach and frequency channels, and zero for channels
      that the grid doesn't have, whatever their spend multiplier. A channel
      at a spend multiplier of 0 or less has no spend, so its incremental
      outcome is zero, even if the grid's smallest spend multiplier is above 0.
    """
    outcomes = []
    for channel, multiplier in zip(channels, multipliers, strict=True):
      if multiplier <= 0:
        outcomes.append(0.0)
      elif channel in self.media_outcomes:
        outcomes.append(
            np.interp(
                multiplier, self.multipliers, self.media_outcomes[channel]
            )
        )
      elif channel in self.rf_outcomes:
        # The incremental outcome of a reach and frequency channel is linear in
        # spend at a fixed frequency.
        outcomes.append(multiplier * self.rf_outcomes[channel])
      else:
        outcomes.append(0.0)
    return np.array(outcomes, dtype=np.float64)

  def marginal_roi(
      self,
      channels: Sequence[str],
      multipliers: np.ndarray,
  ) -> np.ndarray:
    """Returns the marginal ROI of the channels at spend multipliers.

    The marginal ROI is the incremental outcome of 1% more spend, divided by 1%
    of the spend, as in `BudgetOptimizer`. For impression-based channels, it
    stays within the spend multipliers of the grid: a spend multiplier outside
    the grid is moved to the grid's closest spend multiplier, and if 1% more
    spend goes beyond the grid, the marginal ROI is the slope over the last 1%
    of spend instead, or over the whole grid if the grid is narrower than 1%.

    Args:
      channels: The channels.
      multipliers: The spend multiplier of each channel.

    Returns:
      The marginal ROI of each channel, or `NaN` for a channel without spend,
      that is at a spend multiplier of 0 or less or without historical spend,
      and for an impression-based channel on a grid with one spend multiplier.
    """
    is_media = np.isin(channels, list(self.media_outcomes))
    if self.multipliers.size:
      lowest, highest = self.multipliers.min(), self.multipliers.max()
    else:
      lowest = highest = 0.0
    base = np.where(
        is_media, np.clip(multipliers, lowest, highest), multipliers
    )
    increased = base * (1 + _MROI_SPEND_INCREASE)
    beyond_grid = is_media & (increased > highest + _GRID_COORDINATE_ATOL)
    upper = np.where(beyond_grid, base, increased)
    lower = np.where(
        beyond_grid,
        np.maximum(base * (1 - _MROI_SPEND_INCREASE), lowest),
        base,
    )
    # On a grid narrower than 1% of spend, the last 1% of spend starts before
    # the grid, so the slope is over the grid from its smallest multiplier.
    narrow_grid = beyond_grid & (lower >= upper - _GRID_COORDINATE_ATOL)
    upper = np.where(narrow_grid, np.minimum(increased, highest), upper)
    lower = np.where(narrow_grid, base, lower)
    outcome_increase = self.incremental_outcome(
        channels, upper
    ) - self.incremental_outcome(channels, lower)
    spend_increase = self.channel_spend(channels) * (upper - lower)
    return np.where(
        multipliers > 0, _divide(outcome_increase, spend_increase), np.nan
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


def _check_grid_outcome(
    name: str, grid: _WeeklyGrid, analyzer: analyzer_module.Analyzer
) -> None:
  """Checks that a model's grid has the `use_kpi` of the outcome it reports.

  `WeeklyOptimizationGrid.create` stores the `use_kpi` argument as given, but
  a model whose KPI is revenue reports revenue, and a model without
  `revenue_per_kpi` reports KPI. Such grids would mislabel their outcome, and
  the parent would sum revenue and KPI.

  Args:
    name: The name of the model.
    grid: The weekly grid of the model.
    analyzer: The analyzer of the model.

  Raises:
    ValueError: If the grid has `use_kpi=True` and the model's KPI is revenue,
      or if the grid has `use_kpi=False` and the model's KPI isn't revenue and
      it has no `revenue_per_kpi`.
  """
  input_data = analyzer.model_context.input_data
  if grid.use_kpi and input_data.kpi_type == c.REVENUE:
    raise ValueError(
        f'The weekly grid of model {name!r} has `use_kpi=True`, but the KPI of'
        ' the model is revenue, so the grid holds revenue. Build the grids'
        ' with `create_weekly_grids`.'
    )
  if (
      not grid.use_kpi
      and input_data.kpi_type != c.REVENUE
      and input_data.revenue_per_kpi is None
  ):
    raise ValueError(
        f'The weekly grid of model {name!r} has `use_kpi=False`, but the model'
        ' has no `revenue_per_kpi`, so the grid holds KPI. Build the grids'
        ' with `create_weekly_grids`.'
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
  """Checks that the grids have the same outcome and frequency settings.

  Only the grids with reach and frequency channels must have the same
  `use_optimal_frequency`, because the other grids don't use it.

  Args:
    grids: The weekly grid of each model, by model name.

  Raises:
    ValueError: If the grids have different settings.
  """
  rf_grids = {
      name: grid
      for name, grid in grids.items()
      if grid.rf_incremental_outcome is not None
  }
  settings = {
      c.USE_KPI: {name: grid.use_kpi for name, grid in grids.items()},
      c.USE_POSTERIOR: {
          name: grid.use_posterior for name, grid in grids.items()
      },
      'use_optimal_frequency': {
          name: grid.use_optimal_frequency for name, grid in rf_grids.items()
      },
  }
  for setting, values in settings.items():
    if not values:
      continue
    (first_name, first_value), *others = values.items()
    for name, value in others:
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
  _check_channel_types({
      name: (grid.media_channels, grid.rf_channels)
      for name, grid in grids.items()
  })
  media_channels = _distinct(grid.media_channels for grid in grids.values())
  rf_channels = _distinct(grid.rf_channels for grid in grids.values())
  return media_channels, rf_channels


def _check_channel_types(
    model_channels: Mapping[str, tuple[Sequence[str], Sequence[str]]],
) -> None:
  """Checks that each channel has the same type in all models that have it.

  Args:
    model_channels: The impression-based channels and the reach and frequency
      channels of each model, by model name.

  Raises:
    ValueError: If a channel is a reach and frequency channel in one model and
      an impression-based channel in another.
  """
  rf_models = {}
  for name, (_, rf_channels) in model_channels.items():
    for channel in rf_channels:
      rf_models.setdefault(channel, name)
  for name, (media_channels, _) in model_channels.items():
    for channel in media_channels:
      if channel in rf_models:
        raise ValueError(
            f'Channel {channel!r} is a reach and frequency channel in model'
            f' {rf_models[channel]!r} but an impression-based channel in model'
            f' {name!r}. A channel must be a reach and frequency channel in all'
            ' models that have it, or in none.'
        )


def _paid_channels(
    analyzer: analyzer_module.Analyzer,
) -> tuple[list[str], list[str]]:
  """Returns a model's impression-based and reach and frequency channels."""
  model_context = analyzer.model_context
  channels = model_context.input_data.get_all_paid_channels().tolist()
  n_media_channels = model_context.n_media_channels
  return channels[:n_media_channels], channels[n_media_channels:]


def _distinct(channel_lists: Iterable[Sequence[str]]) -> list[str]:
  """Returns the distinct channels of the lists, in the order they appear."""
  return list(dict.fromkeys(itertools.chain.from_iterable(channel_lists)))


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SharedMultipliers:
  """The spend multipliers that all grids cover, and where each grid has them.

  Attributes:
    multipliers: The shared spend multipliers, from the largest minimum
      multiplier to the smallest maximum multiplier.
    masks: For each grid, by model name, a mask of its spend multipliers that
      are shared.
  """

  multipliers: np.ndarray
  masks: Mapping[str, np.ndarray]


def _shared_multipliers(
    media_outcomes: Mapping[str, xr.DataArray],
    multiplier_steps: Mapping[str, float],
) -> _SharedMultipliers:
  """Returns the spend multipliers that all grids cover, and where they are.

  Every grid from `WeeklyOptimizationGrid.create` covers a spend multiplier of
  1, so only grids built in other ways can fail to overlap.

  Args:
    media_outcomes: The incremental outcome of the impression-based channels of
      each grid that has them, by model name.
    multiplier_steps: The `multiplier_step` of each grid in `media_outcomes`, by
      model name.

  Returns:
    The spend multipliers of the grids, from the largest minimum multiplier to
    the smallest maximum multiplier, and where each grid has them.

  Raises:
    ValueError: If the multipliers of the grids don't overlap, or aren't the
      same where they overlap.
  """
  multipliers = {
      name: outcome[c.SPEND_MULTIPLIER].values
      for name, outcome in media_outcomes.items()
  }
  lower = max(values.min() for values in multipliers.values())
  upper = min(values.max() for values in multipliers.values())
  masks = {
      name: _in_range(values, lower, upper)
      for name, values in multipliers.items()
  }
  shared = {name: multipliers[name][mask] for name, mask in masks.items()}
  (first_name, first), *others = shared.items()
  if not first.size:
    raise ValueError("The spend multipliers of the weekly grids don't overlap.")
  for name, values in others:
    if values.shape != first.shape or not np.allclose(
        values, first, rtol=0, atol=_GRID_COORDINATE_ATOL
    ):
      message = (
          f"The spend multipliers of model {name!r} aren't the same as those of"
          f' model {first_name!r} from {lower:g} to {upper:g}.'
      )
      step, first_step = multiplier_steps[name], multiplier_steps[first_name]
      if not np.isclose(step, first_step, rtol=1e-9, atol=0):
        raise ValueError(
            f'{message} Model {name!r} has `multiplier_step` {step:g} and model'
            f' {first_name!r} has {first_step:g}. Build the weekly grids with'
            ' the same explicit `multiplier_step`, because the default step'
            ' depends on `max_budget_percent_decrease`.'
        )
      raise ValueError(
          f'{message} Both grids have `multiplier_step` {step:g}, so their'
          ' spend multipliers are offset, as in grids built by older versions'
          ' of Meridian. Rebuild the weekly grids with the current version of'
          ' Meridian.'
      )
  return _SharedMultipliers(multipliers=first, masks=masks)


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
    arrays: Iterable[xr.DataArray], channels: Sequence[str]
) -> xr.DataArray:
  """Sums arrays by channel, one array at a time.

  Each array is added to the sum one channel at a time and then released, so a
  generator of arrays keeps only one of them in memory.

  Args:
    arrays: At least one array, each with a leading `channel` dimension and the
      same other dimensions and coordinates.
    channels: The channels of the sum, which include the channels of every
      array. An array without a channel contributes zero to it.

  Returns:
    The sum in float64, with `channels` as its `channel` coordinate. Float64
    keeps the sum of float32 grids exact enough that the models' incremental
    outcomes add up to the parent's.

  Raises:
    ValueError: If `arrays` is empty.
  """
  rows = {channel: i for i, channel in enumerate(channels)}
  total = None
  dims = ()
  coords = {}
  for array in arrays:
    if total is None:
      dims = array.dims
      coords = {dim: array[dim].values for dim in dims[1:]}
      total = np.zeros((len(channels), *array.shape[1:]))
    for index, channel in enumerate(array[c.CHANNEL].values):
      total[rows[channel]] += array.values[index]
    # Releases the array before the generator builds the next one.
    del array
  if total is None:
    raise ValueError('`arrays` must have at least one array.')
  return xr.DataArray(
      total, coords={c.CHANNEL: list(channels)} | coords, dims=dims
  )
