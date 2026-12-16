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

"""Module to output budget optimization scenarios based on the model."""

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import functools
import hashlib
import math
import os
from typing import Any, TypeAlias, TypeVar
import warnings

import altair as alt
import jinja2
from meridian import backend
from meridian import constants as c
from meridian.analysis import analyzer as analyzer_module
from meridian.analysis import changepoint_effects
from meridian.analysis import summary_text
from meridian.analysis import tensors
from meridian.common import currency as currency_module
from meridian.common import errors as common_errors
from meridian.data import time_coordinates as tc
from meridian.model import context
from meridian.model import equations
from meridian.model import model
from meridian.model import spec
from meridian.templates import formatter
import numpy as np
import pandas as pd
import xarray as xr

__all__ = [
    'BudgetOptimizer',
    'OptimizationGrid',
    'OptimizationResults',
    'FixedBudgetScenario',
    'FlexibleBudgetScenario',
    'get_optimization_bounds',
    'get_round_factor',
]

# Disable max row limitations in Altair.
alt.data_transformers.disable_max_rows()

_SpendConstraint: TypeAlias = float | Sequence[float]
# A changepoint effect, or a mapping from channel names to
# `changepoint_effects.Interval` that gives each channel its own interval.
_ChangepointEffectArg: TypeAlias = (
    changepoint_effects.ChangepointEffect
    | Mapping[str, changepoint_effects.Interval]
)

# Relative tolerance (with respect to the maximum absolute incremental outcome
# of a channel) used when checking whether a response curve is monotonic.
_MONOTONICITY_RTOL = 1e-5

# Number of significant decimal digits, relative to the largest absolute
# iterative ROI in the grid, retained when rounding the iterative ROI grid in
# the hill-climbing search. Rounding absorbs floating-point noise (for example,
# between RF channels whose incremental outcome per spend is constant) so ties
# are broken deterministically, while scaling the precision with the ROI
# magnitude preserves the ordering of small marginal ROIs (for example, when
# spend is in large-unit currencies and the outcome is a small KPI count).
_ROI_GRID_SIGNIFICANT_DECIMALS = 8


@dataclasses.dataclass(frozen=True)
class FixedBudgetScenario:
  """A fixed budget optimization scenario.

  Attributes:
    total_budget: The total budget for the optimization period. Must be
      non-negative. If unspecified, it represents historical total spend.
  """

  total_budget: float | None = None

  def __post_init__(self):
    if self.total_budget is not None and self.total_budget < 0:
      raise ValueError('Total budget must be non-negative.')


@dataclasses.dataclass(frozen=True)
class FlexibleBudgetScenario:
  """A flexible budget optimization scenario.

  Attributes:
    target_metric: The target metric to optimize for. This should be ROI or
      mROI.
    target_value: The target value for the above metric. Must be non-negative.
  """

  target_metric: str
  target_value: float

  def __post_init__(self):
    if self.target_metric not in (c.ROI, c.MROI):
      raise ValueError(
          f'Unsupported target metric: {self.target_metric} for flexible budget'
          ' scenario.'
      )
    if self.target_value < 0:
      raise ValueError('Target value must be non-negative.')


@dataclasses.dataclass(frozen=True)
class OptimizationGrid:
  """Optimization grid information.

  Attributes:
    historical_spend: ndarray of shape `(n_paid_channels,)` containing
      aggregated historical spend allocation for all media and RF channels.
    use_kpi: Whether using generic KPI or revenue.
    use_posterior: Whether posterior distributions were used, or prior.
    use_optimal_frequency: Whether optimal frequency was used.
    max_frequency: The maximum frequency for reach and frequency channels.
    start_date: The start date of the optimization period.
    end_date: The end date of the optimization period.
    gtol: Float indicating the acceptable relative error for the budget used in
      the grid setup. The budget is rounded by `10^n`, where `n` is the smallest
      integer such that `(budget - rounded_budget)` is less than or equal to
      `(budget * gtol)`.
    round_factor: The round factor used for the optimization grid.
    optimal_frequency: Optional ndarray of shape `(n_paid_channels,)`,
      containing the optimal frequency per channel. Value is `None` if the model
      does not contain reach and frequency data, or if the model does contain
      reach and frequency data, but historical frequency is used for the
      optimization scenario.
    selected_geos: The geo coordinates from the model used in this grid.
    selected_times: The time coordinates from the model used in this grid. This
      is a list of strings indicating the time coordinates used in this grid.
    changepoint_effect: The effect that the channels with changepoints use in
      this grid: a `changepoint_effects.Latest`, `changepoint_effects.History`,
      or `changepoint_effects.Interval` instance, or a read-only mapping from
      channel names to `changepoint_effects.Interval`. Value is `None` if the
      model has no changepoints.
  """

  _grid_dataset: xr.Dataset

  historical_spend: np.ndarray
  use_kpi: bool
  use_posterior: bool
  use_optimal_frequency: bool
  start_date: tc.Date
  end_date: tc.Date
  gtol: float
  round_factor: int
  optimal_frequency: np.ndarray | None
  selected_geos: Sequence[str] | None
  selected_times: Sequence[str] | None
  max_frequency: float | None = None
  changepoint_effect: (
      changepoint_effects.Latest
      | changepoint_effects.History
      | changepoint_effects.Interval
      | Mapping[str, changepoint_effects.Interval]
      | None
  ) = None
  # Fingerprint of the paid media data, `revenue_per_kpi` and spend the grid was
  # computed from. `None` if unknown, in which case the data is not checked when
  # the grid is reused.
  _data_fingerprint: str | None = None

  @property
  def grid_dataset(self) -> xr.Dataset:
    """Dataset holding the grid information used for optimization.

    The dataset contains the following:

      - Coordinates:  `grid_spend_index`, `channel`
      - Data variables: `spend_grid`, `incremental_outcome_grid`
      - Attributes: `spend_step_size`
    """
    return self._grid_dataset

  @property
  def spend_grid(self) -> xr.DataArray:
    """The spend grid."""
    return self.grid_dataset.spend_grid

  @property
  def incremental_outcome_grid(self) -> xr.DataArray:
    """The incremental outcome grid."""
    return self.grid_dataset.incremental_outcome_grid

  @property
  def spend_step_size(self) -> float:
    """The spend step size."""
    return self.grid_dataset.attrs[c.SPEND_STEP_SIZE]

  @property
  def channels(self) -> list[str]:
    """The spend channels in the grid."""
    return self.grid_dataset.channel.data.tolist()

  def optimize(
      self,
      scenario: FixedBudgetScenario | FlexibleBudgetScenario,
      pct_of_spend: Sequence[float] | None = None,
      spend_constraint_lower: _SpendConstraint | None = None,
      spend_constraint_upper: _SpendConstraint | None = None,
  ) -> xr.Dataset:
    """Finds the optimal budget allocation that maximizes outcome.

    Args:
      scenario: The optimization scenario with corresponding parameters.
      pct_of_spend: Numeric list of size `channels` containing the percentage
        allocation for spend for all channels. The values must be between 0 and
        1, summing to 1. By default, the historical allocation is used. Budget
        and allocation are used in conjunction to determine the non-optimized
        media-level spend, which is used to calculate the non-optimized
        performance metrics (for example, ROI) and construct the feasible range
        of media-level spend with the spend constraints.
      spend_constraint_lower: Numeric list of size `channels` or float (same
        constraint for all channels) indicating the lower bound of media-level
        spend. If given as a channel-indexed array, the order must match
        `channels`. The lower bound of media-level spend is `(1 -
        spend_constraint_lower) * budget * allocation`. The value must be
        between 0 and 1. Defaults to `0.3` for fixed budget and `1` for
        flexible.
      spend_constraint_upper: Numeric list of size `channels` or float (same
        constraint for all channels) indicating the upper bound of media-level
        spend. If given as a channel-indexed array, the order must match
        `channels`. The upper bound of media-level spend is `(1 +
        spend_constraint_upper) * budget * allocation`. Defaults to `0.3` for
        fixed budget and `1` for flexible.

    Returns:
      An xarray Dataset with `channel` as the coordinate and the following
      data variables.

        * `optimized`: media spend that maximizes incremental outcome based
          on spend constraints for all media and RF channels.
        * `non_optimized`: rounded channel-level spend.

    Raises:
      UserWarning: If the budget's rounding should be different from the grid's
        round factor, or if the response curve of any channel is non-monotonic
        within the optimization bounds.
      ValueError: If spend allocation is not within the grid coverage.
    """
    total_budget = (
        scenario.total_budget
        if isinstance(scenario, FixedBudgetScenario)
        else None
    )
    budget = total_budget or np.sum(self.historical_spend)
    valid_pct_of_spend = _validate_pct_of_spend(
        n_channels=len(self.channels),
        hist_spend=self.historical_spend,
        pct_of_spend=pct_of_spend,
    )
    spend = budget * valid_pct_of_spend
    spend_constraint_default = (
        c.SPEND_CONSTRAINT_DEFAULT_FIXED_BUDGET
        if isinstance(scenario, FixedBudgetScenario)
        else c.SPEND_CONSTRAINT_DEFAULT_FLEXIBLE_BUDGET
    )
    if spend_constraint_lower is None:
      spend_constraint_lower = spend_constraint_default
    if spend_constraint_upper is None:
      spend_constraint_upper = spend_constraint_default
    optimization_lower_bound, optimization_upper_bound = (
        get_optimization_bounds(
            n_channels=len(self.channels),
            spend=spend,
            round_factor=self.round_factor,
            spend_constraint_lower=spend_constraint_lower,
            spend_constraint_upper=spend_constraint_upper,
        )
    )
    round_factor = get_round_factor(budget, self.gtol)
    if round_factor != self.round_factor:
      warnings.warn(
          'Optimization accuracy may suffer owing to budget level differences.'
          ' Consider creating a new grid with smaller `gtol` if you intend to'
          ' shrink total budget significantly across optimization runs.'
          ' It is only a problem when you use a much smaller budget, '
          ' for which the intended step size is smaller. '
      )
    spend_grid, incremental_outcome_grid = self.trim_grids(
        spend_bound_lower=optimization_lower_bound,
        spend_bound_upper=optimization_upper_bound,
    )
    _raise_warning_if_response_curves_non_monotonic(
        incremental_outcome_grid=incremental_outcome_grid,
        channels=self.channels,
    )
    rounded_spend = np.round(spend, self.round_factor).astype(int)
    if isinstance(scenario, FixedBudgetScenario):
      scenario = dataclasses.replace(
          scenario, total_budget=np.sum(rounded_spend)
      )
    optimal_spend = self._grid_search(
        spend_grid=spend_grid,
        incremental_outcome_grid=incremental_outcome_grid,
        scenario=scenario,
    )

    return xr.Dataset(
        coords={c.CHANNEL: self.channels},
        data_vars={
            c.OPTIMIZED: ([c.CHANNEL], optimal_spend),
            c.NON_OPTIMIZED: ([c.CHANNEL], rounded_spend),
        },
    )

  def trim_grids(
      self,
      spend_bound_lower: np.ndarray,
      spend_bound_upper: np.ndarray,
  ) -> tuple[xr.DataArray, xr.DataArray]:
    """Trims the grids based on a more restricted spend bound.

    Args:
      spend_bound_lower: The lower bound of spend for each channel. Must be in
        the same order as `self.channels`.
      spend_bound_upper: The upper bound of spend for each channel. Must be in
        the same order as `self.channels`.

    Returns:
      updated_spend: The updated spend grid with only valid spend values.
      updated_incremental_outcome: The updated incremental outcome grid
        containing only the corresponding incremental outcome values for the
        updated spend grid.
    """
    self.check_optimization_bounds(
        lower_bound=spend_bound_lower,
        upper_bound=spend_bound_upper,
    )
    spend_grid = self.spend_grid
    updated_spend = self.spend_grid.copy()
    updated_incremental_outcome = self.incremental_outcome_grid.copy()

    for ch in range(len(self.channels)):
      valid_indices = np.where(
          (spend_grid[:, ch] >= spend_bound_lower[ch])
          & (spend_grid[:, ch] <= spend_bound_upper[ch])
      )[0]
      first_valid_index = valid_indices[0]
      last_valid_index = valid_indices[-1]

      # Move the smallest spend to the first row.
      updated_spend[:, ch] = np.roll(
          updated_spend[:, ch], shift=-first_valid_index
      )
      # Move the corresponding incremental outcome to the first row.
      updated_incremental_outcome[:, ch] = np.roll(
          updated_incremental_outcome[:, ch], shift=-first_valid_index
      )

      # Fill the invalid indices with NaN.
      nan_indices = last_valid_index - first_valid_index + 1
      updated_spend[nan_indices:, ch] = np.nan
      updated_incremental_outcome[nan_indices:, ch] = np.nan

    # Drop the rows with all NaN values.
    updated_spend = updated_spend.dropna(dim=c.GRID_SPEND_INDEX, how='all')
    updated_incremental_outcome = updated_incremental_outcome.dropna(
        dim=c.GRID_SPEND_INDEX, how='all'
    )

    return (updated_spend, updated_incremental_outcome)

  def check_optimization_bounds(
      self,
      lower_bound: np.ndarray,
      upper_bound: np.ndarray,
  ) -> None:
    """Checks if the spend grid fits within the optimization bounds.

    Args:
      lower_bound: `np.ndarray` of shape `(n_channels,)` containing the lower
        bound for each channel. Must be in the same order as `self.channels`.
      upper_bound: `np.ndarray` of shape `(n_channels,)` containing the upper
        bound for each channel. Must be in the same order as `self.channels`.

    Raises:
      ValueError: If the spend grid does not fit within the optimization bounds.
    """
    min_spend = np.min(self.spend_grid, axis=0)
    max_spend = np.max(self.spend_grid, axis=0)
    errors = []
    for i, channel_min_spend in enumerate(min_spend.data):
      if lower_bound[i] < channel_min_spend:
        errors.append(
            f'Lower bound {lower_bound[i]} for channel'
            f' {self.channels[i]} is below the mimimum spend of the grid'
            f' {channel_min_spend}.'
        )
    for i, channel_max_spend in enumerate(max_spend.data):
      if upper_bound[i] > channel_max_spend:
        errors.append(
            f'Upper bound {upper_bound[i]} for channel'
            f' {self.channels[i]} is above the maximum spend of the grid'
            f' {channel_max_spend}.'
        )

    if errors:
      raise ValueError(
          'Spend allocation is not within the grid coverage:\n'
          + '\n'.join(errors)
      )

  def _grid_search(
      self,
      spend_grid: xr.DataArray,
      incremental_outcome_grid: xr.DataArray,
      scenario: FixedBudgetScenario | FlexibleBudgetScenario,
  ) -> np.ndarray:
    """Hill-climbing search algorithm for budget optimization.

    Args:
      spend_grid: Discrete grid with dimensions (`grid_length` x
        `n_total_channels`) containing spend by channel for all media and RF
        channels, used in the hill-climbing search algorithm.
      incremental_outcome_grid: Discrete grid with dimensions (`grid_length` x
        `n_total_channels`) containing incremental outcome by channel for all
        media and RF channels, used in the hill-climbing search algorithm.
      scenario: The optimization scenario with corresponding parameters.

    Returns:
      `np.ndarray` of dimension (`n_total_channels`) containing the optimal
      media spend that maximizes incremental outcome based on spend constraints
      for all media and RF channels.
    """
    spend_grid_values = np.array(spend_grid.values, dtype=np.float64)
    incremental_outcome_grid_values = np.array(
        incremental_outcome_grid.values, dtype=np.float64
    )

    spend = spend_grid_values[0, :].copy()
    incremental_outcome = incremental_outcome_grid_values[0, :].copy()
    spend_grid_values = spend_grid_values[1:, :]
    incremental_outcome_grid_values = incremental_outcome_grid_values[1:, :]

    numerator = incremental_outcome_grid_values - incremental_outcome
    denominator = spend_grid_values - spend
    # All ROI comparisons in the search (selecting the next step and checking
    # ROI targets) are made at the same precision, so ROIs that differ only by
    # floating-point noise are treated as equal.
    iterative_roi_grid = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=(denominator != 0),
    )
    roi_decimals = _roi_grid_rounding_decimals(iterative_roi_grid)
    iterative_roi_grid = np.round(iterative_roi_grid, decimals=roi_decimals)

    while True:
      # If none of the exit criteria are met roi_grid will eventually be filled
      # with all nans.
      if np.isnan(iterative_roi_grid).all():
        break
      point = np.unravel_index(
          np.nanargmax(iterative_roi_grid), iterative_roi_grid.shape
      )
      row_idx = point[0]
      media_idx = point[1]
      # Save the previous state to revert if constraints are exceeded.
      prev_spend = spend[media_idx]
      prev_incremental_outcome = incremental_outcome[media_idx]
      spend[media_idx] = spend_grid_values[row_idx, media_idx]
      incremental_outcome[media_idx] = incremental_outcome_grid_values[
          row_idx, media_idx
      ]
      roi_grid_point = iterative_roi_grid[row_idx, media_idx]
      if _exceeds_optimization_constraints(
          spend=spend,
          incremental_outcome=incremental_outcome,
          roi_grid_point=roi_grid_point,
          scenario=scenario,
          roi_decimals=roi_decimals,
      ):
        # Revert to the previous valid state.
        spend[media_idx] = prev_spend
        incremental_outcome[media_idx] = prev_incremental_outcome
        if isinstance(scenario, FixedBudgetScenario):
          # Invalidate this knot and all higher knots for this channel. Since
          # spend grid values are ascending, any larger step for this channel
          # would also exceed the total budget.
          iterative_roi_grid[row_idx:, media_idx] = np.nan
          continue
        # For flexible budget scenarios, the ROI/mROI target criteria act as the
        # termination rule: `roi_grid_point` is the global maximum of the
        # remaining grid, so no remaining step can satisfy the target either.
        break

      iterative_roi_grid[0 : row_idx + 1, media_idx] = np.nan

      num_col = (
          incremental_outcome_grid_values[row_idx + 1 :, media_idx]
          - incremental_outcome_grid_values[row_idx, media_idx]
      )
      den_col = (
          spend_grid_values[row_idx + 1 :, media_idx]
          - spend_grid_values[row_idx, media_idx]
      )
      new_roi_col = np.divide(
          num_col,
          den_col,
          out=np.zeros_like(num_col),
          where=(den_col != 0),
      )
      iterative_roi_grid[row_idx + 1 :, media_idx] = np.round(
          new_roi_col, decimals=roi_decimals
      )
    return spend.astype(int)


@dataclasses.dataclass(frozen=True)
class OptimizationResults:
  """The optimized budget allocation.

  This is a dataclass object containing datasets output from `BudgetOptimizer`.

  The performance metrics (data variables) are: spend, percentage of spend, ROI,
  mROI, incremental outcome, CPIK, and effectiveness.

  Attributes:
    meridian: The fitted Meridian model that was used to create this budget
      allocation.
    analyzer: The analyzer bound to the model above.
    spend_ratio: The spend ratio used to scale the non-optimized performance
      metrics to the optimized performance metrics.
    spend_bounds: The spend bounds used to scale the non-optimized performance
      metrics to the optimized performance metrics.
    nonoptimized_data: Performance metrics under the non-optimized budget. For
      R&F channels, the non-optimized frequency is used.
    nonoptimized_data_with_optimal_freq: Performance metrics under the
      non-optimized budget. For R&F channels, the optimal frequency is used if
      frequency was optimized.
    optimized_data: Performance metrics under the optimized budget. For R&F
      channels, the optimal frequency is used if frequency was optimized.
    optimization_grid: The grid information used for optimization.
    new_data: The optional `DataTensors` container that was used to create this
      budget allocation.
  """
  analyzer: analyzer_module.Analyzer
  spend_ratio: np.ndarray  # spend / historical spend
  spend_bounds: tuple[np.ndarray, np.ndarray]

  # The optimized budget allocation datasets. See: each @property pydocs below.
  _nonoptimized_data: xr.Dataset
  _nonoptimized_data_with_optimal_freq: xr.Dataset
  _optimized_data: xr.Dataset
  _optimization_grid: OptimizationGrid

  meridian: model.Meridian | None = None
  # The optional `DataTensors` container to use if optimization was performed
  # on data different from the original `input_data`.
  new_data: tensors.DataTensors | None = None

  # TODO: Move this, and the plotting methods, to a summarizer.
  @functools.cached_property
  def template_env(self) -> jinja2.Environment:
    """A shared template environment bound to this optimized budget."""
    return formatter.create_template_env()

  @property
  def _kpi_or_revenue(self) -> str:
    return (
        c.REVENUE
        if self.nonoptimized_data.attrs[c.IS_REVENUE_KPI]
        else c.KPI.upper()
    )

  @property
  def nonoptimized_data(self) -> xr.Dataset:
    """Dataset holding the non-optimized performance metrics.

    For channels that have reach and frequency data, their performance metrics
    are based on historical frequency.

    The dataset contains the following:

      - Coordinates: `channel`
      - Data variables: `spend`, `pct_of_spend`, `roi`, `mroi`, `cpik`,
        `incremental_outcome`, `effectiveness`
      - Attributes: `start_date`, `end_date`, `budget`, `profit`,
        `total_incremental_outcome`, `total_roi`, `total_cpik`,
        `is_revenue_kpi`, `use_historical_budget`

    ROI and mROI are only included if `revenue_per_kpi` is known. Otherwise,
    CPIK is used.
    """
    return self._nonoptimized_data

  @property
  def nonoptimized_data_with_optimal_freq(self) -> xr.Dataset:
    """Dataset holding the non-optimized performance metrics.

    For channels that have reach and frequency data, their performance metrics
    are based on optimal frequency.

    The dataset contains the following:

      - Coordinates: `channel`
      - Data variables: `spend`, `pct_of_spend`, `roi`, `mroi`, `cpik`,
        `incremental_outcome`, `effectiveness`
      - Attributes: `start_date`, `end_date`, `budget`, `profit`,
        `total_incremental_outcome`, `total_roi`, `total_cpik`,
        `is_revenue_kpi`, `use_historical_budget`
    """
    return self._nonoptimized_data_with_optimal_freq

  @property
  def optimized_data(self) -> xr.Dataset:
    """Dataset holding the optimized performance metrics.

    For channels that have reach and frequency data, their performance metrics
    are based on optimal frequency.

    The dataset contains the following:

      - Coordinates: `channel`
      - Data variables: `spend`, `pct_of_spend`, `roi`, `mroi`, `cpik`,
        `incremental_outcome`, `effectiveness`
      - Attributes: `start_date`, `end_date`, `budget`, `profit`,
        `total_incremental_outcome`, `total_roi`, `total_cpik`, `fixed_budget`,
        `is_revenue_kpi`, `use_historical_budget`
    """
    return self._optimized_data

  @property
  def optimization_grid(self) -> OptimizationGrid:
    """The grid information used for optimization."""
    return self._optimization_grid

  def output_optimization_summary(
      self,
      filename: str,
      filepath: str,
      currency: str | None = None,
  ):
    """Generates and saves the HTML optimization summary output.

    Args:
      filename: The filename for the output summary.
      filepath: The directory path to save the output summary.
      currency: (Deprecated) The currency symbol to use for formatting monetary
        values. If None, defaults to resolving from the model's
        `input_data.currency_code` (falling back to
        `constants.DEFAULT_CURRENCY_SYMBOL`).
    """
    if currency is None:
      currency_code = getattr(
          self.analyzer.model_context.input_data, 'currency_code', None
      )
      currency = currency_module.get_currency_symbol(currency_code)
    else:
      warnings.warn(
          'Passing `currency` explicitly is deprecated and will be removed in a'
          ' future version. Specify `currency_code` on `InputData` instead.',
          DeprecationWarning,
          stacklevel=2,
      )
    os.makedirs(filepath, exist_ok=True)
    with open(os.path.join(filepath, filename), 'w') as f:
      f.write(self._gen_optimization_summary(currency))

  def plot_incremental_outcome_delta(
      self, *, is_vertical: bool = True
  ) -> alt.Chart:
    """Plots a waterfall chart showing the change in incremental outcome.

    Args:
      is_vertical: If `True`, the plot has a vertical orientation. If `False`,
        it has a horizontal orientation. Defaults to `True`.

    Returns:
      An Altair chart object representing the waterfall chart of incremental
      outcome changes.
    """
    outcome = self._kpi_or_revenue
    if outcome == c.REVENUE:
      quantitative_axis_label = summary_text.INC_REVENUE_LABEL
    else:
      quantitative_axis_label = summary_text.INC_KPI_LABEL
    df = self._transform_outcome_delta_data()
    base = (
        alt.Chart(df)
        .transform_window(
            sum_outcome=f'sum({c.INCREMENTAL_OUTCOME})',
            lead_channel=f'lead({c.CHANNEL})',
        )
        .transform_calculate(
            calc_lead=(
                'datum.lead_channel === null ? datum.channel :'
                ' datum.lead_channel'
            ),
            prev_sum=(
                f"datum.channel === '{c.OPTIMIZED}' ? 0 : datum.sum_outcome -"
                ' datum.incremental_outcome'
            ),
            calc_amount=(
                f"datum.channel === '{c.OPTIMIZED}' ?"
                f" {formatter.compact_number_expr('sum_outcome')} :"
                f' {formatter.compact_number_expr(c.INCREMENTAL_OUTCOME)}'
            ),
            text_pos=(
                'datum.sum_outcome < datum.prev_sum ? datum.prev_sum :'
                ' datum.sum_outcome'
            ),
        )
    )

    color_coding = {
        'condition': [
            {
                'test': (
                    f"datum.channel === '{c.NON_OPTIMIZED}' || datum.channel"
                    f" === '{c.OPTIMIZED}'"
                ),
                'value': c.BLUE_500,
            },
            {'test': 'datum.incremental_outcome < 0', 'value': c.RED_300},
        ],
        'value': c.CYAN_400,
    }

    # To show the details of the incremental outcome delta, zoom into the plot
    # by adjusting the domain of the y-axis so that the incremental outcome does
    # not start at 0. Calculate the total decrease in incremental outcome to pad
    # the y-axis from the non-optimized total incremental outcome value.
    sum_decr = df[df.incremental_outcome < 0].incremental_outcome.sum()
    y_padding = float(f'1e{int(math.log10(-sum_decr))}') if sum_decr < 0 else 2
    domain_scale = [
        self.nonoptimized_data.total_incremental_outcome + sum_decr - y_padding,
        self.optimized_data.total_incremental_outcome + y_padding,
    ]

    if is_vertical:
      chart_width = (c.BAR_SIZE + c.PADDING_20) * len(
          df
      ) + c.BAR_SIZE * 2 * c.SCALED_PADDING
      chart_height = 400
      channel_axis_name, quantitative_axis_name = 'x', 'y'
      channel_encoding, quantitative_encoding = alt.X, alt.Y
      text_mark_props = {'baseline': 'top', 'dy': -20}
      channel_axis_props = {'labelAngle': -45}
      quantitative_axis_title_props = formatter.Y_AXIS_TITLE_CONFIG
    else:
      chart_width = 600
      chart_height = (c.BAR_SIZE + c.PADDING_20) * len(
          df
      ) + c.BAR_SIZE * 2 * c.SCALED_PADDING
      channel_axis_name, quantitative_axis_name = 'y', 'x'
      channel_encoding, quantitative_encoding = alt.Y, alt.X
      text_mark_props = {'baseline': 'middle', 'dx': 5, 'align': 'left'}
      channel_axis_props = {}
      quantitative_axis_title_props = formatter.X_AXIS_TITLE_CONFIG

    channel_axis = alt.Axis(
        ticks=False,
        labelPadding=c.PADDING_10,
        domainColor=c.GREY_300,
        **channel_axis_props,  # pyrefly: ignore[bad-argument-type]
    )
    quantitative_axis = alt.Axis(
        title=quantitative_axis_label,
        ticks=False,
        domain=False,
        tickCount=5,
        labelPadding=c.PADDING_10,
        labelExpr=formatter.compact_number_expr(),
        **quantitative_axis_title_props,  # pyrefly: ignore[bad-argument-type]
    )

    base = base.encode(**{  # pyrefly: ignore[bad-argument-type]
        channel_axis_name: channel_encoding(
            f'{c.CHANNEL}:N',
            axis=channel_axis,
            sort=None,
            title=None,
            scale=alt.Scale(paddingOuter=c.SCALED_PADDING),
        )
    })

    bar = base.mark_bar(
        size=c.BAR_SIZE, clip=True, cornerRadius=c.CORNER_RADIUS
    ).encode(**{
        quantitative_axis_name: quantitative_encoding(
            'prev_sum:Q',
            axis=quantitative_axis,
            scale=alt.Scale(domain=domain_scale),
        ),
        f'{quantitative_axis_name}2': 'sum_outcome:Q',
        'color': color_coding,
        'tooltip': [f'{c.CHANNEL}:N', f'{c.INCREMENTAL_OUTCOME}:Q'],
    })

    text = base.mark_text(
        fontSize=c.AXIS_FONT_SIZE, color=c.GREY_800, **text_mark_props
    ).encode(
        text=alt.Text('calc_amount:N'), **{quantitative_axis_name: 'text_pos:Q'}
    )

    return (
        (bar + text)
        .properties(
            title=formatter.custom_title_params(
                summary_text.OUTCOME_DELTA_CHART_TITLE.format(outcome=outcome)
            ),
            width=chart_width,
            height=chart_height,
        )
        .configure_axis(**formatter.TEXT_CONFIG)
        .configure_view(strokeOpacity=0)
    )

  def plot_budget_allocation(self, optimized: bool = True) -> alt.Chart:
    """Plots a pie chart showing the spend allocated for each channel.

    Args:
      optimized: If `True`, shows the optimized spend. If `False`, shows the
        non-optimized spend.

    Returns:
      An Altair pie chart showing the spend by channel.
    """
    data = self.optimized_data if optimized else self.nonoptimized_data
    df = data.spend.to_dataframe().reset_index()
    return (
        alt.Chart(df)
        .mark_arc(tooltip=True, padAngle=0.02)
        .encode(
            theta=f'{c.SPEND}:Q',
            color=alt.Color(
                f'{c.CHANNEL}:N',
                legend=alt.Legend(
                    title=None, rowPadding=c.PADDING_10, offset=-25
                ),
            ),
        )
        .configure_view(stroke=None)
        .properties(
            title=formatter.custom_title_params(
                summary_text.SPEND_ALLOCATION_CHART_TITLE
            ),
            width=c.VEGALITE_FACET_DEFAULT_WIDTH,
        )
    )

  def plot_spend_delta(
      self,
      currency: str | None = None,
      *,
      is_vertical: bool = True,
  ) -> alt.Chart:
    """Plots a bar chart showing the optimized change in spend per channel.

    Args:
      currency: (Deprecated) The currency symbol to use for the quantitative
        axis. If None, defaults to resolving from the model's
        `input_data.currency_code` (falling back to
        `constants.DEFAULT_CURRENCY_SYMBOL`).
      is_vertical: If `True`, the plot has a vertical orientation. If `False`,
        it has a horizontal orientation. Defaults to `True`.

    Returns:
      An Altair bar chart showing the optimized change in spend per channel.
    """
    if currency is None:
      currency_code = getattr(
          self.analyzer.model_context.input_data, 'currency_code', None
      )
      currency = currency_module.get_currency_symbol(currency_code)
    else:
      warnings.warn(
          'Passing `currency` explicitly is deprecated and will be removed in a'
          ' future version. Specify `currency_code` on `InputData` instead.',
          DeprecationWarning,
          stacklevel=2,
      )
    df = self._get_delta_data(c.SPEND)
    quantitative_axis_label = currency

    if is_vertical:
      chart_width = formatter.bar_chart_width(len(df) + 2)
      chart_height = 400
      channel_axis_name, quantitative_axis_name = 'x', 'y'
      channel_encoding, quantitative_encoding = alt.X, alt.Y
      text_mark_props = {'baseline': 'top', 'dy': -20}
      channel_axis_props = {'labelAngle': -45}
      quantitative_axis_title_props = formatter.Y_AXIS_TITLE_CONFIG
    else:
      chart_width = 600
      chart_height = formatter.bar_chart_width(len(df) + 2)
      channel_axis_name, quantitative_axis_name = 'y', 'x'
      channel_encoding, quantitative_encoding = alt.Y, alt.X
      text_mark_props = {'baseline': 'middle', 'dx': 5, 'align': 'left'}
      channel_axis_props = {}
      quantitative_axis_title_props = formatter.X_AXIS_TITLE_CONFIG

    base = alt.Chart(df).transform_calculate(
        text_value=f'{formatter.compact_number_expr(c.SPEND, 2)}',
        text_pos='datum.spend < 0 ? 0 : datum.spend',
    )

    channel_axis = alt.Axis(
        title=None, **formatter.AXIS_CONFIG, **channel_axis_props  # pyrefly: ignore[bad-argument-type]
    )
    quantitative_axis = alt.Axis(
        title=quantitative_axis_label,
        domain=False,
        labelExpr=formatter.compact_number_expr(),
        **formatter.AXIS_CONFIG,  # pyrefly: ignore[bad-argument-type]
        **quantitative_axis_title_props,  # pyrefly: ignore[bad-argument-type]
    )

    base = base.encode(**{  # pyrefly: ignore[bad-argument-type]
        channel_axis_name: channel_encoding(
            f'{c.CHANNEL}:N',
            sort=None,
            axis=channel_axis,
            scale=alt.Scale(padding=c.BAR_SIZE),
        )
    })

    bar_plot = base.mark_bar(
        tooltip=True, size=c.BAR_SIZE, cornerRadiusEnd=c.CORNER_RADIUS
    ).encode(
        **{
            quantitative_axis_name: quantitative_encoding(
                f'{c.SPEND}:Q',
                axis=quantitative_axis,
            )
        },
        color=alt.condition(
            alt.datum.spend > 0,
            alt.value(c.CYAN_400),
            alt.value(c.RED_300),
        ),
    )

    text = base.mark_text(
        fontSize=c.AXIS_FONT_SIZE, color=c.GREY_800, **text_mark_props
    ).encode(
        text=alt.Text('text_value:N'),
        **{quantitative_axis_name: 'text_pos:Q'},
    )

    return (
        (bar_plot + text)
        .configure_view(stroke=None)
        .properties(
            title=formatter.custom_title_params(
                summary_text.SPEND_DELTA_CHART_TITLE
            ),
            width=chart_width,
            height=chart_height,
        )
        .configure_axis(**formatter.TEXT_CONFIG)
    )

  def plot_response_curves(
      self, n_top_channels: int | None = None
  ) -> alt.Chart:
    """Plots the response curves, with spend constraints, for each channel.

    Args:
      n_top_channels: Optional number of top channels by spend to include. By
        default, all channels are included.

    Returns:
      An Altair plot showing the response curves with optimization details.
    """
    outcome = self._kpi_or_revenue
    if outcome == c.REVENUE:
      title = summary_text.INC_REVENUE_LABEL
    else:
      title = summary_text.INC_KPI_LABEL
    df = self._get_plottable_response_curves_df(n_top_channels=n_top_channels)
    base = (
        alt.Chart(df, width=c.VEGALITE_FACET_DEFAULT_WIDTH)
        .transform_calculate(
            spend_constraint=(
                'datum.spend_multiplier >= datum.lower_bound &&'
                ' datum.spend_multiplier <= datum.upper_bound ?'
                ' "Within spend constraint" : "Outside spend constraint"'
            ),
        )
        .encode(
            x=alt.X(
                f'{c.SPEND}:Q',
                title='Spend',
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
        (alt.datum.spend_multiplier)
        & (alt.datum.spend_multiplier <= alt.datum.lower_bound)
    )
    curve_at_constraint_and_above = (
        base.mark_line()
        .encode(
            strokeDash=alt.StrokeDash(
                f'{c.SPEND_CONSTRAINT}:N',
                sort='descending',
                legend=alt.Legend(title=None),
            )
        )
        .transform_filter(
            (alt.datum.spend_multiplier)
            & (alt.datum.spend_multiplier >= alt.datum.lower_bound)
        )
    )
    points = (
        base.mark_point(filled=True, opacity=1, size=c.POINT_SIZE, tooltip=True)
        .encode(
            shape=alt.Shape(f'{c.SPEND_LEVEL}:N', legend=alt.Legend(title=None))
        )
        .transform_filter(alt.datum.spend_level)
    )

    sorter = list(df[c.CHANNEL].unique()) if n_top_channels else None
    return (
        alt.layer(curve_below_constraint, curve_at_constraint_and_above, points)
        .facet(
            facet=alt.Facet(f'{c.CHANNEL}:N', title=None, sort=sorter),
            columns=3,
        )
        .resolve_scale(y='independent', x='independent')
        .configure_axis(**formatter.TEXT_CONFIG)
    )

  def _get_top_channels_by_spend(self, n_channels: int) -> Sequence[str]:
    """Gets the top channels by spend."""
    data = self.optimized_data
    if n_channels > data[c.CHANNEL].size:
      raise ValueError(
          f'Top number of channels ({n_channels}) by spend must be less than'
          f' the total number of channels ({data[c.CHANNEL].size})'
      )
    return list(
        data[c.SPEND]
        .to_dataframe()
        .sort_values(by=c.SPEND, ascending=False)
        .reset_index()[c.CHANNEL][:n_channels]
    )

  def get_response_curves(self) -> xr.Dataset:
    """Calculates response curves, per budget optimization scenario.

    This method is a wrapper for `Analyzer.response_curves()`, that sets the
    following arguments to be consistent with the budget optimization scenario
    specified in `BudgetOptimizer.optimize()` call that returned this result.
    In particular:

    1. `spend_multiplier` matches the discrete optimization grid, considering
      the grid step size and any channel-level constraint bounds.
    2. `selected_times`, `by_reach`, and `use_optimal_frequency` match the
      values set in `BudgetOptimizer.optimize()`.

    Returns:
      A dataset returned by `Analyzer.response_curves()`, per budget
      optimization scenario specified in `BudgetOptimizer.optimize()` call that
      returned this result.
    """
    channels = self.optimized_data.channel.values
    selected_times = _expand_selected_times(
        model_context=self.analyzer.model_context,
        start_date=self.optimized_data.start_date,
        end_date=self.optimized_data.end_date,
        new_data=self.new_data,
    )
    _, ubounds = self.spend_bounds
    upper_bound = (
        ubounds.repeat(len(channels)) * self.spend_ratio
        if len(ubounds) == 1
        else ubounds * self.spend_ratio
    )

    # Get the upper limit for plotting the response curves. Default to 2 or the
    # max upper spend constraint + padding.
    upper_limit = max(max(upper_bound) + c.SPEND_CONSTRAINT_PADDING, 2)
    spend_multiplier = np.arange(0, upper_limit, c.RESPONSE_CURVE_STEP_SIZE)
    # WARN: If `selected_times` is not None (i.e. a subset time range), this
    # response curve computation might take a significant amount of time.
    changepoint_effect = self.optimization_grid.changepoint_effect
    with (
        contextlib.nullcontext()
        if changepoint_effect is None
        else self.analyzer._use_changepoint_effect(changepoint_effect)  # pylint: disable=protected-access
    ):
      return self.analyzer.response_curves(
          new_data=self.new_data,
          spend_multipliers=spend_multiplier,  # pyrefly: ignore[bad-argument-type]
          use_posterior=self.optimization_grid.use_posterior,
          selected_geos=self.optimization_grid.selected_geos,
          selected_times=selected_times,
          by_reach=True,
          use_kpi=not self.nonoptimized_data.attrs[c.IS_REVENUE_KPI],
          use_optimal_frequency=self.optimization_grid.use_optimal_frequency,
      )

  def _get_plottable_response_curves_df(
      self, n_top_channels: int | None = None
  ) -> pd.DataFrame:
    """Calculates the response curve data frame, for plotting.

    Args:
      n_top_channels: Optional number of top channels by spend to include. If
        None, include all channels.

    Returns:
      A dataframe containing the response curve data suitable for plotting.
    """
    channels = self.optimized_data.channel.values
    lbounds, ubounds = self.spend_bounds
    lower_bound = (
        lbounds.repeat(len(channels)) * self.spend_ratio
        if len(lbounds) == 1
        else lbounds * self.spend_ratio
    )
    upper_bound = (
        ubounds.repeat(len(channels)) * self.spend_ratio
        if len(ubounds) == 1
        else ubounds * self.spend_ratio
    )
    spend_constraints_df = pd.DataFrame({
        c.CHANNEL: channels,
        c.LOWER_BOUND: lower_bound,
        c.UPPER_BOUND: upper_bound,
    })

    response_curves_ds = self.get_response_curves()
    response_curves_df = (
        response_curves_ds.to_dataframe()
        .reset_index()
        .pivot(
            index=[
                c.CHANNEL,
                c.SPEND,
                c.SPEND_MULTIPLIER,
            ],
            columns=c.METRIC,
            values=c.INCREMENTAL_OUTCOME,
        )
        .reset_index()
    )
    non_optimized_points_df = (
        self.nonoptimized_data_with_optimal_freq[
            [c.SPEND, c.INCREMENTAL_OUTCOME]
        ]
        .sel(metric=c.MEAN, drop=True)
        .to_dataframe()
        .reset_index()
        .rename(columns={c.INCREMENTAL_OUTCOME: c.MEAN})
    )
    non_optimized_points_df[c.SPEND_LEVEL] = (
        summary_text.NONOPTIMIZED_SPEND_LABEL
    )
    optimal_points_df = (
        self.optimized_data[[c.SPEND, c.INCREMENTAL_OUTCOME]]
        .sel(metric=c.MEAN, drop=True)
        .to_dataframe()
        .reset_index()
        .rename(columns={c.INCREMENTAL_OUTCOME: c.MEAN})
    )
    optimal_points_df[c.SPEND_LEVEL] = summary_text.OPTIMIZED_SPEND_LABEL

    concat_df = pd.concat(
        [response_curves_df, optimal_points_df, non_optimized_points_df]
    )
    merged_df = concat_df.merge(spend_constraints_df, on=c.CHANNEL)
    if n_top_channels:
      top_channels = self._get_top_channels_by_spend(n_top_channels)
      merged_df[c.CHANNEL] = merged_df[c.CHANNEL].astype('category')
      merged_df[c.CHANNEL] = merged_df[c.CHANNEL].cat.set_categories(
          top_channels
      )
      return merged_df[merged_df[c.CHANNEL].isin(top_channels)].sort_values(
          by=c.CHANNEL
      )
    else:
      return merged_df

  def _get_delta_data(self, metric: str) -> pd.DataFrame:
    """Calculates and sorts the optimized delta for the specified metric."""
    delta = self.optimized_data[metric] - self.nonoptimized_data[metric]
    if c.METRIC in delta.dims:
      delta = delta.sel(metric=c.MEAN, drop=True)
    df = delta.to_dataframe().reset_index()
    return pd.concat([
        df[df[metric] < 0].sort_values([metric]),
        df[df[metric] >= 0].sort_values([metric], ascending=False),
    ]).reset_index(drop=True)

  def _transform_outcome_delta_data(self) -> pd.DataFrame:
    """Calculates the incremental outcome delta after optimization."""
    sorted_df = self._get_delta_data(c.INCREMENTAL_OUTCOME)
    sorted_df.loc[len(sorted_df)] = [c.OPTIMIZED, 0]
    sorted_df.loc[-1] = [
        c.NON_OPTIMIZED,
        self.nonoptimized_data.total_incremental_outcome,
    ]
    sorted_df.sort_index(inplace=True)
    return sorted_df

  def _gen_optimization_summary(self, currency: str) -> str:
    """Generates HTML optimization summary output (as sanitized content str)."""
    start_date = tc.normalize_date(self.optimized_data.start_date)
    if start_date is None:
      raise ValueError('`start_date` cannot be None.')
    self.template_env.globals[c.START_DATE] = start_date.strftime(  # pyrefly: ignore[unsupported-operation]
        f'%b {start_date.day}, %Y'
    )
    time_coordinates = (
        self.analyzer.model_context.input_data.time_coordinates
    )
    end_date_adjusted = time_coordinates.period_end(
        self.optimized_data.end_date
    )
    self.template_env.globals[c.END_DATE] = end_date_adjusted.strftime(  # pyrefly: ignore[unsupported-operation]
        f'%b {end_date_adjusted.day}, %Y'
    )
    self.template_env.globals[c.SELECTED_GEOS] = (
        self.optimization_grid.selected_geos  # pyrefly: ignore[unsupported-operation]
    )

    html_template = self.template_env.get_template('summary.html.jinja')
    return html_template.render(
        title=summary_text.OPTIMIZATION_TITLE,
        cards=self._create_output_sections(currency),
    )

  def _create_output_sections(self, currency: str) -> Sequence[str]:
    """Creates the HTML snippets for cards in the summary page."""
    return [
        self._create_scenario_plan_section(currency),
        self._create_budget_allocation_section(currency),
        self._create_response_curves_section(),
    ]

  def _create_scenario_plan_section(self, currency: str) -> str:
    """Creates the HTML card snippet for the scenario plan section."""
    card_spec = formatter.CardSpec(
        id=summary_text.SCENARIO_PLAN_CARD_ID,
        title=summary_text.SCENARIO_PLAN_CARD_TITLE,
    )
    scenario_type = (
        summary_text.FIXED_BUDGET_LABEL.lower()
        if self.optimized_data.fixed_budget
        else summary_text.FLEXIBLE_BUDGET_LABEL
    )
    lbounds, ubounds = self.spend_bounds
    if len(lbounds) > 1 or len(ubounds) > 1:
      insights = summary_text.SCENARIO_PLAN_INSIGHTS_VARIED_SPEND_BOUNDS.format(
          scenario_type=scenario_type,
      )
    else:
      lower_bound = int((1 - lbounds[0]) * 100)
      upper_bound = int((ubounds[0] - 1) * 100)
      insights = (
          summary_text.SCENARIO_PLAN_INSIGHTS_UNIFORM_SPEND_BOUNDS.format(
              scenario_type=scenario_type,
              lower_bound=lower_bound,
              upper_bound=upper_bound,
          )
      )
    if self.nonoptimized_data.use_historical_budget:
      insights += (
          ' '
          + summary_text.SCENARIO_PLAN_INSIGHTS_HISTORICAL_BUDGET.format(
              start_date=self.optimized_data.start_date,
              end_date=self.optimized_data.end_date,
          )
      )
    else:
      insights += ' ' + summary_text.SCENARIO_PLAN_INSIGHTS_NEW_BUDGET.format(
          start_date=self.optimized_data.start_date,
          end_date=self.optimized_data.end_date,
      )
    return formatter.create_card_html(
        self.template_env,
        card_spec,
        insights,
        stats_specs=self._create_scenario_stats_specs(currency),
    )

  def _create_scenario_stats_specs(
      self, currency: str
  ) -> Sequence[formatter.StatsSpec]:
    """Creates the stats to fill the scenario plan section."""
    outcome = self._kpi_or_revenue
    budget_diff = self.optimized_data.budget - self.nonoptimized_data.budget
    budget_prefix = '+' if budget_diff > 0 else ''
    non_optimized_budget = formatter.StatsSpec(
        title=summary_text.NON_OPTIMIZED_BUDGET_LABEL,
        stat=formatter.format_monetary_num(
            num=self.nonoptimized_data.budget,
            currency=currency,
        ),
    )
    optimized_budget = formatter.StatsSpec(
        title=summary_text.OPTIMIZED_BUDGET_LABEL,
        stat=formatter.format_monetary_num(
            num=self.optimized_data.budget, currency=currency
        ),
        delta=(
            budget_prefix
            + formatter.format_monetary_num(num=budget_diff, currency=currency)
        ),
    )

    if outcome == c.REVENUE:
      diff = round(
          self.optimized_data.total_roi - self.nonoptimized_data.total_roi, 1
      )
      non_optimized_performance_title = summary_text.NON_OPTIMIZED_ROI_LABEL
      non_optimized_performance_stat = round(
          self.nonoptimized_data.total_roi, 1
      )
      optimized_performance_title = summary_text.OPTIMIZED_ROI_LABEL
      optimized_performance_stat = round(self.optimized_data.total_roi, 1)
      optimized_performance_diff = f'+{str(diff)}' if diff > 0 else str(diff)
    else:
      diff = self.optimized_data.total_cpik - self.nonoptimized_data.total_cpik
      non_optimized_performance_title = summary_text.NON_OPTIMIZED_CPIK_LABEL
      non_optimized_performance_stat = (
          f'{currency}{self.nonoptimized_data.total_cpik:.2f}'
      )
      optimized_performance_title = summary_text.OPTIMIZED_CPIK_LABEL
      optimized_performance_stat = (
          f'{currency}{self.optimized_data.total_cpik:.2f}'
      )
      optimized_performance_diff = formatter.compact_number(diff, 2, currency)
    non_optimized_performance = formatter.StatsSpec(
        title=non_optimized_performance_title,
        stat=non_optimized_performance_stat,
    )
    optimized_performance = formatter.StatsSpec(
        title=optimized_performance_title,
        stat=optimized_performance_stat,
        delta=optimized_performance_diff,
    )

    inc_outcome_diff = (
        self.optimized_data.total_incremental_outcome
        - self.nonoptimized_data.total_incremental_outcome
    )
    inc_outcome_prefix = '+' if inc_outcome_diff > 0 else ''
    currency = currency if outcome == c.REVENUE else ''
    non_optimized_inc_outcome = formatter.StatsSpec(
        title=summary_text.NON_OPTIMIZED_INC_OUTCOME_LABEL.format(
            outcome=outcome
        ),
        stat=formatter.compact_number(
            n=self.nonoptimized_data.total_incremental_outcome,
            precision=0,
            currency=currency,
        ),
    )
    optimized_inc_outcome = formatter.StatsSpec(
        title=summary_text.OPTIMIZED_INC_OUTCOME_LABEL.format(outcome=outcome),
        stat=formatter.compact_number(
            n=self.optimized_data.total_incremental_outcome,
            precision=0,
            currency=currency,
        ),
        delta=inc_outcome_prefix
        + formatter.compact_number(inc_outcome_diff, 0, currency),
    )
    return [
        non_optimized_budget,
        optimized_budget,
        non_optimized_performance,
        optimized_performance,
        non_optimized_inc_outcome,
        optimized_inc_outcome,
    ]

  def _create_budget_allocation_section(self, currency: str) -> str:
    """Creates the HTML card snippet for the budget allocation section."""
    outcome = self._kpi_or_revenue
    card_spec = formatter.CardSpec(
        id=summary_text.BUDGET_ALLOCATION_CARD_ID,
        title=summary_text.BUDGET_ALLOCATION_CARD_TITLE,
    )
    spend_delta = formatter.ChartSpec(
        id=summary_text.SPEND_DELTA_CHART_ID,
        description=summary_text.SPEND_DELTA_CHART_INSIGHTS,
        chart_json=self.plot_spend_delta(currency).to_json(),
    )
    spend_allocation = formatter.ChartSpec(
        id=summary_text.SPEND_ALLOCATION_CHART_ID,
        chart_json=self.plot_budget_allocation().to_json(),
    )
    outcome_delta = formatter.ChartSpec(
        id=summary_text.OUTCOME_DELTA_CHART_ID,
        description=summary_text.OUTCOME_DELTA_CHART_INSIGHTS_FORMAT.format(
            outcome=outcome
        ),
        chart_json=self.plot_incremental_outcome_delta().to_json(),
    )
    spend_allocation_table = formatter.TableSpec(
        id=summary_text.SPEND_ALLOCATION_TABLE_ID,
        title=summary_text.SPEND_ALLOCATION_CHART_TITLE,
        column_headers=[
            summary_text.CHANNEL_LABEL,
            summary_text.NONOPTIMIZED_SPEND_LABEL,
            summary_text.OPTIMIZED_SPEND_LABEL,
        ],
        row_values=self._create_budget_allocation_table().values.tolist(),
    )

    return formatter.create_card_html(
        self.template_env,
        card_spec,
        summary_text.BUDGET_ALLOCATION_INSIGHTS,
        [spend_delta, spend_allocation, outcome_delta, spend_allocation_table],
    )

  def _create_budget_allocation_table(self) -> pd.DataFrame:
    """Creates a table of the non-optimized vs optimized spend allocation."""
    non_optimized = (
        self.nonoptimized_data[c.PCT_OF_SPEND]
        .to_dataframe()
        .reset_index()
        .rename(columns={c.PCT_OF_SPEND: c.NON_OPTIMIZED})
    )
    optimized = (
        self.optimized_data[c.PCT_OF_SPEND]
        .to_dataframe()
        .reset_index()
        .rename(columns={c.PCT_OF_SPEND: c.OPTIMIZED})
    )
    df = (
        non_optimized.merge(optimized, on=c.CHANNEL)
        .sort_values(by=c.OPTIMIZED, ascending=False)
        .reset_index(drop=True)
    )
    df[c.NON_OPTIMIZED] = df[c.NON_OPTIMIZED].apply(
        lambda x: f'{round(x * 100)}%'
    )
    df[c.OPTIMIZED] = df[c.OPTIMIZED].apply(lambda x: f'{round(x * 100)}%')
    return df

  def _create_response_curves_section(self) -> str:
    """Creates the HTML card snippet for the response curves section."""
    card_spec = formatter.CardSpec(
        id=summary_text.OPTIMIZED_RESPONSE_CURVES_CARD_ID,
        title=summary_text.OPTIMIZED_RESPONSE_CURVES_CARD_TITLE,
    )
    n_channels = min(len(self.optimized_data.channel), 6)
    response_curves = formatter.ChartSpec(
        id=summary_text.OPTIMIZED_RESPONSE_CURVES_CHART_ID,
        chart_json=self.plot_response_curves(
            n_top_channels=n_channels
        ).to_json(),
    )
    return formatter.create_card_html(
        self.template_env,
        card_spec,
        summary_text.OPTIMIZED_RESPONSE_CURVES_INSIGHTS_FORMAT.format(
            outcome=self._kpi_or_revenue,
        ),
        [response_curves],
    )


def _raise_if_changepoints(model_spec: spec.ModelSpec, name: str) -> None:
  """Raises an error if a model has changepoints, for surfaces without support.

  Some surfaces, such as `WeeklyOptimizationGrid`, assume that each channel has
  one effect, so their results would be wrong for a model with changepoints.
  They call this function before doing any work.

  Args:
    model_spec: The model spec of the model.
    name: The surface without support, as shown in the error message, for
      example "`WeeklyOptimizationGrid`".

  Raises:
    NotImplementedError: If the model has changepoints.
  """
  # The `Mapping` check is needed because tests often pass mock models, whose
  # attributes are always truthy.
  changepoints = model_spec.changepoints
  if isinstance(changepoints, Mapping) and changepoints:
    raise NotImplementedError(
        f'{name} does not support models with `changepoints` yet: its results'
        ' would not reflect the time-varying effects. Use'
        ' `BudgetOptimizer.optimize(changepoint_effect=...)` instead.'
    )


_Method = TypeVar('_Method', bound=Callable[..., Any])


def _with_changepoint_effect(method: _Method) -> _Method:
  """Runs a `BudgetOptimizer` method with a changepoint effect.

  The method's `changepoint_effect` argument is resolved by
  `BudgetOptimizer._use_changepoint_effect`, and every outcome that the method
  computes uses that effect for the channels with changepoints.

  Args:
    method: A `BudgetOptimizer` method with a keyword-only `changepoint_effect`
      argument.

  Returns:
    The method, with its `changepoint_effect` resolved.
  """

  @functools.wraps(method)
  def wrapper(
      self: 'BudgetOptimizer',
      *args: Any,
      changepoint_effect: _ChangepointEffectArg | None = None,
      **kwargs: Any,
  ) -> Any:
    # pylint: disable=protected-access
    with self._use_changepoint_effect(changepoint_effect) as effect:
      # pylint: enable=protected-access
      return method(self, *args, changepoint_effect=effect, **kwargs)

  return wrapper  # pyrefly: ignore[bad-return]


class BudgetOptimizer:
  """Runs and outputs budget optimization scenarios on your model.

  Finds the optimal budget allocation that maximizes outcome based on various
  scenarios where the budget, data, and constraints can be customized. The
  results can be viewed as plots and as an HTML summary output page.
  """

  def __init__(
      self,
      # TODO: Remove deprecated meridian parameter.
      meridian: model.Meridian | None = None,
      *,
      analyzer: analyzer_module.Analyzer | None = None,
  ):
    """Initializes the Budget Optimizer based on the model data and params.

    Args:
      meridian: Media mix model with the raw data from the model fitting.
      analyzer: The analyzer bound to the model. If `analyzer` is an `Analyzer`
        subclass that overrides how incremental outcome is computed, for example
        to include indirect effects through a mediator, the optimization grid
        for media channels is built by calling its `incremental_outcome` method
        for each spend level. The optimal allocation then includes the override,
        but creating the grid is slower.
    """
    # TODO: Throw a deprecation warning for meridian.

    if analyzer is not None:
      self._analyzer = analyzer
      self._meridian = meridian
    elif meridian is not None:
      self._analyzer = analyzer_module.Analyzer(
          model_context=meridian.model_context,
          inference_data=meridian.inference_data,
      )
      self._meridian = meridian
    else:
      raise ValueError('Either `analyzer` or `meridian` must be provided.')

  @contextlib.contextmanager
  def _use_changepoint_effect(
      self, effect: _ChangepointEffectArg | None
  ) -> Iterator[_ChangepointEffectArg | None]:
    """Uses `effect` for the channels with changepoints inside the `with` block.

    Args:
      effect: The effect that the channels with changepoints use, or a mapping
        from channel names to `changepoint_effects.Interval`, where each
        channel uses its own interval and the other channels with changepoints
        use `changepoint_effects.Latest()`. `None` means
        `changepoint_effects.Latest()`.

    Yields:
      The effect used: `effect` (a read-only copy for a mapping),
      `changepoint_effects.Latest()` for `None`, or `None` for a model without
      changepoints, where every effect gives the same results.

    Raises:
      TypeError: If `effect` isn't a changepoint effect or a mapping from
        channel names to `changepoint_effects.Interval`.
      ValueError: If the date of an `Interval` isn't in the training data, or
        if the mapping has channels without changepoints.
    """
    # pylint: disable=protected-access
    if effect is not None:
      effect = changepoint_effects._check_effect(effect)
    # Mock analyzers in tests may lack the attribute or have a truthy one.
    has_changepoints = getattr(self._analyzer, '_has_changepoints', False)
    if not (isinstance(has_changepoints, bool) and has_changepoints):
      yield None
      return
    if effect is None:
      effect = changepoint_effects.Latest()
    with self._analyzer._use_changepoint_effect(effect):
      # Fails early if the effect isn't defined for the model, for example for
      # a date outside the training data.
      self._analyzer._changepoint_time_indices(None)
      yield effect
    # pylint: enable=protected-access

  def _validate_model_fit(self, use_posterior: bool):
    """Validates that the model is fit."""
    dist_type = c.POSTERIOR if use_posterior else c.PRIOR
    if dist_type not in self._analyzer.inference_data.groups():
      raise common_errors.NotFittedModelError(
          'Running budget optimization scenarios requires fitting the model.'
      )

  def _raise_warning_if_slope_m_greater_than_one(self, use_posterior: bool):
    """Raises a warning if the `slope_m` distribution contains values > 1.

    A Hill `slope` parameter greater than one is a necessary (but not
    sufficient) condition for the response curve to be non-concave. The
    optimization algorithm assumes concave response curves and may not find the
    global optimum otherwise. Only media channels using Hill saturation are
    considered, since `slope_m` is not used for linear channels.

    Args:
      use_posterior: Whether the posterior (or prior) distribution is checked.
    """
    m_context = self._analyzer.model_context
    n_media_channels = m_context.n_media_channels
    if n_media_channels == 0:
      return
    dist_type = c.POSTERIOR if use_posterior else c.PRIOR
    dist = getattr(self._analyzer.inference_data, dist_type)
    if c.SLOPE_M not in dist.data_vars:
      return
    is_hill_mask = np.asarray(
        equations.ModelEquations(m_context).get_saturation_mask(
            m_context.saturation_spec.media, n_media_channels
        ),
        dtype=bool,
    )
    slope_m = np.asarray(dist[c.SLOPE_M].values, dtype=np.float64)
    if np.any(slope_m[..., is_hill_mask] > 1):
      warnings.warn(
          'Optimizer may not find the global optimum due to potentially'
          f' non-concave response curves: the {dist_type} distribution of'
          ' `slope_m` contains values greater than 1. This issue can be avoided'
          ' by using a prior on `slope_m` that does not have probability mass'
          ' for values greater than one.'
      )

  @_with_changepoint_effect
  def optimize(
      self,
      new_data: tensors.DataTensors | None = None,
      use_posterior: bool = True,
      selected_geos: Sequence[str] | None = None,
      # TODO: Remove this argument.
      selected_times: tuple[str | None, str | None] | None = None,
      start_date: tc.Date = None,
      end_date: tc.Date = None,
      fixed_budget: bool = True,
      budget: float | None = None,
      pct_of_spend: Sequence[float] | None = None,
      spend_constraint_lower: _SpendConstraint | None = None,
      spend_constraint_upper: _SpendConstraint | None = None,
      target_roi: float | None = None,
      target_mroi: float | None = None,
      gtol: float = 0.0001,
      # TODO:
      # merging use_optimal_frequency and max_frequency into a single argument.
      use_optimal_frequency: bool = True,
      max_frequency: float | None = None,
      use_kpi: bool = False,
      confidence_level: float = c.DEFAULT_CONFIDENCE_LEVEL,
      batch_size: int = c.DEFAULT_BATCH_SIZE,
      optimization_grid: OptimizationGrid | None = None,
      *,
      changepoint_effect: (
          changepoint_effects.Latest
          | changepoint_effects.History
          | changepoint_effects.Interval
          | Mapping[str, changepoint_effects.Interval]
          | None
      ) = None,
  ) -> OptimizationResults:
    """Finds the optimal budget allocation that maximizes outcome.

    Define B to be the historical spend of a channel within `selected_geos` and
    between `start_date` and `end_date`. When the optimization assigns a new
    budget N to this channel, the historical media units for each geo and time
    period are assumed to scale by the ratio N / B. Media units prior to
    `selected_times` are also scaled by N / B. The incremental outcome of each
    channel is aggregated over `selected_geos` and between `start_date` and
    `end_date`.

    The incremental outcome includes the (lagged) amount generated between
    `start_date` and `end_date` by media executed prior to `start_date`, but it
    excludes the (lagged) amount generated after `end_date` by media executed
    between `start_date` and `end_date`. This definition does not require any
    assumptions about media execution levels, media costs, or revenue per kpi
    for time periods after `end_date`.

    These assumptions are equivalent to assuming that for each channel, neither
    the flighting pattern nor the cost per media unit depend on the overall
    budget assigned to that channel.

    The following optimization parameters are assigned default values based on
    the model input data:
    1. Flighting pattern. This is the relative allocation of a channel's media
      units across geos and time periods. By default, the historical flighting
      pattern is used. The default can be overridden by passing
      `new_data.media`. The flighting pattern is held constant during
      optimization and does not depend on the overall budget assigned to the
      channel.
    2. Cost per media unit. By default, the historical spend divided by
      historical media units is used. This can optionally vary by geo or time
      period or both depending on whether the spend data has geo and time
      dimensions. The default can be overridden by passing `new_data.spend`.
      The cost per media unit is held constant during optimization and does not
      depend on the overall budget assigned to the channel.
    3. Center of the spend box constraint for each channel. By default, the
      historical percentage of spend within `selected_geos` and between
      `start_date` and `end_date` is used. This can be overridden by passing
      `pct_of_spend`.
    4. Total budget to be allocated (for fixed budget scenarios only). By
      default, the historical spend within `selected_geos` and between
      `start_date` and `end_date` is used. This can be overridden by passing
      `budget`.

    Passing `new_data.media` (or `new_data.reach` or `new_data.frequency`) will
    override both the flighting pattern and cost per media unit. Passing
    `new_data.spend` (or `new_data.rf_spend`) will only override the cost per
    media unit.

    If `start_date` or `end_date` is specified, these values must be selected
    from `new_data.time` (if provided) or from `Meridian.n_times` (if
    `new_data.time` is not provided). The `start_date` and `end_date` default to
    the first and last time periods, respectively.

    Args:
      new_data: An optional `DataTensors` container with optional tensors:
        `media`, `reach`, `frequency`, `media_spend`, `rf_spend`,
        `revenue_per_kpi`, and `time`. If `None`, the original tensors from the
        Meridian object are used. If `new_data` is provided, the optimization is
        run on the versions of the tensors in `new_data` and the original
        versions of all the remaining tensors. If any of the tensors in
        `new_data` is provided with a different number of time periods than in
        `InputData`, then all tensors must be provided with the same number of
        time periods and the `time` tensor must be provided. In this case, spend
        tensors must be provided with `geo` and `time` granularity. If
        `use_optimal_frequency` is `True`, `new_data.frequency` does not need to
        be provided and is ignored. The optimal frequency is used instead.
      use_posterior: Boolean. If `True`, then the budget is optimized based on
        the posterior distribution of the model. Otherwise, the prior
        distribution is used.
      selected_geos: Optional list containing a subset of geos to include. By
        default, all geos are included. The selected geos should match those in
        `InputData.geo`.
      selected_times: Deprecated. Tuple containing the start and end time
        dimension coordinates for the duration to run the optimization on. Use
        `start_date` and `end_date` instead.
      start_date: Optional start date selector, *inclusive*, in _yyyy-mm-dd_
        format. Default is the first time period of `Meridian.InputData.time` if
        `new_data` is not provided; otherwise it is the first time period of
        `new_data.time`.
      end_date: Optional end date selector, *inclusive*, in _yyyy-mm-dd_ format.
        Default is the last time period of `Meridian.InputData.time` if
        `new_data` is not provided; otherwise it is the last time period of
        `new_data.time`.
      fixed_budget: Boolean indicating whether it's a fixed budget optimization
        or flexible budget optimization. Defaults to `True`. If `False`, must
        specify either `target_roi` or `target_mroi`.
      budget: Number indicating the total budget for the fixed budget scenario.
        Defaults to the historical budget.
      pct_of_spend: Numeric list of size `n_paid_channels` containing the
        percentage allocation for spend for all media and RF channels. The order
        must match `(InputData.media + InputData.reach)` with values between 0
        and 1, summing to 1. By default, the historical allocation is used.
        Budget and allocation are used in conjunction to determine the
        non-optimized media-level spend, which is used to calculate the
        non-optimized performance metrics (for example, ROI) and construct the
        feasible range of media-level spend with the spend constraints. Consider
        using `InputData.get_paid_channels_argument_builder()` to construct this
        argument.
      spend_constraint_lower: Numeric list of size `n_paid_channels` or float
        (same constraint for all channels) indicating the lower bound of
        media-level spend. If given as a channel-indexed array, the order must
        match `(InputData.media + InputData.reach)`. The lower bound of
        media-level spend is `(1 - spend_constraint_lower) * budget *
        allocation`. The value must be between 0 and 1. Defaults to `0.3` for
        fixed budget and `1` for flexible. Consider using
        `InputData.get_paid_channels_argument_builder()` to construct this
        argument.
      spend_constraint_upper: Numeric list of size `n_paid_channels` or float
        (same constraint for all channels) indicating the upper bound of
        media-level spend. If given as a channel-indexed array, the order must
        match `(InputData.media + InputData.reach)`. The upper bound of
        media-level spend is `(1 + spend_constraint_upper) * budget *
        allocation`. Defaults to `0.3` for fixed budget and `1` for flexible.
        Consider using `InputData.get_paid_channels_argument_builder()` to
        construct this argument.
      target_roi: Float indicating the target ROI constraint. Only used for
        flexible budget scenarios. The budget is constrained to when the ROI of
        the total spend hits `target_roi`.
      target_mroi: Float indicating the target marginal ROI constraint. Only
        used for flexible budget scenarios. The budget is constrained to when
        the marginal ROI of the total spend hits `target_mroi`.
      gtol: Float indicating the acceptable relative error for the budget used
        in the grid setup. The budget will be rounded by `10^n`, where `n` is
        the smallest integer such that `(budget - rounded_budget)` is less than
        or equal to `(budget * gtol)`. `gtol` must be less than 1.
      use_optimal_frequency: If `True`, uses `optimal_frequency` calculated by
        trained Meridian model for optimization. If `False`, uses historical
        frequency or `new_data.frequency` if provided.
      max_frequency: Float indicating the frequency upper bound for the optimal
        frequency search space. If `None` when `use_optimal_frequency` is
        `True`, the max frequency of the input data is used. If
        `use_optimal_frequency` is `False`, `max_frequency` is ignored.
      use_kpi: If `True`, runs the optimization on KPI. Defaults to revenue.
      confidence_level: The threshold for computing the confidence intervals.
      batch_size: Maximum draws per chain in each batch. The calculation is run
        in batches to avoid memory exhaustion. If a memory error occurs, try
        reducing `batch_size`. The calculation will generally be faster with
        larger `batch_size` values.
      optimization_grid: An `OptimizationGrid` object containing the grid
        information. Grid creating is a time consuming part of optimization.
        Creating one grid and running various optimizations on it can save time.
        If `None` or grid doesn't match the optimization arguments, a new grid
        will be created.
      changepoint_effect: The effect that the channels with changepoints use
        (see `ModelSpec.changepoints`). `changepoint_effects.Latest()` uses the
        effect of each channel's latest interval for every time period.
        `changepoint_effects.History()` uses each time period's own effect and
        is only defined for time periods in the training data.
        `changepoint_effects.Interval(date=...)` uses the effect of the interval
        that contains `date` for every time period. A mapping from channel names
        to `changepoint_effects.Interval` gives each channel its own interval.
        Channels with changepoints omitted from the mapping use
        `changepoint_effects.Latest()`. The effect applies to every outcome that
        the optimization reports: the optimization grid, the incremental
        outcome, ROI, marginal ROI, and CPIK before and after optimization, the
        response curves, and the optimal frequency. If `None`,
        `changepoint_effects.Latest()` is used. For a model without
        changepoints, every option gives the same results.

    Returns:
      An `OptimizationResults` object containing optimized budget allocation
      datasets, along with some of the intermediate values used to derive them.
    """
    if selected_times is not None:
      warnings.warn(
          '`selected_times` is deprecated. Please use `start_date` and'
          ' `end_date` instead.',
          DeprecationWarning,
          stacklevel=2,
      )
      deprecated_start_date, deprecated_end_date = selected_times
      start_date = start_date or deprecated_start_date
      end_date = end_date or deprecated_end_date

    _validate_budget(
        fixed_budget=fixed_budget,
        budget=budget,
        target_roi=target_roi,
        target_mroi=target_mroi,
    )
    spend_constraint_default = (
        c.SPEND_CONSTRAINT_DEFAULT_FIXED_BUDGET
        if fixed_budget
        else c.SPEND_CONSTRAINT_DEFAULT_FLEXIBLE_BUDGET
    )
    if spend_constraint_lower is None:
      spend_constraint_lower = spend_constraint_default
    if spend_constraint_upper is None:
      spend_constraint_upper = spend_constraint_default
    use_grid_arg = optimization_grid is not None and self._validate_grid(
        new_data=new_data,
        use_posterior=use_posterior,
        selected_geos=selected_geos,
        start_date=start_date,
        end_date=end_date,
        budget=budget,
        pct_of_spend=pct_of_spend,
        spend_constraint_lower=spend_constraint_lower,
        spend_constraint_upper=spend_constraint_upper,
        gtol=gtol,
        use_optimal_frequency=use_optimal_frequency,
        max_frequency=max_frequency,
        use_kpi=use_kpi,
        optimization_grid=optimization_grid,
        changepoint_effect=changepoint_effect,
    )
    if optimization_grid is None or not use_grid_arg:
      optimization_grid = self.create_optimization_grid(
          new_data=new_data,
          selected_geos=selected_geos,
          start_date=start_date,
          end_date=end_date,
          budget=budget,
          pct_of_spend=pct_of_spend,
          spend_constraint_lower=spend_constraint_lower,
          spend_constraint_upper=spend_constraint_upper,
          gtol=gtol,
          use_posterior=use_posterior,
          use_kpi=use_kpi,
          use_optimal_frequency=use_optimal_frequency,
          max_frequency=max_frequency,
          batch_size=batch_size,
          changepoint_effect=changepoint_effect,
      )

    if fixed_budget:
      scenario = FixedBudgetScenario(total_budget=budget)
    elif target_roi:
      scenario = FlexibleBudgetScenario(
          target_metric=c.ROI, target_value=target_roi
      )
    else:
      scenario = FlexibleBudgetScenario(
          target_metric=c.MROI, target_value=target_mroi  # pyrefly: ignore[bad-argument-type]
      )
    spend = optimization_grid.optimize(
        scenario=scenario,
        pct_of_spend=pct_of_spend,
        spend_constraint_lower=spend_constraint_lower,
        spend_constraint_upper=spend_constraint_upper,
    )

    use_historical_budget = budget is None or np.isclose(
        budget, np.sum(optimization_grid.historical_spend)
    )
    new_data = new_data or tensors.DataTensors()
    nonoptimized_data = self._create_budget_dataset(
        new_data=new_data.filter_fields(c.PAID_DATA + (c.TIME,)),
        use_posterior=use_posterior,
        use_kpi=use_kpi,
        hist_spend=optimization_grid.historical_spend,
        spend=spend.non_optimized,
        selected_geos=selected_geos,
        start_date=start_date,
        end_date=end_date,
        confidence_level=confidence_level,
        batch_size=batch_size,
        use_historical_budget=use_historical_budget,
    )
    if optimization_grid.optimal_frequency is None:
      nonoptimized_data_with_optimal_freq = nonoptimized_data
    else:
      nonoptimized_data_with_optimal_freq = self._create_budget_dataset(
          new_data=new_data.filter_fields(c.PAID_DATA + (c.TIME,)),
          use_posterior=use_posterior,
          use_kpi=use_kpi,
          hist_spend=optimization_grid.historical_spend,
          spend=spend.non_optimized,
          selected_geos=selected_geos,
          start_date=start_date,
          end_date=end_date,
          optimal_frequency=optimization_grid.optimal_frequency,  # pyrefly: ignore[bad-argument-type]
          confidence_level=confidence_level,
          batch_size=batch_size,
          use_historical_budget=use_historical_budget,
      )
    constraints = {
        c.FIXED_BUDGET: fixed_budget,
    }
    if target_roi:
      constraints[c.TARGET_ROI] = target_roi  # pyrefly: ignore[unsupported-operation]
    elif target_mroi:
      constraints[c.TARGET_MROI] = target_mroi  # pyrefly: ignore[unsupported-operation]
    optimized_data = self._create_budget_dataset(
        new_data=new_data.filter_fields(c.PAID_DATA + (c.TIME,)),
        use_posterior=use_posterior,
        use_kpi=use_kpi,
        hist_spend=optimization_grid.historical_spend,
        spend=spend.optimized,
        selected_geos=selected_geos,
        start_date=start_date,
        end_date=end_date,
        optimal_frequency=optimization_grid.optimal_frequency,  # pyrefly: ignore[bad-argument-type]
        attrs=constraints,
        confidence_level=confidence_level,
        batch_size=batch_size,
        use_historical_budget=use_historical_budget,
    )

    if not fixed_budget:
      _raise_warning_if_target_constraints_not_met(
          target_roi=target_roi,
          target_mroi=target_mroi,
          optimized_data=optimized_data,
      )

    spend_ratio = np.divide(
        spend.non_optimized,
        optimization_grid.historical_spend,
        out=np.zeros_like(optimization_grid.historical_spend, dtype=float),
        where=optimization_grid.historical_spend != 0,
    )
    n_paid_channels = len(
        self._analyzer.model_context.input_data.get_all_paid_channels()
    )
    spend_bounds = _get_spend_bounds(
        n_channels=n_paid_channels,
        spend_constraint_lower=spend_constraint_lower,
        spend_constraint_upper=spend_constraint_upper,
    )

    return OptimizationResults(
        new_data=new_data,
        meridian=self._meridian,
        analyzer=self._analyzer,
        spend_ratio=spend_ratio,
        spend_bounds=spend_bounds,
        _nonoptimized_data=nonoptimized_data,
        _nonoptimized_data_with_optimal_freq=nonoptimized_data_with_optimal_freq,
        _optimized_data=optimized_data,
        _optimization_grid=optimization_grid,
    )

  def create_optimization_tensors(
      self,
      time: Sequence[str] | backend.Tensor,
      cpmu: backend.Tensor | None = None,
      media: backend.Tensor | None = None,
      media_spend: backend.Tensor | None = None,
      cprf: backend.Tensor | None = None,
      rf_impressions: backend.Tensor | None = None,
      frequency: backend.Tensor | None = None,
      rf_spend: backend.Tensor | None = None,
      revenue_per_kpi: backend.Tensor | None = None,
      use_optimal_frequency: bool = True,
  ) -> tensors.DataTensors:
    """Creates a `DataTensors` object for optimization from CPM and flighting data.

    CPM is broken down into cost per media unit, `cpmu`, for the media channels
    and cost per impression (reach * frequency), `cprf`, for the reach and
    frequency channels.

    The flighting pattern can be specified as the spend flighting or the media
    units flighting pattern at the time or geo and time granularity. If data is
    passed without a geo dimension, then the values are interpreted as
    national-level totals. If the model is a geo-level model, then the values
    are allocated across geos based on the population used in the model.

    Below are the different combinations of tensors that can be provided:
      For media:
      1) `media`, `cpmu` (media units flighting pattern)
      2) `media_spend`, `cpmu` (spend flighting pattern)

      For R&F:
      If `use_optimal_frequency=True`, `frequency` should not be provided.
      Frequency input is not required for the optimization, so the new
      `DataTensors` object will be created with `frequency` arbitrarily set to
      1 and `reach=rf_impressions`.
      1) `rf_impressions`, `cprf` (impressions flighting pattern)
      2) `rf_spend`, `cprf` (spend flighting pattern)

      If `use_optimal_frequency=False`:
      1) `rf_impressions`, `frequency`, `cprf` (impressions flighting pattern)
      2) `rf_spend`, `frequency`, `cprf` (spend flighting pattern)


    Args:
      time: A sequence or tensor of time coordinates in the "YYYY-mm-dd" string
        format.
      cpmu: A tensor of cost per media unit with dimensions
        `(n_media_channels)`, `(T, n_media_channels)`, or `(n_geos, T,
        n_media_channels)` for any time dimension `T`.
      media: An optional tensor of media unit values with dimensions `(T,
        n_media_channels)` or `(n_geos, T, n_media_channels)` for any time
        dimension `T`.
      media_spend: A tensor of media spend values with dimensions `(T,
        n_media_channels)` or `(n_geos, T, n_media_channels)` for any time
        dimension `T`.
      cprf: A tensor of cost per impression (reach * frequency) with dimensions
        `(n_rf_channels)`, `(T, n_rf_channels)`, or `(n_geos, T, n_rf_channels)`
        for any time dimension `T`.
      rf_impressions: A tensor of impressions (reach * frequency) values with
        dimensions `(T, n_rf_channels)` or `(n_geos, T, n_rf_channels)` for any
        time dimension `T`.
      frequency: A tensor of frequency values with dimensions `(n_rf_channels)`,
        `(T, n_rf_channels)` or `(n_geos, T, n_rf_channels)` for any time
        dimension `T`. If `use_optimal_frequency=True`, then this tensor should
        not be provided and the optimal frequency will be calculated and used.
      rf_spend: A tensor of rf spend values with dimensions `(T, n_rf_channels)`
        or `(n_geos, T, n_rf_channels)` for any time dimension `T`.
      revenue_per_kpi: A tensor of revenue per KPI values with dimensions `()`,
        `(T)`, or `(n_geos, T)` for any time dimension `T`.
      use_optimal_frequency: Boolean. If `True`, the optimal frequency will be
        used in the optimization and a frequency value should not be provided.
        In this case, `reach=rf_impressions` and `frequency=1` (by arbitrary
        convention) in the new data. If `False`, the frequency value must be
        provided.

    Returns:
      A `DataTensors` object with optional tensors `media`, `reach`,
      `frequency`, `media_spend`, `rf_spend`, `revenue_per_kpi`, and `time`.
    """
    n_times = time.shape[0] if isinstance(time, backend.Tensor) else len(time)
    n_geos = self._analyzer.model_context.n_geos
    self._validate_optimization_tensors(
        expected_n_geos=n_geos,
        expected_n_times=n_times,
        cpmu=cpmu,
        cprf=cprf,
        media=media,
        rf_impressions=rf_impressions,
        frequency=frequency,
        media_spend=media_spend,
        rf_spend=rf_spend,
        revenue_per_kpi=revenue_per_kpi,
        use_optimal_frequency=use_optimal_frequency,
    )

    tensors_dict = {}
    if media is not None:
      cpmu = _expand_tensor(cpmu, (n_geos, n_times, media.shape[-1]))  # pyrefly: ignore[bad-argument-type]
      tensors_dict[c.MEDIA] = self._allocate_tensor_by_population(media)
      tensors_dict[c.MEDIA_SPEND] = tensors_dict[c.MEDIA] * cpmu
    if media_spend is not None:
      cpmu = _expand_tensor(cpmu, (n_geos, n_times, media_spend.shape[-1]))  # pyrefly: ignore[bad-argument-type]
      tensors_dict[c.MEDIA_SPEND] = self._allocate_tensor_by_population(
          media_spend
      )
      tensors_dict[c.MEDIA] = tensors_dict[c.MEDIA_SPEND] / cpmu
    if rf_impressions is not None:
      shape = (n_geos, n_times, rf_impressions.shape[-1])
      cprf = _expand_tensor(cprf, shape)  # pyrefly: ignore[bad-argument-type]
      allocated_impressions = self._allocate_tensor_by_population(
          rf_impressions
      )
      tensors_dict[c.RF_SPEND] = allocated_impressions * cprf
      if use_optimal_frequency:
        frequency = backend.ones_like(allocated_impressions)
      tensors_dict[c.FREQUENCY] = _expand_tensor(frequency, shape)  # pyrefly: ignore[bad-argument-type]
      tensors_dict[c.REACH] = backend.divide_no_nan(
          allocated_impressions, tensors_dict[c.FREQUENCY]
      )
    if rf_spend is not None:
      shape = (n_geos, n_times, rf_spend.shape[-1])
      cprf = _expand_tensor(cprf, shape)  # pyrefly: ignore[bad-argument-type]
      tensors_dict[c.RF_SPEND] = self._allocate_tensor_by_population(rf_spend)
      impressions = backend.divide_no_nan(tensors_dict[c.RF_SPEND], cprf)
      if use_optimal_frequency:
        frequency = backend.ones_like(impressions)
      tensors_dict[c.FREQUENCY] = _expand_tensor(frequency, shape)  # pyrefly: ignore[bad-argument-type]
      tensors_dict[c.REACH] = backend.divide_no_nan(
          impressions, tensors_dict[c.FREQUENCY]
      )
    if revenue_per_kpi is not None:
      tensors_dict[c.REVENUE_PER_KPI] = _expand_tensor(
          revenue_per_kpi, (n_geos, n_times)
      )
    tensors_dict[c.TIME] = time
    return tensors.DataTensors(**tensors_dict)

  def _validate_grid(
      self,
      new_data: tensors.DataTensors | None,
      use_posterior: bool,
      selected_geos: Sequence[str] | None,
      start_date: tc.Date,
      end_date: tc.Date,
      budget: float | None,
      pct_of_spend: Sequence[float] | None,
      spend_constraint_lower: _SpendConstraint,
      spend_constraint_upper: _SpendConstraint,
      gtol: float,
      use_optimal_frequency: bool,
      max_frequency: float | None,
      use_kpi: bool,
      optimization_grid: OptimizationGrid,
      changepoint_effect: _ChangepointEffectArg | None,
  ) -> bool:
    """Checks if the grid is valid for the optimization scenario."""

    if use_posterior != optimization_grid.use_posterior:
      warnings.warn(
          'Given optimization grid was created with `use_posterior` ='
          f' {optimization_grid.use_posterior}, but optimization was called'
          f' with `use_posterior` = {use_posterior}. A new grid will be'
          ' created.'
      )
      return False

    if use_kpi != optimization_grid.use_kpi:
      warnings.warn(
          'Given optimization grid was created with `use_kpi` ='
          f' {optimization_grid.use_kpi}, but optimization was called'
          f' with `use_kpi` = {use_kpi}. A new grid will be'
          ' created.'
      )
      return False

    if use_optimal_frequency != optimization_grid.use_optimal_frequency:
      warnings.warn(
          'Given optimization grid was created with `use_optimal_frequency` ='
          f' {optimization_grid.use_optimal_frequency}, but optimization was'
          f' called with `use_optimal_frequency` = {use_optimal_frequency}. A'
          ' new grid will be created.'
      )
      return False

    if max_frequency != optimization_grid.max_frequency:
      warnings.warn(
          'Given optimization grid was created with `use_optimal_frequency` ='
          f' {optimization_grid.max_frequency}, but optimization was'
          f' called with `max_frequency` = {max_frequency}. A'
          ' new grid will be created.'
      )
      return False

    grid_changepoint_effect = optimization_grid.changepoint_effect
    if changepoint_effect != grid_changepoint_effect:
      # pylint: disable=protected-access
      warnings.warn(
          'Given optimization grid was created with `changepoint_effect` ='
          f' {changepoint_effects._describe(grid_changepoint_effect)}, but'
          ' optimization was called with `changepoint_effect` ='
          f' {changepoint_effects._describe(changepoint_effect)}. A new grid'
          ' will be created.'
      )
      # pylint: enable=protected-access
      return False
    if new_data is None:
      new_data = tensors.DataTensors()
    required_tensors = c.PERFORMANCE_DATA + (c.TIME,)
    filled_data = new_data.validate_and_fill_missing_data(
        required_tensors_names=required_tensors,
        model_context=self._analyzer.model_context,
    )
    assert filled_data.time is not None
    time_array = filled_data.time
    first_date = tc.normalize_date(time_array[0])
    last_date = tc.normalize_date(time_array[-1])

    normalized_start_date = tc.normalize_date(start_date) or first_date
    normalized_start_date_grid = (
        tc.normalize_date(optimization_grid.start_date) or first_date
    )
    normalized_end_date = tc.normalize_date(end_date) or last_date
    normalized_end_date_grid = (
        tc.normalize_date(optimization_grid.end_date) or last_date
    )
    if (
        normalized_start_date != normalized_start_date_grid
        or normalized_end_date != normalized_end_date_grid
    ):
      warnings.warn(
          'Given optimization grid was created with `start_date` ='
          f' {normalized_start_date_grid} and `end_date` ='
          f' {normalized_end_date_grid}, but optimization was called with'
          f' `start_date` = {normalized_start_date} and `end_date` ='
          f' {normalized_end_date}. A new grid will be created.'
      )
      return False
    paid_channels = (
        self._analyzer.model_context.input_data.get_all_paid_channels()
    )
    if not np.array_equal(paid_channels, optimization_grid.channels):
      warnings.warn(
          'Given optimization grid was created with `channels` ='
          f' {optimization_grid.channels}, but optimization request was'
          f' resolved with `channels` = {paid_channels}. A new grid will be'
          ' created.'
      )
      return False

    s_geos = sorted(selected_geos or [])
    g_geos = sorted(optimization_grid.selected_geos or [])
    if s_geos != g_geos:
      warnings.warn(
          'Given optimization grid was created with `selected_geos` ='
          f' {optimization_grid.selected_geos}, but optimization request was'
          f' called with `selected_geos` = {selected_geos}. A new grid will be'
          ' created.'
      )
      return False

    grid_fingerprint = optimization_grid._data_fingerprint  # pylint: disable=protected-access
    if (
        grid_fingerprint is not None
        and grid_fingerprint != _data_fingerprint(filled_data)
    ):
      warnings.warn(
          'Given optimization grid was created from different data (e.g. media'
          ' impressions, reach, frequency, spend or `revenue_per_kpi`) than the'
          ' optimization request uses. A new grid will be created.'
      )
      return False

    n_channels = len(optimization_grid.channels)
    selected_times = _expand_selected_times(
        model_context=self._analyzer.model_context,
        start_date=start_date,
        end_date=end_date,
        new_data=new_data,
    )
    hist_spend = self._analyzer.get_aggregated_spend(
        new_data=filled_data.filter_fields(c.PAID_CHANNELS + c.SPEND_DATA),
        selected_times=selected_times,
        include_media=self._analyzer.model_context.n_media_channels > 0,
        include_rf=self._analyzer.model_context.n_rf_channels > 0,
    ).data
    budget = budget or np.sum(hist_spend)
    valid_pct_of_spend = _validate_pct_of_spend(
        n_channels=n_channels,
        hist_spend=hist_spend,
        pct_of_spend=pct_of_spend,
    )
    spend = budget * valid_pct_of_spend
    optimization_lower_bound, optimization_upper_bound = (
        get_optimization_bounds(
            n_channels=n_channels,
            spend=spend,
            round_factor=optimization_grid.round_factor,
            spend_constraint_lower=spend_constraint_lower,
            spend_constraint_upper=spend_constraint_upper,
        )
    )
    try:
      optimization_grid.check_optimization_bounds(
          lower_bound=optimization_lower_bound,
          upper_bound=optimization_upper_bound,
      )
    except ValueError as e:
      warnings.warn(
          'Optimization called with bounds that are not within the grid. A new'
          f' grid will be created. Error message: {str(e)}'
      )
      return False

    round_factor = get_round_factor(budget, gtol)
    if round_factor != optimization_grid.round_factor:
      warnings.warn(
          'Optimization accuracy may suffer owing to budget level differences.'
          ' Consider creating a new grid with smaller `gtol` if you intend to'
          ' shrink total budget significantly across optimization runs.'
          ' It is only a problem when you use a much smaller budget, '
          ' for which the intended step size is smaller.'
      )

    return True

  @_with_changepoint_effect
  def create_optimization_grid(
      self,
      new_data: xr.Dataset | None = None,
      use_posterior: bool = True,
      selected_geos: Sequence[str] | None = None,
      # TODO: Remove this argument.
      selected_times: tuple[str | None, str | None] | None = None,
      start_date: tc.Date = None,
      end_date: tc.Date = None,
      budget: float | None = None,
      pct_of_spend: Sequence[float] | None = None,
      spend_constraint_lower: _SpendConstraint = c.SPEND_CONSTRAINT_DEFAULT,
      spend_constraint_upper: _SpendConstraint = c.SPEND_CONSTRAINT_DEFAULT,
      gtol: float = 0.0001,
      use_optimal_frequency: bool = True,
      max_frequency: float | None = None,
      use_kpi: bool = False,
      batch_size: int = c.DEFAULT_BATCH_SIZE,
      *,
      changepoint_effect: (
          changepoint_effects.Latest
          | changepoint_effects.History
          | changepoint_effects.Interval
          | Mapping[str, changepoint_effects.Interval]
          | None
      ) = None,
  ) -> OptimizationGrid:
    """Creates an `OptimizationGrid` for optimization.

    If `start_date` or `end_date` is specified, then the default values are
    inferred based on the subset of time periods specified. Both start and end
    time selectors should align with the Meridian time dimension coordinates in
    the underlying model if optimizing the original data. If `new_data` is
    provided with a different number of time periods than in `InputData`, then
    the start and end time coordinates must match the time dimensions in
    `new_data.time`. By default, all time periods are used. Either start or
    end time component can be `None` to represent the first or the last time
    coordinate, respectively.

    Args:
      new_data: An optional `DataTensors` container with optional tensors:
        `media`, `reach`, `frequency`, `media_spend`, `rf_spend`,
        `revenue_per_kpi`, and `time`. If `None`, the original tensors from the
        Meridian object are used. If `new_data` is provided, the grid is created
        using the versions of the tensors in `new_data` and the original
        versions of all the remaining tensors. If any of the tensors in
        `new_data` is provided with a different number of time periods than in
        `InputData`, then all tensors must be provided with the same number of
        time periods and the `time` tensor must be provided.
      use_posterior: Boolean. If `True`, then the incremental outcome is derived
        from the posterior distribution of the model. Otherwise, the prior
        distribution is used.
      selected_geos: Optional list containing a subset of geos to include. By
        default, all geos are included. The selected geos should match those in
        `InputData.geo`.
      selected_times: Deprecated. Tuple containing the start and end time
        dimension coordinates. Use `start_date` and `end_date` instead.
      start_date: Optional start date selector, *inclusive*, in _yyyy-mm-dd_
        format. Default is `None`, i.e. the first time period.
      end_date: Optional end date selector, *inclusive*, in _yyyy-mm-dd_ format.
        Default is `None`, i.e. the last time period.
      budget: Number indicating the total budget for the fixed budget scenario.
        Defaults to the historical budget.
      pct_of_spend: Numeric list of size `n_paid_channels` containing the
        percentage allocation for spend for all media and RF channels. The order
        must match `(InputData.media + InputData.reach)` with values between 0
        and 1, summing to 1. By default, the historical allocation is used.
        Budget and allocation are used in conjunction to determine the
        non-optimized media-level spend, which is used to calculate the
        non-optimized performance metrics (for example, ROI) and construct the
        feasible range of media-level spend with the spend constraints. Consider
        using `InputData.get_paid_channels_argument_builder()` to construct this
        argument.
      spend_constraint_lower: Numeric list of size `n_paid_channels` or float
        (same constraint for all channels) indicating the lower bound of
        media-level spend. If given as a channel-indexed array, the order must
        match `(InputData.media + InputData.reach)`. The lower bound of
        media-level spend is `(1 - spend_constraint_lower) * budget *
        allocation`. The value must be between 0 and 1. Defaults to `0.3` for
        fixed budget and `1` for flexible. Consider using
        `InputData.get_paid_channels_argument_builder()` to construct this
        argument.
      spend_constraint_upper: Numeric list of size `n_paid_channels` or float
        (same constraint for all channels) indicating the upper bound of
        media-level spend. If given as a channel-indexed array, the order must
        match `(InputData.media + InputData.reach)`. The upper bound of
        media-level spend is `(1 + spend_constraint_upper) * budget *
        allocation`. Defaults to `0.3` for fixed budget and `1` for flexible.
        Consider using `InputData.get_paid_channels_argument_builder()` to
        construct this argument.
      gtol: Float indicating the acceptable relative error for the budget used
        in the grid setup. The budget will be rounded by `10^n`, where `n` is
        the smallest integer such that `(budget - rounded_budget)` is less than
        or equal to `(budget * gtol)`. `gtol` must be less than 1.
      use_optimal_frequency: Boolean. Whether to use optimal frequency.
      max_frequency: Float indicating the frequency upper bound for the optimal
        frequency search space. If `None` when `use_optimal_frequency` is
        `True`, the max frequency of the input data is used. If
        `use_optimal_frequency` is `False`, `max_frequency` is ignored.
      use_kpi: Boolean. If `True`, then the incremental outcome is derived from
        the KPI impact. Otherwise, the incremental outcome is derived from the
        revenue impact.
      batch_size: Max draws per chain in each batch. The calculation is run in
        batches to avoid memory exhaustion. If a memory error occurs, try
        reducing `batch_size`. The calculation will generally be faster with
        larger `batch_size` values.
      changepoint_effect: The effect that the channels with changepoints use
        (see `ModelSpec.changepoints`). `changepoint_effects.Latest()` uses the
        effect of each channel's latest interval for every time period.
        `changepoint_effects.History()` uses each time period's own effect and
        is only defined for time periods in the training data.
        `changepoint_effects.Interval(date=...)` uses the effect of the interval
        that contains `date` for every time period. A mapping from channel names
        to `changepoint_effects.Interval` gives each channel its own interval.
        Channels with changepoints omitted from the mapping use
        `changepoint_effects.Latest()`. The effect applies to the incremental
        outcome in the grid and to the optimal frequency. If `None`,
        `changepoint_effects.Latest()` is used. For a model without
        changepoints, every option gives the same results.

    Returns:
      An OptimizationGrid object containing the grid data for optimization.
    """
    self._validate_model_fit(use_posterior)
    self._raise_warning_if_slope_m_greater_than_one(use_posterior=use_posterior)
    if new_data is None:
      new_data = tensors.DataTensors()
    if selected_geos is not None and not selected_geos:
      raise ValueError('`selected_geos` must not be empty.')
    if selected_times is not None:
      warnings.warn(
          '`selected_times` is deprecated. Please use `start_date` and'
          ' `end_date` instead.',
          DeprecationWarning,
          stacklevel=2,
      )
      deprecated_start_date, deprecated_end_date = selected_times
      start_date = start_date or deprecated_start_date
      end_date = end_date or deprecated_end_date

    required_tensors = c.PERFORMANCE_DATA + (c.TIME,)
    model_context = self._analyzer.model_context
    filled_data = new_data.validate_and_fill_missing_data(
        required_tensors_names=required_tensors,
        model_context=model_context,
    )
    selected_times = _expand_selected_times(  # pyrefly: ignore[bad-assignment]
        model_context=model_context,
        start_date=start_date,
        end_date=end_date,
        new_data=filled_data,
    )
    hist_spend = self._analyzer.get_aggregated_spend(
        new_data=filled_data.filter_fields(c.PAID_CHANNELS + c.SPEND_DATA),
        selected_geos=selected_geos,
        selected_times=selected_times,  # pyrefly: ignore[bad-argument-type]
        include_media=model_context.n_media_channels > 0,
        include_rf=model_context.n_rf_channels > 0,
    ).data
    n_paid_channels = len(model_context.input_data.get_all_paid_channels())
    budget = budget or np.sum(hist_spend)
    valid_pct_of_spend = _validate_pct_of_spend(
        n_channels=n_paid_channels,
        hist_spend=hist_spend,
        pct_of_spend=pct_of_spend,
    )
    spend = budget * valid_pct_of_spend
    round_factor = get_round_factor(budget, gtol)
    optimization_lower_bound, optimization_upper_bound = (
        get_optimization_bounds(
            n_channels=n_paid_channels,
            spend=spend,
            round_factor=round_factor,
            spend_constraint_lower=spend_constraint_lower,
            spend_constraint_upper=spend_constraint_upper,
        )
    )
    if model_context.n_rf_channels > 0 and use_optimal_frequency:
      opt_freq_data = tensors.DataTensors(
          rf_impressions=filled_data.reach * filled_data.frequency,  # pyrefly: ignore[unsupported-operation]
          rf_spend=filled_data.rf_spend,
          revenue_per_kpi=filled_data.revenue_per_kpi,
          time=filled_data.time,
      )
      optimal_frequency = backend.to_tensor(
          self._analyzer.optimal_freq(
              new_data=opt_freq_data,
              use_posterior=use_posterior,
              selected_geos=selected_geos,
              selected_times=selected_times,  # pyrefly: ignore[bad-argument-type]
              use_kpi=use_kpi,
              max_frequency=max_frequency,
          ).optimal_frequency,
          dtype=backend.float_dtype,
      )
    else:
      optimal_frequency = None

    step_size = 10 ** (-round_factor)
    spend_grid, incremental_outcome_grid = self._create_grids(
        spend=hist_spend,
        spend_bound_lower=optimization_lower_bound,
        spend_bound_upper=optimization_upper_bound,
        step_size=step_size,
        selected_geos=selected_geos,
        selected_times=selected_times,  # pyrefly: ignore[bad-argument-type]
        new_data=filled_data.filter_fields(c.PAID_DATA),
        use_posterior=use_posterior,
        use_kpi=use_kpi,
        optimal_frequency=optimal_frequency,  # pyrefly: ignore[bad-argument-type]
        batch_size=batch_size,
    )
    grid_dataset = self._create_grid_dataset(
        spend_grid=spend_grid,
        spend_step_size=step_size,
        incremental_outcome_grid=incremental_outcome_grid,
    )

    return OptimizationGrid(
        _grid_dataset=grid_dataset,
        historical_spend=hist_spend,
        use_kpi=use_kpi,
        use_posterior=use_posterior,
        use_optimal_frequency=use_optimal_frequency,
        max_frequency=max_frequency,
        start_date=start_date,
        end_date=end_date,
        gtol=gtol,
        round_factor=round_factor,
        optimal_frequency=optimal_frequency,  # pyrefly: ignore[bad-argument-type]
        selected_geos=selected_geos,
        selected_times=selected_times,  # pyrefly: ignore[bad-argument-type]
        changepoint_effect=changepoint_effect,
        _data_fingerprint=_data_fingerprint(filled_data),
    )

  def _create_grid_dataset(
      self,
      spend_grid: np.ndarray,
      spend_step_size: float,
      incremental_outcome_grid: np.ndarray,
  ) -> xr.Dataset:
    """Creates the optimization grid dataset.

    Args:
      spend_grid: Discrete two-dimensional grid with the number of rows equal to
        the maximum number of spend points among all channels, and the number of
        columns is equal to the number of total channels, containing spend by
        channel.
      spend_step_size: The step size of the spend grid.
      incremental_outcome_grid: Discrete two-dimensional grid with the size same
        as the `spend_grid` containing incremental outcome by channel.

    Returns:
      The optimization grid dataset. The dataset contains the following:
        - Coordinates:  `grid_spend_index`, `channel`
        - Data variables: `spend_grid`, `incremental_outcome_grid`
        - Attributes: `spend_step_size`
    """
    data_vars = {
        c.SPEND_GRID: ([c.GRID_SPEND_INDEX, c.CHANNEL], spend_grid),
        c.INCREMENTAL_OUTCOME_GRID: (
            [c.GRID_SPEND_INDEX, c.CHANNEL],
            incremental_outcome_grid,
        ),
    }

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            c.GRID_SPEND_INDEX: np.arange(0, len(spend_grid)),
            c.CHANNEL: (
                self._analyzer.model_context.input_data.get_all_paid_channels()
            ),
        },
        attrs={c.SPEND_STEP_SIZE: spend_step_size},
    )

  def _get_incremental_outcome_tensors(
      self,
      hist_spend: np.ndarray,
      spend: np.ndarray,
      new_data: tensors.DataTensors | None = None,
      optimal_frequency: Sequence[float] | None = None,
  ) -> tuple[
      backend.Tensor | None,
      backend.Tensor | None,
      backend.Tensor | None,
  ]:
    """Gets the tensors for incremental outcome, based on spend data.

    This function is used to get the tensor data used when calling
    incremental_outcome() for creating budget data. new_media is calculated
    assuming a constant cpm between historical spend and optimization spend.
    new_reach and new_frequency are calculated by first multiplying them
    together and getting `rf_impressions`, and then calculating
    `new_rf_impressions` given the same formula for `new_media`. `new_frequency`
    is `optimal_frequency` if `optimal_frequency` is not None, and
    `self._meridian.rf_tensors.frequency` otherwise. `new_reach` is calculated
    using `new_rf_impressions / new_frequency`.

    Args:
      hist_spend: historical spend data.
      spend: new optimized spend data.
      new_data: An optional `DataTensors` object containing the new `media`,
        `reach`, and `frequency` tensors. If `None`, the existing tensors from
        the Meridian object are used. If any of the tensors is provided with a
        different number of time periods than in `InputData`, then all tensors
        must be provided with the same number of time periods, and
        `new_data.time` must be provided.
      optimal_frequency: xr.DataArray with dimension `n_rf_channels`, containing
        the optimal frequency per channel, that maximizes posterior mean roi.
        Value is `None` if the model does not contain reach and frequency data,
        or if the model does contain reach and frequency data, but historical
        frequency is used for the optimization scenario.

    Returns:
      Tuple of backend.tensors (new_media, new_reach, new_frequency).
    """
    new_data = new_data or tensors.DataTensors()
    model_context = self._analyzer.model_context
    filled_data = new_data.validate_and_fill_missing_data(
        required_tensors_names=c.PAID_CHANNELS,
        model_context=model_context,
    )
    if model_context.n_media_channels > 0:
      new_media = (
          backend.divide_no_nan(
              spend[: model_context.n_media_channels],
              hist_spend[: model_context.n_media_channels],
          )
          * filled_data.media
      )
    else:
      new_media = None
    if model_context.n_rf_channels > 0:
      rf_impressions = filled_data.reach * filled_data.frequency  # pyrefly: ignore[unsupported-operation]
      new_rf_impressions = (
          backend.divide_no_nan(
              spend[-model_context.n_rf_channels :],
              hist_spend[-model_context.n_rf_channels :],
          )
          * rf_impressions
      )
      frequency = (
          filled_data.frequency
          if optimal_frequency is None
          else optimal_frequency
      )
      new_reach = backend.divide_no_nan(new_rf_impressions, frequency)
      new_frequency = backend.divide_no_nan(new_rf_impressions, new_reach)
    else:
      new_reach = None
      new_frequency = None

    return (new_media, new_reach, new_frequency)

  def _create_budget_dataset(
      self,
      hist_spend: np.ndarray,
      spend: np.ndarray,
      new_data: tensors.DataTensors | None = None,
      use_posterior: bool = True,
      use_kpi: bool = False,
      selected_geos: Sequence[str] | None = None,
      start_date: tc.Date = None,
      end_date: tc.Date = None,
      optimal_frequency: Sequence[float] | None = None,
      attrs: Mapping[str, Any] | None = None,
      confidence_level: float = c.DEFAULT_CONFIDENCE_LEVEL,
      batch_size: int = c.DEFAULT_BATCH_SIZE,
      use_historical_budget: bool = True,
  ) -> xr.Dataset:
    """Creates the budget dataset."""
    model_context = self._analyzer.model_context
    new_data = new_data or tensors.DataTensors()
    filled_data = new_data.validate_and_fill_missing_data(
        required_tensors_names=c.PAID_DATA + (c.TIME,),
        model_context=model_context,
    )
    selected_times = _expand_selected_times(
        model_context=self._analyzer.model_context,
        start_date=start_date,
        end_date=end_date,
        new_data=new_data,
    )
    spend_tensor = backend.to_tensor(spend, dtype=backend.float_dtype)
    hist_spend = backend.to_tensor(hist_spend, dtype=backend.float_dtype)  # pyrefly: ignore[bad-assignment]
    new_media, new_reach, new_frequency = self._get_incremental_outcome_tensors(
        hist_spend,
        spend_tensor,  # pyrefly: ignore[bad-argument-type]
        new_data=filled_data.filter_fields(c.PAID_CHANNELS),
        optimal_frequency=optimal_frequency,
    )
    budget = np.sum(spend_tensor)
    inc_outcome_data = tensors.DataTensors(
        media=new_media,
        reach=new_reach,
        frequency=new_frequency,
        revenue_per_kpi=filled_data.revenue_per_kpi,
        time=filled_data.time,
    )

    # incremental_outcome here is a tensor with the shape
    # (n_chains, n_draws, n_channels)
    incremental_outcome = self._analyzer.incremental_outcome(
        use_posterior=use_posterior,
        new_data=inc_outcome_data,
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
        batch_size=batch_size,
        include_non_paid_channels=False,
    )
    incremental_increase = 0.01
    mroi_numerator = self._analyzer.incremental_outcome(
        new_data=inc_outcome_data,
        selected_geos=selected_geos,
        selected_times=selected_times,
        scaling_factor0=1.0,
        scaling_factor1=1 + incremental_increase,
        use_posterior=use_posterior,
        use_kpi=use_kpi,
        batch_size=batch_size,
        include_non_paid_channels=False,
    )
    # incremental_outcome_with_mean_median_and_ci here is an ndarray with the
    # shape (n_channels, n_metrics) where n_metrics = 4 for (mean, median,
    # ci_lo, and ci_hi)
    incremental_outcome_with_mean_median_and_ci = (
        analyzer_module.get_central_tendency_and_ci(
            data=incremental_outcome,
            confidence_level=confidence_level,
            include_median=True,
        )
    )
    # Total of `mean` column.
    total_incremental_outcome = np.sum(
        incremental_outcome_with_mean_median_and_ci[:, 0]
    )

    aggregated_impressions = self._analyzer.get_aggregated_impressions(
        new_data=tensors.DataTensors(
            media=new_media,
            reach=new_reach,
            frequency=new_frequency,
            time=filled_data.time,
        ),
        selected_times=selected_times,
        selected_geos=selected_geos,
        aggregate_times=True,
        aggregate_geos=True,
        optimal_frequency=optimal_frequency,
        include_non_paid_channels=False,
    )
    effectiveness_with_mean_median_and_ci = (
        analyzer_module.get_central_tendency_and_ci(
            data=backend.divide(incremental_outcome, aggregated_impressions),  # pyrefly: ignore[bad-argument-type]
            confidence_level=confidence_level,
            include_median=True,
        )
    )

    roi = analyzer_module.get_central_tendency_and_ci(
        data=backend.divide(incremental_outcome, spend_tensor),  # pyrefly: ignore[bad-argument-type]
        confidence_level=confidence_level,
        include_median=True,
    )
    marginal_roi = analyzer_module.get_central_tendency_and_ci(
        data=backend.divide(
            mroi_numerator, spend_tensor * incremental_increase  # pyrefly: ignore[bad-argument-type]
        ),
        confidence_level=confidence_level,
        include_median=True,
    )

    cpik = analyzer_module.get_central_tendency_and_ci(
        data=backend.divide(spend_tensor, incremental_outcome),  # pyrefly: ignore[bad-argument-type]
        confidence_level=confidence_level,
        include_median=True,
    )
    total_inc_outcome = backend.reduce_sum(incremental_outcome, -1)  # pyrefly: ignore[bad-argument-type]
    total_cpik = np.asarray(
        backend.nanmean(
            backend.divide(budget, total_inc_outcome),
            axis=(0, 1),
        )
    ).item()

    total_spend = np.sum(spend) if np.sum(spend) > 0 else 1
    pct_of_spend = spend / total_spend
    data_vars = {
        c.SPEND: ([c.CHANNEL], np.array(spend.data, dtype=np.float64)),
        c.PCT_OF_SPEND: (
            [c.CHANNEL],
            np.array(pct_of_spend.data, dtype=np.float64),
        ),
        c.INCREMENTAL_OUTCOME: (
            [c.CHANNEL, c.METRIC],
            np.array(
                incremental_outcome_with_mean_median_and_ci, dtype=np.float64
            ),
        ),
        c.EFFECTIVENESS: (
            [c.CHANNEL, c.METRIC],
            np.array(effectiveness_with_mean_median_and_ci, dtype=np.float64),
        ),
        c.ROI: ([c.CHANNEL, c.METRIC], np.array(roi, dtype=np.float64)),
        c.MROI: (
            [c.CHANNEL, c.METRIC],
            np.array(marginal_roi, dtype=np.float64),
        ),
        c.CPIK: ([c.CHANNEL, c.METRIC], np.array(cpik, dtype=np.float64)),
    }

    assert filled_data.time is not None
    all_times = list(filled_data.time)

    attributes = {
        c.START_DATE: start_date if start_date else all_times[0],
        c.END_DATE: end_date if end_date else all_times[-1],
        c.BUDGET: budget,
        c.PROFIT: total_incremental_outcome - budget,
        c.TOTAL_INCREMENTAL_OUTCOME: total_incremental_outcome,
        c.TOTAL_ROI: total_incremental_outcome / budget,
        c.TOTAL_CPIK: total_cpik,
        c.IS_REVENUE_KPI: (
            model_context.input_data.kpi_type == c.REVENUE or not use_kpi
        ),
        c.CONFIDENCE_LEVEL: confidence_level,
        c.USE_HISTORICAL_BUDGET: use_historical_budget,
    }

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            c.CHANNEL: model_context.input_data.get_all_paid_channels(),
            c.METRIC: [c.MEAN, c.MEDIAN, c.CI_LO, c.CI_HI],
        },
        attrs=attributes | (attrs or {}),  # pyrefly: ignore[unsupported-operation]
    )

  def _create_grids(
      self,
      spend: np.ndarray,
      spend_bound_lower: np.ndarray,
      spend_bound_upper: np.ndarray,
      step_size: int,
      new_data: tensors.DataTensors | None = None,
      selected_geos: Sequence[str] | None = None,
      selected_times: Sequence[str] | None = None,
      use_posterior: bool = True,
      use_kpi: bool = False,
      optimal_frequency: xr.DataArray | None = None,
      batch_size: int = c.DEFAULT_BATCH_SIZE,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Creates spend and incremental outcome grids for optimization algorithm.

    Args:
      spend: `np.ndarray` with actual spend per media or RF channel.
      spend_bound_lower: `np.ndarray` of dimension (`n_total_channels`)
        containing the lower constraint spend for each channel.
      spend_bound_upper: `np.ndarray` of dimension (`n_total_channels`)
        containing the upper constraint spend for each channel.
      step_size: Integer indicating the step size, or interval, between values
        in the spend grid. All media channels have the same step size.
      new_data: An optional `DataTensors` object containing the new `media`,
        `reach`, `frequency`, and `revenue_per_kpi` tensors. If `None`, the
        existing tensors from the Meridian object are used. If any of the
        tensors is provided with a different number of time periods than in
        `InputData`, then all tensors must be provided with the same number of
        time periods.
      selected_geos: Optional list containing a subset of geos to include. By
        default, all geos are included. The selected geos should match those in
        `InputData.geo`.
      selected_times: Optional list of strings containing a subset of dates to
        include. The values accepted here must match time dimension coordinates
        from `InputData.time` (or `new_data.time` if `new_data` is provided). By
        default, all time periods are included.
      use_posterior: Boolean. If `True`, then the incremental outcome is derived
        from the posterior distribution of the model. Otherwise, the prior
        distribution is used.
      use_kpi: Boolean. If `True`, then the incremental outcome is derived from
        the KPI impact. Otherwise, the incremental outcome is derived from the
        revenue impact.
      optimal_frequency: `xr.DataArray` with dimension `n_rf_channels`,
        containing the optimal frequency per channel, that maximizes mean ROI
        over the corresponding prior/posterior distribution. Value is `None` if
        the model does not contain reach and frequency data, or if the model
        does contain reach and frequency data, but historical frequency is used
        for the optimization scenario.
      batch_size: Max draws per chain in each batch. The calculation is run in
        batches to avoid memory exhaustion. If a memory error occurs, try
        reducing `batch_size`. The calculation will generally be faster with
        larger `batch_size` values.

    Returns:
      spend_grid: Discrete two-dimensional grid with the number of rows
        determined by the `spend_bound_**` and `step_size`, and the number of
        columns is equal to the number of total channels, containing spend by
        channel.
      incremental_outcome_grid: Discrete two-dimensional grid with the number of
        rows determined by the `spend_bound_**` and `step_size`, and the
        number of columns is equal to the number of total channels, containing
        incremental outcome by channel.
    """
    model_context = self._analyzer.model_context
    n_grid_rows = int(
        (np.max(np.subtract(spend_bound_upper, spend_bound_lower)) // step_size)
        + 1
    )
    n_grid_columns = len(model_context.input_data.get_all_paid_channels())
    spend_grid = np.full([n_grid_rows, n_grid_columns], np.nan)
    for i in range(n_grid_columns):
      spend_grid_m = np.arange(
          spend_bound_lower[i],
          spend_bound_upper[i] + step_size,
          step_size,
      )
      spend_grid[: len(spend_grid_m), i] = spend_grid_m
    incremental_outcome_grid = np.full([n_grid_rows, n_grid_columns], np.nan)
    multipliers_grid_base = backend.cast(
        backend.divide_no_nan(spend_grid, spend), dtype=backend.float_dtype
    )
    multipliers_grid = np.where(
        np.isnan(spend_grid), np.nan, multipliers_grid_base
    )
    new_data = new_data or tensors.DataTensors()
    filled_data = new_data.validate_and_fill_missing_data(
        required_tensors_names=c.PAID_DATA,
        model_context=model_context,
    )
    if model_context.n_media_channels > 0:
      # The fast path computes the media grid from the model parameters, so it
      # would ignore an `Analyzer` subclass that overrides incremental outcome
      # (for example, to add indirect effects through a mediator).
      analyzer_class = type(self._analyzer)
      compute_media_grid = (
          self._compute_media_incremental_outcome_grid_per_row
          if analyzer_module.overrides_incremental_outcome(analyzer_class)
          else self._compute_media_incremental_outcome_grid
      )
      incremental_outcome_grid[:, : model_context.n_media_channels] = (
          compute_media_grid(
              multipliers_grid=multipliers_grid,
              filled_data=filled_data,
              selected_geos=selected_geos,
              selected_times=selected_times,
              use_posterior=use_posterior,
              use_kpi=use_kpi,
              batch_size=batch_size,
          )
      )
    # In theory, for RF channels, incremental_outcome/spend should always be
    # same despite of spend, But given the level of precision,
    # incremental_outcome/spend could have very tiny difference in high
    # decimals. This tiny difference will cause issue in
    # np.unravel_index(np.nanargmax(iROAS_grid), iROAS_grid.shape). Therefore
    # we use the following code to fix it, and ensure incremental_outcome/spend
    # is always same for RF channels.
    if model_context.n_rf_channels > 0:
      rf_spend_grid = spend_grid[:, -model_context.n_rf_channels :]
      last_valid_indices = np.sum(~np.isnan(rf_spend_grid), axis=0) - 1
      valid_rf = last_valid_indices >= 0
      if np.any(valid_rf):
        rf_column_indices = np.arange(
            model_context.n_media_channels, n_grid_columns
        )
        rf_multipliers = multipliers_grid[
            np.maximum(last_valid_indices, 0), rf_column_indices
        ]
        if optimal_frequency is not None:
          new_frequency = (
              backend.ones_like(filled_data.frequency) * optimal_frequency  # pyrefly: ignore[bad-argument-type]
          )
          new_reach = backend.divide_no_nan(
              rf_multipliers * filled_data.reach * filled_data.frequency,
              new_frequency,
          )
        else:
          new_frequency = filled_data.frequency
          new_reach = rf_multipliers * filled_data.reach
        rf_reference_outcome = np.mean(
            np.asarray(
                self._analyzer.incremental_outcome(
                    use_posterior=use_posterior,
                    new_data=tensors.DataTensors(
                        media=filled_data.media,
                        reach=new_reach,  # pyrefly: ignore[bad-argument-type]
                        frequency=new_frequency,  # pyrefly: ignore[bad-argument-type]
                        revenue_per_kpi=filled_data.revenue_per_kpi,
                        time=filled_data.time,
                    ),
                    selected_geos=selected_geos,
                    selected_times=selected_times,
                    use_kpi=use_kpi,
                    include_non_paid_channels=False,
                    batch_size=batch_size,
                )
            ),
            axis=(c.CHAINS_DIMENSION, c.DRAWS_DIMENSION),
            dtype=np.float64,
        )
        incremental_outcome_grid[
            last_valid_indices[valid_rf], rf_column_indices[valid_rf]
        ] = rf_reference_outcome[rf_column_indices[valid_rf]]
      incremental_outcome_grid = backend.stabilize_rf_roi_grid(
          spend_grid, incremental_outcome_grid, model_context.n_rf_channels
      )
    return (spend_grid, incremental_outcome_grid)

  @backend.function(jit_compile=True, static_argnames=['n_times_output'])
  def _prepare_media_grid_batch(
      self,
      scaled_media: backend.Tensor,
      alpha_m: backend.Tensor,
      ec_m: backend.Tensor,
      slope_m: backend.Tensor,
      beta_gm: backend.Tensor,
      scale_gt: backend.Tensor,
      n_times_output: int,
      geo_indices: backend.Tensor | None = None,
      time_indices: backend.Tensor | None = None,
  ) -> tuple[backend.Tensor, backend.Tensor, backend.Tensor, backend.Tensor]:
    """Precomputes batch-level base media, Hill powers, and geo-time weights.

    `beta_gm` has shape `(..., n_geos, n_media_channels)`, or `(..., n_geos,
    n_times, n_media_channels)` with the coefficient of each time period when
    some media channel has changepoints.
    """
    m_context = self._analyzer.model_context
    model_equations = equations.ModelEquations(m_context)
    by_time = len(beta_gm.shape) == len(alpha_m.shape) + 2
    if geo_indices is not None:
      beta_gm = backend.gather(beta_gm, geo_indices, axis=-3 if by_time else -2)
    if by_time and time_indices is not None:
      beta_gm = backend.gather(beta_gm, time_indices, axis=-2)
    media_base, base_t1, t2 = model_equations.prepare_adstock_hill_media(
        media=scaled_media,
        alpha=alpha_m,
        ec=ec_m,
        slope=slope_m,
        decay_functions=m_context.adstock_decay_spec.media,
        n_times_output=n_times_output,
        time_indices=time_indices,
    )
    if by_time:
      weight_gtm = beta_gm * scale_gt
    else:
      weight_gtm = beta_gm[..., :, backend.newaxis, :] * scale_gt
    return media_base, base_t1, t2, weight_gtm

  @backend.function(jit_compile=True, static_argnames=['n_times_output'])
  def _eval_media_grid_row(
      self,
      multiplier_row: backend.Tensor,
      alpha_m: backend.Tensor,
      slope_m: backend.Tensor,
      media_base: backend.Tensor,
      base_t1: backend.Tensor,
      t2: backend.Tensor,
      weight_gtm: backend.Tensor,
      is_hill_mask: backend.Tensor,
      n_times_output: int,
      time_indices: backend.Tensor | None = None,
  ) -> backend.Tensor:
    """Evaluates incremental outcome summed over chains and draws for one row."""
    m_context = self._analyzer.model_context
    model_equations = equations.ModelEquations(m_context)
    selected = model_equations.apply_adstock_hill_media(
        multiplier=multiplier_row,
        alpha=alpha_m,
        slope=slope_m,
        media_base=media_base,
        base_t1=base_t1,
        t2=t2,
        saturation_mask=is_hill_mask,
        n_times_output=n_times_output,
        decay_functions=m_context.adstock_decay_spec.media,
        time_indices=time_indices,
    )
    row_cdm = backend.einsum('cdgtm,cdgtm->cdm', selected, weight_gtm)
    return backend.reduce_sum(row_cdm, axis=(0, 1))

  def _compute_media_incremental_outcome_grid(
      self,
      multipliers_grid: np.ndarray,
      filled_data: tensors.DataTensors,
      selected_geos: Sequence[str] | None = None,
      selected_times: Sequence[str] | None = None,
      use_posterior: bool = True,
      use_kpi: bool = False,
      batch_size: int = c.DEFAULT_BATCH_SIZE,
  ) -> np.ndarray:
    """Computes the incremental outcome grid for paid media channels.

    Precomputes Adstock and base Hill powers once per draw batch, then evaluates
    each spend multiplier row against the precomputed tensors.

    Args:
      multipliers_grid: 2D array of spend multipliers of shape `(n_grid_rows,
        n_total_paid_channels)`.
      filled_data: Validated `DataTensors` containing paid channel and
        `revenue_per_kpi` data.
      selected_geos: Optional subset of geos to include.
      selected_times: Optional subset of time coordinates to include.
      use_posterior: If `True`, uses posterior draws; otherwise prior draws.
      use_kpi: If `True`, computes KPI outcome; otherwise revenue outcome.
      batch_size: Maximum number of draws per chain in each batch.

    Returns:
      2D `np.ndarray` of shape `(n_grid_rows, n_media_channels)` containing mean
      incremental outcome across chains and draws for each grid point.
    """
    m_context = self._analyzer.model_context
    model_equations = equations.ModelEquations(m_context)
    n_grid_rows = multipliers_grid.shape[0]
    n_media_channels = m_context.n_media_channels
    accumulated_grid = np.zeros(
        (n_grid_rows, n_media_channels), dtype=np.float64
    )

    builder = tensors.DataTensorsBuilder(m_context)
    inputs1 = builder.build_counterfactual_inputs(
        new_data=filled_data,
        scaling_factor=1.0,
        selected_geos=selected_geos,
        selected_times=selected_times,
        include_non_paid_channels=False,
        is_baseline=False,
    )
    scaled_media = inputs1.tensors.media
    assert scaled_media is not None
    n_times_actual = (
        m_context.n_times
        if scaled_media.shape[1] == m_context.n_media_times
        else scaled_media.shape[1]
    )
    scale_gt = self._analyzer.inverse_outcome(
        backend.ones(
            (m_context.n_geos, n_times_actual, 1), dtype=scaled_media.dtype
        ),
        use_kpi=use_kpi,
        revenue_per_kpi=inputs1.tensors.revenue_per_kpi,
    )
    if inputs1.geo_indices is not None:
      scaled_media = backend.gather(scaled_media, inputs1.geo_indices, axis=0)
      scale_gt = backend.gather(scale_gt, inputs1.geo_indices, axis=0)
    if inputs1.time_indices is not None:
      scale_gt = backend.gather(scale_gt, inputs1.time_indices, axis=1)

    is_hill_mask = model_equations.get_saturation_mask(
        m_context.saturation_spec.media, n_media_channels
    )
    media_multipliers = backend.to_tensor(
        np.nan_to_num(multipliers_grid[:, :n_media_channels], nan=0.0),
        dtype=backend.float_dtype,
    )
    param_list = [
        c.ALPHA_M,
        c.EC_M,
        c.SLOPE_M,
        c.BETA_GM,
    ]
    total_samples = 0
    # pylint: disable=protected-access
    # For channels with changepoints, `beta_gm` has the coefficient of each time
    # period of the data, from the changepoint effect.
    batches = self._analyzer._yield_batched_distribution_tensors(
        param_list=param_list,
        use_posterior=use_posterior,
        batch_size=batch_size,
        time_indices=self._analyzer._changepoint_time_indices(
            inputs1.tensors.time
        ),
    )
    # pylint: enable=protected-access
    for dist_tensors in batches:
      batch_samples = (
          dist_tensors.alpha_m.shape[0] * dist_tensors.alpha_m.shape[1]  # pyrefly: ignore[missing-attribute]
      )
      total_samples += batch_samples
      media_base, base_t1, t2, weight_gtm = self._prepare_media_grid_batch(
          scaled_media=scaled_media,
          alpha_m=dist_tensors.alpha_m,
          ec_m=dist_tensors.ec_m,
          slope_m=dist_tensors.slope_m,
          beta_gm=dist_tensors.beta_gm,
          scale_gt=scale_gt,
          n_times_output=n_times_actual,
          geo_indices=inputs1.geo_indices,
          time_indices=inputs1.time_indices,
      )
      for i in range(n_grid_rows):
        row_outcome = self._eval_media_grid_row(
            multiplier_row=media_multipliers[i],
            alpha_m=dist_tensors.alpha_m,
            slope_m=dist_tensors.slope_m,
            media_base=media_base,
            base_t1=base_t1,
            t2=t2,
            weight_gtm=weight_gtm,
            is_hill_mask=is_hill_mask,
            n_times_output=n_times_actual,
            time_indices=inputs1.time_indices,
        )
        accumulated_grid[i] += np.asarray(row_outcome, dtype=np.float64)

    return np.where(
        np.isnan(multipliers_grid[:, :n_media_channels]),
        np.nan,
        accumulated_grid / total_samples,
    )

  def _compute_media_incremental_outcome_grid_per_row(
      self,
      multipliers_grid: np.ndarray,
      filled_data: tensors.DataTensors,
      selected_geos: Sequence[str] | None = None,
      selected_times: Sequence[str] | None = None,
      use_posterior: bool = True,
      use_kpi: bool = False,
      batch_size: int = c.DEFAULT_BATCH_SIZE,
  ) -> np.ndarray:
    """Computes the paid media incremental outcome grid one row at a time.

    Calls `Analyzer.incremental_outcome` once per spend multiplier row. This is
    slower than `_compute_media_incremental_outcome_grid`, but it includes any
    override of incremental outcome in an `Analyzer` subclass.

    Args:
      multipliers_grid: 2D array of spend multipliers of shape `(n_grid_rows,
        n_total_paid_channels)`.
      filled_data: Validated `DataTensors` containing paid channel and
        `revenue_per_kpi` data.
      selected_geos: Optional subset of geos to include.
      selected_times: Optional subset of time coordinates to include.
      use_posterior: If `True`, uses posterior draws; otherwise prior draws.
      use_kpi: If `True`, computes KPI outcome; otherwise revenue outcome.
      batch_size: Maximum number of draws per chain in each batch.

    Returns:
      2D `np.ndarray` of shape `(n_grid_rows, n_media_channels)` containing mean
      incremental outcome across chains and draws for each grid point.
    """
    n_media_channels = self._analyzer.model_context.n_media_channels
    media = filled_data.media
    assert media is not None
    media_multipliers = multipliers_grid[:, :n_media_channels]
    # `NaN` multipliers mark spend levels outside a channel's grid. They are
    # evaluated at zero spend and masked afterwards, so that an `Analyzer`
    # subclass that combines channels can't spread `NaN` to other channels.
    filled_media_multipliers = backend.to_tensor(
        np.nan_to_num(media_multipliers, nan=0.0), dtype=backend.float_dtype
    )
    incremental_outcome_grid = np.full(media_multipliers.shape, np.nan)
    for i in range(media_multipliers.shape[0]):
      if np.all(np.isnan(media_multipliers[i])):
        continue
      incremental_outcome = self._analyzer.incremental_outcome(
          use_posterior=use_posterior,
          new_data=tensors.DataTensors(
              media=filled_media_multipliers[i] * media,
              reach=filled_data.reach,
              frequency=filled_data.frequency,
              revenue_per_kpi=filled_data.revenue_per_kpi,
              time=filled_data.time,
          ),
          selected_geos=selected_geos,
          selected_times=selected_times,
          use_kpi=use_kpi,
          include_non_paid_channels=False,
          batch_size=batch_size,
      )
      incremental_outcome_grid[i] = np.mean(
          np.asarray(incremental_outcome)[..., :n_media_channels],
          axis=(c.CHAINS_DIMENSION, c.DRAWS_DIMENSION),
          dtype=np.float64,
      )
    return np.where(
        np.isnan(media_multipliers), np.nan, incremental_outcome_grid
    )

  def _validate_optimization_tensors(
      self,
      expected_n_geos: int,
      expected_n_times: int,
      cpmu: backend.Tensor | None = None,
      cprf: backend.Tensor | None = None,
      media: backend.Tensor | None = None,
      rf_impressions: backend.Tensor | None = None,
      frequency: backend.Tensor | None = None,
      media_spend: backend.Tensor | None = None,
      rf_spend: backend.Tensor | None = None,
      revenue_per_kpi: backend.Tensor | None = None,
      use_optimal_frequency: bool = True,
  ):
    """Validates the tensors needed for optimization."""
    if (media is not None or media_spend is not None) and cpmu is None:
      raise ValueError(
          'If `media` or `media_spend` is provided, then `cpmu` must also be'
          ' provided.'
      )
    if (media is None and media_spend is None) and cpmu is not None:
      raise ValueError(
          'If `cpmu` is provided, then one of `media` or `media_spend` must'
          ' also be provided.'
      )
    if (rf_impressions is not None or rf_spend is not None) and cprf is None:
      raise ValueError(
          'If `reach` and `frequency` or `rf_spend` is provided, then `cprf`'
          ' must also be provided.'
      )
    if (rf_impressions is None and rf_spend is None) and cprf is not None:
      raise ValueError(
          'If `cprf` is provided, then one of `rf_impressions` or `rf_spend`'
          ' must also be provided.'
      )
    if media is not None and media_spend is not None:
      raise ValueError('Only one of `media` or `media_spend` can be provided.')
    if rf_impressions is not None and rf_spend is not None:
      raise ValueError(
          'Only one of `rf_impressions` or `rf_spend` can be provided.'
      )
    if use_optimal_frequency and frequency is not None:
      raise ValueError(
          'If `use_optimal_frequency` is `True`, then `frequency` must not be'
          ' provided.'
      )
    if not use_optimal_frequency and frequency is None:
      if rf_impressions is not None or rf_spend is not None:
        raise ValueError(
            'If `use_optimal_frequency` is `False`, then `frequency` must be'
            ' provided.'
        )
    n_geos_list = []
    n_times_list = []
    tensor_list = [
        cpmu,
        cprf,
        media,
        rf_impressions,
        frequency,
        media_spend,
        rf_spend,
    ]
    for t in tensor_list:
      # `(n_geos, T, n_channels)` shape
      if t is not None and t.ndim == 3:
        n_geos_list.append(t.shape[0])
        n_times_list.append(t.shape[1])
      # `(T, n_channels)` shape
      elif t is not None and t.ndim == 2:
        n_times_list.append(t.shape[0])

    # `(n_geos, T)` shape
    if revenue_per_kpi is not None and revenue_per_kpi.ndim == 2:
      n_geos_list.append(revenue_per_kpi.shape[0])
      n_times_list.append(revenue_per_kpi.shape[1])
    # `(T)` shape
    elif revenue_per_kpi is not None and revenue_per_kpi.ndim == 1:
      n_times_list.append(revenue_per_kpi.shape[0])

    if any(n_geo != expected_n_geos for n_geo in n_geos_list):
      raise ValueError(
          'All tensors with a geo dimension must have'
          f' {expected_n_geos} geos (as defined in `meridian.InputData`).'
      )

    if any(n_time != expected_n_times for n_time in n_times_list):
      raise ValueError(
          'All tensors with a time dimension must have'
          f' {expected_n_times} times (as defined in `time` argument).'
      )

  def _allocate_tensor_by_population(
      self, tensor: backend.Tensor, required_ndim: int = 3
  ):
    """Allocates a tensor of shape (time,) or (time, channel) by the population.

    Args:
      tensor: A tensor of shape (time,) or (time, channel).
      required_ndim: The required number of dimensions for the tensor.

    Returns:
      The scaled tensor of shape (geo, time) or (geo, time, channel).
    """
    if tensor.ndim == required_ndim:
      return tensor

    if tensor.ndim != required_ndim - 1:
      raise ValueError(
          'Tensor must have 1 less than the required number of dimensions, '
          f'{required_ndim}, in order to be allocated by population. Found '
          f'{tensor.ndim} dimensions.'
      )

    population = self._analyzer.model_context.input_data.population
    normalized_population = population / backend.reduce_sum(population)  # pyrefly: ignore[bad-argument-type]
    if tensor.ndim == 1:
      reshaped_population = normalized_population[:, backend.newaxis]
      reshaped_tensor = tensor[backend.newaxis, :]
    else:
      reshaped_population = normalized_population[
          :, backend.newaxis, backend.newaxis
      ]
      reshaped_tensor = tensor[backend.newaxis, :, :]
    return reshaped_tensor * reshaped_population


def get_optimization_bounds(
    n_channels: int,
    spend: np.ndarray,
    round_factor: int,
    spend_constraint_lower: _SpendConstraint,
    spend_constraint_upper: _SpendConstraint,
) -> tuple[np.ndarray, np.ndarray]:
  """Get optimization bounds from spend and spend constraints.

  Args:
    n_channels: Integer number of total channels.
    spend: np.ndarray with size `n_total_channels` containing media-level spend
      for all media and RF channels.
    round_factor: Integer number of digits to round optimization bounds to.
    spend_constraint_lower: Numeric list of size `n_total_channels` or float
      (same constraint for all media) indicating the lower bound of media-level
      spend. The lower bound of media-level spend is `(1 -
      spend_constraint_lower) * budget * allocation`. The value must be between
      0 and 1.
    spend_constraint_upper: Numeric list of size `n_total_channels` or float
      (same constraint for all media) indicating the upper bound of media-level
      spend. The upper bound of media-level spend is `(1 +
      spend_constraint_upper) * budget * allocation`.

  Returns:
    lower_bound: np.ndarray of size `n_total_channels` containing the treated
      lower bound spend for each media and RF channel.
    upper_bound: np.ndarray of size `n_total_channels` containing the treated
      upper bound spend for each media and RF channel.
  """
  spend_bounds = _get_spend_bounds(
      n_channels=n_channels,
      spend_constraint_lower=spend_constraint_lower,
      spend_constraint_upper=spend_constraint_upper,
  )
  lower = np.round(spend_bounds[0] * spend, round_factor).astype(int)
  upper = np.round(spend_bounds[1] * spend, round_factor).astype(int)
  return (lower, upper)


def _data_fingerprint(data: tensors.DataTensors) -> str:
  """Returns a digest of the data that an optimization grid depends on.

  This covers the paid media data, `revenue_per_kpi` and the media and RF spend.
  """
  digest = hashlib.sha256()
  for name in c.PERFORMANCE_DATA:
    value = getattr(data, name)
    digest.update(name.encode())
    if value is None:
      continue
    array = np.ascontiguousarray(np.asarray(value))
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
  return digest.hexdigest()


def get_round_factor(budget: float, gtol: float) -> int:
  """Gets the number of integer digits to round off of budget.

  Args:
    budget: Float number for total advertising budget.
    gtol: Float indicating the acceptable relative error for the budget used in
      the grid setup. The budget will be rounded by `10^n`, where `n` is the
      smallest int such that `(budget - rounded_budget) <= (budget * gtol)`.
      `gtol` must be less than 1.

  Returns:
    Integer number of digits to round budget to.
  """
  tolerance = budget * gtol
  if gtol >= 1.0:
    raise ValueError('gtol must be less than one.')
  elif budget <= 0.0:
    raise ValueError('`budget` must be greater than zero.')
  elif tolerance < 1.0:
    return 0
  else:
    return -int(math.log10(tolerance)) - 1


def _validate_pct_of_spend(
    n_channels: int,
    hist_spend: np.ndarray,
    pct_of_spend: Sequence[float] | None,
) -> np.ndarray:
  """Validates and returns the percent of spend."""
  if pct_of_spend is not None:
    if len(pct_of_spend) != n_channels:
      raise ValueError('Percent of spend must be specified for all channels.')
    if not math.isclose(np.sum(pct_of_spend), 1.0, abs_tol=0.001):
      raise ValueError('Percent of spend must sum to one.')
    return np.array(pct_of_spend)
  else:
    return hist_spend / np.sum(hist_spend)


def _validate_spend_constraints(
    n_channels: int,
    const_lower: _SpendConstraint,
    const_upper: _SpendConstraint,
) -> tuple[np.ndarray, np.ndarray]:
  """Validates and returns the spend constraint requirements."""

  def get_const_array(const: _SpendConstraint) -> np.ndarray:
    if isinstance(const, (float, int)):
      const = np.array([const])  # pyrefly: ignore[bad-assignment]
    else:
      const = np.array(const)  # pyrefly: ignore[bad-assignment]
    return const  # pyrefly: ignore[bad-return]

  const_lower = get_const_array(const_lower)  # pyrefly: ignore[bad-assignment]
  const_upper = get_const_array(const_upper)  # pyrefly: ignore[bad-assignment]

  if any(
      len(const) not in (1, n_channels) for const in [const_lower, const_upper]  # pyrefly: ignore[bad-argument-type]
  ):
    raise ValueError(
        'Spend constraints must be either a single constraint or be specified'
        ' for all channels.'
    )

  for const in const_lower:  # pyrefly: ignore[not-iterable]
    if not 0.0 <= const <= 1.0:
      raise ValueError(
          'The lower spend constraint must be between 0 and 1 inclusive.'
      )
  for const in const_upper:  # pyrefly: ignore[not-iterable]
    if const < 0:
      raise ValueError('The upper spend constraint must be positive.')

  return (const_lower, const_upper)  # pyrefly: ignore[bad-return]


def _get_spend_bounds(
    n_channels: int,
    spend_constraint_lower: _SpendConstraint,
    spend_constraint_upper: _SpendConstraint,
) -> tuple[np.ndarray, np.ndarray]:
  """Get spend bounds from spend constraints.

  Args:
    n_channels: Integer number of total channels.
    spend_constraint_lower: Numeric list of size `n_total_channels` or float
      (same constraint for all media) indicating the lower bound of media-level
      spend. The lower bound of media-level spend is `(1 -
      spend_constraint_lower) * budget * allocation`. The value must be between
      0 and 1.
    spend_constraint_upper: Numeric list of size `n_total_channels` or float
      (same constraint for all media) indicating the upper bound of media-level
      spend. The upper bound of media-level spend is `(1 +
      spend_constraint_upper) * budget * allocation`.

  Returns:
    spend_bounds: tuple of np.ndarray of size `n_total_channels` containing
      the untreated lower and upper bound spend for each media and RF channel.
  """
  spend_const_lower, spend_const_upper = _validate_spend_constraints(
      n_channels,
      spend_constraint_lower,
      spend_constraint_upper,
  )
  spend_bounds = (
      np.maximum((1 - spend_const_lower), 0),
      (1 + spend_const_upper),
  )
  return spend_bounds


def _validate_budget(
    fixed_budget: bool,
    budget: float | None,
    target_roi: float | None,
    target_mroi: float | None,
) -> None:
  """Validates the budget optimization arguments."""
  if fixed_budget:
    if target_roi is not None:
      raise ValueError(
          '`target_roi` is only used for flexible budget scenarios.'
      )
    if target_mroi is not None:
      raise ValueError(
          '`target_mroi` is only used for flexible budget scenarios.'
      )
    if budget is not None and budget <= 0:
      raise ValueError('`budget` must be greater than zero.')
  else:
    if budget is not None:
      raise ValueError('`budget` is only used for fixed budget scenarios.')
    if target_roi is None and target_mroi is None:
      raise ValueError(
          'Must specify either `target_roi` or `target_mroi` for flexible'
          ' budget optimization.'
      )
    if target_roi is not None and target_mroi is not None:
      raise ValueError(
          'Must specify only one of `target_roi` or `target_mroi` for'
          'flexible budget optimization.'
      )


def _roi_grid_rounding_decimals(roi_grid: np.ndarray) -> int:
  """Returns the number of decimals used to round the iterative ROI grid.

  The precision is `_ROI_GRID_SIGNIFICANT_DECIMALS` significant digits relative
  to the largest absolute finite ROI in the grid, and never coarser than
  `_ROI_GRID_SIGNIFICANT_DECIMALS` absolute decimals. This keeps distinct
  marginal ROIs of small magnitude (for example, `1e-9`) from collapsing into
  the same rounded value.

  Args:
    roi_grid: The iterative ROI grid. May contain NaNs.

  Returns:
    The number of decimals to pass to `np.round`.
  """
  finite_abs = np.abs(roi_grid[np.isfinite(roi_grid)])
  max_abs = finite_abs.max() if finite_abs.size else 0.0
  if max_abs == 0:
    return _ROI_GRID_SIGNIFICANT_DECIMALS
  magnitude = int(np.floor(np.log10(max_abs)))
  return max(
      _ROI_GRID_SIGNIFICANT_DECIMALS,
      _ROI_GRID_SIGNIFICANT_DECIMALS - magnitude,
  )


def _exceeds_optimization_constraints(
    spend: np.ndarray,
    incremental_outcome: np.ndarray,
    roi_grid_point: float,
    scenario: FixedBudgetScenario | FlexibleBudgetScenario,
    roi_decimals: int,
) -> bool:
  """Checks optimization scenario constraints.

    Optimality is verified within the optimization constraints, such as budget
    flexibility, target_roi, and target_mroi.

  Args:
    spend: np.ndarray with dimensions (`n_total_channels`) containing spend per
      channel for all media and RF channels.
    incremental_outcome: np.ndarray with dimensions (`n_total_channels`)
      containing incremental outcome per channel for all media and RF channels.
    roi_grid_point: float roi for non-optimized optimation step, rounded to
      `roi_decimals` decimals.
    scenario: FixedBudgetScenario or FlexibleBudgetScenario.
    roi_decimals: Number of decimals the iterative ROI grid is rounded to. ROI
      comparisons are made at this precision.

  Returns:
    bool indicating whether optimal spend and incremental outcome have been
      found, given the optimization constraints.
  """
  if isinstance(scenario, FixedBudgetScenario):
    # total_budget is guaranteed to be not None.
    return np.sum(spend) > scenario.total_budget
  elif (
      isinstance(scenario, FlexibleBudgetScenario)
      and scenario.target_metric == c.ROI
  ):
    cur_total_roi = np.sum(incremental_outcome) / np.sum(spend)
    # In addition to the total roi being less than the target roi, the roi of
    # the current optimization step should also be less than the total roi.
    # Without the second condition, the optimization algorithm may not have
    # found the roi point close to the target roi yet.
    target_value = scenario.target_value
    # Compare the step ROI with the total ROI at the same precision as the
    # rounded step ROI. Otherwise a step from zero spend (whose step ROI equals
    # the total ROI) or a step along a nearly linear response curve would be
    # rejected depending on rounding. The target threshold stays exact.
    rounded_total_roi = np.round(cur_total_roi, decimals=roi_decimals)
    return cur_total_roi < target_value and roi_grid_point < rounded_total_roi
  else:
    return roi_grid_point < scenario.target_value


def _raise_warning_if_response_curves_non_monotonic(
    incremental_outcome_grid: xr.DataArray,
    channels: Sequence[str],
) -> None:
  """Raises a warning if the response curve of any channel is non-monotonic.

  Response curves can be non-monotonic (that is, have regions of negative slope)
  when `media_effects_dist='normal'`, because some geos may have negative
  coefficient estimates and geos saturate at different rates. The hill-climbing
  optimization algorithm assumes concave response curves and may not find the
  global optimum when a response curve is non-monotonic.

  Args:
    incremental_outcome_grid: Discrete grid with dimensions (`grid_length` x
      `n_channels`) containing incremental outcome by channel, where the spend
      is increasing along the first dimension. Missing grid points are `NaN`.
    channels: The channel names, in the same order as the grid columns.
  """
  outcome_grid = np.asarray(incremental_outcome_grid.values, dtype=np.float64)
  non_monotonic_channels = []
  for i, channel in enumerate(channels):
    outcome = outcome_grid[:, i]
    outcome = outcome[~np.isnan(outcome)]
    if outcome.size < 2:
      continue
    # Compare each grid point to the running maximum of all preceding grid
    # points, so that a sequence of small consecutive drops is flagged when the
    # total drop is material. The tolerance allows for floating point noise
    # between grid points, which is most likely to occur when the response
    # curve is nearly saturated.
    tolerance = _MONOTONICITY_RTOL * np.max(np.abs(outcome))
    if np.any(np.maximum.accumulate(outcome) - outcome > tolerance):
      non_monotonic_channels.append(channel)
  if non_monotonic_channels:
    warnings.warn(
        'Optimizer may not find the global optimum due to non-monotonic'
        f' response curves for channels: {non_monotonic_channels}. This issue'
        " can be avoided by using `media_effects_dist='log_normal'`."
    )


def _raise_warning_if_target_constraints_not_met(
    target_roi: float | None,
    target_mroi: float | None,
    optimized_data: xr.Dataset,
) -> None:
  """Raises a warning if the target constraints are not met."""
  if target_roi:
    # Total ROI is a scalar value.
    optimized_roi = optimized_data.attrs[c.TOTAL_ROI]
    if optimized_roi < target_roi:
      warnings.warn(
          f'Target ROI constraint was not met. The target ROI is {target_roi}'
          f', but the actual ROI is {optimized_roi}.'
      )
  elif target_mroi:
    # Compare each channel's marginal ROI to the target.
    # optimized_data[c.MROI] is an array of shape (n_channels, 4), where the
    # last dimension is [mean, median, ci_lo, ci_hi].
    optimized_mroi = optimized_data[c.MROI][:, 0]
    # Replace NaN with -np.inf so it's treated as failing the constraint.
    # +/-inf will be converted to large-magnitude finite numbers.
    compare_mroi = np.nan_to_num(optimized_mroi, nan=-np.inf)
    if np.any(compare_mroi < target_mroi):
      warnings.warn(
          'Target marginal ROI constraint was not met. The target marginal'
          f' ROI is {target_mroi}, but the actual channel marginal ROIs are'
          f' {optimized_mroi}.'
      )


def _expand_tensor(tensor: backend.Tensor, required_shape: tuple[int, ...]):
  """Expands a tensor to the required number of dimensions."""
  if tensor.shape == required_shape:
    return tensor
  if tensor.ndim == 0:
    return backend.fill(required_shape, tensor)

  # Tensor must be less than or equal to the required number of dimensions and
  # the shape must match the required shape excluding the difference in number
  # of dims.
  if tensor.ndim <= len(required_shape) and list(tensor.shape) == list(
      required_shape[-tensor.ndim :]
  ):
    n_tile_dims = len(required_shape) - tensor.ndim
    repeats = list(required_shape[:n_tile_dims]) + [1] * tensor.ndim
    reshaped_tensor = backend.reshape(
        tensor, [1] * n_tile_dims + list(tensor.shape)  # pyrefly: ignore[bad-argument-type]
    )
    return backend.tile(reshaped_tensor, repeats)

  raise ValueError(
      f'Cannot expand tensor with shape {tensor.shape} to target'
      f' {required_shape}.'
  )


def _expand_selected_times(
    model_context: context.ModelContext,
    start_date: tc.Date,
    end_date: tc.Date,
    new_data: tensors.DataTensors | None,
) -> list[str] | None:
  """Creates selected_times from start_date and end_date.

  This function creates `selected_times` argument based on `start_date`,
  `end_date` and `new_data`. If `new_data` is not used or `new_data.time` is
  None, dates are selected from `model_context.expand_selected_time_dims`.
  Otherwise, dates are selected from `new_data.expand_selected_time_dims`.

  Args:
    model_context: The `ModelContext` object with original data.
    start_date: Start date of the selected time period.
    end_date: End date of the selected time period.
    new_data: The optional `DataTensors` object.

  Returns:
    If both `start_date` and `end_date` are `None`, returns `None`. Otherwise,
    returns a list of strings with selected dates.
  """
  if new_data is not None and new_data.time is not None:
    return new_data.expand_selected_time_dims(
        start_date=start_date,
        end_date=end_date,
    )
  return model_context.expand_selected_time_dims(
      start_date=start_date,
      end_date=end_date,
  )
