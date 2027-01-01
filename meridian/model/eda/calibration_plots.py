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

"""Plotting and visualization functions for prior calibration in EDA."""

from collections.abc import Callable, Sequence
import dataclasses
import math
from typing import TypeVar

import altair as alt
from meridian import backend
from meridian import constants
from meridian.model.calibration import base as calibration_base
from meridian.model.calibration import experiments as calibration_experiments
from meridian.model.eda import constants as eda_constants
from meridian.model.eda import eda_outcome
import numpy as np
import pandas as pd
import xarray as xr

__all__ = [
    'CalibrationPlotData',
    'build_calibration_chart',
    'build_experiment_adjustment_data',
    'build_experiment_adjustment_grid',
    'create_interactive_hover_layers',
    'create_roi_grid',
    'filter_and_sort_experiments',
    'get_experiment_label_suffix',
    'make_calibration_plot_df',
    'make_density_line_chart',
    'plot_single_channel_calibration',
    'prepare_calibration_data',
]


def make_calibration_plot_df(
    x: np.ndarray, y: np.ndarray, label: str
) -> pd.DataFrame:
  """Helper to create a DataFrame for calibration plotting."""
  return pd.DataFrame({
      constants.ROI: x,
      eda_constants.DENSITY: y,
      eda_constants.LABEL: label,
  })


def create_roi_grid(
    calibrated_prior_dist: backend.tfd.Distribution,
    experiments: Sequence[calibration_base.CalibratedExperiment],
) -> np.ndarray:
  """Creates a grid of ROI values for plotting PDFs."""
  prior_upper_quantile = float(
      np.array(
          calibrated_prior_dist.quantile(eda_constants.PRIOR_QUANTILE_THRESHOLD)
      ).item()
  )
  prior_lower_quantile = float(
      np.array(
          calibrated_prior_dist.quantile(
              1 - eda_constants.PRIOR_QUANTILE_THRESHOLD
          )
      ).item()
  )

  exp_mins, exp_maxs = [], []
  for exp in experiments:
    res = exp.adjusted_experiment_result
    margin = eda_constants.EXPERIMENT_SD_MULTIPLIER * res.standard_error
    exp_mins.append(res.point_estimate - margin)
    exp_maxs.append(res.point_estimate + margin)

  min_val = min([prior_lower_quantile] + exp_mins)
  x_min = (
      eda_constants.ROI_GRID_BOUND_MULTIPLIER * min_val
      if min_val < 0
      else eda_constants.MIN_ROI
  )

  max_val = max([prior_upper_quantile] + exp_maxs)
  x_max = eda_constants.ROI_GRID_BOUND_MULTIPLIER * max_val
  return np.linspace(x_min, x_max, eda_constants.ROI_GRID_POINTS)


_T = TypeVar('_T')


def filter_and_sort_experiments(
    experiments: Sequence[_T],
    get_se_fn: Callable[[_T], float],
    limit_experiments: int | None,
    sort_experiments: bool,
) -> Sequence[tuple[int, _T]]:
  """Associates experiments with 1-based indices, filters by SE, and sorts by index."""
  indexed_experiments = list(enumerate(experiments, start=1))
  if sort_experiments:
    sorted_experiments = sorted(
        indexed_experiments, key=lambda item: get_se_fn(item[1])
    )
  else:
    sorted_experiments = list(indexed_experiments)

  if limit_experiments is not None:
    sorted_experiments = sorted_experiments[:limit_experiments]
  return sorted(sorted_experiments, key=lambda item: item[0])


@dataclasses.dataclass(frozen=True)
class CalibrationPlotData:
  """Container for calibration plotting DataFrames.

  Attributes:
    baseline_df: Optional DataFrame containing the baseline prior PDF curve
      data, or None if no baseline prior exists.
    exp_dfs: List of DataFrames, each containing a single experiment's
      likelihood PDF curve data.
    intermediary_df: DataFrame containing the intermediary prior density
      histogram data.
    calibrated_df: DataFrame containing the calibrated Meridian prior PDF curve
      data.
  """

  baseline_df: pd.DataFrame | None
  exp_dfs: list[pd.DataFrame]
  intermediary_df: pd.DataFrame
  calibrated_df: pd.DataFrame


def get_experiment_label_suffix(
    source_type: calibration_base.SourceType,
) -> str:
  """Returns the formatted label suffix based on experiment source type."""
  return eda_constants.EXPERIMENT_SOURCE_TYPE_TO_LABEL_SUFFIX.get(
      source_type,
      eda_constants.EXPERIMENT_SOURCE_TYPE_TO_LABEL_SUFFIX[
          calibration_base.SourceType.GENERIC
      ],
  )


def prepare_calibration_data(
    calibrated_output: calibration_experiments.CalibrationOutput,
    calibrated_prior_dist: backend.tfd.Distribution,
    indexed_experiments: Sequence[
        tuple[int, calibration_base.CalibratedExperiment]
    ],
    rng_handler: backend.RNGHandler,
) -> CalibrationPlotData:
  """Prepares the DataFrames for calibration plotting."""
  samples = np.array(
      calibrated_output.intermediary_prior.sample(
          sample_shape=(eda_constants.DEFAULT_PRIOR_N_DRAW,),
          seed=rng_handler.get_next_seed(),
      )
  ).flatten()

  experiments = [exp for _, exp in indexed_experiments]
  grid = create_roi_grid(calibrated_prior_dist, experiments)
  x_min, x_max = grid[0], grid[-1]

  density, bins = np.histogram(
      samples,
      bins=eda_constants.HISTOGRAM_BINS,
      range=(x_min, x_max),
      density=True,
  )
  bin_centers = (bins[:-1] + bins[1:]) / 2

  baseline_df = None
  if calibrated_output.baseline_prior is not None:
    baseline_pdf = np.array(calibrated_output.baseline_prior.prob(grid))
    baseline_df = make_calibration_plot_df(
        grid, baseline_pdf, eda_constants.BASELINE_PRIOR
    )

  exp_dfs = []
  for exp_idx, exp in indexed_experiments:
    mu = exp.adjusted_experiment_result.point_estimate
    sigma = exp.adjusted_experiment_result.standard_error
    exp_dist = backend.tfd.Normal(loc=mu, scale=sigma)
    exp_pdf = np.array(exp_dist.prob(grid))
    label_suffix = get_experiment_label_suffix(exp.source_type)
    label = f'{eda_constants.EXPERIMENT_LABEL_PREFIX} {exp_idx}{label_suffix}'
    exp_dfs.append(make_calibration_plot_df(grid, exp_pdf, label))

  intermediary_df = make_calibration_plot_df(
      bin_centers, density, eda_constants.INTERMEDIARY_PRIOR
  )

  calibrated_pdf = np.array(calibrated_prior_dist.prob(grid))
  calibrated_df = make_calibration_plot_df(
      grid, calibrated_pdf, eda_constants.CALIBRATED_PRIOR
  )

  return CalibrationPlotData(
      baseline_df=baseline_df,
      exp_dfs=exp_dfs,
      intermediary_df=intermediary_df,
      calibrated_df=calibrated_df,
  )


def make_density_line_chart(
    df: pd.DataFrame,
    color_scale: alt.Scale,
    legend_selection: alt.Parameter,
    tooltips: Sequence[alt.Tooltip],
    stroke_dash: Sequence[int] | None = None,
    stroke_width: float = 2.0,
) -> alt.Chart:
  """Creates a line chart with standardized encoding, tooltips, and legend selection opacity."""
  kwargs = {'strokeWidth': stroke_width}
  if stroke_dash:
    kwargs['strokeDash'] = stroke_dash  # pyrefly: ignore[bad-assignment]
  return (
      alt.Chart(df)
      .mark_line(**kwargs)
      .encode(
          x=f'{constants.ROI}:Q',
          y=f'{eda_constants.DENSITY}:Q',
          color=alt.Color(f'{eda_constants.LABEL}:N', scale=color_scale),
          opacity=alt.condition(
              legend_selection, alt.value(1.0), alt.value(0.15)
          ),
          tooltip=tooltips,
      )
  )


def create_interactive_hover_layers(
    combined_df: pd.DataFrame,
    color_scale: alt.Scale,
    tooltips: Sequence[alt.Tooltip],
) -> list[alt.Chart]:
  """Creates transparent trigger points, active circle highlights, and vertical rule lines."""
  hover_selection = alt.selection_point(
      fields=[constants.ROI],
      nearest=True,
      on='pointerover',
      empty=False,
  )
  points = (
      alt.Chart(combined_df)
      .mark_point(size=1)
      .encode(
          x=f'{constants.ROI}:Q',
          opacity=alt.value(0.0),
      )
      .add_params(hover_selection)
  )
  active_circles = (
      alt.Chart(combined_df)
      .mark_circle(size=50)
      .encode(
          x=f'{constants.ROI}:Q',
          y=f'{eda_constants.DENSITY}:Q',
          color=alt.Color(f'{eda_constants.LABEL}:N', scale=color_scale),
          opacity=alt.condition(
              hover_selection, alt.value(1.0), alt.value(0.0)
          ),
          tooltip=tooltips,
      )
  )
  rule = (
      alt.Chart(combined_df)
      .mark_rule(color='gray', strokeDash=[2, 2], opacity=0.7)
      .encode(x=f'{constants.ROI}:Q')
      .transform_filter(hover_selection)
  )
  return [points, active_circles, rule]


def build_calibration_chart(
    ch_name: str,
    plot_data: CalibrationPlotData,
    spend: float | None = None,
) -> alt.Chart:
  """Builds the Altair chart for a single channel.

  Args:
    ch_name: The name of the channel being plotted.
    plot_data: Container holding the empirical, baseline, calibrated, and
      experiment DataFrames.
    spend: Optional total media spend for the channel, used in plot titles.

  Returns:
    An Altair Chart containing the 1x2 side-by-side calibration subplots.
  """
  exp_labels = []
  for df in plot_data.exp_dfs:
    if not df.empty and eda_constants.LABEL in df.columns:
      exp_labels.append(df[eda_constants.LABEL].iloc[0])

  domain = []
  range_ = []
  if plot_data.baseline_df is not None:
    domain.append(eda_constants.BASELINE_PRIOR)
    range_.append(eda_constants.BASELINE_PRIOR_COLOR)

  domain.extend(exp_labels)
  range_.extend([
      eda_constants.EXPERIMENT_COLORS[i % len(eda_constants.EXPERIMENT_COLORS)]
      for i in range(len(exp_labels))
  ])

  domain.extend([
      eda_constants.INTERMEDIARY_PRIOR,
      eda_constants.CALIBRATED_PRIOR,
  ])
  range_.extend([
      eda_constants.INTERMEDIARY_PRIOR_COLOR,
      eda_constants.CALIBRATED_PRIOR_COLOR,
  ])

  unified_color_scale = alt.Scale(domain=domain, range=range_)

  x_title = constants.ROI.upper()
  y_title = eda_constants.DENSITY.capitalize()

  legend_selection = alt.selection_point(
      fields=[eda_constants.LABEL], bind='legend'
  )

  tooltips = [
      alt.Tooltip(f'{eda_constants.LABEL}:N', title='Type'),
      alt.Tooltip(f'{constants.ROI}:Q', title=x_title, format='.2f'),
      alt.Tooltip(f'{eda_constants.DENSITY}:Q', title=y_title, format='.4f'),
  ]

  intermediary_chart = (
      alt.Chart(plot_data.intermediary_df)
      .mark_bar()
      .encode(
          x=alt.X(f'{constants.ROI}:Q', title=x_title),
          y=alt.Y(f'{eda_constants.DENSITY}:Q', title=y_title),
          color=alt.Color(
              f'{eda_constants.LABEL}:N',
              scale=unified_color_scale,
              legend=alt.Legend(title=None),
          ),
          opacity=alt.condition(
              legend_selection, alt.value(0.4), alt.value(0.1)
          ),
          tooltip=tooltips,
      )
  )

  left_layers = [intermediary_chart]
  left_df_list = [plot_data.intermediary_df]

  if plot_data.baseline_df is not None:
    left_layers.append(
        make_density_line_chart(
            plot_data.baseline_df,
            unified_color_scale,
            legend_selection,
            tooltips,
            stroke_dash=[5, 5],
        )
    )
    left_df_list.append(plot_data.baseline_df)

  if plot_data.exp_dfs:
    combined_exp_df = pd.concat(plot_data.exp_dfs)
    left_layers.append(
        make_density_line_chart(
            combined_exp_df,
            unified_color_scale,
            legend_selection,
            tooltips,
        )
    )
    left_df_list.append(combined_exp_df)

  left_hover_layers = create_interactive_hover_layers(
      pd.concat(left_df_list), unified_color_scale, tooltips
  )
  left_layers.extend(left_hover_layers)

  left_subplot = (
      alt.layer(*left_layers)
      .properties(
          title=alt.TitleParams(
              text=eda_constants.CALIBRATION_LEFT_PLOT_TITLE,
              anchor='start',
              fontSize=12,
          ),
          width=280,
          height=200,
      )
      .add_params(legend_selection)
  )

  calibrated_line_chart = make_density_line_chart(
      plot_data.calibrated_df,
      unified_color_scale,
      legend_selection,
      tooltips,
      stroke_width=2.5,
  )

  right_combined_df = pd.concat(
      [plot_data.intermediary_df, plot_data.calibrated_df]
  )
  right_hover_layers = create_interactive_hover_layers(
      right_combined_df, unified_color_scale, tooltips
  )

  right_subplot = (
      alt.layer(
          intermediary_chart,
          calibrated_line_chart,
          *right_hover_layers,
      )
      .properties(
          title=alt.TitleParams(
              text=eda_constants.CALIBRATION_RIGHT_PLOT_TITLE,
              anchor='start',
              fontSize=12,
          ),
          width=280,
          height=200,
      )
      .add_params(legend_selection)
  )

  channel_title = f'Prior Calibration: {ch_name}'
  if spend is not None:
    channel_title += f' (Total Spend: ${spend:,.0f})'

  return (
      alt.hconcat(left_subplot, right_subplot)
      .resolve_scale(y='shared')
      .properties(
          title=alt.TitleParams(
              text=channel_title,
              anchor='start',
              fontSize=14,
              fontWeight='bold',
          )
      )
  )


def plot_single_channel_calibration(
    ch_name: str,
    calibrated_output: calibration_experiments.CalibrationOutput,
    calibrated_prior_dist: backend.tfd.Distribution,
    indexed_experiments: Sequence[
        tuple[int, calibration_base.CalibratedExperiment]
    ],
    rng_handler: backend.RNGHandler,
    total_spend_da: xr.DataArray | None,
    show_spend_in_title: bool,
) -> alt.Chart:
  """Coordinates plotting for a single channel."""
  plot_data = prepare_calibration_data(
      calibrated_output=calibrated_output,
      calibrated_prior_dist=calibrated_prior_dist,
      indexed_experiments=indexed_experiments,
      rng_handler=rng_handler,
  )

  if (
      show_spend_in_title
      and total_spend_da is not None
      and ch_name in total_spend_da[constants.CHANNEL].values
  ):
    spend = float(total_spend_da.sel({constants.CHANNEL: ch_name}).values)
  else:
    spend = None

  return build_calibration_chart(
      ch_name=ch_name,
      plot_data=plot_data,
      spend=spend,
  )


def _calculate_unadjusted_raw(
    experiment: calibration_base.CalibratedExperiment,
) -> eda_outcome.ExperimentAdjustmentStageData:
  """Calculates Unadjusted (Raw) [Mean, SE] for an experiment.

  Args:
    experiment: CalibratedExperiment instance.

  Returns:
    ExperimentAdjustmentStageData for Unadjusted (Raw) stage.
  """
  return eda_outcome.ExperimentAdjustmentStageData(
      stage=eda_outcome.CalibrationExperimentAdjustmentStage.UNADJUSTED_RAW,
      point_estimate=experiment.raw_experiment_result.point_estimate,
      standard_error=experiment.raw_experiment_result.standard_error,
  )


def _calculate_spend_adjusted(
    experiment: calibration_base.CalibratedExperiment,
) -> eda_outcome.ExperimentAdjustmentStageData:
  """Calculates Spend Adjusted [Mean, SE] for an experiment.

  Args:
    experiment: CalibratedExperiment instance.

  Returns:
    ExperimentAdjustmentStageData for Spend Adjusted stage.

  Raises:
    ValueError: If `1.0 + tau_spend` is negative.
  """
  sigma_raw = experiment.raw_experiment_result.standard_error
  tau_s = experiment.tau_spend
  if tau_s < -1.0:
    raise ValueError(f'`tau_spend` must be >= -1.0, got {tau_s}.')

  se2 = sigma_raw * math.sqrt(1.0 + tau_s)
  return eda_outcome.ExperimentAdjustmentStageData(
      stage=eda_outcome.CalibrationExperimentAdjustmentStage.SPEND_ADJUSTED,
      point_estimate=experiment.raw_experiment_result.point_estimate,
      standard_error=se2,
  )


def _calculate_spend_duration_adjusted(
    experiment: calibration_base.CalibratedExperiment,
) -> eda_outcome.ExperimentAdjustmentStageData:
  """Calculates Spend + Duration Adjusted [Mean, SE] for an experiment.

  Args:
    experiment: CalibratedExperiment instance.

  Returns:
    ExperimentAdjustmentStageData for Spend + Duration Adjusted stage.

  Raises:
    ValueError: If `1.0 + tau_spend + tau_duration` is negative.
  """
  mu_raw = experiment.raw_experiment_result.point_estimate
  sigma_raw = experiment.raw_experiment_result.standard_error
  gamma_d = experiment.gamma_duration
  tau_s = experiment.tau_spend
  tau_d = experiment.tau_duration

  if 1.0 + tau_s + tau_d < 0.0:
    raise ValueError(
        '`1.0 + tau_spend + tau_duration` must be >= 0, got'
        f' {1.0 + tau_s + tau_d}.'
    )

  mean3 = gamma_d * mu_raw
  se3 = sigma_raw * math.sqrt(1.0 + tau_s + tau_d)
  return eda_outcome.ExperimentAdjustmentStageData(
      stage=eda_outcome.CalibrationExperimentAdjustmentStage.SPEND_DURATION_ADJUSTED,
      point_estimate=mean3,
      standard_error=se3,
  )


def _calculate_spend_duration_recency_adjusted(
    experiment: calibration_base.CalibratedExperiment,
) -> eda_outcome.ExperimentAdjustmentStageData:
  """Calculates Spend + Duration + Recency Adjusted [Mean, SE] for an experiment.

  Args:
    experiment: CalibratedExperiment instance.

  Returns:
    ExperimentAdjustmentStageData for Spend + Duration + Recency Adjusted stage.

  Raises:
    ValueError: If `1.0 + tau_spend + tau_duration + tau_recency` is negative.
  """
  mu_raw = experiment.raw_experiment_result.point_estimate
  sigma_raw = experiment.raw_experiment_result.standard_error
  gamma_d = experiment.gamma_duration
  tau_s = experiment.tau_spend
  tau_d = experiment.tau_duration
  tau_r = experiment.tau_recency

  if 1.0 + tau_s + tau_d + tau_r < 0.0:
    raise ValueError(
        '`1.0 + tau_spend + tau_duration + tau_recency` must be >= 0, got'
        f' {1.0 + tau_s + tau_d + tau_r}.'
    )

  mean4 = gamma_d * mu_raw
  se4 = sigma_raw * math.sqrt(1.0 + tau_s + tau_d + tau_r)
  return eda_outcome.ExperimentAdjustmentStageData(
      stage=eda_outcome.CalibrationExperimentAdjustmentStage.SPEND_DURATION_RECENCY_ADJUSTED,
      point_estimate=mean4,
      standard_error=se4,
  )


def _calculate_spend_duration_recency_user_adjusted(
    experiment: calibration_base.CalibratedExperiment,
) -> eda_outcome.ExperimentAdjustmentStageData:
  """Calculates Stage 5 (Optional User): Spend + Duration + Recency + User Adjusted [Mean, SE].

  Args:
    experiment: CalibratedExperiment instance.

  Returns:
    ExperimentAdjustmentStageData for Spend + Duration + Recency + User Adjusted
    stage.

  Raises:
    ValueError: If `1.0 + tau_spend + tau_duration + tau_recency +
    user_standard_error_adjustment` is negative.
  """
  mu_raw = experiment.raw_experiment_result.point_estimate
  sigma_raw = experiment.raw_experiment_result.standard_error
  gamma_d = experiment.gamma_duration
  tau_s = experiment.tau_spend
  tau_d = experiment.tau_duration
  tau_r = experiment.tau_recency
  gamma_user = (
      experiment.user_point_estimate_adjustment
      if experiment.user_point_estimate_adjustment is not None
      else 0.0
  )
  tau_user = (
      experiment.user_standard_error_adjustment
      if experiment.user_standard_error_adjustment is not None
      else 0.0
  )

  sum_tau = 1.0 + tau_s + tau_d + tau_r + tau_user
  if sum_tau < 0.0:
    raise ValueError(
        '`1.0 + tau_spend + tau_duration + tau_recency +'
        f' user_standard_error_adjustment` must be >= 0, got {sum_tau}.'
    )

  mean5 = (gamma_d + gamma_user) * mu_raw
  se5 = sigma_raw * math.sqrt(sum_tau)
  return eda_outcome.ExperimentAdjustmentStageData(
      stage=eda_outcome.CalibrationExperimentAdjustmentStage.SPEND_DURATION_RECENCY_USER_ADJUSTED,
      point_estimate=mean5,
      standard_error=se5,
  )


def _calculate_final_adjusted(
    experiment: calibration_base.CalibratedExperiment,
) -> eda_outcome.ExperimentAdjustmentStageData:
  """Calculates Adjusted (Final) [Mean, SE] for an experiment.

  Args:
    experiment: CalibratedExperiment instance.

  Returns:
    ExperimentAdjustmentStageData for Final Adjusted stage.
  """
  return eda_outcome.ExperimentAdjustmentStageData(
      stage=eda_outcome.CalibrationExperimentAdjustmentStage.FINAL_ADJUSTED,
      point_estimate=experiment.adjusted_experiment_result.point_estimate,
      standard_error=experiment.adjusted_experiment_result.standard_error,
  )


def build_experiment_adjustment_data(
    exp: calibration_base.CalibratedExperiment,
) -> eda_outcome.ExperimentAdjustmentData:
  """Computes step-by-step adjustment stages for a single calibrated experiment.

  Args:
    exp: A calibrated experiment containing raw inputs, variance inflation
      factors, optional user adjustment deltas, and final adjusted metrics.

  Returns:
    An ``ExperimentAdjustmentData`` instance containing the ordered adjustment
    stages (unadjusted raw, spend, duration, recency, optional user override,
    and final adjusted).
  """
  stages = [
      _calculate_unadjusted_raw(exp),
      _calculate_spend_adjusted(exp),
      _calculate_spend_duration_adjusted(exp),
      _calculate_spend_duration_recency_adjusted(exp),
  ]
  if (
      exp.user_point_estimate_adjustment is not None
      or exp.user_standard_error_adjustment is not None
  ):
    stages.append(_calculate_spend_duration_recency_user_adjusted(exp))
  stages.append(_calculate_final_adjusted(exp))
  return eda_outcome.ExperimentAdjustmentData(
      source_type=str(exp.source_type),
      stages=stages,
  )


def _build_experiment_adjustment_chart_layers(
    df: pd.DataFrame, channel_title: str | Sequence[str]
) -> alt.Chart:
  """Constructs and layers the Altair components for experiment adjustment grid."""
  x_encoding = alt.X(
      f'{eda_constants.STAGE}:N',
      sort=None,
      title=None,
      axis=alt.Axis(
          labelAngle=-20,
          labelFontSize=11,
          labelExpr=r"split(datum.label, '\n')",
      ),
  )
  y_encoding = alt.Y(
      f'{eda_constants.POINT_ESTIMATE}:Q',
      title=eda_constants.MEAN_ROI_PLUS_MINUS_SE,
      scale=alt.Scale(zero=False, padding=70),
  )
  color_encoding = alt.Color(
      f'{eda_constants.VARIABLE}:N',
      legend=None,
  )

  tooltips = [
      alt.Tooltip(f'{eda_constants.STAGE}:N', title='Stage'),
      alt.Tooltip(f'{eda_constants.VARIABLE}:N', title='Experiment'),
      alt.Tooltip(
          f'{eda_constants.POINT_ESTIMATE}:Q',
          title='Point Estimate (Mean)',
          format='.4f',
      ),
      alt.Tooltip(
          f'{eda_constants.STANDARD_ERROR}:Q',
          title='Standard Error (SE)',
          format='.4f',
      ),
      alt.Tooltip(
          f'{eda_constants.CI_LOWER}:Q', title='Mean - SE', format='.4f'
      ),
      alt.Tooltip(
          f'{eda_constants.CI_UPPER}:Q', title='Mean + SE', format='.4f'
      ),
  ]

  rules = (
      alt.Chart(df)
      .mark_rule(strokeWidth=2)
      .encode(
          x=x_encoding,
          y=alt.Y(
              f'{eda_constants.CI_LOWER}:Q',
              title=eda_constants.MEAN_ROI_PLUS_MINUS_SE,
              scale=alt.Scale(zero=False, padding=70),
          ),
          y2=alt.Y2(f'{eda_constants.CI_UPPER}:Q'),
          color=color_encoding,
          tooltip=tooltips,
      )
  )

  ticks_lower = (
      alt.Chart(df)
      .mark_tick(size=12, strokeWidth=2)
      .encode(
          x=x_encoding,
          y=alt.Y(f'{eda_constants.CI_LOWER}:Q'),
          color=color_encoding,
          tooltip=tooltips,
      )
  )

  ticks_upper = (
      alt.Chart(df)
      .mark_tick(size=12, strokeWidth=2)
      .encode(
          x=x_encoding,
          y=alt.Y(f'{eda_constants.CI_UPPER}:Q'),
          color=color_encoding,
          tooltip=tooltips,
      )
  )

  points = (
      alt.Chart(df)
      .mark_point(filled=False, size=90, strokeWidth=2)
      .encode(
          x=x_encoding,
          y=y_encoding,
          color=color_encoding,
          tooltip=tooltips,
      )
  )

  df_3_lines = df[df[eda_constants.LABEL_TEXT].str.count('\n') >= 2]
  df_2_lines = df[df[eda_constants.LABEL_TEXT].str.count('\n') == 1]

  text_layer_3 = (
      alt.Chart(df_3_lines)
      .mark_text(
          align='center',
          baseline='top',
          dy=-38,
          fontSize=10,
          fontWeight='bold',
          lineBreak='\n',
      )
      .encode(
          x=x_encoding,
          y=alt.Y(f'{eda_constants.CI_UPPER}:Q'),
          text=f'{eda_constants.LABEL_TEXT}:N',
          color=color_encoding,
      )
  )

  text_layer_2 = (
      alt.Chart(df_2_lines)
      .mark_text(
          align='center',
          baseline='top',
          dy=-26,
          fontSize=10,
          fontWeight='bold',
          lineBreak='\n',
      )
      .encode(
          x=x_encoding,
          y=alt.Y(f'{eda_constants.CI_UPPER}:Q'),
          text=f'{eda_constants.LABEL_TEXT}:N',
          color=color_encoding,
      )
  )

  return alt.layer(  # pyrefly: ignore[bad-return]
      rules, ticks_lower, ticks_upper, points, text_layer_3, text_layer_2
  ).properties(
      title=alt.TitleParams(
          text=channel_title,
          anchor='start',
          fontSize=12,
          fontWeight='bold',
      ),
      width=400,
      height=220,
  )


def _format_experiment_label(
    exp_idx: int,
    source_type: calibration_base.SourceType,
) -> str:
  """Formats an experiment label with its 1-based index and source type suffix."""
  label_suffix = get_experiment_label_suffix(source_type)
  return f'{eda_constants.EXPERIMENT_LABEL_PREFIX} {exp_idx}{label_suffix}'


def _prepare_experiment_adjustment_df(
    indexed_exp_data_list: Sequence[
        tuple[int, eda_outcome.ExperimentAdjustmentData]
    ],
) -> pd.DataFrame:
  """Processes experiment adjustment data into a DataFrame for Altair plotting."""
  rows = []
  for exp_idx, exp_data in indexed_exp_data_list:
    exp_label = _format_experiment_label(
        exp_idx, calibration_base.SourceType(exp_data.source_type)
    )

    baseline_mean = exp_data.stages[0].point_estimate
    baseline_se = exp_data.stages[0].standard_error
    num_stages = len(exp_data.stages)

    for stage_idx, stage_data in enumerate(exp_data.stages):
      stage_name = stage_data.stage.value
      mean = stage_data.point_estimate
      se = stage_data.standard_error

      if stage_idx == 0:
        label_text = f'Baseline\nM: {mean:.2f}\nSE: {se:.2f}'
      elif stage_idx == num_stages - 1:
        label_text = f'Final\nM: {mean:.2f}\nSE: {se:.2f}'
      else:
        delta_m = mean - baseline_mean
        delta_se = se - baseline_se
        label_text = f'ΔM: {delta_m:+.2f}\nΔSE: {delta_se:+.2f}'

      rows.append({
          eda_constants.VARIABLE: exp_label,
          eda_constants.STAGE: stage_name,
          eda_constants.POINT_ESTIMATE: mean,
          eda_constants.STANDARD_ERROR: se,
          eda_constants.CI_LOWER: mean - se,
          eda_constants.CI_UPPER: mean + se,
          eda_constants.LABEL_TEXT: label_text,
      })

  return pd.DataFrame(rows)


def build_experiment_adjustment_grid(
    ch_name: str,
    indexed_exp_data_list: Sequence[
        tuple[int, eda_outcome.ExperimentAdjustmentData]
    ],
    spend: float | None = None,
    show_spend_in_title: bool = True,
) -> alt.Chart | None:
  """Builds the Altair errorbar grid chart for a single channel's experiment adjustments."""
  chart_title = eda_constants.EXPERIMENT_ADJUSTMENTS_PLOT_TITLE_TEMPLATE.format(
      ch_name=ch_name
  )
  if show_spend_in_title and spend is not None:
    channel_title = f'{chart_title} (Total Spend: ${spend:,.0f})'
  else:
    channel_title = chart_title

  sub_charts = []
  for exp_idx, exp_data in indexed_exp_data_list:
    exp_df = _prepare_experiment_adjustment_df([(exp_idx, exp_data)])
    exp_name = _format_experiment_label(
        exp_idx, calibration_base.SourceType(exp_data.source_type)
    )
    sub_title = [
        f'{channel_title}',
        f'({exp_name})',
    ]
    sub_chart = _build_experiment_adjustment_chart_layers(exp_df, sub_title)
    sub_charts.append(sub_chart)

  if not sub_charts:
    return None
  return alt.hconcat(*sub_charts) if len(sub_charts) > 1 else sub_charts[0]  # pyrefly: ignore[bad-return]
