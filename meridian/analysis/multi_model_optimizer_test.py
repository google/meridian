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

from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import datetime
import inspect
import os
import re
from typing import Any
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import arviz as az
from meridian import constants as c
from meridian.analysis import analyzer
from meridian.analysis import multi_model_optimizer
from meridian.analysis import optimizer as optimizer_module
from meridian.analysis import summary_text
from meridian.analysis import weekly_optimization_grid
from meridian.analysis.review import checks
from meridian.analysis.review import configs
from meridian.analysis.review import results
from meridian.common import errors as common_errors
from meridian.data import input_data as input_data_module
from meridian.data import test_utils as data_test_utils
from meridian.model import context
from meridian.model import spec
from meridian.templates import formatter
import numpy as np
import xarray as xr

_TEST_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), 'model', 'test_data'
)

# The dimensions of the sample posterior with media and RF channels.
_N_GEOS = 5
_N_TIMES = 52
_N_MEDIA_TIMES = 55
_N_MEDIA_CHANNELS = 3
_N_RF_CHANNELS = 2
_N_CONTROLS = 2

_WEEKS = ('2025-01-06', '2025-01-13', '2025-01-20')

_OVERLAP_WARNING = 'If both models count the same spend'

# Values of the wrong type, for testing type checks.
_NOT_AN_ANALYZER: Any = 'analyzer'
_NOT_A_GRID: Any = 'grid'


def _input_data(
    *,
    geo_prefix: str = 'geo_',
    n_geos: int = _N_GEOS,
    n_times: int = _N_TIMES,
    currency_code: str | None = 'USD',
    media_channels: tuple[str, ...] | None = None,
    rf_channels: tuple[str, ...] | None = None,
    seed: int = 0,
) -> input_data_module.InputData:
  """Returns sample input data with media and RF channels."""
  dataset = data_test_utils.random_dataset(
      n_geos=n_geos,
      n_times=n_times,
      n_media_times=n_times + _N_MEDIA_TIMES - _N_TIMES,
      n_controls=_N_CONTROLS,
      n_media_channels=_N_MEDIA_CHANNELS,
      n_rf_channels=_N_RF_CHANNELS,
      seed=seed,
  ).assign_coords({c.GEO: [f'{geo_prefix}{i}' for i in range(n_geos)]})
  if media_channels is not None:
    dataset = dataset.assign_coords({c.MEDIA_CHANNEL: list(media_channels)})
  if rf_channels is not None:
    dataset = dataset.assign_coords({c.RF_CHANNEL: list(rf_channels)})
  return dataclasses.replace(
      data_test_utils.sample_input_data_from_dataset(dataset, c.NON_REVENUE),
      currency_code=currency_code,
  )


def _fitted_inference_data() -> az.InferenceData:
  """Returns the sample prior and posterior with media and RF channels."""
  return az.InferenceData(
      prior=xr.open_dataset(
          os.path.join(_TEST_DATA_DIR, 'sample_prior_media_and_rf.nc')
      ),
      posterior=xr.open_dataset(
          os.path.join(_TEST_DATA_DIR, 'sample_posterior_media_and_rf.nc')
      ),
  )


def _analyzer(
    data: input_data_module.InputData,
    inference_data: az.InferenceData | None = None,
) -> analyzer.Analyzer:
  """Returns an analyzer of a model, unfitted by default."""
  return analyzer.Analyzer(
      model_context=context.ModelContext(
          input_data=data, model_spec=spec.ModelSpec()
      ),
      inference_data=inference_data or az.InferenceData(),
  )


class _CustomAnalyzer(analyzer.Analyzer):
  """An analyzer that overrides how incremental outcome is computed."""

  def incremental_outcome(self, *args, **kwargs):
    return 2 * super().incremental_outcome(*args, **kwargs)


def _convergence_result(
    case: results.ConvergenceCases,
) -> results.ConvergenceCheckResult:
  return results.ConvergenceCheckResult(
      case=case,
      config=configs.ConvergenceConfig(),
      max_r_hat=1.1,
      max_parameter='alpha_m',
  )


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
          1_000.0 * rng.integers(100, 200, size=(len(channels), len(weeks))),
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


def _piecewise_linear_grid(
    *,
    outcomes: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    spend: Mapping[str, float],
) -> weekly_optimization_grid.WeeklyOptimizationGrid:
  """Returns a one-week grid with spend multipliers from 0 to 2.

  Args:
    outcomes: The incremental outcome of each channel as a function of the spend
      multiplier.
    spend: The historical spend of each channel.
  """
  multipliers = np.round(np.arange(201) * 0.01, 2)
  channels = list(spend)
  return weekly_optimization_grid.WeeklyOptimizationGrid(
      incremental_outcome=xr.DataArray(
          np.stack([outcomes[channel](multipliers) for channel in channels])[
              :, :, np.newaxis
          ],
          coords={
              c.CHANNEL: channels,
              c.SPEND_MULTIPLIER: multipliers,
              c.TIME: [_WEEKS[0]],
          },
          dims=[c.CHANNEL, c.SPEND_MULTIPLIER, c.TIME],
      ),
      rf_incremental_outcome=None,
      nonoptimized_spend=xr.DataArray(
          [[spend[channel]] for channel in channels],
          coords={c.CHANNEL: channels, c.TIME: [_WEEKS[0]]},
          dims=[c.CHANNEL, c.TIME],
      ),
      use_kpi=False,
      use_posterior=True,
      multiplier_step=0.01,
      max_budget_percent_decrease=1.0,
      max_budget_percent_increase=1.0,
      max_constraint_variation=0.5,
      use_optimal_frequency=False,
  )


def _reported_budgets(message: str) -> list[int]:
  """Returns the budgets that a beyond-grid error message reports."""
  match = re.search(
      r'the budget (?:must be from ([\d,]+) to ([\d,]+)|must be ([\d,]+)|can'
      r' be at most ([\d,]+))\.',
      message,
  )
  assert match is not None
  return [int(group.replace(',', '')) for group in match.groups() if group]


def _with_multipliers_between(
    grid: weekly_optimization_grid.WeeklyOptimizationGrid,
    lowest: float,
    highest: float,
) -> weekly_optimization_grid.WeeklyOptimizationGrid:
  """Returns the grid with only the spend multipliers from lowest to highest."""
  assert grid.incremental_outcome is not None
  return dataclasses.replace(
      grid,
      incremental_outcome=grid.incremental_outcome.sel(
          {c.SPEND_MULTIPLIER: slice(lowest, highest)}
      ),
  )


def _youtube(multipliers: np.ndarray) -> np.ndarray:
  """YouTube's outcome: a marginal ROI of 2 up to 80% of 1,000,000, then 0.1."""
  return 2e6 * np.minimum(multipliers, 0.8) + 1e5 * np.maximum(
      multipliers - 0.8, 0
  )


def _search(multipliers: np.ndarray) -> np.ndarray:
  """Search's outcome: a marginal ROI of 1.5 up to 140% of 500,000, then 0.1."""
  return 7.5e5 * np.minimum(multipliers, 1.4) + 5e4 * np.maximum(
      multipliers - 1.4, 0
  )


def _example_grids() -> (
    Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid]
):
  """Returns the grids of two countries, whose parent spends 1,500,000.

  France has 25% of the parent's YouTube spend and 50% of its Search spend. Its
  shares of the incremental outcome differ, which the split doesn't use.
  """
  return {
      'France': _piecewise_linear_grid(
          outcomes={
              'YouTube': lambda m: 0.5 * _youtube(m),
              'Search': lambda m: 0.6 * _search(m),
          },
          spend={'YouTube': 250_000.0, 'Search': 250_000.0},
      ),
      'Germany': _piecewise_linear_grid(
          outcomes={
              'YouTube': lambda m: 0.5 * _youtube(m),
              'Search': lambda m: 0.4 * _search(m),
          },
          spend={'YouTube': 750_000.0, 'Search': 250_000.0},
      ),
  }


def _with_rf_youtube(
    grid: weekly_optimization_grid.WeeklyOptimizationGrid,
    *,
    outcomes: tuple[float, ...],
    frequencies: tuple[float, ...],
    spend: float,
    use_optimal_frequency: bool,
) -> weekly_optimization_grid.WeeklyOptimizationGrid:
  """Returns a one-week grid with YouTube as a reach and frequency channel.

  Args:
    grid: A one-week grid without reach and frequency channels, to which YouTube
      is added.
    outcomes: YouTube's incremental outcome at historical spend at each
      frequency.
    frequencies: The candidate frequencies, or `(nan,)` for historical
      frequency.
    spend: YouTube's historical spend.
    use_optimal_frequency: Whether the grid uses optimal frequency.
  """
  weeks = grid.time
  rf_spend = xr.DataArray(
      [[spend]],
      coords={c.CHANNEL: ['YouTube'], c.TIME: weeks},
      dims=[c.CHANNEL, c.TIME],
  )
  return dataclasses.replace(
      grid,
      rf_incremental_outcome=xr.DataArray(
          np.array(outcomes)[np.newaxis, :, np.newaxis],
          coords={
              c.CHANNEL: ['YouTube'],
              c.FREQUENCY: list(frequencies),
              c.TIME: weeks,
          },
          dims=[c.CHANNEL, c.FREQUENCY, c.TIME],
      ),
      nonoptimized_spend=xr.concat(
          [grid.nonoptimized_spend, rf_spend], dim=c.CHANNEL
      ),
      use_optimal_frequency=use_optimal_frequency,
  )


def _rf_example_grids(
    *,
    youtube_outcomes: Mapping[str, tuple[float, ...]],
    frequencies: tuple[float, ...],
    use_optimal_frequency: bool,
) -> Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid]:
  """Returns the grids of two countries with YouTube as an RF channel.

  The parent spends 500,000 on Search, whose outcome is `_search`, and 500,000
  on YouTube, of which France spends 200,000.

  Args:
    youtube_outcomes: YouTube's incremental outcome at historical spend at each
      frequency, by country.
    frequencies: The candidate frequencies, or `(nan,)` for historical
      frequency.
    use_optimal_frequency: Whether the grids use optimal frequency.
  """
  return {
      'France': _with_rf_youtube(
          _piecewise_linear_grid(
              outcomes={'Search': lambda m: 0.6 * _search(m)},
              spend={'Search': 250_000.0},
          ),
          outcomes=youtube_outcomes['France'],
          frequencies=frequencies,
          spend=200_000.0,
          use_optimal_frequency=use_optimal_frequency,
      ),
      'Germany': _with_rf_youtube(
          _piecewise_linear_grid(
              outcomes={'Search': lambda m: 0.4 * _search(m)},
              spend={'Search': 250_000.0},
          ),
          outcomes=youtube_outcomes['Germany'],
          frequencies=frequencies,
          spend=300_000.0,
          use_optimal_frequency=use_optimal_frequency,
      ),
  }


def _optimize_weekly_grids(
    weekly_grids: Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid],
    *,
    start_date: datetime.date | str | None = None,
    end_date: str | None = None,
    fixed_budget: bool = True,
    budget: float | None = None,
    spend_constraint_lower: float | Sequence[float] | None = None,
    spend_constraint_upper: float | Sequence[float] | None = None,
    target_roi: float | None = None,
    target_mroi: float | None = None,
    currency_code: str | None = None,
) -> multi_model_optimizer.MultiModelOptimizationResults:
  """Optimizes weekly grids that aren't of fitted models."""
  options = multi_model_optimizer._OptimizationOptions(  # pylint: disable=protected-access
      start_date=start_date,
      end_date=end_date,
      fixed_budget=fixed_budget,
      budget=budget,
      spend_constraint_lower=spend_constraint_lower,
      spend_constraint_upper=spend_constraint_upper,
      target_roi=target_roi,
      target_mroi=target_mroi,
      currency_code=currency_code,
  )
  return multi_model_optimizer._optimize_weekly_grids(  # pylint: disable=protected-access
      weekly_grids, options
  )


def _converged() -> contextlib.AbstractContextManager[Any]:
  """Patches the convergence check, which the sample posterior fails."""
  return mock.patch.object(
      checks.ConvergenceCheck,
      'run',
      autospec=True,
      return_value=_convergence_result(results.ConvergenceCases.CONVERGED),
  )


class MultiModelBudgetOptimizerInitTest(parameterized.TestCase):

  def test_init_with_one_model(self):
    multi_model_optimizer.MultiModelBudgetOptimizer(
        {'France': _analyzer(_input_data())}
    )

  def test_init_without_models_raises(self):
    with self.assertRaisesRegex(
        ValueError, '`analyzers` must have at least one model'
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({})

  def test_init_with_non_analyzer_raises(self):
    with self.assertRaisesRegex(
        TypeError,
        "The analyzer of model 'Germany' must be an `Analyzer`, but it is a"
        ' str',
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data()),
          'Germany': _NOT_AN_ANALYZER,
      })

  def test_init_with_custom_analyzer_raises(self):
    custom_analyzer = _CustomAnalyzer(
        model_context=context.ModelContext(
            input_data=_input_data(), model_spec=spec.ModelSpec()
        ),
        inference_data=az.InferenceData(),
    )
    with self.assertRaisesRegex(
        ValueError,
        "The analyzer of model 'France' is a _CustomAnalyzer, which overrides"
        ' how incremental outcome is computed',
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': custom_analyzer}
      )

  def test_init_with_changepoints_raises(self):
    data = _input_data()
    assert data.media_channel is not None
    model_context = context.ModelContext(
        input_data=data,
        model_spec=spec.ModelSpec(
            changepoints={
                str(data.media_channel.values[0]): [
                    data.time_coordinates.all_dates[2]
                ]
            }
        ),
    )
    with self.assertRaisesRegex(
        NotImplementedError,
        r"`MultiModelBudgetOptimizer` \(model 'France'\) does not support"
        ' models with `changepoints`',
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': analyzer.Analyzer(
              model_context=model_context, inference_data=az.InferenceData()
          )
      })

  def test_init_with_different_training_windows_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "The models must be fitted on the same weeks, but model 'Germany' is"
        ' fitted on 53 weeks from 2021-01-25 to 2022-01-24 and model'
        " 'France' on 52 weeks from 2021-01-25 to 2022-01-17. Refit the"
        ' models on the same weeks.',
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data(geo_prefix='fr_')),
          'Germany': _analyzer(
              _input_data(geo_prefix='de_', n_times=_N_TIMES + 1)
          ),
      })

  def test_init_with_different_currencies_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'The models must use the same currency, but they use USD in models'
        r" \['France'\], EUR in models \['Germany'\]",
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data(geo_prefix='fr_')),
          'Germany': _analyzer(
              _input_data(geo_prefix='de_', currency_code='EUR')
          ),
      })

  def test_init_with_currency_codes_in_different_formats(self):
    # Doesn't raise, because the codes differ only in case and whitespace.
    multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(_input_data(geo_prefix='fr_', currency_code='USD')),
        'Germany': _analyzer(
            _input_data(geo_prefix='de_', currency_code=' usd ')
        ),
    })

  @parameterized.named_parameters(
      ('none', None),
      ('empty', ''),
      ('whitespace', ' '),
  )
  def test_init_without_currency_code_warns(self, currency_code: str | None):
    with self.assertWarnsRegex(
        UserWarning,
        r"Models \['Germany'\] don't set `InputData.currency_code`",
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data(geo_prefix='fr_')),
          'Germany': _analyzer(
              _input_data(geo_prefix='de_', currency_code=currency_code)
          ),
      })

  def test_init_with_one_model_without_currency_code_does_not_warn(self):
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter('always')
      multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': _analyzer(_input_data(currency_code=None))}
      )
    self.assertEmpty([
        caught
        for caught in caught_warnings
        if 'currency_code' in str(caught.message)
    ])

  def test_init_with_revenue_kpi_and_model_without_revenue_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'The models must be able to report the same outcome, but the KPI of'
        r" models \['France'\] is revenue and models \['Germany'\] have no"
        ' `revenue_per_kpi` to report revenue. Provide `revenue_per_kpi` for'
        r" models \['Germany'\].",
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(
              dataclasses.replace(
                  _input_data(geo_prefix='fr_'), kpi_type=c.REVENUE
              )
          ),
          'Germany': _analyzer(
              dataclasses.replace(
                  _input_data(geo_prefix='de_'), revenue_per_kpi=None
              )
          ),
      })

  def test_init_with_revenue_kpi_and_model_with_revenue_per_kpi(self):
    # Germany reports revenue with its `revenue_per_kpi`.
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            dataclasses.replace(
                _input_data(geo_prefix='fr_'), kpi_type=c.REVENUE
            )
        ),
        'Germany': _analyzer(_input_data(geo_prefix='de_')),
    })

    self.assertIsInstance(
        optimizer, multi_model_optimizer.MultiModelBudgetOptimizer
    )

  def test_init_with_rf_and_impression_based_channel_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "Channel 'ch_0' is a reach and frequency channel in model 'Germany' but"
        " an impression-based channel in model 'France'",
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data(geo_prefix='fr_')),
          'Germany': _analyzer(
              _input_data(
                  geo_prefix='de_',
                  media_channels=('tv', 'ch_1', 'ch_2'),
                  rf_channels=('ch_0', 'rf_ch_1'),
              )
          ),
      })

  def test_init_with_unconverged_model_raises(self):
    # The sample posterior hasn't converged.
    with self.assertRaisesRegex(
        ValueError,
        r"Model 'Germany' fails the convergence check \(NOT_CONVERGED\): The"
        " model hasn't converged, and the `max_r_hat` for parameter",
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data(geo_prefix='fr_')),
          'Germany': _analyzer(
              _input_data(geo_prefix='de_'), _fitted_inference_data()
          ),
      })

  def test_init_with_unassessable_convergence_raises(self):
    inference_data = _fitted_inference_data()
    one_chain = az.InferenceData(
        posterior=inference_data.posterior.isel({c.CHAIN: [0]})  # pyrefly: ignore[missing-attribute]
    )
    with self.assertRaisesRegex(
        ValueError,
        r"Model 'France' fails the convergence check \(NOT_ASSESSED\):"
        " Convergence can't be assessed: R-hat needs at least 2 chains",
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': _analyzer(_input_data(), one_chain)}
      )

  @parameterized.named_parameters(
      ('converged', results.ConvergenceCases.CONVERGED),
      ('not_fully_converged', results.ConvergenceCases.NOT_FULLY_CONVERGED),
  )
  def test_init_with_combinable_convergence_case(
      self, case: results.ConvergenceCases
  ):
    mock_run = self.enter_context(
        mock.patch.object(
            checks.ConvergenceCheck,
            'run',
            autospec=True,
            return_value=_convergence_result(case),
        )
    )
    multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            _input_data(geo_prefix='fr_'), _fitted_inference_data()
        ),
        'Germany': _analyzer(
            _input_data(geo_prefix='de_'), _fitted_inference_data()
        ),
    })
    self.assertEqual(mock_run.call_count, 2)

  def test_init_with_not_fully_converged_model_warns(self):
    self.enter_context(
        mock.patch.object(
            checks.ConvergenceCheck,
            'run',
            autospec=True,
            return_value=_convergence_result(
                results.ConvergenceCases.NOT_FULLY_CONVERGED
            ),
        )
    )

    with self.assertWarnsRegex(
        UserWarning,
        "Model 'France' may make the budget optimized across the models"
        " unreliable. The model hasn't fully converged, and the `max_r_hat`"
        ' for parameter `alpha_m` is 1.10.',
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': _analyzer(_input_data(), _fitted_inference_data())}
      )

  def test_init_with_converged_model_does_not_warn_about_convergence(self):
    self.enter_context(
        mock.patch.object(
            checks.ConvergenceCheck,
            'run',
            autospec=True,
            return_value=_convergence_result(
                results.ConvergenceCases.CONVERGED
            ),
        )
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter('always')
      multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': _analyzer(_input_data(), _fitted_inference_data())}
      )

    self.assertEmpty([
        caught
        for caught in caught_warnings
        if 'converged' in str(caught.message)
    ])

  def test_init_with_shared_geos_and_channels_warns(self):
    with self.assertWarnsRegex(
        UserWarning,
        "Models 'France' and 'Germany' share 5 geos and the channels"
        r" \['ch_0', 'ch_1', 'ch_2', 'rf_ch_0', 'rf_ch_1'\]. If both models"
        ' count the same spend, the parent counts it twice.',
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data(seed=0)),
          'Germany': _analyzer(_input_data(seed=1)),
      })

  @parameterized.named_parameters(
      ('different_geos', 'fr_', 'de_', _N_GEOS),
      ('national_models', 'national_', 'national_', 1),
  )
  def test_init_does_not_warn_about_overlap(
      self, geo_prefix: str, other_geo_prefix: str, n_geos: int
  ):
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter('always')
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(
              _input_data(geo_prefix=geo_prefix, n_geos=n_geos)
          ),
          'Germany': _analyzer(
              _input_data(geo_prefix=other_geo_prefix, n_geos=n_geos, seed=1)
          ),
      })
    self.assertEmpty([
        caught
        for caught in caught_warnings
        if _OVERLAP_WARNING in str(caught.message)
    ])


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

  def test_combine_normalizes_dimension_week_and_channel_order(self):
    grid = _weekly_grid(media_channels=('tv', 'search'), rf_channels=('yt',))
    reversed_weeks = {c.TIME: list(reversed(_WEEKS))}
    # The same grid, with transposed dimensions, the weeks of the incremental
    # outcomes reversed and the channels reordered.
    reordered = dataclasses.replace(
        grid,
        incremental_outcome=_media_outcome(grid)
        .sel(reversed_weeks)
        .sel({c.CHANNEL: ['search', 'tv']})
        .transpose(c.TIME, c.SPEND_MULTIPLIER, c.CHANNEL),
        rf_incremental_outcome=_rf_outcome(grid)
        .sel(reversed_weeks)
        .transpose(c.FREQUENCY, c.TIME, c.CHANNEL),
        nonoptimized_spend=grid.nonoptimized_spend.sel(
            {c.CHANNEL: ['yt', 'search', 'tv']}
        ).transpose(c.TIME, c.CHANNEL),
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': grid, 'France reordered': reordered}
    )

    xr.testing.assert_allclose(_media_outcome(parent), 2 * _media_outcome(grid))
    xr.testing.assert_allclose(_rf_outcome(parent), 2 * _rf_outcome(grid))
    xr.testing.assert_allclose(
        parent.nonoptimized_spend, 2 * grid.nonoptimized_spend
    )

  def test_combined_grid_creates_optimization_grid(self):
    france = _weekly_grid(media_channels=('tv',), rf_channels=('yt',), seed=1)
    germany = _weekly_grid(
        media_channels=('search',), rf_channels=('yt',), seed=2
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )
    optimization_grid = parent.to_optimization_grid()

    assert optimization_grid is not None
    self.assertEqual(optimization_grid.channels, parent.channels)
    self.assertIsNone(optimization_grid.optimal_frequency)
    self.assertIsNone(parent.opt_freq_ds)

  def test_combined_grid_resolves_optimal_frequency(self):
    france = dataclasses.replace(
        _weekly_grid(
            media_channels=('tv',),
            rf_channels=('yt',),
            frequencies=(1.0, 1.5, 2.0),
            seed=1,
        ),
        use_optimal_frequency=True,
    )
    germany = dataclasses.replace(
        _weekly_grid(
            media_channels=('search',),
            rf_channels=('yt',),
            frequencies=(1.0, 1.5, 2.0),
            seed=2,
        ),
        use_optimal_frequency=True,
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )
    optimization_grid = parent.to_optimization_grid()
    opt_freq_ds = parent.opt_freq_ds

    # The parent's optimal frequency maximizes the models' summed outcome.
    expected = (
        (_rf_outcome(france) + _rf_outcome(germany))
        .sum(c.TIME)
        .idxmax(c.FREQUENCY)
        .values
    )
    assert optimization_grid is not None
    assert opt_freq_ds is not None
    np.testing.assert_array_equal(optimization_grid.optimal_frequency, expected)
    np.testing.assert_array_equal(
        opt_freq_ds[c.OPTIMAL_FREQUENCY].values, expected
    )

  def test_combine_media_only_and_rf_only_grids(self):
    # The grid without impression-based channels comes first and has another
    # `multiplier_step`, which the parent doesn't take.
    germany = dataclasses.replace(
        _weekly_grid(rf_channels=('yt',), seed=2), multiplier_step=0.1
    )
    france = _weekly_grid(media_channels=('tv',), seed=1)

    parent = multi_model_optimizer.combine_weekly_grids(
        {'Germany': germany, 'France': france}
    )

    xr.testing.assert_allclose(_media_outcome(parent), _media_outcome(france))
    xr.testing.assert_allclose(_rf_outcome(parent), _rf_outcome(germany))
    xr.testing.assert_allclose(
        parent.nonoptimized_spend,
        _sum_by_channel(
            [germany.nonoptimized_spend, france.nonoptimized_spend],
            ['tv', 'yt'],
        ),
    )
    self.assertEqual(parent.channels, ['tv', 'yt'])
    self.assertEqual(parent.multiplier_step, france.multiplier_step)

  def test_combine_slices_grids_to_shared_multipliers(self):
    france = _weekly_grid(
        media_channels=('tv',), multipliers=(0.5, 1.0, 1.5, 2.0), seed=1
    )
    germany = _weekly_grid(
        media_channels=('tv',), multipliers=(0.0, 0.5, 1.0, 1.5), seed=2
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )

    shared = {c.SPEND_MULTIPLIER: [0.5, 1.0, 1.5]}
    xr.testing.assert_allclose(
        _media_outcome(parent),
        _media_outcome(france).sel(shared)
        + _media_outcome(germany).sel(shared),
    )

  def test_combine_matches_multipliers_within_tolerance(self):
    france = _weekly_grid(
        media_channels=('tv',), multipliers=(0.5, 1.0, 1.5, 2.0), seed=1
    )
    # Germany's multipliers differ from France's by less than the tolerance,
    # also at both ends of the shared range.
    germany = _weekly_grid(
        media_channels=('tv',),
        multipliers=(0.0, 0.5 - 1e-12, 1.0 + 1e-12, 1.5 - 1e-12),
        seed=2,
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )

    shared = [0.5, 1.0, 1.5]
    np.testing.assert_array_equal(
        _media_outcome(parent)[c.SPEND_MULTIPLIER].values, shared
    )
    xr.testing.assert_allclose(
        _media_outcome(parent),
        _media_outcome(france).isel({c.SPEND_MULTIPLIER: slice(0, 3)})
        + _media_outcome(germany)
        .isel({c.SPEND_MULTIPLIER: slice(1, 4)})
        .assign_coords({c.SPEND_MULTIPLIER: shared}),
    )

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

  def test_combine_ignores_max_frequency_of_grids_without_rf_channels(self):
    rf_grid = dataclasses.replace(
        _weekly_grid(rf_channels=('yt',), frequencies=(1.0, 1.1)),
        use_optimal_frequency=True,
        max_frequency=10.0,
    )
    media_grid = dataclasses.replace(
        _weekly_grid(media_channels=('tv',)), use_optimal_frequency=True
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': rf_grid, 'Germany': media_grid}
    )

    self.assertEqual(parent.max_frequency, 10.0)

  def test_combine_takes_use_optimal_frequency_from_grids_with_rf_channels(
      self,
  ):
    # The grid without reach and frequency channels doesn't use
    # `use_optimal_frequency`.
    media_grid = dataclasses.replace(
        _weekly_grid(media_channels=('tv',)), use_optimal_frequency=True
    )
    rf_grid = _weekly_grid(rf_channels=('yt',))

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': media_grid, 'Germany': rf_grid}
    )

    self.assertFalse(parent.use_optimal_frequency)

  def test_combine_without_rf_channels_has_no_max_frequency(self):
    grid = dataclasses.replace(
        _weekly_grid(media_channels=('tv',)), max_frequency=10.0
    )

    parent = multi_model_optimizer.combine_weekly_grids({'France': grid})

    self.assertIsNone(parent.max_frequency)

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

  def test_combine_grids_of_fitted_models(self):
    france = weekly_optimization_grid.WeeklyOptimizationGrid.create(
        _analyzer(_input_data(geo_prefix='fr_'), _fitted_inference_data()),
        max_budget_percent_decrease=0.3,
        max_budget_percent_increase=0.3,
        multiplier_step=0.1,
        use_optimal_frequency=False,
    )
    germany = weekly_optimization_grid.WeeklyOptimizationGrid.create(
        _analyzer(
            _input_data(geo_prefix='de_', seed=1), _fitted_inference_data()
        ),
        max_budget_percent_decrease=0.5,
        max_budget_percent_increase=0.3,
        multiplier_step=0.1,
        use_optimal_frequency=False,
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )

    # France's spend multipliers are 0.4 to 1.7 and Germany's are 0.3 to 1.7.
    multipliers = _media_outcome(france)[c.SPEND_MULTIPLIER].values
    xr.testing.assert_allclose(
        _media_outcome(parent),
        _media_outcome(france)
        + _media_outcome(germany)
        .isel({c.SPEND_MULTIPLIER: slice(1, None)})
        .assign_coords({c.SPEND_MULTIPLIER: multipliers}),
    )
    xr.testing.assert_allclose(
        _rf_outcome(parent), _rf_outcome(france) + _rf_outcome(germany)
    )
    xr.testing.assert_allclose(
        parent.nonoptimized_spend,
        france.nonoptimized_spend + germany.nonoptimized_spend,
    )

  def test_combine_without_grids_raises(self):
    with self.assertRaisesRegex(
        ValueError, '`weekly_grids` must have at least one model'
    ):
      multi_model_optimizer.combine_weekly_grids({})

  def test_combine_with_non_grid_raises(self):
    with self.assertRaisesRegex(
        TypeError,
        "The weekly grid of model 'Germany' must be a"
        ' `WeeklyOptimizationGrid`, but it is a str',
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(media_channels=('tv',)),
          'Germany': _NOT_A_GRID,
      })

  @parameterized.named_parameters(
      ('use_kpi', {c.USE_KPI: True}, c.USE_KPI),
      ('use_posterior', {c.USE_POSTERIOR: False}, c.USE_POSTERIOR),
      (
          'use_optimal_frequency',
          {'use_optimal_frequency': True},
          'use_optimal_frequency',
      ),
  )
  def test_combine_with_different_settings_raises(
      self, changes: Mapping[str, Any], setting: str
  ):
    grid = _weekly_grid(media_channels=('tv',), rf_channels=('yt',))
    with self.assertRaisesRegex(
        ValueError,
        f'The weekly grids must have the same `{setting}`, but it is'
        f" {changes[setting]} for model 'Germany' and {not changes[setting]}"
        " for model 'France'",
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': grid,
          'Germany': dataclasses.replace(grid, **changes),
      })

  def test_combine_with_different_weeks_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "The weekly grids must have the same weeks, but model 'Germany' has 2"
        " weeks from 2025-01-06 to 2025-01-13 and model 'France' has 3 weeks"
        ' from 2025-01-06 to 2025-01-20',
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(media_channels=('tv',)),
          'Germany': _weekly_grid(media_channels=('tv',), weeks=_WEEKS[:2]),
      })

  def test_combine_with_different_weeks_in_between_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "The weekly grids must have the same weeks, but model 'Germany' has 3"
        ' weeks from 2025-01-06 to 2025-01-20 with 2025-01-14 as week 2 and'
        " model 'France' has 3 weeks from 2025-01-06 to 2025-01-20 with"
        ' 2025-01-13 as week 2',
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(media_channels=('tv',)),
          'Germany': _weekly_grid(
              media_channels=('tv',),
              weeks=('2025-01-06', '2025-01-14', '2025-01-20'),
          ),
      })

  def test_combine_with_rf_and_impression_based_channel_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "Channel 'yt' is a reach and frequency channel in model 'Germany' but"
        " an impression-based channel in model 'France'",
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(media_channels=('yt',)),
          'Germany': _weekly_grid(rf_channels=('yt',)),
      })

  def test_combine_with_disjoint_multipliers_raises(self):
    with self.assertRaisesRegex(
        ValueError, "The spend multipliers of the weekly grids don't overlap."
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(
              media_channels=('tv',), multipliers=(0.5, 1.0)
          ),
          'Germany': _weekly_grid(
              media_channels=('tv',), multipliers=(1.5, 2.0)
          ),
      })

  def test_combine_with_offset_multipliers_raises(self):
    # Both grids have `multiplier_step` 0.5, but different multipliers.
    with self.assertRaisesRegex(
        ValueError,
        "The spend multipliers of model 'Germany' aren't the same as those of"
        " model 'France' from 0.6 to 1.5. Both grids have `multiplier_step`"
        ' 0.5, so their spend multipliers are offset, as in grids built by'
        ' older versions of Meridian. Rebuild the weekly grids with the current'
        ' version of Meridian.',
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(
              media_channels=('tv',), multipliers=(0.5, 1.0, 1.5)
          ),
          'Germany': _weekly_grid(
              media_channels=('tv',), multipliers=(0.6, 1.1, 1.6)
          ),
      })

  def test_combine_with_different_multiplier_steps_raises(self):
    germany = dataclasses.replace(
        _weekly_grid(
            media_channels=('tv',), multipliers=(0.5, 0.75, 1.0, 1.25, 1.5)
        ),
        multiplier_step=0.25,
    )
    with self.assertRaisesRegex(
        ValueError,
        "The spend multipliers of model 'Germany' aren't the same as those of"
        " model 'France' from 0.5 to 1.5. Model 'Germany' has"
        " `multiplier_step` 0.25 and model 'France' has 0.5. Build the weekly"
        ' grids with the same explicit `multiplier_step`, because the default'
        ' step depends on `max_budget_percent_decrease`.',
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(
              media_channels=('tv',), multipliers=(0.5, 1.0, 1.5)
          ),
          'Germany': germany,
      })

  @parameterized.named_parameters(
      ('different_frequencies', (1.0, 1.2)),
      ('different_number_of_frequencies', (1.0, 1.1, 1.2)),
  )
  def test_combine_with_different_frequencies_raises(
      self, other_frequencies: tuple[float, ...]
  ):
    france = dataclasses.replace(
        _weekly_grid(rf_channels=('yt',), frequencies=(1.0, 1.1)),
        use_optimal_frequency=True,
    )
    germany = dataclasses.replace(
        _weekly_grid(rf_channels=('yt',), frequencies=other_frequencies),
        use_optimal_frequency=True,
    )
    with self.assertRaisesRegex(
        ValueError,
        'The weekly grids must have the same candidate frequencies for reach'
        " and frequency channels, but those of model 'Germany' differ from"
        " those of model 'France'",
    ):
      multi_model_optimizer.combine_weekly_grids(
          {'France': france, 'Germany': germany}
      )

  def test_combine_matches_frequencies_within_tolerance(self):
    france = dataclasses.replace(
        _weekly_grid(rf_channels=('yt',), frequencies=(1.0, 1.1), seed=1),
        use_optimal_frequency=True,
    )
    germany = dataclasses.replace(
        _weekly_grid(
            rf_channels=('yt',), frequencies=(1.0 + 1e-12, 1.1 - 1e-12), seed=2
        ),
        use_optimal_frequency=True,
    )

    parent = multi_model_optimizer.combine_weekly_grids(
        {'France': france, 'Germany': germany}
    )

    np.testing.assert_array_equal(
        _rf_outcome(parent)[c.FREQUENCY].values, [1.0, 1.1]
    )
    xr.testing.assert_allclose(
        _rf_outcome(parent),
        _rf_outcome(france)
        + _rf_outcome(germany).assign_coords({c.FREQUENCY: [1.0, 1.1]}),
    )


class CreateWeeklyGridsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(_converged())

  def test_create_weekly_grids(self):
    france = _analyzer(_input_data(geo_prefix='fr_'), _fitted_inference_data())
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
        {'France': france}
    )

    grids = optimizer.create_weekly_grids()

    # Studio's defaults: spend multipliers from 0.49 to 1.69 at a step of
    # 0.01, and reach and frequency channels at historical frequency, which
    # the grid holds under a NaN frequency.
    self.assertEqual(list(grids), ['France'])
    np.testing.assert_allclose(
        _media_outcome(grids['France'])[c.SPEND_MULTIPLIER].values,
        np.round(np.arange(49, 170) * 0.01, 2),
    )
    np.testing.assert_array_equal(
        _rf_outcome(grids['France'])[c.FREQUENCY].values, [np.nan]
    )
    self.assertEqual(
        _settings(grids['France']),
        (False, True, 0.01, 0.3, 0.3, 0.3, False, None),
    )

  def test_create_weekly_grids_with_optimal_frequency(self):
    france = _analyzer(_input_data(geo_prefix='fr_'), _fitted_inference_data())
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
        {'France': france}
    )

    grids = optimizer.create_weekly_grids(
        multiplier_step=0.1, use_optimal_frequency=True
    )

    np.testing.assert_allclose(
        _rf_outcome(grids['France'])[c.FREQUENCY].values,
        np.arange(1, 10.0, 0.1),
    )
    self.assertEqual(
        _settings(grids['France']),
        (False, True, 0.1, 0.3, 0.3, 0.3, True, 10.0),
    )

  def test_create_weekly_grids_uses_studio_defaults(self):
    france = _analyzer(_input_data(geo_prefix='fr_'), _fitted_inference_data())
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
        {'France': france}
    )
    mock_create = self.enter_context(
        mock.patch.object(
            weekly_optimization_grid.WeeklyOptimizationGrid,
            'create',
            autospec=True,
        )
    )

    optimizer.create_weekly_grids()

    self.assertEqual(
        mock_create.call_args,
        mock.call(
            france,
            use_posterior=True,
            use_kpi=False,
            max_budget_percent_decrease=0.3,
            max_budget_percent_increase=0.3,
            max_constraint_variation=0.3,
            multiplier_step=0.01,
            batch_size=10,
            use_optimal_frequency=False,
            max_frequency=None,
        ),
    )

  def test_create_weekly_grids_shares_max_frequency(self):
    analyzers = {
        'France': _analyzer(
            _input_data(geo_prefix='fr_'), _fitted_inference_data()
        ),
        'Germany': _analyzer(
            _input_data(geo_prefix='de_', seed=1), _fitted_inference_data()
        ),
    }
    largest_frequencies = [
        float(np.max(np.array(analyzer.model_context.rf_tensors.frequency)))
        for analyzer in analyzers.values()
    ]
    # The models' own largest frequencies differ.
    self.assertNotEqual(largest_frequencies[0], largest_frequencies[1])
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(analyzers)
    mock_create = self.enter_context(
        mock.patch.object(
            weekly_optimization_grid.WeeklyOptimizationGrid,
            'create',
            autospec=True,
        )
    )

    optimizer.create_weekly_grids(use_optimal_frequency=True)

    self.assertEqual(
        [call.kwargs['max_frequency'] for call in mock_create.call_args_list],
        [10.0, 10.0],
    )

  def test_create_weekly_grids_builds_grids_with_the_same_arguments(self):
    france = _analyzer(_input_data(geo_prefix='fr_'), _fitted_inference_data())
    germany = _analyzer(
        _input_data(geo_prefix='de_', seed=1), _fitted_inference_data()
    )
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
        {'France': france, 'Germany': germany}
    )
    mock_create = self.enter_context(
        mock.patch.object(
            weekly_optimization_grid.WeeklyOptimizationGrid,
            'create',
            autospec=True,
        )
    )

    grids = optimizer.create_weekly_grids(
        use_posterior=False,
        max_budget_percent_decrease=0.5,
        max_budget_percent_increase=0.4,
        max_constraint_variation=0.2,
        multiplier_step=0.05,
        use_optimal_frequency=True,
        max_frequency=8.0,
        batch_size=5,
    )

    self.assertEqual(list(grids), ['France', 'Germany'])
    arguments = dict(
        use_posterior=False,
        use_kpi=False,
        max_budget_percent_decrease=0.5,
        max_budget_percent_increase=0.4,
        max_constraint_variation=0.2,
        multiplier_step=0.05,
        batch_size=5,
        use_optimal_frequency=True,
        max_frequency=8.0,
    )
    self.assertEqual(
        mock_create.call_args_list,
        [mock.call(france, **arguments), mock.call(germany, **arguments)],
    )

  @parameterized.named_parameters(
      ('posterior', True, 'posterior', 'sample_posterior'),
      ('prior', False, 'prior', 'sample_prior'),
  )
  def test_create_weekly_grids_without_samples_raises(
      self, use_posterior: bool, distribution: str, method: str
  ):
    inference_data = _fitted_inference_data()
    if use_posterior:
      other_samples = az.InferenceData(prior=inference_data[c.PRIOR])
    else:
      other_samples = az.InferenceData(posterior=inference_data[c.POSTERIOR])
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(_input_data(geo_prefix='fr_'), inference_data),
        'Germany': _analyzer(_input_data(geo_prefix='de_'), other_samples),
    })
    with self.assertRaisesRegex(
        common_errors.NotFittedModelError,
        f"Model 'Germany' has no {distribution} samples. Run `{method}\\(\\)`"
        ' first.',
    ):
      optimizer.create_weekly_grids(use_posterior=use_posterior)

  @parameterized.named_parameters(
      dict(
          testcase_name='revenue',
          use_kpi=False,
          kpi_type=c.NON_REVENUE,
          germany_has_revenue_per_kpi=False,
          fix=(
              r"Provide `revenue_per_kpi` for models \['Germany'\], or pass"
              r' `use_kpi=True`\.'
          ),
      ),
      dict(
          # Germany already has `revenue_per_kpi`.
          testcase_name='kpi_with_revenue_per_kpi',
          use_kpi=True,
          kpi_type=c.REVENUE,
          germany_has_revenue_per_kpi=True,
          fix=r'Pass `use_kpi=False`\.',
      ),
  )
  def test_create_weekly_grids_with_different_outcomes_raises(
      self,
      use_kpi: bool,
      kpi_type: str,
      germany_has_revenue_per_kpi: bool,
      fix: str,
  ):
    germany_data = _input_data(geo_prefix='de_')
    if not germany_has_revenue_per_kpi:
      germany_data = dataclasses.replace(germany_data, revenue_per_kpi=None)
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            dataclasses.replace(
                _input_data(geo_prefix='fr_'), kpi_type=kpi_type
            ),
            _fitted_inference_data(),
        ),
        'Germany': _analyzer(germany_data, _fitted_inference_data()),
    })
    with self.assertRaisesRegex(
        ValueError,
        rf"The models must report the same outcome, but models \['France'\]"
        rf" report revenue and models \['Germany'\] report KPI. {fix}$",
    ):
      optimizer.create_weekly_grids(use_kpi=use_kpi)

  @parameterized.named_parameters(
      ('one', 1.0),
      ('zero', 0.0),
      ('nan', np.nan),
  )
  def test_create_weekly_grids_with_invalid_max_frequency_raises(
      self, max_frequency: float
  ):
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            _input_data(geo_prefix='fr_'), _fitted_inference_data()
        ),
    })
    mock_create = self.enter_context(
        mock.patch.object(
            weekly_optimization_grid.WeeklyOptimizationGrid,
            'create',
            autospec=True,
        )
    )
    with self.assertRaisesRegex(
        ValueError,
        '`max_frequency` must be greater than 1 when `use_optimal_frequency`'
        ' is `True`. Got',
    ):
      optimizer.create_weekly_grids(
          use_optimal_frequency=True, max_frequency=max_frequency
      )
    mock_create.assert_not_called()

  def test_create_weekly_grids_without_revenue_uses_kpi(self):
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            dataclasses.replace(_input_data(), revenue_per_kpi=None),
            _fitted_inference_data(),
        ),
    })
    mock_create = self.enter_context(
        mock.patch.object(
            weekly_optimization_grid.WeeklyOptimizationGrid,
            'create',
            autospec=True,
        )
    )

    with self.assertWarnsRegex(
        UserWarning,
        'Revenue analysis is not available when `revenue_per_kpi` is unknown.',
    ):
      optimizer.create_weekly_grids()

    self.assertTrue(mock_create.call_args.kwargs[c.USE_KPI])

  def test_create_weekly_grids_with_revenue_kpi_uses_revenue(self):
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            dataclasses.replace(_input_data(), kpi_type=c.REVENUE),
            _fitted_inference_data(),
        ),
    })
    mock_create = self.enter_context(
        mock.patch.object(
            weekly_optimization_grid.WeeklyOptimizationGrid,
            'create',
            autospec=True,
        )
    )

    with self.assertWarnsRegex(
        UserWarning,
        'Setting `use_kpi=True` has no effect when `kpi_type=REVENUE`',
    ):
      optimizer.create_weekly_grids(use_kpi=True)

    self.assertFalse(mock_create.call_args.kwargs[c.USE_KPI])


class OptimizeTest(parameterized.TestCase):

  _france: analyzer.Analyzer
  _optimizer: multi_model_optimizer.MultiModelBudgetOptimizer
  _weekly_grids: Mapping[str, weekly_optimization_grid.WeeklyOptimizationGrid]

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._france = _analyzer(
        _input_data(geo_prefix='fr_'), _fitted_inference_data()
    )
    germany = _analyzer(
        _input_data(geo_prefix='de_', seed=1), _fitted_inference_data()
    )
    with _converged():
      cls._optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': cls._france, 'Germany': germany}
      )
    cls._weekly_grids = cls._optimizer.create_weekly_grids()

  @parameterized.named_parameters(
      ('all_weeks', None, None, 1.0),
      ('some_weeks', '2021-03-01', '2021-08-30', 1.2),
  )
  def test_optimize_one_model_matches_its_weekly_grid(
      self,
      start_date: str | None,
      end_date: str | None,
      budget_ratio: float,
  ):
    with _converged():
      optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': self._france}
      )
    grid = self._weekly_grids['France']
    weeks = slice(start_date, end_date)
    budget = budget_ratio * float(
        grid.nonoptimized_spend.sel({c.TIME: weeks}).sum()
    )

    optimization_results = optimizer.optimize(
        weekly_grids={'France': grid},
        start_date=start_date,
        end_date=end_date,
        budget=budget,
    )

    optimization_grid = grid.to_optimization_grid(
        start_date=start_date,
        end_date=end_date,
        budget=budget,
        spend_constraint_lower=0.3,
        spend_constraint_upper=0.3,
    )
    assert optimization_grid is not None
    expected = optimization_grid.optimize(
        scenario=optimizer_module.FixedBudgetScenario(total_budget=budget),
        spend_constraint_lower=0.3,
        spend_constraint_upper=0.3,
    )
    optimized_data = optimization_results.optimized_data
    np.testing.assert_allclose(optimized_data.spend, expected[c.OPTIMIZED])
    np.testing.assert_allclose(
        optimization_results.nonoptimized_data.spend, expected[c.NON_OPTIMIZED]
    )
    # The incremental outcome at the optimized spend is the grid's.
    spend_grid = optimization_grid.spend_grid.values
    rows = [
        np.flatnonzero(np.isclose(spend_grid[:, i], spend))[0]
        for i, spend in enumerate(expected[c.OPTIMIZED].values)
    ]
    np.testing.assert_allclose(
        optimized_data.incremental_outcome.sel({c.METRIC: c.MEAN}),
        optimization_grid.incremental_outcome_grid.values[
            rows, np.arange(len(rows))
        ],
        rtol=1e-6,
    )

  def test_optimize_splits_the_parent_plan_by_spend_share(self):
    optimization_results = self._optimizer.optimize(
        weekly_grids=self._weekly_grids
    )

    allocation = optimization_results.allocation_by_model
    self.assertEqual(list(allocation[c.MODEL].values), ['France', 'Germany'])
    self.assertEqual(
        list(allocation[c.CHANNEL].values),
        list(optimization_results.optimized_data[c.CHANNEL].values),
    )
    totals = allocation.sum(c.MODEL)
    np.testing.assert_allclose(
        totals.nonoptimized_spend, optimization_results.nonoptimized_data.spend
    )
    np.testing.assert_allclose(
        totals.optimized_spend, optimization_results.optimized_data.spend
    )
    np.testing.assert_allclose(
        totals.nonoptimized_incremental_outcome,
        optimization_results.nonoptimized_data.incremental_outcome.sel(
            {c.METRIC: c.MEAN}
        ),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        totals.optimized_incremental_outcome,
        optimization_results.optimized_data.incremental_outcome.sel(
            {c.METRIC: c.MEAN}
        ),
        rtol=1e-6,
    )
    # Each model keeps its share of each channel's spend.
    np.testing.assert_allclose(
        allocation.optimized_spend / totals.optimized_spend,
        allocation.nonoptimized_spend / totals.nonoptimized_spend,
        rtol=1e-6,
    )

  def test_optimize_any_window_without_computing_the_models(self):
    mock_create = self.enter_context(
        mock.patch.object(
            weekly_optimization_grid.WeeklyOptimizationGrid,
            'create',
            autospec=True,
        )
    )

    first_half = self._optimizer.optimize(
        weekly_grids=self._weekly_grids, end_date='2021-07-19'
    )
    second_half = self._optimizer.optimize(
        weekly_grids=self._weekly_grids, start_date='2021-07-26'
    )

    mock_create.assert_not_called()
    self.assertEqual(
        (
            first_half.optimized_data.start_date,
            first_half.optimized_data.end_date,
        ),
        ('2021-01-25', '2021-07-19'),
    )
    self.assertEqual(
        (
            second_half.optimized_data.start_date,
            second_half.optimized_data.end_date,
        ),
        ('2021-07-26', '2022-01-17'),
    )

  def test_optimize_without_weekly_grids_creates_them(self):
    mock_create_weekly_grids = self.enter_context(
        mock.patch.object(
            multi_model_optimizer.MultiModelBudgetOptimizer,
            'create_weekly_grids',
            autospec=True,
            return_value=self._weekly_grids,
        )
    )

    self._optimizer.optimize()

    mock_create_weekly_grids.assert_called_once_with(self._optimizer)

  @parameterized.named_parameters(
      ('target_roi', 1.0, None, c.TARGET_ROI, c.ROI),
      ('target_mroi', None, 0.5, c.TARGET_MROI, c.MROI),
  )
  def test_optimize_flexible_budget(
      self,
      target_roi: float | None,
      target_mroi: float | None,
      target_attribute: str,
      target_metric: str,
  ):
    optimization_results = self._optimizer.optimize(
        weekly_grids=self._weekly_grids,
        fixed_budget=False,
        target_roi=target_roi,
        target_mroi=target_mroi,
    )

    optimization_grid = multi_model_optimizer.combine_weekly_grids(
        self._weekly_grids
    ).to_optimization_grid()
    assert optimization_grid is not None
    target = target_roi if target_mroi is None else target_mroi
    assert target is not None
    expected = optimization_grid.optimize(
        scenario=optimizer_module.FlexibleBudgetScenario(
            target_metric=target_metric, target_value=target
        ),
        spend_constraint_lower=0.3,
        spend_constraint_upper=0.3,
    )
    optimized_data = optimization_results.optimized_data
    np.testing.assert_allclose(optimized_data.spend, expected[c.OPTIMIZED])
    self.assertFalse(optimized_data.attrs[c.FIXED_BUDGET])
    self.assertEqual(optimized_data.attrs[target_attribute], target)

  def test_optimize_results(self):
    budget = 1.2 * float(
        multi_model_optimizer.combine_weekly_grids(
            self._weekly_grids
        ).nonoptimized_spend.sum()
    )

    optimization_results = self._optimizer.optimize(
        weekly_grids=self._weekly_grids, budget=budget
    )

    for data in (
        optimization_results.nonoptimized_data,
        optimization_results.optimized_data,
    ):
      self.assertEqual(
          list(data.data_vars),
          [c.SPEND, c.PCT_OF_SPEND, c.INCREMENTAL_OUTCOME, c.ROI, c.MROI],
      )
      self.assertEqual(list(data[c.METRIC].values), [c.MEAN])
      outcome = data.incremental_outcome.sel({c.METRIC: c.MEAN})
      np.testing.assert_allclose(data.pct_of_spend, data.spend / data.budget)
      np.testing.assert_allclose(
          data.roi.sel({c.METRIC: c.MEAN}), outcome / data.spend
      )
      self.assertAlmostEqual(data.budget, float(data.spend.sum()))
      self.assertAlmostEqual(
          data.total_incremental_outcome, float(outcome.sum())
      )
      self.assertAlmostEqual(
          data.total_roi, data.total_incremental_outcome / data.budget
      )
      self.assertTrue(data.is_revenue_kpi)
      self.assertEqual(data.start_date, '2021-01-25')
      self.assertEqual(data.end_date, '2022-01-17')
    self.assertAlmostEqual(
        optimization_results.nonoptimized_data.budget,
        budget,
        delta=0.01 * budget,
    )
    self.assertLessEqual(
        optimization_results.optimized_data.budget,
        optimization_results.nonoptimized_data.budget,
    )
    self.assertTrue(optimization_results.optimized_data.fixed_budget)

  def test_optimize_with_optimal_frequency(self):
    weekly_grids = self._optimizer.create_weekly_grids(
        multiplier_step=0.1, use_optimal_frequency=True
    )

    optimization_results = self._optimizer.optimize(
        weekly_grids=weekly_grids, end_date='2021-06-28'
    )

    rf_channels = {
        c.CHANNEL: (
            multi_model_optimizer.combine_weekly_grids(weekly_grids).rf_channels
        )
    }
    np.testing.assert_allclose(
        optimization_results.allocation_by_model
        .optimized_incremental_outcome.sum(c.MODEL)
        .sel(rf_channels),
        optimization_results.optimized_data.incremental_outcome.sel(
            rf_channels
        ).sel({c.METRIC: c.MEAN}),
        rtol=1e-6,
    )

  @parameterized.named_parameters(
      ('models_without_media_channel', False),
      ('models_without_rf_channel_at_optimal_frequency', True),
  )
  def test_optimize_models_without_a_channel_of_another(
      self, use_optimal_frequency: bool
  ):
    # France has 'ch_2' and 'rf_ch_1', and Germany has 'tv' and 'podcast'.
    germany = _analyzer(
        _input_data(
            geo_prefix='de_',
            media_channels=('ch_0', 'ch_1', 'tv'),
            rf_channels=('rf_ch_0', 'podcast'),
            seed=1,
        ),
        _fitted_inference_data(),
    )
    with _converged():
      optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': self._france, 'Germany': germany}
      )
    weekly_grids = optimizer.create_weekly_grids(
        multiplier_step=0.1, use_optimal_frequency=use_optimal_frequency
    )

    optimization_results = optimizer.optimize(weekly_grids=weekly_grids)

    allocation = optimization_results.allocation_by_model
    self.assertEqual(
        list(allocation[c.CHANNEL].values),
        ['ch_0', 'ch_1', 'ch_2', 'tv', 'rf_ch_0', 'rf_ch_1', 'podcast'],
    )
    for model, channels in (
        ('France', ['tv', 'podcast']),
        ('Germany', ['ch_2', 'rf_ch_1']),
    ):
      np.testing.assert_array_equal(
          allocation.sel({c.MODEL: model, c.CHANNEL: channels})
          .to_array()
          .values,
          0.0,
      )
    totals = allocation.sum(c.MODEL)
    np.testing.assert_allclose(
        totals.optimized_spend, optimization_results.optimized_data.spend
    )
    np.testing.assert_allclose(
        totals.optimized_incremental_outcome,
        optimization_results.optimized_data.incremental_outcome.sel(
            {c.METRIC: c.MEAN}
        ),
        rtol=1e-6,
    )

  @parameterized.named_parameters(
      (
          'negative_target_roi',
          {c.FIXED_BUDGET: False, c.TARGET_ROI: -1.0},
          'Target value must be non-negative.',
      ),
      (
          'negative_target_mroi',
          {c.FIXED_BUDGET: False, c.TARGET_MROI: -1.0},
          'Target value must be non-negative.',
      ),
      (
          'start_date_outside_training_window',
          {c.START_DATE: '2020-01-06'},
          (
              "`start_date` 2020-01-06 isn't a week of the weekly grids, which"
              ' have 52 weeks from 2021-01-25 to 2022-01-17.'
          ),
      ),
      (
          'start_date_after_end_date',
          {c.START_DATE: '2021-07-26', c.END_DATE: '2021-07-19'},
          '`start_date` 2021-07-26 is after `end_date` 2021-07-19.',
      ),
      (
          'zero_budget',
          {'budget': 0.0},
          '`budget` must be greater than zero.',
      ),
      (
          'negative_budget',
          {'budget': -1.0},
          '`budget` must be greater than zero.',
      ),
      (
          'lower_spend_constraint_above_one',
          {'spend_constraint_lower': 1.5},
          'The lower spend constraint must be between 0 and 1 inclusive.',
      ),
      (
          'negative_upper_spend_constraint',
          {'spend_constraint_upper': -0.1},
          'The upper spend constraint must be positive.',
      ),
      (
          'spend_constraints_not_per_channel',
          {'spend_constraint_lower': [0.3, 0.3]},
          (
              'Spend constraints must be either a single constraint or be'
              ' specified for all channels.'
          ),
      ),
      (
          'budget_beyond_default_grids',
          {'budget': 1e12},
          'The budget and spend constraints need',
      ),
      (
          'spend_constraint_beyond_default_grids',
          {'spend_constraint_upper': 2.0},
          'The budget and spend constraints need',
      ),
  )
  def test_optimize_without_weekly_grids_checks_arguments_first(
      self, arguments: Mapping[str, Any], message: str
  ):
    mock_create_weekly_grids = self.enter_context(
        mock.patch.object(
            multi_model_optimizer.MultiModelBudgetOptimizer,
            'create_weekly_grids',
            autospec=True,
        )
    )

    with self.assertRaisesRegex(ValueError, message):
      self._optimizer.optimize(**arguments)

    mock_create_weekly_grids.assert_not_called()

  @parameterized.named_parameters(
      (
          'start_date_after_end_date',
          {c.START_DATE: '2021-07-26', c.END_DATE: '2021-07-19'},
          '`start_date` 2021-07-26 is after `end_date` 2021-07-19.',
      ),
      ('zero_budget', {'budget': 0.0}, '`budget` must be greater than zero.'),
      (
          'negative_budget',
          {'budget': -1.0},
          '`budget` must be greater than zero.',
      ),
  )
  def test_optimize_with_weekly_grids_raises(
      self, arguments: Mapping[str, Any], message: str
  ):
    with self.assertRaisesRegex(ValueError, message):
      self._optimizer.optimize(weekly_grids=self._weekly_grids, **arguments)

  @parameterized.named_parameters(
      ('budget', {'budget': 1e12}),
      ('spend_constraint', {'spend_constraint_upper': 2.0}),
      (
          'flexible_budget_spend_constraint',
          {
              c.FIXED_BUDGET: False,
              c.TARGET_ROI: 1.0,
              'spend_constraint_lower': 0.95,
          },
      ),
  )
  def test_optimize_without_weekly_grids_raises_as_with_default_grids(
      self, arguments: Mapping[str, Any]
  ):
    # The grids of the class are the default grids.
    with self.assertRaises(ValueError) as with_grids:
      self._optimizer.optimize(weekly_grids=self._weekly_grids, **arguments)
    mock_create_weekly_grids = self.enter_context(
        mock.patch.object(
            multi_model_optimizer.MultiModelBudgetOptimizer,
            'create_weekly_grids',
            autospec=True,
        )
    )

    with self.assertRaises(ValueError) as without_grids:
      self._optimizer.optimize(**arguments)

    mock_create_weekly_grids.assert_not_called()
    self.assertEqual(str(without_grids.exception), str(with_grids.exception))

  def test_optimize_without_weekly_grids_in_window_without_spend_raises(self):
    data = _input_data(geo_prefix='fr_')
    media_spend, rf_spend = data.media_spend, data.rf_spend
    assert media_spend is not None and rf_spend is not None
    # France has no spend in the first 4 weeks.
    data = dataclasses.replace(
        data,
        media_spend=media_spend.where(media_spend[c.TIME] > '2021-02-15', 0.0),
        rf_spend=rf_spend.where(rf_spend[c.TIME] > '2021-02-15', 0.0),
    )
    with _converged():
      optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': _analyzer(data, _fitted_inference_data())}
      )
    message = (
        'The models have no historical spend from 2021-01-25 to 2021-02-15.'
        ' Choose a window with spend.'
    )
    with mock.patch.object(
        multi_model_optimizer.MultiModelBudgetOptimizer,
        'create_weekly_grids',
        autospec=True,
    ) as mock_create_weekly_grids:
      with self.assertRaisesRegex(ValueError, message):
        optimizer.optimize(end_date='2021-02-15')
      mock_create_weekly_grids.assert_not_called()
    weekly_grids = optimizer.create_weekly_grids(multiplier_step=0.1)

    with self.assertRaisesRegex(ValueError, message):
      optimizer.optimize(weekly_grids=weekly_grids, end_date='2021-02-15')

  def test_optimize_charts(self):
    # The constructor passes the models' currency to the charts.
    with _converged():
      optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(
              _input_data(geo_prefix='fr_', currency_code='EUR'),
              _fitted_inference_data(),
          ),
          'Germany': _analyzer(
              _input_data(geo_prefix='de_', seed=1, currency_code='EUR'),
              _fitted_inference_data(),
          ),
      })
    optimization_results = optimizer.optimize(weekly_grids=self._weekly_grids)

    spend_delta = optimization_results.plot_spend_delta()
    response_curves = optimization_results.plot_response_curves()

    self.assertEqual(
        spend_delta.layer[0].encoding.to_dict()['y']['axis']['title'], '€'
    )
    self.assertEqual(
        set(response_curves.data[c.CHANNEL]),
        set(optimization_results.optimized_data[c.CHANNEL].values),
    )
    spend_delta.to_dict()
    response_curves.to_dict()

  def test_optimize_with_grids_of_other_models_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r"The weekly grids must be of the models \['France', 'Germany'\], but"
        r" they are of the models \['France'\].",
    ):
      self._optimizer.optimize(
          weekly_grids={'France': self._weekly_grids['France']}
      )

  def test_optimize_with_grid_of_other_channels_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r"The weekly grid of model 'Germany' has the channels \['tv'\], but"
        " the model has the channels \\['ch_0', 'ch_1', 'ch_2', 'rf_ch_0',"
        " 'rf_ch_1'\\].",
    ):
      self._optimizer.optimize(
          weekly_grids={
              'France': self._weekly_grids['France'],
              'Germany': _weekly_grid(media_channels=('tv',)),
          }
      )

  def test_optimize_with_grid_of_other_channel_types_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "The weekly grid of model 'Germany' has the impression-based channels"
        r" \['ch_0', 'ch_1'\] and the reach and frequency channels \['ch_2',"
        r" 'rf_ch_0', 'rf_ch_1'\], but the model has the impression-based"
        r" channels \['ch_0', 'ch_1', 'ch_2'\] and the reach and frequency"
        r" channels \['rf_ch_0', 'rf_ch_1'\].",
    ):
      self._optimizer.optimize(
          weekly_grids={
              'France': self._weekly_grids['France'],
              'Germany': _weekly_grid(
                  media_channels=('ch_0', 'ch_1'),
                  rf_channels=('ch_2', 'rf_ch_0', 'rf_ch_1'),
              ),
          }
      )

  def test_optimize_with_kpi_grid_of_revenue_kpi_model_raises(self):
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            dataclasses.replace(
                _input_data(geo_prefix='fr_'), kpi_type=c.REVENUE
            )
        )
    })
    with self.assertRaisesRegex(
        ValueError,
        "The weekly grid of model 'France' has `use_kpi=True`, but the KPI of"
        ' the model is revenue, so the grid holds revenue.',
    ):
      optimizer.optimize(
          weekly_grids={
              'France': dataclasses.replace(
                  self._weekly_grids['France'], use_kpi=True
              )
          }
      )

  def test_optimize_with_revenue_grid_of_model_without_revenue_raises(self):
    optimizer = multi_model_optimizer.MultiModelBudgetOptimizer({
        'France': _analyzer(
            dataclasses.replace(
                _input_data(geo_prefix='fr_'), revenue_per_kpi=None
            )
        )
    })
    with self.assertRaisesRegex(
        ValueError,
        "The weekly grid of model 'France' has `use_kpi=False`, but the model"
        ' has no `revenue_per_kpi`, so the grid holds KPI.',
    ):
      optimizer.optimize(weekly_grids={'France': self._weekly_grids['France']})

  def test_optimize_with_grid_of_other_weeks_raises(self):
    germany = self._weekly_grids['Germany']
    with self.assertRaisesRegex(
        ValueError,
        "The weekly grid of model 'Germany' has 2 weeks from 2021-01-25 to"
        ' 2021-02-01, but the model is fitted on 52 weeks from 2021-01-25 to'
        ' 2022-01-17.',
    ):
      self._optimizer.optimize(
          weekly_grids={
              'France': self._weekly_grids['France'],
              'Germany': dataclasses.replace(
                  germany,
                  nonoptimized_spend=germany.nonoptimized_spend.isel(
                      {c.TIME: slice(0, 2)}
                  ),
              ),
          }
      )

  def test_optimize_with_non_grid_raises(self):
    with self.assertRaisesRegex(
        TypeError,
        "The weekly grid of model 'Germany' must be a"
        ' `WeeklyOptimizationGrid`, but it is a str',
    ):
      self._optimizer.optimize(
          weekly_grids={
              'France': self._weekly_grids['France'],
              'Germany': _NOT_A_GRID,
          }
      )

  def test_optimize_fixed_budget_with_target_raises(self):
    with self.assertRaisesRegex(
        ValueError, '`target_roi` is only used for flexible budget scenarios.'
    ):
      self._optimizer.optimize(weekly_grids=self._weekly_grids, target_roi=1.0)


def _window_grid(
    *,
    multipliers: tuple[float, ...] = (0.5, 1.0, 1.5),
    tv_outcomes: tuple[float, ...] = (100.0, 150.0, 175.0),
) -> multi_model_optimizer._WindowGrid:  # pylint: disable=protected-access
  """Returns a window grid of TV and of YouTube, a reach and frequency channel.

  Args:
    multipliers: The spend multipliers of TV.
    tv_outcomes: The incremental outcome of TV at each spend multiplier.
  """
  return multi_model_optimizer._WindowGrid(  # pylint: disable=protected-access
      spend={'tv': 100.0, 'yt': 50.0},
      multipliers=np.array(multipliers),
      media_outcomes={'tv': np.array(tv_outcomes)},
      rf_outcomes={'yt': 80.0},
  )


def _optimal_frequency_grid() -> (
    weekly_optimization_grid.WeeklyOptimizationGrid
):
  """Returns a grid of YouTube with the candidate frequencies 1, 2 and 3."""
  return dataclasses.replace(
      _weekly_grid(rf_channels=('yt',), frequencies=(1.0, 2.0, 3.0)),
      use_optimal_frequency=True,
  )


class WindowGridTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('below_smallest_multiplier', 0.4, 1.0),
      ('between_multipliers', 0.8, 1.0),
      ('after_middle_multiplier', 1.2, 0.5),
      ('at_largest_multiplier', 1.5, 0.5),
      ('beyond_largest_multiplier', 1.6, 0.5),
  )
  def test_marginal_roi(self, multiplier: float, expected: float):
    marginal_roi = _window_grid().marginal_roi(['tv'], np.array([multiplier]))

    np.testing.assert_allclose(marginal_roi, [expected])

  @parameterized.named_parameters(
      ('nan_multiplier', np.nan),
      ('inf_multiplier', np.inf),
  )
  def test_incremental_outcome_of_missing_channel_is_zero(
      self, multiplier: float
  ):
    outcome = _window_grid().incremental_outcome(
        ['radio', 'yt'], np.array([multiplier, 2.0])
    )

    # The grid doesn't have radio, and YouTube's outcome is linear in spend.
    np.testing.assert_array_equal(outcome, [0.0, 160.0])

  def test_incremental_outcome_without_spend_is_zero(self):
    outcome = _window_grid().incremental_outcome(
        ['tv', 'tv', 'yt'], np.array([0.0, -1.0, -1.0])
    )

    # TV's grid starts at the spend multiplier 0.5, with an outcome of 100.
    np.testing.assert_array_equal(outcome, [0.0, 0.0, 0.0])

  def test_marginal_roi_of_rf_channel(self):
    marginal_roi = _window_grid().marginal_roi(['yt'], np.array([1.0]))

    np.testing.assert_allclose(marginal_roi, [1.6])

  def test_marginal_roi_on_grid_without_media_channels(self):
    window_grid = multi_model_optimizer._WindowGrid(  # pylint: disable=protected-access
        spend={'yt': 50.0},
        multipliers=np.zeros(0),
        media_outcomes={},
        rf_outcomes={'yt': 80.0},
    )

    marginal_roi = window_grid.marginal_roi(['yt'], np.array([1.0]))

    np.testing.assert_allclose(marginal_roi, [1.6])

  def test_marginal_roi_on_grid_narrower_than_spend_increase(self):
    window_grid = _window_grid(
        multipliers=(1.0, 1.005), tv_outcomes=(150.0, 151.0)
    )

    marginal_roi = window_grid.marginal_roi(['tv'], np.array([1.0]))

    np.testing.assert_allclose(marginal_roi, [2.0])

  def test_marginal_roi_on_grid_with_one_multiplier_is_nan(self):
    window_grid = _window_grid(multipliers=(1.0,), tv_outcomes=(150.0,))

    marginal_roi = window_grid.marginal_roi(['tv'], np.array([1.0]))

    self.assertTrue(np.isnan(marginal_roi).all())

  def test_marginal_roi_without_spend_is_nan(self):
    # The grid doesn't have radio, so radio has no historical spend.
    marginal_roi = _window_grid().marginal_roi(
        ['tv', 'yt', 'yt', 'radio'], np.array([0.0, 0.0, -1.0, 1.0])
    )

    self.assertTrue(np.isnan(marginal_roi).all())


class WindowGridCreateTest(absltest.TestCase):

  def test_create_sums_weeks_of_window(self):
    grid = _weekly_grid(
        media_channels=('tv',), rf_channels=('yt',), frequencies=(1.0, 2.0)
    )
    weeks = list(_WEEKS[1:])

    window_grid = multi_model_optimizer._WindowGrid.create(  # pylint: disable=protected-access
        grid, weeks, {'yt': 1}
    )

    selected = {c.TIME: weeks}
    np.testing.assert_allclose(window_grid.multipliers, [0.5, 1.0, 1.5])
    np.testing.assert_allclose(
        window_grid.media_outcomes['tv'],
        _media_outcome(grid).sel({c.CHANNEL: 'tv'} | selected).sum(c.TIME),
    )
    # The frequency index 1 selects the frequency 2.
    self.assertAlmostEqual(
        window_grid.rf_outcomes['yt'],
        float(
            _rf_outcome(grid)
            .sel({c.CHANNEL: 'yt', c.FREQUENCY: 2.0} | selected)
            .sum(c.TIME)
        ),
    )
    self.assertEqual(
        window_grid.spend,
        {
            channel: float(
                grid.nonoptimized_spend.sel(
                    {c.CHANNEL: channel} | selected
                ).sum()
            )
            for channel in ('tv', 'yt')
        },
    )

  def test_create_sums_float32_grid_in_float64(self):
    grid = _weekly_grid(media_channels=('tv',))
    # In float32, 100,000,000 + 4 + 4 rounds to 100,000,000.
    spend = xr.DataArray(
        np.array([[1e8, 4.0, 4.0]], dtype=np.float32),
        coords={c.CHANNEL: ['tv'], c.TIME: list(_WEEKS)},
        dims=[c.CHANNEL, c.TIME],
    )

    window_grid = multi_model_optimizer._WindowGrid.create(  # pylint: disable=protected-access
        dataclasses.replace(grid, nonoptimized_spend=spend), list(_WEEKS), {}
    )

    self.assertEqual(window_grid.spend['tv'], 100_000_008.0)

  def test_create_without_media_channels(self):
    grid = _weekly_grid(rf_channels=('yt',))

    window_grid = multi_model_optimizer._WindowGrid.create(  # pylint: disable=protected-access
        grid, list(_WEEKS), {'yt': 0}
    )

    self.assertEmpty(window_grid.multipliers)
    self.assertEmpty(window_grid.media_outcomes)
    self.assertEqual(list(window_grid.rf_outcomes), ['yt'])

  def test_channel_spend(self):
    np.testing.assert_array_equal(
        _window_grid().channel_spend(['yt', 'radio', 'tv']), [50.0, 0.0, 100.0]
    )

  def test_incremental_outcome(self):
    outcome = _window_grid().incremental_outcome(
        ['tv', 'yt', 'radio'], np.array([0.75, 0.5, 1.0])
    )

    # TV's outcome is interpolated between 100 at 0.5 and 150 at 1.0,
    # YouTube's is linear in spend, and the grid doesn't have radio.
    np.testing.assert_allclose(outcome, [125.0, 40.0, 0.0])

  def test_incremental_outcome_with_fewer_multipliers_raises(self):
    with self.assertRaisesRegex(ValueError, 'argument 2 is shorter'):
      _window_grid().incremental_outcome(['tv', 'yt'], np.array([1.0]))


class RfFrequencyIndicesTest(parameterized.TestCase):

  def test_rf_frequency_indices(self):
    indices = multi_model_optimizer._rf_frequency_indices(  # pylint: disable=protected-access
        _optimal_frequency_grid(), np.array([2.0])
    )

    self.assertEqual(indices, {'yt': 1})

  def test_rf_frequency_indices_at_historical_frequency(self):
    indices = multi_model_optimizer._rf_frequency_indices(  # pylint: disable=protected-access
        _weekly_grid(rf_channels=('yt',)), None
    )

    self.assertEqual(indices, {'yt': 0})

  @parameterized.named_parameters(
      (
          'optimal_frequency_on_historical_frequency_grid',
          False,
          np.array([2.0]),
          'The optimal frequency must be given if and only if',
      ),
      (
          'no_optimal_frequency_on_optimal_frequency_grid',
          True,
          None,
          'The optimal frequency must be given if and only if',
      ),
      (
          'frequency_between_candidates',
          True,
          np.array([2.5]),
          "The optimal frequency 2.5 of yt isn't a candidate frequency",
      ),
      (
          'nan_frequency',
          True,
          np.array([np.nan]),
          "The optimal frequency nan of yt isn't a candidate frequency",
      ),
  )
  def test_rf_frequency_indices_with_wrong_frequency_raises(
      self,
      use_optimal_frequency: bool,
      optimal_frequency: np.ndarray | None,
      message: str,
  ):
    grid = dataclasses.replace(
        _optimal_frequency_grid(), use_optimal_frequency=use_optimal_frequency
    )

    with self.assertRaisesRegex(ValueError, message):
      multi_model_optimizer._rf_frequency_indices(grid, optimal_frequency)  # pylint: disable=protected-access


class BudgetDatasetTest(absltest.TestCase):

  def test_budget_dataset(self):
    dataset = multi_model_optimizer._budget_dataset(  # pylint: disable=protected-access
        channels=['tv', 'radio'],
        spend=np.array([300.0, 100.0]),
        incremental_outcome=np.array([600.0, 0.0]),
        marginal_roi=np.array([1.5, np.nan]),
        attrs={c.START_DATE: '2025-01-06'},
    )

    mean = {c.METRIC: c.MEAN}
    self.assertEqual(list(dataset[c.CHANNEL].values), ['tv', 'radio'])
    np.testing.assert_allclose(dataset[c.SPEND], [300.0, 100.0])
    np.testing.assert_allclose(dataset[c.PCT_OF_SPEND], [0.75, 0.25])
    np.testing.assert_allclose(
        dataset[c.INCREMENTAL_OUTCOME].sel(mean), [600.0, 0.0]
    )
    np.testing.assert_allclose(dataset[c.ROI].sel(mean), [2.0, 0.0])
    np.testing.assert_allclose(dataset[c.MROI].sel(mean), [1.5, np.nan])
    self.assertEqual(
        dataset.attrs,
        {
            c.BUDGET: 400.0,
            c.PROFIT: 200.0,
            c.TOTAL_INCREMENTAL_OUTCOME: 600.0,
            c.TOTAL_ROI: 1.5,
            c.START_DATE: '2025-01-06',
        },
    )

  def test_budget_dataset_without_budget(self):
    dataset = multi_model_optimizer._budget_dataset(  # pylint: disable=protected-access
        channels=['tv'],
        spend=np.zeros(1),
        incremental_outcome=np.zeros(1),
        marginal_roi=np.array([np.nan]),
        attrs={},
    )

    np.testing.assert_array_equal(dataset[c.PCT_OF_SPEND], [0.0])
    self.assertTrue(np.isnan(dataset[c.ROI]).all())
    self.assertEqual(dataset.attrs[c.BUDGET], 0.0)
    self.assertTrue(np.isnan(dataset.attrs[c.TOTAL_ROI]))


class DivideTest(absltest.TestCase):

  def test_divide_with_integer_default(self):
    quotient = multi_model_optimizer._divide(  # pylint: disable=protected-access
        np.array([1.0, 2.0]), np.array([2.0, 0.0]), default=0
    )

    np.testing.assert_array_equal(quotient, [0.5, 0.0])
    self.assertEqual(quotient.dtype, np.float64)


class FormatRoundedDownTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('zero', 0.0, '0'),
      ('one', 1.0, '1'),
      ('float_error_below', 1.69 - 1, '0.69'),
      ('float_error_above', 1 - 0.49, '0.51'),
      ('six_decimals', 2.600007 - 1, '1.600007'),
      ('more_decimals', 2 / 3, '0.666666'),
  )
  def test_format_rounded_down(self, value: float, expected: str):
    self.assertEqual(
        multi_model_optimizer._format_rounded_down(value),  # pylint: disable=protected-access
        expected,
    )


class _CapturedError(Exception):
  """Stops `WeeklyOptimizationGrid.create` once its arguments are captured."""


class DefaultGridBoundsTest(absltest.TestCase):
  """Checks that the bounds of the default grids are those that they get."""

  def test_create_weekly_grids_defaults_are_module_constants(self):
    parameters = inspect.signature(
        multi_model_optimizer.MultiModelBudgetOptimizer.create_weekly_grids
    ).parameters

    self.assertEqual(
        {
            name: parameters[name].default
            for name in (
                'max_budget_percent_decrease',
                'max_budget_percent_increase',
                'max_constraint_variation',
                'multiplier_step',
                'use_optimal_frequency',
                'max_frequency',
            )
        },
        {
            'max_budget_percent_decrease': (
                multi_model_optimizer._MAX_BUDGET_PERCENT_DECREASE  # pylint: disable=protected-access
            ),
            'max_budget_percent_increase': (
                multi_model_optimizer._MAX_BUDGET_PERCENT_INCREASE  # pylint: disable=protected-access
            ),
            'max_constraint_variation': (
                multi_model_optimizer._MAX_CONSTRAINT_VARIATION  # pylint: disable=protected-access
            ),
            'multiplier_step': multi_model_optimizer._MULTIPLIER_STEP,  # pylint: disable=protected-access
            'use_optimal_frequency': (
                multi_model_optimizer._USE_OPTIMAL_FREQUENCY  # pylint: disable=protected-access
            ),
            'max_frequency': multi_model_optimizer._MAX_FREQUENCY,  # pylint: disable=protected-access
        },
    )

  def test_bounds_of_default_grids_use_spend_multipliers_of_default_grids(
      self,
  ):
    analyzer_ = _analyzer(_input_data(), _fitted_inference_data())
    with _converged():
      optimizer = multi_model_optimizer.MultiModelBudgetOptimizer(
          {'France': analyzer_}
      )
    grid_class = weekly_optimization_grid.WeeklyOptimizationGrid
    spend_multiplier_grid = grid_class._spend_multiplier_grid  # pylint: disable=protected-access
    # Stops `create` after it asks for its spend multipliers, before it
    # computes the model.
    with mock.patch.object(
        grid_class,
        '_spend_multiplier_grid',
        autospec=True,
        side_effect=_CapturedError,
    ) as mock_create_multipliers:
      with self.assertRaises(_CapturedError):
        optimizer.create_weekly_grids()
    with mock.patch.object(
        grid_class,
        '_spend_multiplier_grid',
        autospec=True,
        side_effect=spend_multiplier_grid,
    ) as mock_default_multipliers:
      multi_model_optimizer._bounds_of_default_grids(  # pylint: disable=protected-access
          {'France': analyzer_},
          analyzer_.model_context.input_data.time_coordinates.all_dates_str,
      )

    self.assertEqual(
        mock_default_multipliers.call_args,
        mock_create_multipliers.call_args,
    )


class ChannelsBeyondGridTest(parameterized.TestCase):
  """Checks that `_channels_beyond_grid` matches the grid's own validation."""

  @parameterized.named_parameters(
      dict(
          testcase_name='within',
          budget=None,
          lower=0.3,
          upper=0.3,
          expected=set(),
      ),
      dict(
          testcase_name='upper',
          budget=2e6,
          lower=0.3,
          upper=0.3,
          expected={('Upper', 'Search')},
      ),
      dict(
          testcase_name='lower',
          budget=None,
          lower=0.6,
          upper=0.3,
          expected={('Lower', 'Search')},
      ),
      dict(
          testcase_name='lower_and_upper',
          budget=2e6,
          lower=0.7,
          upper=0.5,
          expected={('Lower', 'Search'), ('Upper', 'Search')},
      ),
      dict(
          testcase_name='rf_and_no_spend',
          budget=None,
          lower=0.3,
          upper=[0.3, 0.3, 3.0, 3.0],
          expected=set(),
      ),
      dict(
          testcase_name='per_channel',
          budget=None,
          lower=[0.3, 0.9, 1.0, 1.0],
          upper=[0.9, 0.3, 3.0, 3.0],
          expected={('Upper', 'Search')},
      ),
  )
  def test_channels_beyond_grid_matches_grid_validation(
      self,
      budget: float | None,
      lower: float | Sequence[float],
      upper: float | Sequence[float],
      expected: set[tuple[str, str]],
  ):
    # Display's spend is small, so the grid's rounding decides whether its
    # bounds fail. TV has no spend, and YouTube is a reach and frequency
    # channel.
    grid = _with_rf_youtube(
        _with_multipliers_between(
            _piecewise_linear_grid(
                outcomes={
                    'Search': _search,
                    'Display': _search,
                    'TV': lambda m: 0.0 * m,
                },
                spend={'Search': 1e6, 'Display': 100.0, 'TV': 0.0},
            ),
            0.49,
            1.69,
        ),
        outcomes=(1e6,),
        frequencies=(np.nan,),
        spend=5e5,
        use_optimal_frequency=False,
    )
    spend = grid.nonoptimized_spend.sum(c.TIME).values
    pattern = r'(Lower|Upper) bound \S+ for channel (\S+) is'

    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter('always')
      optimization_grid = grid.to_optimization_grid(
          budget=budget,
          spend_constraint_lower=lower,
          spend_constraint_upper=upper,
      )
    bounds = multi_model_optimizer._GridBounds.of_grid(grid, grid.time)  # pylint: disable=protected-access
    assert bounds is not None
    sentences = multi_model_optimizer._channels_beyond_grid(  # pylint: disable=protected-access
        bounds,
        budget=float(np.sum(spend)) if budget is None else budget,
        spend_constraint_lower=lower,
        spend_constraint_upper=upper,
    )

    self.assertEqual(set(re.findall(pattern, sentences)), expected)
    self.assertEqual(
        set(re.findall(pattern, '\n'.join(str(w.message) for w in caught))),
        expected,
    )
    self.assertEqual(not sentences, optimization_grid is not None)


class OptimizeWeeklyGridsTest(parameterized.TestCase):

  def test_optimize_example(self):
    optimization_results = _optimize_weekly_grids(_example_grids())

    # The optimization moves 200,000 from YouTube to Search.
    optimized_data = optimization_results.optimized_data
    np.testing.assert_allclose(optimized_data.spend, [800_000, 700_000])
    np.testing.assert_allclose(
        optimized_data.incremental_outcome.sel({c.METRIC: c.MEAN}),
        [1_600_000, 1_050_000],
    )
    np.testing.assert_allclose(
        optimized_data.roi.sel({c.METRIC: c.MEAN}), [2.0, 1.5]
    )
    np.testing.assert_allclose(
        optimized_data.mroi.sel({c.METRIC: c.MEAN}), [0.1, 0.1]
    )
    # France gains budget because it has a larger share of Search than of
    # YouTube.
    allocation = optimization_results.allocation_by_model
    np.testing.assert_allclose(
        allocation.nonoptimized_spend,
        [[250_000, 250_000], [750_000, 250_000]],
    )
    np.testing.assert_allclose(
        allocation.optimized_spend, [[200_000, 350_000], [600_000, 350_000]]
    )
    np.testing.assert_allclose(
        allocation.optimized_spend.sum(c.CHANNEL), [550_000, 950_000]
    )
    np.testing.assert_allclose(
        allocation.nonoptimized_incremental_outcome,
        [
            [0.5 * 1_620_000, 0.6 * 750_000],
            [0.5 * 1_620_000, 0.4 * 750_000],
        ],
    )
    np.testing.assert_allclose(
        allocation.optimized_incremental_outcome,
        [
            [0.5 * 1_600_000, 0.6 * 1_050_000],
            [0.5 * 1_600_000, 0.4 * 1_050_000],
        ],
    )

  def test_optimize_example_with_flexible_budget(self):
    optimization_results = _optimize_weekly_grids(
        _example_grids(), fixed_budget=False, target_mroi=0.5
    )

    np.testing.assert_allclose(
        optimization_results.optimized_data.spend, [800_000, 700_000]
    )

  def test_optimize_example_with_target_roi(self):
    optimization_results = _optimize_weekly_grids(
        _example_grids(), fixed_budget=False, target_roi=1.8
    )

    # From the lower bounds, 500,000 on YouTube and 250,000 on Search, spend
    # grows on YouTube up to 800,000, then on Search while the parent's ROI is
    # at least 1.8: up to (1,975,000 + 1.5 * 283,333) / (1,050,000 + 283,333).
    optimized_data = optimization_results.optimized_data
    np.testing.assert_allclose(
        optimized_data.spend, [800_000, 533_333], rtol=1e-3
    )
    self.assertGreaterEqual(optimized_data.attrs[c.TOTAL_ROI], 1.8)
    self.assertFalse(optimized_data.attrs[c.FIXED_BUDGET])
    self.assertEqual(optimized_data.attrs[c.TARGET_ROI], 1.8)
    self.assertNotIn(c.TARGET_MROI, optimized_data.attrs)

  def test_optimize_rf_channel_at_parent_optimal_frequency(self):
    # YouTube's outcome is largest at frequency 2 for France and at frequency 3
    # for Germany, but at frequency 2 for the parent: 500,000, an ROI of 1. At
    # frequency 3 it would be 450,000, and at each model's own optimal
    # frequency 550,000.
    weekly_grids = _rf_example_grids(
        youtube_outcomes={
            'France': (100_000.0, 250_000.0, 150_000.0),
            'Germany': (100_000.0, 250_000.0, 300_000.0),
        },
        frequencies=(1.0, 2.0, 3.0),
        use_optimal_frequency=True,
    )

    optimization_results = _optimize_weekly_grids(weekly_grids)

    nonoptimized_data = optimization_results.nonoptimized_data.sel(
        {c.METRIC: c.MEAN}
    )
    self.assertEqual(
        nonoptimized_data.channel.values.tolist(), ['Search', 'YouTube']
    )
    np.testing.assert_allclose(nonoptimized_data.spend, [500_000, 500_000])
    np.testing.assert_allclose(
        nonoptimized_data.incremental_outcome, [750_000, 500_000]
    )
    np.testing.assert_allclose(nonoptimized_data.mroi, [1.5, 1.0])
    # The optimization moves 200,000 from YouTube to Search, whose marginal ROI
    # is 1.5 up to 700,000. YouTube's outcome scales linearly with its spend.
    optimized_data = optimization_results.optimized_data.sel({c.METRIC: c.MEAN})
    np.testing.assert_allclose(optimized_data.spend, [700_000, 300_000])
    np.testing.assert_allclose(
        optimized_data.incremental_outcome, [1_050_000, 300_000]
    )
    np.testing.assert_allclose(optimized_data.roi, [1.5, 1.0])
    np.testing.assert_allclose(optimized_data.mroi, [0.1, 1.0])
    # Each model's YouTube outcome is at the parent's optimal frequency 2, so
    # Germany's is 250,000 at historical spend, not 300,000 at its own optimal
    # frequency 3.
    allocation = optimization_results.allocation_by_model
    np.testing.assert_allclose(
        allocation.nonoptimized_spend, [[250_000, 200_000], [250_000, 300_000]]
    )
    np.testing.assert_allclose(
        allocation.optimized_spend, [[350_000, 120_000], [350_000, 180_000]]
    )
    np.testing.assert_allclose(
        allocation.nonoptimized_incremental_outcome,
        [[0.6 * 750_000, 250_000], [0.4 * 750_000, 250_000]],
    )
    np.testing.assert_allclose(
        allocation.optimized_incremental_outcome,
        [[0.6 * 1_050_000, 150_000], [0.4 * 1_050_000, 150_000]],
    )
    for spend, incremental_outcome, data in (
        (
            allocation.nonoptimized_spend,
            allocation.nonoptimized_incremental_outcome,
            nonoptimized_data,
        ),
        (
            allocation.optimized_spend,
            allocation.optimized_incremental_outcome,
            optimized_data,
        ),
    ):
      np.testing.assert_allclose(spend.sum(c.MODEL), data.spend)
      np.testing.assert_allclose(
          incremental_outcome.sum(c.MODEL), data.incremental_outcome
      )

  def test_optimize_rf_channel_at_historical_frequency(self):
    # The parent's YouTube outcome at historical frequency is 350,000, an ROI
    # of 0.7.
    weekly_grids = _rf_example_grids(
        youtube_outcomes={'France': (150_000.0,), 'Germany': (200_000.0,)},
        frequencies=(np.nan,),
        use_optimal_frequency=False,
    )

    optimization_results = _optimize_weekly_grids(weekly_grids)

    nonoptimized_data = optimization_results.nonoptimized_data.sel(
        {c.METRIC: c.MEAN}
    )
    np.testing.assert_allclose(
        nonoptimized_data.incremental_outcome, [750_000, 350_000]
    )
    optimized_data = optimization_results.optimized_data.sel({c.METRIC: c.MEAN})
    np.testing.assert_allclose(optimized_data.spend, [700_000, 300_000])
    np.testing.assert_allclose(
        optimized_data.incremental_outcome, [1_050_000, 210_000]
    )
    np.testing.assert_allclose(optimized_data.roi, [1.5, 0.7])
    np.testing.assert_allclose(optimized_data.mroi, [0.1, 0.7])

  @parameterized.named_parameters(
      # Frequency 1 has the largest outcome over all weeks.
      ('all_weeks', None, 11_000.0),
      # Frequency 3 has the largest outcome over the last two weeks.
      ('last_weeks', '2025-01-13', 6_000.0),
  )
  def test_optimize_resolves_optimal_frequency_in_window(
      self, start_date: str | None, expected_outcome: float
  ):
    grid = _optimal_frequency_grid()
    # The outcome at frequencies 1, 2 and 3 in each of the three weeks.
    grid = dataclasses.replace(
        grid,
        rf_incremental_outcome=_rf_outcome(grid).copy(
            data=1_000.0
            * np.array([[[9.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 3.0, 3.0]]])
        ),
    )

    optimization_results = _optimize_weekly_grids(
        {'France': grid}, start_date=start_date
    )

    # The only channel keeps its historical spend.
    for data in (
        optimization_results.nonoptimized_data,
        optimization_results.optimized_data,
    ):
      np.testing.assert_allclose(
          data.incremental_outcome.sel({c.METRIC: c.MEAN}), [expected_outcome]
      )

  def test_optimize_window(self):
    grid = _weekly_grid(media_channels=('tv', 'radio'))
    outcome = _media_outcome(grid)
    # Concave response curves, which the optimization expects.
    grid = dataclasses.replace(
        grid,
        incremental_outcome=xr.ones_like(outcome)
        * np.sqrt(outcome[c.SPEND_MULTIPLIER]),
    )

    optimization_results = _optimize_weekly_grids(
        {'France': grid}, start_date=datetime.date(2025, 1, 13)
    )

    nonoptimized_data = optimization_results.nonoptimized_data
    self.assertEqual(
        (nonoptimized_data.start_date, nonoptimized_data.end_date),
        ('2025-01-13', '2025-01-20'),
    )
    np.testing.assert_allclose(
        nonoptimized_data.spend,
        grid.nonoptimized_spend.sel({c.TIME: list(_WEEKS[1:])}).sum(c.TIME),
    )

  def test_optimize_marginal_roi_at_largest_multiplier(self):
    # The spend multiplier of YouTube is 2, the largest of the grid.
    optimization_results = _optimize_weekly_grids(
        {
            'France': _piecewise_linear_grid(
                outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
            )
        },
        budget=2e6,
        spend_constraint_lower=0.0,
        spend_constraint_upper=0.0,
    )

    optimized_data = optimization_results.optimized_data
    np.testing.assert_allclose(optimized_data.spend, [2e6])
    np.testing.assert_allclose(
        optimized_data.mroi.sel({c.METRIC: c.MEAN}), [0.1]
    )

  def test_optimize_channel_without_spend_has_no_outcome(self):
    optimization_results = _optimize_weekly_grids({
        'France': _piecewise_linear_grid(
            outcomes={
                'YouTube': _youtube,
                'Radio': lambda m: np.full_like(m, 5e4),
            },
            spend={'YouTube': 1e6, 'Radio': 0.0},
        )
    })

    optimized_data = optimization_results.optimized_data.sel(
        {c.CHANNEL: 'Radio', c.METRIC: c.MEAN}
    )
    self.assertEqual(float(optimized_data.spend), 0.0)
    self.assertEqual(float(optimized_data.incremental_outcome), 0.0)
    self.assertTrue(np.isnan(optimized_data.roi))
    self.assertTrue(np.isnan(optimized_data.mroi))
    # Radio's grid has an incremental outcome of 50,000 at every multiplier.
    allocation = optimization_results.allocation_by_model.sel(
        {c.CHANNEL: 'Radio'}
    )
    for variable in allocation.data_vars.values():
      np.testing.assert_array_equal(variable, [0.0])

  def test_optimize_models_with_different_spend_multipliers(self):
    grids = _example_grids()
    germany = grids['Germany']
    # Germany's grid covers only the spend multipliers from 0.5 to 1.5.
    narrow_germany = dataclasses.replace(
        germany,
        incremental_outcome=_media_outcome(germany).sel(
            {c.SPEND_MULTIPLIER: slice(0.5, 1.5)}
        ),
    )

    optimization_results = _optimize_weekly_grids(
        {'France': grids['France'], 'Germany': narrow_germany}
    )

    # The optimal spend multipliers, 0.8 and 1.4, are in both grids, so the
    # results are those of the full grids.
    np.testing.assert_allclose(
        optimization_results.optimized_data.spend, [800_000, 700_000]
    )
    allocation = optimization_results.allocation_by_model
    np.testing.assert_allclose(
        allocation.optimized_incremental_outcome,
        [
            [0.5 * 1_600_000, 0.6 * 1_050_000],
            [0.5 * 1_600_000, 0.4 * 1_050_000],
        ],
    )

  def test_split_back_reads_models_within_parent_multipliers(self):
    grids = _example_grids()
    germany = grids['Germany']
    # France's grid covers the spend multipliers from 0 to 2, but Germany's and
    # so the parent's only cover those from 0.5 to 1.5.
    weekly_grids = {
        'France': grids['France'],
        'Germany': dataclasses.replace(
            germany,
            incremental_outcome=_media_outcome(germany).sel(
                {c.SPEND_MULTIPLIER: slice(0.5, 1.5)}
            ),
        ),
    }

    # The optimized spend multipliers, 0.4 for YouTube and 1.6 for Search, are
    # outside the parent's grid.
    optimization_results = multi_model_optimizer._split_back(  # pylint: disable=protected-access
        weekly_grids,
        parent_grid=multi_model_optimizer.combine_weekly_grids(weekly_grids),
        weeks=[_WEEKS[0]],
        optimal_frequency=None,
        nonoptimized_spend=np.array([1_000_000.0, 500_000.0]),
        optimized_spend=np.array([400_000.0, 800_000.0]),
        spend_bounds=(np.array([0.5]), np.array([1.5])),
    )

    # The parent's outcomes are at the edges of its grid: 1,000,000 for YouTube
    # at 0.5 and 1,055,000 for Search at 1.5. France's are read there too, not
    # at 0.4 and 1.6 in its wider grid, so the models add up to the parent.
    optimized_data = optimization_results.optimized_data.sel({c.METRIC: c.MEAN})
    np.testing.assert_allclose(
        optimized_data.incremental_outcome, [1_000_000, 1_055_000]
    )
    allocation = optimization_results.allocation_by_model
    np.testing.assert_allclose(
        allocation.optimized_incremental_outcome,
        [
            [0.5 * 1_000_000, 0.6 * 1_055_000],
            [0.5 * 1_000_000, 0.4 * 1_055_000],
        ],
    )
    np.testing.assert_allclose(
        allocation.optimized_incremental_outcome.sum(c.MODEL),
        optimized_data.incremental_outcome,
    )

  def test_optimize_model_without_a_channel(self):
    grids = {
        'France': _example_grids()['France'],
        # Germany has only a reach and frequency channel, which France doesn't
        # have.
        'Germany': _weekly_grid(rf_channels=('yt_rf',), weeks=(_WEEKS[0],)),
    }

    optimization_results = _optimize_weekly_grids(grids)

    allocation = optimization_results.allocation_by_model
    for name, missing_channels in (
        ('France', ['yt_rf']),
        ('Germany', ['YouTube', 'Search']),
    ):
      missing = allocation.sel({c.MODEL: name, c.CHANNEL: missing_channels})
      for variable in missing.data_vars.values():
        np.testing.assert_array_equal(variable, 0.0)
    optimized_data = optimization_results.optimized_data
    np.testing.assert_allclose(
        allocation.optimized_spend.sum(c.MODEL), optimized_data.spend
    )
    np.testing.assert_allclose(
        allocation.optimized_incremental_outcome.sum(c.MODEL),
        optimized_data.incremental_outcome.sel({c.METRIC: c.MEAN}),
    )

  def test_optimize_model_without_spend_on_a_channel_keeps_its_outcome(self):
    grids = {
        'France': _example_grids()['France'],
        # Germany has no YouTube spend in the window, but its YouTube spend
        # before the window carries over into it, in proportion to the spend
        # multiplier.
        'Germany': _piecewise_linear_grid(
            outcomes={
                'YouTube': lambda m: 1e4 * m,
                'Search': lambda m: 0.4 * _search(m),
            },
            spend={'YouTube': 0.0, 'Search': 250_000.0},
        ),
    }

    optimization_results = _optimize_weekly_grids(grids)

    # The parent's YouTube spend is France's 250,000, which the optimization
    # cuts to 200,000, a spend multiplier of 0.8.
    np.testing.assert_allclose(
        optimization_results.optimized_data.spend, [200_000, 550_000]
    )
    allocation = optimization_results.allocation_by_model
    germany_youtube = allocation.sel({c.MODEL: 'Germany', c.CHANNEL: 'YouTube'})
    self.assertEqual(float(germany_youtube.nonoptimized_spend), 0.0)
    self.assertEqual(float(germany_youtube.optimized_spend), 0.0)
    # Germany's YouTube outcome is read from its grid at the parent's spend
    # multipliers, 1 and 0.8.
    np.testing.assert_allclose(
        germany_youtube.nonoptimized_incremental_outcome, 10_000
    )
    np.testing.assert_allclose(
        germany_youtube.optimized_incremental_outcome, 8_000
    )
    for spend, incremental_outcome, data in (
        (
            allocation.nonoptimized_spend,
            allocation.nonoptimized_incremental_outcome,
            optimization_results.nonoptimized_data,
        ),
        (
            allocation.optimized_spend,
            allocation.optimized_incremental_outcome,
            optimization_results.optimized_data,
        ),
    ):
      np.testing.assert_allclose(spend.sum(c.MODEL), data.spend)
      np.testing.assert_allclose(
          incremental_outcome.sum(c.MODEL),
          data.incremental_outcome.sel({c.METRIC: c.MEAN}),
      )

  def test_with_multipliers_of_slices_to_parent_multipliers(self):
    france = _weekly_grid(media_channels=('tv',), multipliers=(0.5, 1.0, 1.5))
    parent = _weekly_grid(media_channels=('tv',), multipliers=(1.0, 1.5))

    sliced = multi_model_optimizer._with_multipliers_of(france, parent)  # pylint: disable=protected-access

    xr.testing.assert_equal(
        _media_outcome(sliced),
        _media_outcome(france).sel({c.SPEND_MULTIPLIER: [1.0, 1.5]}),
    )

  def test_with_multipliers_of_grid_without_media_channels(self):
    rf_grid = _weekly_grid(rf_channels=('yt',))
    parent = _weekly_grid(media_channels=('tv',))

    sliced = multi_model_optimizer._with_multipliers_of(rf_grid, parent)  # pylint: disable=protected-access

    self.assertIs(sliced, rf_grid)

  @parameterized.named_parameters(
      ('start_date', '2025-01-07', None, '`start_date` 2025-01-07'),
      ('end_date', None, '2025-01-27', '`end_date` 2025-01-27'),
  )
  def test_optimize_with_date_outside_grid_raises(
      self, start_date: str | None, end_date: str | None, date: str
  ):
    with self.assertRaisesRegex(
        ValueError,
        f"{date} isn't a week of the weekly grids, which have 3 weeks from"
        ' 2025-01-06 to 2025-01-20.',
    ):
      _optimize_weekly_grids(
          {'France': _weekly_grid(media_channels=('tv',))},
          start_date=start_date,
          end_date=end_date,
      )

  def test_optimize_with_start_date_after_end_date_raises(self):
    with self.assertRaisesRegex(
        ValueError, '`start_date` 2025-01-20 is after `end_date` 2025-01-13.'
    ):
      _optimize_weekly_grids(
          {'France': _weekly_grid(media_channels=('tv',))},
          start_date='2025-01-20',
          end_date='2025-01-13',
      )

  def test_optimize_with_budget_beyond_grid_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'The budget and spend constraints need 1.5 to 4.5 times the'
        ' historical spend of the impression-based channels in the window, but'
        ' the weekly grids cover only 0 to 2 times. Upper bound 4,500,000 for'
        ' channel YouTube is above the maximum spend of the grids 2,000,000.'
        ' With these spend constraints, the budget can be at most 1,333,333.'
        ' To go beyond the grids, build them with wider bounds in'
        ' `create_weekly_grids`.',
    ):
      _optimize_weekly_grids(
          {
              'France': _piecewise_linear_grid(
                  outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
              )
          },
          budget=3e6,
      )

  def test_optimize_with_lower_spend_constraint_of_one_beyond_grid_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'The budget and spend constraints need 0 to 2.5 times the'
        ' historical spend of the impression-based channels in the window, but'
        ' the weekly grids cover only 0 to 2 times. Upper bound 2,500,000 for'
        ' channel YouTube is above the maximum spend of the grids 2,000,000.'
        ' With these spend constraints, the budget can be at most 800,000.',
    ):
      _optimize_weekly_grids(
          {
              'France': _piecewise_linear_grid(
                  outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
              )
          },
          budget=1e6,
          spend_constraint_lower=1.0,
          spend_constraint_upper=1.5,
      )

  def test_optimize_with_channel_spend_constraint_beyond_grid_raises(self):
    # Only Search's upper bound, 2.5 times its historical spend, is beyond the
    # grids.
    with self.assertRaisesRegex(
        ValueError,
        'cover only 0 to 2 times. Upper bound 1,250,000 for channel Search is'
        ' above the maximum spend of the grids 1,000,000. With these spend'
        ' constraints, the budget can be at most 1,200,000.',
    ):
      _optimize_weekly_grids(
          _example_grids(), spend_constraint_upper=[0.5, 1.5]
      )

  def test_optimize_with_budget_beyond_narrow_grid_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'The budget and spend constraints need 0.6 to 1.8 times the'
        ' historical spend of the impression-based channels in the window, but'
        ' the weekly grids cover only 0.49 to 1.69 times. Upper bound 1,800,000'
        ' for channel YouTube is above the maximum spend of the grids'
        ' 1,690,000. With these spend constraints, the budget must be from'
        ' 980,000 to 1,126,666.',
    ):
      _optimize_weekly_grids(
          {
              'France': _with_multipliers_between(
                  _piecewise_linear_grid(
                      outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
                  ),
                  0.49,
                  1.69,
              )
          },
          budget=1.2e6,
      )

  @parameterized.named_parameters(
      dict(testcase_name='lowest', budget=980_000.0),
      dict(testcase_name='highest', budget=1_126_666.0),
  )
  def test_optimize_with_budget_at_narrow_grid_bound(self, budget):
    optimization_results = _optimize_weekly_grids(
        {
            'France': _with_multipliers_between(
                _piecewise_linear_grid(
                    outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
                ),
                0.49,
                1.69,
            )
        },
        budget=budget,
    )

    # The optimizer rounds spend to its step, at most 1,000 for these budgets.
    self.assertAlmostEqual(
        optimization_results.optimized_data.budget, budget, delta=1_000
    )

  def test_optimize_with_rounded_budget_bound_fits_grid(self):
    # The budget can be at most 1,000 * 1.9 / 1.6 = 1,187.5, which rounds down.
    grid = _with_multipliers_between(
        _piecewise_linear_grid(
            outcomes={'YouTube': _youtube}, spend={'YouTube': 1_000.0}
        ),
        0.0,
        1.9,
    )
    with self.assertRaisesRegex(ValueError, 'the budget can be at most 1,187.'):
      _optimize_weekly_grids(
          {'France': grid}, budget=1_500.0, spend_constraint_upper=0.6
      )

    optimization_results = _optimize_weekly_grids(
        {'France': grid}, budget=1_187.0, spend_constraint_upper=0.6
    )

    self.assertEqual(optimization_results.optimized_data.budget, 1_187.0)

  def test_optimize_lower_constraint_of_one_beyond_narrow_grid_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'The budget and spend constraints need 0 to 1.5 times the historical'
        ' spend of the impression-based channels in the window, but the weekly'
        ' grids cover only 0.49 to 1.69 times. Lower bound 0 for channel'
        ' YouTube is below the minimum spend of the grids 490,000. No budget'
        ' fits these spend constraints.',
    ):
      _optimize_weekly_grids(
          {
              'France': _with_multipliers_between(
                  _piecewise_linear_grid(
                      outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
                  ),
                  0.49,
                  1.69,
              )
          },
          budget=1e6,
          spend_constraint_lower=1.0,
      )

  def test_optimize_beyond_grid_ignores_rf_and_channels_without_spend(self):
    # Only Search limits the budget: YouTube is a reach and frequency channel,
    # and TV has no spend, so their spend constraints of 3 don't matter.
    grid = _with_rf_youtube(
        _piecewise_linear_grid(
            outcomes={'Search': _search, 'TV': lambda m: 0.0 * m},
            spend={'Search': 1e6, 'TV': 0.0},
        ),
        outcomes=(1e6,),
        frequencies=(np.nan,),
        spend=5e5,
        use_optimal_frequency=False,
    )
    with self.assertRaisesRegex(
        ValueError,
        'The budget and spend constraints need 1 to 3 times the historical'
        ' spend of the impression-based channels in the window, but the weekly'
        ' grids cover only 0 to 2 times. Upper bound 3,000,000 for channel'
        ' Search is above the maximum spend of the grids 2,000,000. With these'
        ' spend constraints, the budget can be at most 2,000,000.',
    ):
      _optimize_weekly_grids(
          {'France': grid},
          budget=3e6,
          spend_constraint_upper=[0.5, 3.0, 3.0],
      )

  def test_optimize_beyond_grid_names_channels_as_grid_validation(self):
    # Small's upper bound, 1.3 * 2,002,000 * 100 / 1,000,100 = 260.23, is above
    # its grid maximum of 260, but grid validation rounds both to the nearest
    # 1,000 at this budget, so only Big is beyond the grids.
    grid = dataclasses.replace(
        _weekly_grid(
            media_channels=('Big', 'Small'),
            multipliers=(0.07, 1.0, 2.6),
            weeks=(_WEEKS[0],),
        ),
        nonoptimized_spend=xr.DataArray(
            [[1e6], [100.0]],
            coords={c.CHANNEL: ['Big', 'Small'], c.TIME: [_WEEKS[0]]},
            dims=[c.CHANNEL, c.TIME],
        ),
    )
    with self.assertRaisesRegex(
        ValueError,
        'cover only 0.07 to 2.6 times. Upper bound 2,602,000 for channel Big'
        ' is above the maximum spend of the grids 2,600,000. With these spend'
        ' constraints, the budget must be from 100,010 to 2,000,200.',
    ) as error:
      _optimize_weekly_grids({'France': grid}, budget=2_002_000.0)

    self.assertNotIn('Small', str(error.exception))

  @parameterized.named_parameters(
      # At the exact lowest budget, 155,500, grid validation rounds Search's
      # lower bound and grid minimum, both 108,850, to different hundreds.
      dict(testcase_name='rounding', spend=1_555_000.0, lowest=155_501),
      dict(testcase_name='large', spend=1.555e12, lowest=None),
  )
  def test_optimize_beyond_grid_reports_budgets_that_fit_grid(
      self, spend: float, lowest: int | None
  ):
    grid = dataclasses.replace(
        _weekly_grid(
            media_channels=('Search',),
            multipliers=(0.07, 1.0, 2.6),
            weeks=(_WEEKS[0],),
        ),
        nonoptimized_spend=xr.DataArray(
            [[spend]],
            coords={c.CHANNEL: ['Search'], c.TIME: [_WEEKS[0]]},
            dims=[c.CHANNEL, c.TIME],
        ),
    )
    with self.assertRaisesRegex(
        ValueError, 'the budget must be from'
    ) as error:
      _optimize_weekly_grids({'France': grid}, budget=4 * spend)

    budgets = _reported_budgets(str(error.exception))
    if lowest is not None:
      self.assertEqual(budgets[0], lowest)
    for budget in budgets:
      # The grid's default spend constraints are 0.3.
      self.assertIsNotNone(grid.to_optimization_grid(budget=budget))

  def test_optimize_beyond_grid_with_highest_budget_below_one_raises(self):
    # The budget can be at most 1,000 * 1.9 / 1,901 = 0.999, so no whole budget
    # fits.
    with self.assertRaisesRegex(
        ValueError,
        'the maximum spend of the grids 1,900. No budget fits these spend'
        ' constraints.',
    ):
      _optimize_weekly_grids(
          {
              'France': _with_multipliers_between(
                  _piecewise_linear_grid(
                      outcomes={'YouTube': _youtube},
                      spend={'YouTube': 1_000.0},
                  ),
                  0.0,
                  1.9,
              )
          },
          spend_constraint_upper=1_900.0,
      )

  def test_optimize_beyond_grid_with_one_budget_raises(self):
    # Only the historical budget fits: 0.2 / (1 - 0.8) and 1.2 / (1 + 0.2) are
    # both 1, up to floating-point error.
    grid = _with_multipliers_between(
        _piecewise_linear_grid(
            outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
        ),
        0.2,
        1.2,
    )
    with self.assertRaisesRegex(
        ValueError,
        'Upper bound 1,320,000 for channel YouTube is above the maximum spend'
        ' of the grids 1,200,000. With these spend constraints, the budget must'
        ' be 1,000,000.',
    ):
      _optimize_weekly_grids(
          {'France': grid},
          budget=1.1e6,
          spend_constraint_lower=0.8,
          spend_constraint_upper=0.2,
      )

    optimization_results = _optimize_weekly_grids(
        {'France': grid},
        budget=1e6,
        spend_constraint_lower=0.8,
        spend_constraint_upper=0.2,
    )

    self.assertEqual(optimization_results.optimized_data.budget, 1e6)

  def test_optimize_flexible_beyond_grid_rounds_constraints_down(self):
    # The upper spend constraint can be at most 5 / 3 - 1 = 0.6666666..., which
    # rounds down.
    with self.assertRaisesRegex(
        ValueError,
        'With a flexible budget, the lower and upper spend constraints can be'
        ' at most 1 and 0.666666.',
    ):
      _optimize_weekly_grids(
          {
              'France': _weekly_grid(
                  media_channels=('tv',), multipliers=(0.0, 1.0, 5 / 3)
              )
          },
          fixed_budget=False,
          target_roi=1.0,
          spend_constraint_upper=1.0,
      )

  def test_optimize_window_without_spend_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'The models have no historical spend from 2025-01-06 to 2025-01-06.'
        ' Choose a window with spend.',
    ):
      _optimize_weekly_grids(
          {
              'France': _piecewise_linear_grid(
                  outcomes={'YouTube': _youtube}, spend={'YouTube': 0.0}
              )
          },
          budget=1e6,
      )

  def test_optimize_with_budget_for_flexible_budget_raises(self):
    with self.assertRaisesRegex(
        ValueError, '`budget` is only used for fixed budget scenarios.'
    ):
      _optimize_weekly_grids(
          _example_grids(), fixed_budget=False, budget=1e6, target_roi=1.0
      )

  def test_optimize_with_unmet_target_warns(self):
    # The largest marginal ROI of the example is 2.
    with self.assertWarnsRegex(
        UserWarning, 'Target marginal ROI constraint was not met'
    ):
      _optimize_weekly_grids(
          _example_grids(), fixed_budget=False, target_mroi=5.0
      )

  @parameterized.named_parameters(
      ('historical_budget', None, True),
      ('budget_equal_to_historical_spend', 1_500_000.0, True),
      ('other_budget', 1_200_000.0, False),
  )
  def test_optimize_profit_and_use_historical_budget(
      self, budget: float | None, use_historical_budget: bool
  ):
    optimization_results = _optimize_weekly_grids(
        _example_grids(), budget=budget
    )

    for data in (
        optimization_results.nonoptimized_data,
        optimization_results.optimized_data,
    ):
      self.assertEqual(
          data.attrs[c.USE_HISTORICAL_BUDGET], use_historical_budget
      )
      self.assertAlmostEqual(
          data.attrs[c.PROFIT],
          data.attrs[c.TOTAL_INCREMENTAL_OUTCOME] - data.attrs[c.BUDGET],
      )

  def test_optimize_with_spend_constraints_by_channel(self):
    # The spend constraints follow the parent's channels: YouTube, then Search.
    # Search can spend at most 600,000, so YouTube gets the rest of the budget
    # beyond 800,000, where its marginal ROI is 0.1.
    optimization_results = _optimize_weekly_grids(
        _example_grids(),
        spend_constraint_lower=[0.5, 0.0],
        spend_constraint_upper=[0.5, 0.2],
    )

    np.testing.assert_allclose(
        optimization_results.optimized_data.spend, [900_000, 600_000]
    )

  @parameterized.named_parameters(('kpi', True), ('revenue', False))
  def test_optimize_is_revenue_kpi(self, use_kpi: bool):
    weekly_grids = {
        name: dataclasses.replace(grid, use_kpi=use_kpi)
        for name, grid in _example_grids().items()
    }

    optimization_results = _optimize_weekly_grids(weekly_grids)

    for data in (
        optimization_results.nonoptimized_data,
        optimization_results.optimized_data,
    ):
      self.assertEqual(data.attrs[c.IS_REVENUE_KPI], not use_kpi)

  def test_optimize_caps_default_lower_spend_constraint(self):
    # The default lower spend constraint would be 1.5, beyond its largest
    # value 1.
    grid = dataclasses.replace(
        _piecewise_linear_grid(
            outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
        ),
        max_constraint_variation=1.5,
    )

    optimization_results = _optimize_weekly_grids(
        {'France': grid}, spend_constraint_upper=0.5
    )

    np.testing.assert_allclose(optimization_results.optimized_data.spend, [1e6])

  def test_split_back_without_spend_has_no_outcome(self):
    # The grid's smallest spend multiplier is 0.5, above 0.
    grid = _weekly_grid(media_channels=('tv',))

    optimization_results = multi_model_optimizer._split_back(  # pylint: disable=protected-access
        {'France': grid},
        parent_grid=multi_model_optimizer.combine_weekly_grids(
            {'France': grid}
        ),
        weeks=list(_WEEKS),
        optimal_frequency=None,
        nonoptimized_spend=np.array([float(grid.nonoptimized_spend.sum())]),
        optimized_spend=np.array([0.0]),
        spend_bounds=(np.array([0.7]), np.array([1.3])),
    )

    optimized_data = optimization_results.optimized_data.sel({c.METRIC: c.MEAN})
    np.testing.assert_array_equal(optimized_data.incremental_outcome, [0.0])
    self.assertTrue(np.isnan(optimized_data.mroi).all())
    allocation = optimization_results.allocation_by_model
    np.testing.assert_array_equal(
        allocation.optimized_incremental_outcome, [[0.0]]
    )

  def test_optimize_with_flexible_spend_constraints_beyond_grid_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        'With a flexible budget, the lower and upper spend constraints can be'
        ' at most 1 and 1.',
    ):
      _optimize_weekly_grids(
          {
              'France': _piecewise_linear_grid(
                  outcomes={'YouTube': _youtube}, spend={'YouTube': 1e6}
              )
          },
          fixed_budget=False,
          target_roi=1.0,
          spend_constraint_upper=1.5,
      )


class MultiModelOptimizationResultsTest(absltest.TestCase):

  def test_plot_spend_delta(self):
    optimization_results = _optimize_weekly_grids(
        _example_grids(), currency_code='EUR'
    )

    plot = optimization_results.plot_spend_delta()

    self.assertEqual(list(plot.data.columns), [c.CHANNEL, c.SPEND])
    self.assertEqual(list(plot.data[c.CHANNEL]), ['YouTube', 'Search'])
    np.testing.assert_allclose(plot.data[c.SPEND], [-200_000, 200_000])
    self.assertEqual(
        plot.layer[0].encoding.to_dict()['y']['axis']['title'], '€'
    )
    self.assertEqual(plot.title.text, summary_text.SPEND_DELTA_CHART_TITLE)

  def test_plot_spend_delta_orders_and_styles_bars(self):
    channels = ['TV', 'Radio', 'Search', 'YouTube']

    def budget_data(spend: list[float]) -> xr.Dataset:
      return xr.Dataset(
          {c.SPEND: ([c.CHANNEL], spend)}, coords={c.CHANNEL: channels}
      )

    optimization_results = multi_model_optimizer.MultiModelOptimizationResults(
        nonoptimized_data=budget_data([100.0, 100.0, 100.0, 100.0]),
        # Changes of 20, -20, 50 and -50.
        optimized_data=budget_data([120.0, 80.0, 150.0, 50.0]),
        _allocation_by_model=xr.Dataset(),
        _response_curves=xr.Dataset(),
    )

    plot = optimization_results.plot_spend_delta()

    # Decreases first, the largest first, then increases, the largest first,
    # as in `OptimizationResults.plot_spend_delta`.
    self.assertEqual(
        list(plot.data[c.CHANNEL]), ['YouTube', 'Radio', 'Search', 'TV']
    )
    np.testing.assert_allclose(plot.data[c.SPEND], [-50, -20, 50, 20])
    bars = plot.to_dict()['layer'][0]
    self.assertTrue(bars['mark']['tooltip'])
    self.assertEqual(bars['encoding']['x']['axis']['labelAngle'], -45)

  def test_plot_spend_delta_layout(self):
    optimization_results = _optimize_weekly_grids(_example_grids())

    chart_spec = optimization_results.plot_spend_delta().to_dict()

    # The layout of `OptimizationResults.plot_spend_delta`.
    bars, text = chart_spec['layer']
    self.assertIs(bars['encoding']['y']['axis']['domain'], False)
    self.assertEqual(text['mark']['dy'], -20)
    # Two channels, with room for two more bars.
    self.assertEqual(chart_spec['width'], formatter.bar_chart_width(4))

  def test_plot_response_curves(self):
    optimization_results = _optimize_weekly_grids(_example_grids())

    plot = optimization_results.plot_response_curves()

    df = plot.data
    youtube = df[df[c.SPEND_MULTIPLIER].notna() & (df[c.CHANNEL] == 'YouTube')]
    multipliers = np.round(np.arange(201) * 0.01, 2)
    np.testing.assert_allclose(youtube[c.SPEND_MULTIPLIER], multipliers)
    np.testing.assert_allclose(youtube[c.SPEND], 1_000_000 * multipliers)
    np.testing.assert_allclose(youtube[c.MEAN], _youtube(multipliers))
    # The spend constraints are 0.5, the grids' `max_constraint_variation`.
    np.testing.assert_allclose(df[c.LOWER_BOUND], 0.5)
    np.testing.assert_allclose(df[c.UPPER_BOUND], 1.5)
    points = df[df[c.SPEND_LEVEL].notna()].set_index([c.SPEND_LEVEL, c.CHANNEL])
    np.testing.assert_allclose(
        points.loc[
            (summary_text.OPTIMIZED_SPEND_LABEL, 'Search'), [c.SPEND, c.MEAN]
        ],
        [700_000, 1_050_000],
    )
    np.testing.assert_allclose(
        points.loc[
            (summary_text.NONOPTIMIZED_SPEND_LABEL, 'Search'),
            [c.SPEND, c.MEAN],
        ],
        [500_000, 750_000],
    )
    self.assertEqual(
        plot.spec.layer[0].encoding.to_dict()['y']['title'],
        summary_text.INC_REVENUE_LABEL,
    )
    self.assertEqual(plot.columns, 3)

  def test_plot_response_curves_keeps_curve_points_at_zero(self):
    optimization_results = _optimize_weekly_grids(_example_grids())

    chart_spec = optimization_results.plot_response_curves().to_dict()

    # Vega treats 0 as false, so filtering the lines on `spend_multiplier`
    # alone would drop the curves' points at a spend multiplier of 0.
    line_filters = []
    for layer in chart_spec['spec']['layer'][:2]:
      line_filters.extend(
          transform['filter']
          for transform in layer['transform']
          if 'filter' in transform
      )
    self.assertEqual(
        line_filters,
        [
            (
                'isValid(datum.spend_multiplier)'
                ' && datum.spend_multiplier <= datum.lower_bound'
            ),
            (
                'isValid(datum.spend_multiplier)'
                ' && datum.spend_multiplier >= datum.lower_bound'
            ),
        ],
    )

  def test_plot_response_curves_pins_spend_constraint_dashes(self):
    optimization_results = _optimize_weekly_grids(_example_grids())

    chart_spec = optimization_results.plot_response_curves().to_dict()

    # Solid within the spend constraints and dashed outside them.
    stroke_dash = chart_spec['spec']['layer'][1]['encoding']['strokeDash']
    self.assertEqual(
        stroke_dash['scale'],
        {
            'domain': ['Within spend constraint', 'Outside spend constraint'],
            'range': [[1, 0], list(c.STROKE_DASH)],
        },
    )

  def test_plot_response_curves_at_grid_max_keeps_both_dashes(self):
    # The upper spend constraints of 1 reach the grids' largest multiplier, 2,
    # so no point of the curves is outside them.
    optimization_results = _optimize_weekly_grids(
        _example_grids(), spend_constraint_upper=1.0
    )

    plot = optimization_results.plot_response_curves()

    curves = plot.data[plot.data[c.SPEND_MULTIPLIER].notna()]
    np.testing.assert_array_less(
        curves[c.SPEND_MULTIPLIER], curves[c.UPPER_BOUND] + 1e-9
    )
    # The legend still has both entries.
    stroke_dash = plot.to_dict()['spec']['layer'][1]['encoding']['strokeDash']
    self.assertEqual(
        stroke_dash['scale']['domain'],
        ['Within spend constraint', 'Outside spend constraint'],
    )

  def test_plot_response_curves_with_kpi(self):
    optimization_results = _optimize_weekly_grids({
        name: dataclasses.replace(grid, use_kpi=True)
        for name, grid in _example_grids().items()
    })

    plot = optimization_results.plot_response_curves()

    self.assertEqual(
        plot.spec.layer[0].encoding.to_dict()['y']['title'],
        summary_text.INC_KPI_LABEL,
    )

  def test_plot_response_curves_scales_spend_constraints(self):
    # The non-optimized spend is 80% of the historical spend.
    optimization_results = _optimize_weekly_grids(
        _example_grids(),
        budget=1_200_000,
        spend_constraint_lower=[0.2, 0.4],
        spend_constraint_upper=[0.3, 0.5],
    )

    df = optimization_results.plot_response_curves().data

    bounds = df.groupby(c.CHANNEL)[[c.LOWER_BOUND, c.UPPER_BOUND]].first()
    np.testing.assert_allclose(
        bounds.loc[['YouTube', 'Search']],
        [[0.8 * 0.8, 0.8 * 1.3], [0.8 * 0.6, 0.8 * 1.5]],
    )

  def test_plot_response_curves_of_rf_channel_beyond_grid(self):
    # YouTube's spend can triple, beyond the grids' multipliers, because its
    # incremental outcome, 350,000 at historical spend, is linear in spend.
    weekly_grids = _rf_example_grids(
        youtube_outcomes={'France': (150_000.0,), 'Germany': (200_000.0,)},
        frequencies=(np.nan,),
        use_optimal_frequency=False,
    )
    optimization_results = _optimize_weekly_grids(
        weekly_grids, spend_constraint_upper=[0.5, 2.0]
    )

    df = optimization_results.plot_response_curves().data

    curves = df[df[c.SPEND_MULTIPLIER].notna()]
    youtube = curves[curves[c.CHANNEL] == 'YouTube']
    # From 0 to the upper spend constraint of 3 plus a padding of 0.5.
    multipliers = np.arange(0, 3.5, 0.01)
    np.testing.assert_allclose(youtube[c.SPEND_MULTIPLIER], multipliers)
    np.testing.assert_allclose(youtube[c.SPEND], 500_000 * multipliers)
    np.testing.assert_allclose(youtube[c.MEAN], 350_000 * multipliers)
    search = curves[curves[c.CHANNEL] == 'Search']
    np.testing.assert_allclose(
        search[c.SPEND_MULTIPLIER], np.round(np.arange(201) * 0.01, 2)
    )
    np.testing.assert_allclose(
        search[c.MEAN], _search(search[c.SPEND_MULTIPLIER].to_numpy())
    )

  def test_plot_response_curves_of_rf_channels_only(self):
    weekly_grids = {
        'France': _weekly_grid(rf_channels=('YouTube', 'Display'), seed=0),
        'Germany': _weekly_grid(rf_channels=('YouTube', 'Display'), seed=1),
    }
    parent_grid = multi_model_optimizer.combine_weekly_grids(weekly_grids)
    rf_outcome = _rf_outcome(parent_grid).sum(c.TIME).isel({c.FREQUENCY: 0})
    spend = parent_grid.nonoptimized_spend.sum(c.TIME)

    optimization_results = _optimize_weekly_grids(weekly_grids)

    df = optimization_results.plot_response_curves().data
    curves = df[df[c.SPEND_MULTIPLIER].notna()]
    # From 0 to 2, beyond the upper spend constraint of 1.3 plus a padding of
    # 0.5.
    multipliers = np.arange(0, 2, 0.01)
    for channel in ('YouTube', 'Display'):
      curve = curves[curves[c.CHANNEL] == channel]
      np.testing.assert_allclose(curve[c.SPEND_MULTIPLIER], multipliers)
      np.testing.assert_allclose(
          curve[c.SPEND], float(spend.sel({c.CHANNEL: channel})) * multipliers
      )
      np.testing.assert_allclose(
          curve[c.MEAN],
          float(rf_outcome.sel({c.CHANNEL: channel})) * multipliers,
      )

  def test_plot_response_curves_of_fine_grid(self):
    multipliers = np.round(np.arange(2001) * 0.001, 3)
    grid = _piecewise_linear_grid(
        outcomes={'YouTube': _youtube, 'Search': _search},
        spend={'YouTube': 1_000_000.0, 'Search': 500_000.0},
    )
    fine_grid = dataclasses.replace(
        grid,
        incremental_outcome=xr.DataArray(
            np.stack([_youtube(multipliers), _search(multipliers)])[
                :, :, np.newaxis
            ],
            coords={
                c.CHANNEL: ['YouTube', 'Search'],
                c.SPEND_MULTIPLIER: multipliers,
                c.TIME: [_WEEKS[0]],
            },
            dims=[c.CHANNEL, c.SPEND_MULTIPLIER, c.TIME],
        ),
        multiplier_step=0.001,
    )

    optimization_results = _optimize_weekly_grids({'France': fine_grid})

    df = optimization_results.plot_response_curves().data
    youtube = df[df[c.SPEND_MULTIPLIER].notna() & (df[c.CHANNEL] == 'YouTube')]
    # Every tenth multiplier of the grid.
    expected_multipliers = np.round(np.arange(201) * 0.01, 2)
    np.testing.assert_allclose(
        youtube[c.SPEND_MULTIPLIER], expected_multipliers
    )
    np.testing.assert_allclose(youtube[c.MEAN], _youtube(expected_multipliers))


class CurveMultipliersTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('step_of_curves', np.round(np.arange(121) * 0.01 + 0.49, 2)),
      ('coarser_step', np.array([0.5, 1.0, 1.5])),
      ('one_multiplier', np.array([1.0])),
  )
  def test_curve_multipliers_keeps_grid(self, multipliers: np.ndarray):
    np.testing.assert_array_equal(
        multi_model_optimizer._curve_multipliers(multipliers),  # pylint: disable=protected-access
        multipliers,
    )

  def test_curve_multipliers_of_fine_grid(self):
    # The range of 2.53 isn't a multiple of the step of 0.01.
    multipliers = np.linspace(0.07, 2.6, 25_301)

    curve_multipliers = multi_model_optimizer._curve_multipliers(multipliers)  # pylint: disable=protected-access

    self.assertLen(curve_multipliers, 254)
    self.assertEqual(curve_multipliers[0], 0.07)
    self.assertEqual(curve_multipliers[-1], 2.6)
    self.assertTrue(np.all(np.isin(curve_multipliers, multipliers)))
    np.testing.assert_array_less(np.diff(curve_multipliers), 0.0101)


if __name__ == '__main__':
  absltest.main()
