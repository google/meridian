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

from collections.abc import Mapping
import dataclasses
import os
from typing import Any
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import arviz as az
from meridian import constants as c
from meridian.analysis import analyzer
from meridian.analysis import multi_model_optimizer
from meridian.analysis import weekly_optimization_grid
from meridian.analysis.review import checks
from meridian.analysis.review import configs
from meridian.analysis.review import results
from meridian.data import input_data as input_data_module
from meridian.data import test_utils as data_test_utils
from meridian.model import context
from meridian.model import spec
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
    return super().incremental_outcome(*args, **kwargs)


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
        model_spec=spec._ModelSpecWithChangepoints(  # pylint: disable=protected-access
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

  def test_init_without_currency_code_warns(self):
    with self.assertWarnsRegex(
        UserWarning,
        r"Models \['Germany'\] don't set `InputData.currency_code`",
    ):
      multi_model_optimizer.MultiModelBudgetOptimizer({
          'France': _analyzer(_input_data(geo_prefix='fr_')),
          'Germany': _analyzer(
              _input_data(geo_prefix='de_', currency_code=None)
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
    grid = _weekly_grid(media_channels=('tv',))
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
        ValueError,
        "The spend multipliers of the weekly grids don't overlap: those of"
        " model 'Germany' start at 1.5, but those of model 'France' end at 1",
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(
              media_channels=('tv',), multipliers=(0.5, 1.0)
          ),
          'Germany': _weekly_grid(
              media_channels=('tv',), multipliers=(1.5, 2.0)
          ),
      })

  def test_combine_with_different_multipliers_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        "The spend multipliers of model 'Germany' aren't the same as those of"
        " model 'France' from 0.6 to 1.5",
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
    with self.assertRaisesRegex(
        ValueError,
        "The spend multipliers of model 'Germany' aren't the same as those of"
        " model 'France' from 0.5 to 1.5",
    ):
      multi_model_optimizer.combine_weekly_grids({
          'France': _weekly_grid(
              media_channels=('tv',), multipliers=(0.5, 1.0, 1.5)
          ),
          'Germany': _weekly_grid(
              media_channels=('tv',), multipliers=(0.5, 0.75, 1.0, 1.25, 1.5)
          ),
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


if __name__ == '__main__':
  absltest.main()
