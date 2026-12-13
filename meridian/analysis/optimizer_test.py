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

"""Optimization tests using mocked data.

The unit tests generally follow this procedure:
1) Load InferenceData MCMC results from disk.
2) Run an optimization scenario based on the InferenceData.
3) Compare optimization results against the values in the constants below. These
  values are obtained from a previous optimization run that is assumed to be
  correct.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import math
import os
import re
import tempfile
from typing import Any
import warnings
from xml.etree import ElementTree as ET

from absl.testing import absltest
from absl.testing import parameterized
import altair as alt
import arviz as az
from meridian import backend
from meridian import constants as c
from meridian.analysis import analyzer
from meridian.analysis import changepoint_effects
from meridian.analysis import optimizer

from meridian.analysis import summary_text
from meridian.analysis import tensors
from meridian.analysis import test_utils as analysis_test_utils
from meridian.backend import test_utils as backend_test_utils
from meridian.common import errors
from meridian.data import input_data
from meridian.data import test_utils as data_test_utils
from meridian.data import time_coordinates as tc
from meridian.model import context
from meridian.model import model
from meridian.model import prior_distribution
from meridian.model import spec
from meridian.templates import formatter
import numpy as np
import pandas as pd
import xarray as xr

mock = absltest.mock


# Path to the stored inference data generated with
# .../google_internal/generate_test_data.ipynb
_TEST_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), 'model', 'test_data'
)
# Constants below are used for mocking, the values are based on the test data.

# For mocking computed aggregated impressions (per channel).
_AGGREGATED_IMPRESSIONS = np.array([1000, 2000, 3000, 2500, 1500])

# Expected incremental outcome under the actual historical budget scenario,
# where the model contains both R&F and non-R&F channels. The name
# "nonoptimized" refers to an attribute name of the Optimizer class.
_NONOPTIMIZED_INCREMENTAL_OUTCOME = np.array(
    [335.65, 531.11, 791.67, 580.1, 242.4]
)
_NONOPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI = np.array([
    [335.65, 335.65, 335.65, 335.65],
    [531.11, 531.11, 531.11, 531.11],
    [791.67, 791.67, 791.67, 791.67],
    [580.1, 580.1, 580.1, 580.1],
    [242.4, 242.4, 242.4, 242.4],
])
_NONOPTIMIZED_EFFECTIVENESS_WITH_CI = np.array([
    [0.33565, 0.33565, 0.33565, 0.33565],
    [0.26555499, 0.26555499, 0.26555499, 0.26555499],
    [0.26389, 0.26389, 0.26389, 0.26389],
    [0.23203999, 0.23203999, 0.23203999, 0.23203999],
    [0.16159999, 0.16159999, 0.16159999, 0.16159999],
])
# Actual historical spend. The name "nonoptimized" refers to an attribute name
# of the Optimizer class.
_NONOPTIMIZED_SPEND = np.array([312.0, 292.0, 271.0, 289.0, 307.0])
# Correct incremental outcome for a fixed budget scenario, where the model
# contains both R&F and non-R&F channels.
_OPTIMIZED_INCREMENTAL_OUTCOME = np.array([528.7, 648.4, 427.4, 1178.6, 889.0])
_OPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI = np.array([
    [528.7, 528.7, 528.7, 528.7],
    [648.4, 648.4, 648.4, 648.4],
    [427.4, 427.4, 427.4, 427.4],
    [1178.6, 1178.6, 1178.6, 1178.6],
    [889.0, 889.0, 889.0, 889.0],
])
_OPTIMIZED_EFFECTIVENESS_WITH_CI = np.array([
    [0.52869999, 0.52869999, 0.52869999, 0.52869999],
    [0.3242, 0.3242, 0.3242, 0.3242],
    [0.14246666, 0.14246666, 0.14246666, 0.14246666],
    [0.47143999, 0.47143999, 0.47143999, 0.47143999],
    [0.59266669, 0.59266669, 0.59266669, 0.59266669],
])
# Correct optimal spend allocation for fixed budget scenario, where the model
# contains both R&F and non-R&F channels.
_OPTIMIZED_SPEND = np.array([246.0, 232.0, 218.0, 376.0, 399.0])
# Correct optimal spend allocation for fixed budget scenario, where the model
# contains only non-R&F channels.
_OPTIMIZED_MEDIA_ONLY_SPEND = np.array([306.0, 292.0, 277.0])
# Correct optimal spend allocation for fixed budget scenario, where the model
# contains only R&F channels.
_OPTIMIZED_RF_ONLY_SPEND = np.array([376.0, 220.0])
# Correct optimal spend allocation for a flexible budget optimization scenario
# using a target mROI value.
_TARGET_MROI_SPEND = np.array([0.0, 0.0, 0.0, 578.0, 614.0])
# Correct optimal spend allocation for a flexible budget optimization scenario
# using a target ROI value.
_TARGET_ROI_SPEND = np.array([624.0, 584.0, 542.0, 578.0, 614.0])

_N_GEOS = 5
_N_TIMES = 52
_N_MEDIA_TIMES = 55
_N_MEDIA_CHANNELS = 3
_N_RF_CHANNELS = 2
_N_ORGANIC_MEDIA_CHANNELS = 4
_N_ORGANIC_RF_CHANNELS = 1
_N_NON_MEDIA_CHANNELS = 4
_N_CONTROLS = 2
_N_CHAINS = 1
_N_DRAWS = 1


def _create_budget_data(
    spend: np.ndarray,
    inc_outcome: np.ndarray,
    effectiveness: np.ndarray,
    *,
    explicit_roi: np.ndarray | None = None,
    explicit_mroi: np.ndarray | None = None,
    explicit_cpik: np.ndarray | None = None,
    channels: np.ndarray | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> xr.Dataset:
  channels = (
      [f'channel {i}' for i in range(len(spend))]  # pyrefly: ignore[bad-assignment]
      if channels is None
      else channels
  )
  data_vars = {
      c.SPEND: ([c.CHANNEL], spend),
      c.PCT_OF_SPEND: ([c.CHANNEL], spend / np.sum(spend)),
      c.INCREMENTAL_OUTCOME: ([c.CHANNEL, c.METRIC], inc_outcome),
      c.EFFECTIVENESS: ([c.CHANNEL, c.METRIC], effectiveness),
  }
  if explicit_roi is not None:
    data_vars[c.ROI] = (
        [c.CHANNEL, c.METRIC],
        np.array(explicit_roi, dtype=np.float64),
    )
  else:
    data_vars[c.ROI] = (
        [c.CHANNEL, c.METRIC],
        backend.transpose(
            backend.divide(backend.transpose(inc_outcome), spend)
        ),
    )
  if explicit_mroi is not None:
    data_vars[c.MROI] = (
        [c.CHANNEL, c.METRIC],
        np.array(explicit_mroi, dtype=np.float64),
    )
  else:
    data_vars[c.MROI] = (
        [c.CHANNEL, c.METRIC],
        backend.transpose(
            backend.divide(backend.transpose(inc_outcome), spend * 0.01)
        ),
    )

  if explicit_cpik is not None:
    data_vars[c.CPIK] = (
        [c.CHANNEL, c.METRIC],
        np.array(explicit_cpik, dtype=np.float64),
    )
  else:
    data_vars[c.CPIK] = (
        [c.CHANNEL, c.METRIC],
        backend.transpose(
            backend.divide(spend, backend.transpose(inc_outcome))
        ),
    )

  attributes = {
      c.START_DATE: '2021-01-25',
      c.END_DATE: '2022-01-17',
      c.BUDGET: np.sum(spend),
      c.PROFIT: np.sum(inc_outcome[:, 0]) - np.sum(spend),
      c.TOTAL_INCREMENTAL_OUTCOME: np.sum(inc_outcome[:, 0]),
      c.TOTAL_CPIK: np.sum(spend) / np.sum(inc_outcome[:, 0]),
      c.TOTAL_ROI: np.sum(inc_outcome[:, 0]) / np.sum(spend),
      c.CONFIDENCE_LEVEL: c.DEFAULT_CONFIDENCE_LEVEL,
      c.USE_HISTORICAL_BUDGET: True,
  }

  return xr.Dataset(
      data_vars=data_vars,
      coords={
          c.CHANNEL: channels,
          c.METRIC: [c.MEAN, c.MEDIAN, c.CI_LO, c.CI_HI],
      },
      attrs=attributes | (attrs or {}),  # pyrefly: ignore[unsupported-operation]
  )


def _verify_actual_vs_expected_budget_data(
    actual_data: xr.Dataset,
    expected_data: xr.Dataset,
    *,
    atol: float = 0.1,
    rtol: float = 0.01,
) -> None:
  xr.testing.assert_allclose(actual_data, expected_data, atol=atol, rtol=rtol)
  np.testing.assert_allclose(
      actual_data.budget, expected_data.budget, atol=atol, rtol=rtol
  )
  np.testing.assert_allclose(
      actual_data.profit, expected_data.profit, atol=atol, rtol=rtol
  )
  np.testing.assert_allclose(
      actual_data.total_incremental_outcome,
      expected_data.total_incremental_outcome,
      atol=atol,
      rtol=rtol,
  )
  np.testing.assert_allclose(
      actual_data.total_roi, expected_data.total_roi, atol=atol, rtol=rtol
  )
  if c.FIXED_BUDGET in expected_data.attrs:
    np.testing.assert_equal(
        actual_data.fixed_budget, expected_data.fixed_budget
    )
  if c.TARGET_ROI in expected_data.attrs:
    np.testing.assert_equal(actual_data.target_roi, expected_data.target_roi)
  if c.TARGET_MROI in expected_data.attrs:
    np.testing.assert_equal(actual_data.target_mroi, expected_data.target_mroi)
  if c.START_DATE in expected_data.attrs:
    np.testing.assert_equal(actual_data.start_date, expected_data.start_date)
  if c.END_DATE in expected_data.attrs:
    np.testing.assert_equal(actual_data.end_date, expected_data.end_date)


def _get_sample_non_optimized_data(is_revenue_kpi: bool = True) -> xr.Dataset:
  """Creates sample non-optimized budget data on demand."""
  if is_revenue_kpi:
    inc_outcome = np.array(
        [[280, 280, 280, 280], [150, 150, 150, 150], [330, 330, 330, 330]]
    )
  else:
    inc_outcome = np.array(
        [[280, 280, 279, 281], [150, 150, 149, 151], [330, 330, 329, 331]]
    )

  return _create_budget_data(
      spend=np.array([200, 100, 300]),
      inc_outcome=inc_outcome,
      effectiveness=np.array([
          [0.1, 0.2, 0.3, 0.4],
          [0.1, 0.2, 0.3, 0.4],
          [0.1, 0.2, 0.3, 0.4],
      ]),
      attrs={c.IS_REVENUE_KPI: is_revenue_kpi},
  )


def _get_sample_optimized_data(is_revenue_kpi: bool = True) -> xr.Dataset:
  """Creates sample optimized budget data on demand."""
  return _create_budget_data(
      spend=np.array([220, 140, 240]),
      inc_outcome=np.array(
          [[350, 350, 349, 351], [210, 210, 209, 211], [270, 270, 269, 271]]
      ),
      effectiveness=np.array([
          [0.1, 0.2, 0.3, 0.4],
          [0.1, 0.2, 0.3, 0.4],
          [0.1, 0.2, 0.3, 0.4],
      ]),
      attrs={
          c.FIXED_BUDGET: True,
          c.IS_REVENUE_KPI: is_revenue_kpi,
      },
  )


# Index of the paid channel whose incremental outcome `_BoostedAnalyzer`
# multiplies by `_BOOST`. This must be a channel whose optimal spend in the
# sample data is strictly inside its spend constraints, so that boosting its
# outcome visibly changes the optimal allocation. With the sample data, the
# first channel is already allocated its maximum spend without a boost.
_BOOSTED_CHANNEL = 1
_BOOST = 3.0


class _BoostedAnalyzer(analyzer.Analyzer):
  """Multiplies the incremental outcome of one paid channel by `_BOOST`.

  Stands in for an `Analyzer` subclass that changes how incremental outcome is
  computed, such as one that adds indirect effects through a mediator.
  """

  def incremental_outcome(self, *args, **kwargs) -> backend.Tensor:
    outcome = np.array(super().incremental_outcome(*args, **kwargs))
    outcome[..., _BOOSTED_CHANNEL] *= _BOOST
    return backend.to_tensor(outcome, dtype=backend.float_dtype)


class _BoostedAnalyzerSubclass(_BoostedAnalyzer):
  """Inherits the incremental outcome override of `_BoostedAnalyzer`."""


class _AnalyzerWithUnrelatedOverride(analyzer.Analyzer):
  """Doubles the expected outcome, which incremental outcome doesn't use."""

  def expected_outcome(self, *args, **kwargs) -> backend.Tensor:
    return 2 * super().expected_outcome(*args, **kwargs)


def _create_coarse_optimization_grid(
    analyzer_instance: analyzer.Analyzer,
) -> optimizer.OptimizationGrid:
  """Creates an optimization grid with few spend levels for an analyzer.

  `_BoostedAnalyzer` makes `create_optimization_grid` call
  `incremental_outcome` for each spend level, so a coarse `gtol` keeps the
  tests fast.

  Args:
    analyzer_instance: The analyzer to optimize with.

  Returns:
    The optimization grid with historical frequency for reach and frequency
    channels.
  """
  return optimizer.BudgetOptimizer(
      analyzer=analyzer_instance
  ).create_optimization_grid(gtol=0.01, use_optimal_frequency=False)


class OptimizerAlgorithmTest(parameterized.TestCase):
  # TODO: Update the sample datasets to span over 1 year.
  def setUp(self):
    super(OptimizerAlgorithmTest, self).setUp()

    self.input_data_media_and_rf = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            n_controls=_N_CONTROLS,
            seed=0,
        )
    )
    self.input_data_media_only = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_controls=_N_CONTROLS,
            seed=0,
        )
    )
    self.input_data_rf_only = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_rf_channels=_N_RF_CHANNELS,
            n_controls=_N_CONTROLS,
            seed=0,
        )
    )
    self.input_data_all_channels = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
            n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
            n_non_media_channels=_N_NON_MEDIA_CHANNELS,
            n_controls=_N_CONTROLS,
            seed=0,
        )
    )

    self.inference_data_media_and_rf = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_media_and_rf.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_media_and_rf.nc')
        ),
    )
    self.inference_data_media_only = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_media_only.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_media_only.nc')
        ),
    )
    self.inference_data_rf_only = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_rf_only.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_rf_only.nc')
        ),
    )
    self.inference_data_all_channels = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_non_paid.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_non_paid.nc')
        ),
    )

    self.meridian_media_and_rf = model.Meridian(
        input_data=self.input_data_media_and_rf
    )
    self.meridian_media_and_rf_no_lag = model.Meridian(
        input_data=self.input_data_media_and_rf,
        model_spec=spec.ModelSpec(max_lag=0),
    )
    self.meridian_media_only = model.Meridian(
        input_data=self.input_data_media_only
    )
    self.meridian_rf_only = model.Meridian(input_data=self.input_data_rf_only)
    self.meridian_all_channels = model.Meridian(
        input_data=self.input_data_all_channels
    )

    self.budget_optimizer_media_and_rf = optimizer.BudgetOptimizer(
        self.meridian_media_and_rf
    )
    self.budget_optimizer_media_and_rf_no_lag = optimizer.BudgetOptimizer(
        self.meridian_media_and_rf_no_lag
    )
    self.budget_optimizer_media_only = optimizer.BudgetOptimizer(
        self.meridian_media_only
    )
    self.budget_optimizer_rf_only = optimizer.BudgetOptimizer(
        self.meridian_rf_only
    )
    self.budget_optimizer_all_channels = optimizer.BudgetOptimizer(
        self.meridian_all_channels
    )

    # TODO: Remove the mock once `meridian` attribute is removed
    # from `BudgetOptimizer` and `Analyzer`.
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            'inference_data',
            new=property(lambda unused_self: self.inference_data_media_and_rf),
        )
    )
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'inference_data',
            new=property(lambda unused_self: self.inference_data_media_and_rf),
        )
    )
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'summary_metrics',
            return_value=analysis_test_utils.generate_paid_summary_metrics(),
            autospec=True,
        )
    )

  def test_invalid_fixed_budget_scenario(self):
    with self.assertRaises(ValueError):
      optimizer.FixedBudgetScenario(total_budget=-1000000)

  @parameterized.named_parameters(
      dict(
          testcase_name='negative_target_value',
          target_metric=c.ROI,
          target_value=-1.0,
      ),
      dict(
          testcase_name='invalid_target_metric',
          target_metric='invalid',
          target_value=1.0,
      ),
  )
  def test_invalid_flexible_budget_scenario(self, target_metric, target_value):
    with self.assertRaises(ValueError):
      optimizer.FlexibleBudgetScenario(
          target_metric=target_metric,
          target_value=target_value,
      )

  @parameterized.parameters([True, False])
  def test_not_fitted_meridian_model_raises_exception(
      self, use_posterior: bool
  ):
    not_fitted_mmm = mock.create_autospec(model.Meridian, instance=True)
    not_fitted_mmm.inference_data = az.InferenceData()
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'inference_data',
            new=property(lambda unused_self: az.InferenceData()),
        )
    )
    budget_optimizer = optimizer.BudgetOptimizer(not_fitted_mmm)
    with self.assertRaisesRegex(
        errors.NotFittedModelError,
        'Running budget optimization scenarios requires fitting the model.',
    ):
      budget_optimizer.create_optimization_grid(
          use_posterior=use_posterior,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='posterior_only',
          use_posterior=True,
          file_name='sample_posterior_media_and_rf.nc',
      ),
      dict(
          testcase_name='prior_only',
          use_posterior=False,
          file_name='sample_prior_media_and_rf.nc',
      ),
  )
  def test_optimal_frequency_requires_only_selected_distribution(
      self, use_posterior: bool, file_name: str
  ):
    dataset = xr.open_dataset(os.path.join(_TEST_DATA_DIR, file_name))
    inference_data = (
        az.InferenceData(posterior=dataset)
        if use_posterior
        else az.InferenceData(prior=dataset)
    )
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            'inference_data',
            new=property(lambda unused_self: inference_data),
        )
    )
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'inference_data',
            new=property(lambda unused_self: inference_data),
        )
    )
    # `summary_metrics` is already mocked in `setUp`; replace it with a fresh
    # mock to inspect how it's called.
    mock_summary_metrics = self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'summary_metrics',
            return_value=analysis_test_utils.generate_paid_summary_metrics(),
        )
    )

    optimization_grid = (
        self.budget_optimizer_media_and_rf.create_optimization_grid(
            use_posterior=use_posterior,
            use_optimal_frequency=True,
        )
    )

    # `summary_metrics` must only compute the selected distribution, so that
    # the other distribution doesn't need to be sampled.
    self.assertNotEmpty(mock_summary_metrics.call_args_list)
    for call in mock_summary_metrics.call_args_list:
      self.assertIs(call.kwargs['include_prior'], not use_posterior)
      self.assertIs(call.kwargs['include_posterior'], use_posterior)
    self.assertIsNotNone(optimization_grid.optimal_frequency)
    self.assertLen(optimization_grid.optimal_frequency, _N_RF_CHANNELS)

  def test_create_optimization_grid_empty_selected_geos_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        '`selected_geos` must not be empty.',
    ):
      self.budget_optimizer_media_and_rf.create_optimization_grid(
          selected_geos=[],
      )

  def test_fixed_budget_target_roi_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        '`target_roi` is only used for flexible budget scenarios.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=True, target_roi=1.2
      )

  def test_fixed_budget_target_mroi_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        '`target_mroi` is only used for flexible budget scenarios.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=True, target_mroi=1.2
      )

  def test_fixed_budget_negative_budget_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        '`budget` must be greater than zero.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=True, budget=-100
      )

  def test_flexible_budget_with_budget_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        '`budget` is only used for fixed budget scenarios.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=False, budget=10000
      )

  def test_flexible_budget_without_targets_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        'Must specify either `target_roi` or `target_mroi`',
    ):
      self.budget_optimizer_media_and_rf.optimize(fixed_budget=False)

  def test_flexible_budget_with_multiple_targets_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        'Must specify only one of `target_roi` or `target_mroi`',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=False,
          target_roi=1.2,
          target_mroi=1.2,
      )

  def test_pct_of_spend_incorrect_length_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        'Percent of spend must be specified for all channels.',
    ):
      self.budget_optimizer_media_and_rf.optimize(pct_of_spend=[0.3, 0.7])

  def test_pct_of_spend_incorrect_sum_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        'Percent of spend must sum to one.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          pct_of_spend=[0.1, 0.1, 0.1, 0.1, 0.1]
      )

  @parameterized.named_parameters(
      ('incorrect_lower', [0.3, 0.3], 0.3),
      ('incorrect_upper', 0.3, [0.3, 0.3]),
  )
  def test_spend_constraint_incorrect_length_raises_exception(
      self, lower_constraint, upper_constraint
  ):
    with self.assertRaisesRegex(
        ValueError,
        'Spend constraints must be either a single constraint or be specified'
        ' for all channels.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          spend_constraint_lower=lower_constraint,
          spend_constraint_upper=upper_constraint,
      )

  @parameterized.named_parameters(
      ('negative_constraint', -0.3), ('greater_than_1_lower_constraint', 1.2)
  )
  def test_lower_spend_constraint_out_of_bounds_raises_exception(
      self, lower_constraint
  ):
    with self.assertRaisesRegex(
        ValueError,
        'The lower spend constraint must be between 0 and 1 inclusive.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          spend_constraint_lower=lower_constraint
      )

  def test_negative_upper_spend_constraint_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        'The upper spend constraint must be positive.',
    ):
      self.budget_optimizer_media_and_rf.optimize(spend_constraint_upper=-0.3)

  def test_modified_times_new_data_no_time_throws_exception(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        '`time` must be provided in `new_data` if any time dimension in'
        ' `new_data` is modified.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          new_data=tensors.DataTensors(
              media=self.meridian_media_and_rf.media_tensors.media[  # pyrefly: ignore[unsupported-operation]
                  ..., -10:, :
              ],
              reach=self.meridian_media_and_rf.rf_tensors.reach[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
              frequency=self.meridian_media_and_rf.rf_tensors.frequency[  # pyrefly: ignore[unsupported-operation]
                  ..., -10:, :
              ],
              media_spend=self.meridian_media_and_rf.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
                  ..., -10:, :
              ],
              rf_spend=self.meridian_media_and_rf.rf_tensors.rf_spend[  # pyrefly: ignore[unsupported-operation]
                  ..., -10:, :
              ],
              revenue_per_kpi=self.meridian_media_and_rf.revenue_per_kpi[  # pyrefly: ignore[unsupported-operation]
                  ..., -10:
              ],
          )
      )

  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_default_selected_times_all_times(
      self,
      mock_incremental_outcome,
  ):
    mock_incremental_outcome.return_value = backend.ones((
        _N_CHAINS,
        _N_DRAWS,
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    ))

    optimization_results = self.budget_optimizer_media_and_rf.optimize()

    expected_times = self.input_data_media_and_rf.time.values.tolist()
    self.assertEqual(
        optimization_results.optimized_data.start_date,
        expected_times[0],
    )
    self.assertEqual(
        optimization_results.optimized_data.end_date,
        expected_times[-1],
    )
    _, mock_kwargs = mock_incremental_outcome.call_args
    self.assertIsNone(mock_kwargs['selected_times'])

  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_selected_times_all_times(self, mock_incremental_outcome):
    mock_incremental_outcome.return_value = backend.ones((
        _N_CHAINS,
        _N_DRAWS,
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    ))

    expected_times = self.input_data_media_and_rf.time.values.tolist()
    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        start_date=None,
        end_date=None,
    )

    self.assertEqual(
        optimization_results.optimized_data.start_date,
        expected_times[0],
    )
    self.assertEqual(
        optimization_results.optimized_data.end_date,
        expected_times[-1],
    )
    _, mock_kwargs = mock_incremental_outcome.call_args
    self.assertIsNone(mock_kwargs['selected_times'])

  @parameterized.named_parameters(
      {
          'testcase_name': 'selected_times_range',
          'selected_times_arg': ['2021-05-17', '2021-06-14'],
          'expected_times': [
              '2021-05-17',
              '2021-05-24',
              '2021-05-31',
              '2021-06-07',
              '2021-06-14',
          ],
      },
      {
          'testcase_name': 'end_none',
          'selected_times_arg': ['2021-02-08', None],
          'expected_times': (
              pd.date_range(start='2021-2-8', end='2022-01-17', freq='7D')
              .strftime('%Y-%m-%d')
              .tolist()
          ),
      },
      {
          'testcase_name': 'start_none',
          'selected_times_arg': [None, '2021-11-15'],
          'expected_times': (
              pd.date_range(start='2021-01-25', end='2021-11-15', freq='7D')
              .strftime('%Y-%m-%d')
              .tolist()
          ),
      },
      {
          'testcase_name': 'none_tuple',
          'selected_times_arg': [None, None],
          'expected_times': None,
      },
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_selected_times_used_correctly(
      self, mock_incremental_outcome, selected_times_arg, expected_times
  ):
    mock_incremental_outcome.return_value = backend.ones((
        _N_CHAINS,
        _N_DRAWS,
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    ))
    start_time = selected_times_arg[0]
    end_time = selected_times_arg[1]

    self.budget_optimizer_media_and_rf.optimize(
        start_date=start_time,
        end_date=end_time,
    )

    _, mock_kwargs = mock_incremental_outcome.call_args
    self.assertEqual(mock_kwargs['selected_times'], expected_times)

  @parameterized.named_parameters(
      {
          'testcase_name': 'selected_times_range',
          'start_date': '2025-04-07',
          'end_date': '2025-04-21',
          'expected_times': ['2025-04-07', '2025-04-14', '2025-04-21'],
          'expected_dates': ['2025-04-07', '2025-04-21'],
      },
      {
          'testcase_name': 'end_none',
          'start_date': '2025-04-14',
          'end_date': None,
          'expected_times': ['2025-04-14', '2025-04-21', '2025-04-28'],
          'expected_dates': ['2025-04-14', '2025-04-28'],
      },
      {
          'testcase_name': 'start_none',
          'start_date': None,
          'end_date': '2025-04-14',
          'expected_times': ['2025-03-31', '2025-04-07', '2025-04-14'],
          'expected_dates': ['2025-03-31', '2025-04-14'],
      },
      {
          'testcase_name': 'none_tuple',
          'start_date': None,
          'end_date': None,
          'expected_times': None,
          'expected_dates': ['2025-03-31', '2025-04-28'],
      },
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_selected_times_new_data_used_correctly(
      self,
      mock_inc_outcome,
      start_date,
      end_date,
      expected_times,
      expected_dates,
  ):
    mock_inc_outcome.return_value = backend.ones((
        _N_CHAINS,
        _N_DRAWS,
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    ))
    new_times = [
        '2025-03-31',
        '2025-04-07',
        '2025-04-14',
        '2025-04-21',
        '2025-04-28',
    ]

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        start_date=start_date,
        end_date=end_date,
        new_data=tensors.DataTensors(
            media=self.meridian_media_and_rf.media_tensors.media[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            reach=self.meridian_media_and_rf.rf_tensors.reach[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian_media_and_rf.rf_tensors.frequency[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            media_spend=self.meridian_media_and_rf.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            rf_spend=self.meridian_media_and_rf.rf_tensors.rf_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            revenue_per_kpi=self.meridian_media_and_rf.revenue_per_kpi[  # pyrefly: ignore[unsupported-operation]
                ..., -5:
            ],
            time=new_times,
        ),
    )

    _, mock_kwargs = mock_inc_outcome.call_args
    self.assertEqual(mock_kwargs['selected_times'], expected_times)
    self.assertEqual(
        optimization_results.optimized_data.start_date, expected_dates[0]
    )
    self.assertEqual(
        optimization_results.optimized_data.end_date, expected_dates[1]
    )

  def test_default_hist_spend_with_time_geo_dims(self):
    expected_spend = np.round(
        np.sum(self.meridian_media_and_rf.total_spend, axis=(0, 1))
    )

    optimization_results = self.budget_optimizer_media_and_rf.optimize()

    self.assertEqual(self.meridian_media_and_rf.total_spend.ndim, 3)
    np.testing.assert_array_equal(
        optimization_results.nonoptimized_data.spend,
        expected_spend,
    )
    self.assertEqual(
        optimization_results.nonoptimized_data.budget,
        np.sum(expected_spend),
    )

  def test_hist_spend_new_data(self):
    expected_spend = np.round(
        np.sum(self.meridian_media_and_rf.total_spend[..., -5:, :], axis=(0, 1))
    )

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        new_data=tensors.DataTensors(
            media=self.meridian_media_and_rf.media_tensors.media[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            reach=self.meridian_media_and_rf.rf_tensors.reach[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian_media_and_rf.rf_tensors.frequency[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            media_spend=self.meridian_media_and_rf.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            rf_spend=self.meridian_media_and_rf.rf_tensors.rf_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            revenue_per_kpi=self.meridian_media_and_rf.revenue_per_kpi[  # pyrefly: ignore[unsupported-operation]
                ..., -5:
            ],
            time=self.meridian_media_and_rf.input_data.time.values.tolist()[
                -5:
            ],
        )
    )

    self.assertEqual(self.meridian_media_and_rf.total_spend.ndim, 3)
    np.testing.assert_array_equal(
        optimization_results.nonoptimized_data.spend,
        expected_spend,
    )
    self.assertEqual(
        optimization_results.nonoptimized_data.budget,
        np.sum(expected_spend),
    )

  def test_spend_ratio(self):
    optimization_results = self.budget_optimizer_media_and_rf.optimize()
    np.testing.assert_allclose(
        optimization_results.spend_ratio,
        [1, 1, 1, 1, 1],
        atol=0.01,
    )

  def test_hist_spend_with_imputed_cpm(self):
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'incremental_outcome',
            autospec=True,
            spec_set=True,
            return_value=backend.to_tensor(
                [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
            ),
        )
    )

    media_spend_da = data_test_utils.random_media_spend_nd_da(
        n_geos=None,
        n_times=None,
        n_media_channels=_N_MEDIA_CHANNELS,
        seed=0,
    )
    media_spend_da.values = np.array([120.0, 150.0, 652.0])

    rf_spend_da = data_test_utils.random_rf_spend_nd_da(
        n_geos=None,
        n_times=None,
        n_rf_channels=_N_RF_CHANNELS,
        seed=0,
    )
    rf_spend_da.values = np.array([645.0, 654.0])

    self.input_data_media_and_rf.media_spend = media_spend_da
    self.input_data_media_and_rf.rf_spend = rf_spend_da

    # To make the above mock work as intended, we have to recreate the model and
    # optimizer objects, since the `total_spend` property in the shared SUT objs
    # had by now been locked in.
    meridian_media_and_rf = model.Meridian(
        input_data=self.input_data_media_and_rf
    )
    budget_optimizer_media_and_rf = optimizer.BudgetOptimizer(
        meridian_media_and_rf
    )
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter('always')
      optimization_results = budget_optimizer_media_and_rf.optimize(
          start_date='2021-01-25',
          end_date='2021-03-08',
      )
    warning_messages = [str(warning.message) for warning in caught_warnings]
    for spend_name in ('media_spend', 'rf_spend'):
      self.assertIn(
          f'`{spend_name}` does not have geo and time dimensions, so it is'
          ' allocated across all geos and times assuming a constant cost per'
          ' media unit, and then filtered by `selected_times` or'
          ' `aggregate_times=False`.',
          warning_messages,
      )
    expected_spend = [17.0, 18.0, 97.0, 80.0, 94.0]
    self.assertIsNotNone(meridian_media_and_rf.media_tensors.media_spend)
    assert meridian_media_and_rf.media_tensors.media_spend is not None
    self.assertEqual(meridian_media_and_rf.media_tensors.media_spend.ndim, 1)
    self.assertIsNotNone(meridian_media_and_rf.rf_tensors.rf_spend)
    assert meridian_media_and_rf.rf_tensors.rf_spend is not None
    self.assertEqual(meridian_media_and_rf.rf_tensors.rf_spend.ndim, 1)
    np.testing.assert_array_equal(
        optimization_results.nonoptimized_data.spend,
        expected_spend,
    )
    self.assertEqual(
        optimization_results.nonoptimized_data.budget,
        np.sum(expected_spend),
    )

  def test_spend_ratio_handles_zero_hist_spend(self):
    """Tests that spend_ratio is 0 when hist_spend is 0."""
    budget_optimizer = self.budget_optimizer_media_and_rf
    with mock.patch.object(
        budget_optimizer._analyzer,
        'get_aggregated_spend',
        return_value=xr.DataArray(np.array([0, 0, 0, 0, 0])),
        autospec=True,
    ):
      optimization_results = budget_optimizer.optimize(
          budget=1000, pct_of_spend=[0, 0.25, 0.25, 0.25, 0.25]
      )

      np.testing.assert_array_equal(
          optimization_results.spend_ratio,
          np.zeros_like(optimization_results.spend_ratio),
      )

  def test_incremental_outcome_tensors(self):
    spend = backend.to_tensor(
        [100, 200, 300, 400, 500], dtype=backend.float_dtype
    )
    hist_spend = backend.to_tensor(
        [350, 400, 200, 50, 500], dtype=backend.float_dtype
    )
    new_media, new_reach, new_frequency = (
        self.budget_optimizer_media_and_rf._get_incremental_outcome_tensors(
            hist_spend, spend  # pyrefly: ignore[bad-argument-type]
        )
    )
    expected_media = (
        self.meridian_media_and_rf.media_tensors.media
        * backend.divide_no_nan(
            spend[:_N_MEDIA_CHANNELS], hist_spend[:_N_MEDIA_CHANNELS]
        )
    )
    expected_reach = (
        self.meridian_media_and_rf.rf_tensors.reach
        * backend.divide_no_nan(
            spend[-_N_RF_CHANNELS:], hist_spend[-_N_RF_CHANNELS:]
        )
    )
    expected_frequency = self.meridian_media_and_rf.rf_tensors.frequency
    backend_test_utils.assert_allclose(new_media, expected_media)
    backend_test_utils.assert_allclose(new_reach, expected_reach)
    backend_test_utils.assert_allclose(new_frequency, expected_frequency)

  def test_incremental_outcome_tensors_with_optimal_frequency(self):
    spend = backend.to_tensor(
        [100, 200, 300, 400, 500], dtype=backend.float_dtype
    )
    hist_spend = backend.to_tensor(
        [350, 400, 200, 50, 500], dtype=backend.float_dtype
    )
    optimal_frequency = backend.to_tensor([2, 2], dtype=backend.float_dtype)
    new_media, new_reach, new_frequency = (
        self.budget_optimizer_media_and_rf._get_incremental_outcome_tensors(
            hist_spend=hist_spend,  # pyrefly: ignore[bad-argument-type]
            spend=spend,  # pyrefly: ignore[bad-argument-type]
            optimal_frequency=optimal_frequency,  # pyrefly: ignore[bad-argument-type]
        )
    )
    expected_media = (
        self.meridian_media_and_rf.media_tensors.media
        * backend.divide_no_nan(
            spend[:_N_MEDIA_CHANNELS], hist_spend[:_N_MEDIA_CHANNELS]
        )
    )
    rf_media = (
        self.meridian_media_and_rf.rf_tensors.reach  # pyrefly: ignore[unsupported-operation]
        * self.meridian_media_and_rf.rf_tensors.frequency
    )
    expected_reach = backend.divide_no_nan(
        rf_media
        * backend.divide_no_nan(
            spend[-_N_RF_CHANNELS:],
            hist_spend[-_N_RF_CHANNELS:],
        ),
        optimal_frequency,
    )
    expected_frequency = (
        backend.ones_like(self.meridian_media_and_rf.rf_tensors.frequency)  # pyrefly: ignore[bad-argument-type]
        * optimal_frequency
    )
    backend_test_utils.assert_allclose(new_media, expected_media)
    backend_test_utils.assert_allclose(new_reach, expected_reach)
    backend_test_utils.assert_allclose(new_frequency, expected_frequency)

  @mock.patch.object(optimizer.BudgetOptimizer, '_create_grids', autospec=True)
  @mock.patch.object(optimizer, 'get_round_factor', autospec=True)
  def test_optimization_grid(self, mock_get_round_factor, mock_create_grids):
    expected_spend_grid = np.array(
        [
            [500.0, 600.0, 700.0, 800.0, 900.0],
            [700.0, 800.0, 900.0, 1000.0, 1100.0],
            [900.0, 1000.0, 1100.0, 1200.0, np.nan],
            [1100.0, 1200.0, 1300.0, np.nan, np.nan],
            [1300.0, 1400.0, np.nan, np.nan, np.nan],
            [1500.0, np.nan, np.nan, np.nan, np.nan],
        ],
    )
    expected_incremental_outcome_grid = np.array(
        [
            [1.0, 1.0, 1.0, 0.66666667, 0.81818182],
            [1.0, 1.0, 1.0, 0.83333333, 1.0],
            [1.0, 1.0, 1.0, 1.0, np.nan],
            [1.0, 1.0, 1.0, np.nan, np.nan],
            [1.0, 1.0, 1.0, np.nan, np.nan],
            [1.0, 1.0, 1.0, np.nan, np.nan],
        ],
    )
    mock_create_grids.return_value = [
        expected_spend_grid,
        expected_incremental_outcome_grid,
    ]
    # This should correspond to a computed (spend) step size of 100.
    mock_get_round_factor.return_value = -int(math.log10(20)) - 1

    expected_data = xr.Dataset(
        data_vars={
            c.SPEND_GRID: (
                [c.GRID_SPEND_INDEX, c.CHANNEL],
                expected_spend_grid,
            ),
            c.INCREMENTAL_OUTCOME_GRID: (
                [c.GRID_SPEND_INDEX, c.CHANNEL],
                expected_incremental_outcome_grid,
            ),
        },
        coords={
            c.GRID_SPEND_INDEX: np.arange(0, len(expected_spend_grid)),
            c.CHANNEL: self.input_data_media_and_rf.get_all_channels(),
        },
    )
    optimization_grid = (
        self.budget_optimizer_media_and_rf.create_optimization_grid()
    )

    actual_data = optimization_grid.grid_dataset
    self.assertEqual(actual_data, expected_data)
    self.assertEqual(actual_data.spend_step_size, 100.0)

  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_nonoptimized_data_with_defaults_media_and_rf(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS]], backend.float_dtype
    )

    expected_data = _create_budget_data(
        spend=_NONOPTIMIZED_SPEND,
        inc_outcome=_NONOPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI,
        effectiveness=_NONOPTIMIZED_EFFECTIVENESS_WITH_CI,
        channels=self.input_data_media_and_rf.get_all_channels(),
    )
    optimization_results = self.budget_optimizer_media_and_rf.optimize()

    actual_data = optimization_results.nonoptimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)

  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_nonoptimized_data_with_defaults_media_only(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_NONOPTIMIZED_INCREMENTAL_OUTCOME[:_N_MEDIA_CHANNELS]]],
        backend.float_dtype,
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS[:_N_MEDIA_CHANNELS]]], backend.float_dtype
    )
    expected_data = _create_budget_data(
        spend=_NONOPTIMIZED_SPEND[:_N_MEDIA_CHANNELS],
        inc_outcome=_NONOPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI[
            :_N_MEDIA_CHANNELS
        ],
        effectiveness=_NONOPTIMIZED_EFFECTIVENESS_WITH_CI[:_N_MEDIA_CHANNELS],
        channels=self.input_data_media_only.get_all_channels(),
    )
    optimization_results = self.budget_optimizer_media_only.optimize()

    actual_data = optimization_results.nonoptimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)

  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_nonoptimized_data_with_defaults_rf_only(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_NONOPTIMIZED_INCREMENTAL_OUTCOME[-_N_RF_CHANNELS:]]],
        backend.float_dtype,
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS[-_N_RF_CHANNELS:]]], backend.float_dtype
    )
    expected_data = _create_budget_data(
        spend=_NONOPTIMIZED_SPEND[-_N_RF_CHANNELS:],
        inc_outcome=_NONOPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI[-_N_RF_CHANNELS:],
        effectiveness=_NONOPTIMIZED_EFFECTIVENESS_WITH_CI[-_N_RF_CHANNELS:],
        channels=self.input_data_rf_only.get_all_channels(),
    )
    optimization_results = self.budget_optimizer_rf_only.optimize()

    actual_data = optimization_results.nonoptimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)

  @mock.patch.object(
      optimizer.BudgetOptimizer,
      '_compute_media_incremental_outcome_grid',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_optimized_data_with_defaults_media_and_rf(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
      mock_compute_media_grid,
  ):
    mock_compute_media_grid.side_effect = (
        lambda _, multipliers_grid, **kwargs: np.where(
            np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
            np.nan,
            _OPTIMIZED_INCREMENTAL_OUTCOME[:_N_MEDIA_CHANNELS],
        )
    )
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_OPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS]], backend.float_dtype
    )
    expected_data = _create_budget_data(
        spend=_OPTIMIZED_SPEND,
        inc_outcome=_OPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI,
        effectiveness=_OPTIMIZED_EFFECTIVENESS_WITH_CI,
        channels=self.input_data_media_and_rf.get_all_channels(),
        attrs={c.FIXED_BUDGET: True},
    )
    optimization_results = self.budget_optimizer_media_and_rf.optimize()

    actual_data = optimization_results.optimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)
    self.assertEqual(
        actual_data.budget,
        optimization_results.nonoptimized_data.budget,
    )

  @mock.patch.object(
      optimizer.BudgetOptimizer,
      '_compute_media_incremental_outcome_grid',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_optimized_data_with_defaults_media_only(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
      mock_compute_media_grid,
  ):
    mock_compute_media_grid.side_effect = (
        lambda _, multipliers_grid, **kwargs: np.where(
            np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
            np.nan,
            _OPTIMIZED_INCREMENTAL_OUTCOME[:_N_MEDIA_CHANNELS],
        )
    )
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_OPTIMIZED_INCREMENTAL_OUTCOME[:_N_MEDIA_CHANNELS]]],
        backend.float_dtype,
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS[:_N_MEDIA_CHANNELS]]], backend.float_dtype
    )
    expected_data = _create_budget_data(
        spend=_OPTIMIZED_MEDIA_ONLY_SPEND,
        inc_outcome=_OPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI[:_N_MEDIA_CHANNELS],
        effectiveness=_OPTIMIZED_EFFECTIVENESS_WITH_CI[:_N_MEDIA_CHANNELS],
        channels=self.input_data_media_only.get_all_channels(),
        attrs={c.FIXED_BUDGET: True},
    )

    optimization_results = self.budget_optimizer_media_only.optimize()

    actual_data = optimization_results.optimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)
    self.assertEqual(
        actual_data.budget,
        optimization_results.nonoptimized_data.budget,
    )

  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_optimized_data_with_defaults_rf_only(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_OPTIMIZED_INCREMENTAL_OUTCOME[-_N_RF_CHANNELS:]]],
        backend.float_dtype,
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS[-_N_RF_CHANNELS:]]], backend.float_dtype
    )
    expected_data = _create_budget_data(
        spend=_OPTIMIZED_RF_ONLY_SPEND,
        inc_outcome=_OPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI[-_N_RF_CHANNELS:],
        effectiveness=_OPTIMIZED_EFFECTIVENESS_WITH_CI[-_N_RF_CHANNELS:],
        channels=self.input_data_rf_only.get_all_channels(),
        attrs={c.FIXED_BUDGET: True},
    )

    optimization_results = self.budget_optimizer_rf_only.optimize()

    actual_data = optimization_results.optimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)
    self.assertEqual(
        actual_data.budget,
        optimization_results.nonoptimized_data.budget,
    )

  @mock.patch.object(
      optimizer.BudgetOptimizer,
      '_compute_media_incremental_outcome_grid',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_optimized_data_with_target_mroi(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
      mock_compute_media_grid,
  ):
    mock_compute_media_grid.side_effect = (
        lambda _, multipliers_grid, **kwargs: np.where(
            np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
            np.nan,
            _OPTIMIZED_INCREMENTAL_OUTCOME[:_N_MEDIA_CHANNELS],
        )
    )
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_OPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS]], backend.float_dtype
    )
    expected_roi = np.array([
        [np.inf, np.inf, np.nan, np.nan],
        [np.inf, np.inf, np.nan, np.nan],
        [np.inf, np.inf, np.nan, np.nan],
        [2.03910035, 2.03910035, 2.03910035, 2.03910035],
        [1.44788274, 1.44788274, 1.44788274, 1.44788274],
    ])
    expected_mroi = np.array([
        [np.inf, np.inf, np.nan, np.nan],
        [np.inf, np.inf, np.nan, np.nan],
        [np.inf, np.inf, np.nan, np.nan],
        [203.91003460, 203.91003460, 203.91003460, 203.91003460],
        [144.78827362, 144.78827362, 144.78827362, 144.78827362],
    ])
    expected_data = _create_budget_data(
        spend=_TARGET_MROI_SPEND,
        inc_outcome=_OPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI,
        effectiveness=_OPTIMIZED_EFFECTIVENESS_WITH_CI,
        explicit_roi=expected_roi,
        explicit_mroi=expected_mroi,
        channels=self.input_data_media_and_rf.get_all_channels(),
        attrs={c.FIXED_BUDGET: False, c.TARGET_MROI: 1},
    )

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        fixed_budget=False, target_mroi=1
    )

    actual_data = optimization_results.optimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)

  @mock.patch.object(
      optimizer.BudgetOptimizer,
      '_compute_media_incremental_outcome_grid',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(
      analyzer.Analyzer, 'get_aggregated_impressions', autospec=True
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_optimized_data_with_target_roi(
      self,
      mock_incremental_outcome,
      mock_get_aggregated_impressions,
      mock_compute_media_grid,
  ):
    mock_compute_media_grid.side_effect = (
        lambda _, multipliers_grid, **kwargs: np.where(
            np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
            np.nan,
            _OPTIMIZED_INCREMENTAL_OUTCOME[:_N_MEDIA_CHANNELS],
        )
    )
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_OPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    mock_get_aggregated_impressions.return_value = backend.to_tensor(
        [[_AGGREGATED_IMPRESSIONS]], backend.float_dtype
    )
    expected_data = _create_budget_data(
        spend=_TARGET_ROI_SPEND,
        inc_outcome=_OPTIMIZED_INCREMENTAL_OUTCOME_WITH_CI,
        effectiveness=_OPTIMIZED_EFFECTIVENESS_WITH_CI,
        channels=self.input_data_media_and_rf.get_all_channels(),
        attrs={c.FIXED_BUDGET: False, c.TARGET_ROI: 1},
    )

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        fixed_budget=False, target_roi=1
    )

    actual_data = optimization_results.optimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)

  @parameterized.named_parameters(
      dict(
          testcase_name='optimal_frequency',
          use_optimal_frequency=True,
          expected_spend=np.array([302.0, 204.0, 190.0, 376.0, 399.0]),
          expected_incremental_outcome=np.array([
              [1301.4969, 1284.8735, 727.74542, 1886.8098],
              [229.59685, 227.92368, 31.420666, 433.0209],
              [180.68182, 177.4299, 35.264351, 328.7504],
              [4365.0225, 4289.7583, 279.0769, 8546.1328],
              [1161.6307, 1162.4152, 107.69918, 2214.8357],
          ]),
          expected_effectiveness=np.array([
              [8.75864208e-01, 8.64677310e-01, 4.89748538e-01, 1.26976037e+00],
              [2.26541966e-01, 2.24891037e-01, 3.10025997e-02, 4.27259386e-01],
              [1.90662533e-01, 1.87230974e-01, 3.72123234e-02, 3.46910238e-01],
              [9.49742622e-04, 9.33366653e-04, 6.07216207e-05, 1.85946969e-03],
              [2.43316026e-04, 2.43480317e-04, 2.25587482e-05, 4.63921082e-04],
          ]),
          expected_mroi=np.array([
              [2.7664542, 2.732657, 2.0770395, 3.4840243],
              [1.0141779, 1.0069689, 0.13158116, 1.9205101],
              [0.83693916, 0.82193178, 0.16094992, 1.5251143],
              [11.609113, 11.408944, 0.74222201, 22.72909],
              [2.9113543, 2.9133043, 0.26992252, 5.5510268],
          ]),
          expected_cpik=np.array([
              [0.28771502, 0.28902742, 0.16005869, 0.41498032],
              [3.4756362, 3.4705768, 0.47111005, 6.4925442],
              [2.9841344, 2.9877834, 0.57794607, 5.3878775],
              [0.69350958, 0.69240928, 0.043996509, 1.3472989],
              [1.9192431, 1.8625644, 0.18014881, 3.7047637],
          ]),
      ),
      dict(
          testcase_name='historical_frequency',
          use_optimal_frequency=False,
          expected_spend=np.array([406.0, 284.0, 190.0, 376.0, 215.0]),
          expected_incremental_outcome=np.array([
              [1561.9248, 1542.1842, 934.45441, 2203.6169],
              [307.87506, 305.65015, 41.410267, 581.43164],
              [180.68182, 177.4299, 35.264351, 328.7504],
              [1051.1012, 1033.2625, 86.875778, 2037.8876],
              [168.72758, 168.84204, 30.672552, 306.48209],
          ]),
          expected_effectiveness=np.array([
              [7.81870067e-01, 7.71988392e-01, 4.67770308e-01, 1.10308921e+00],
              [2.18207166e-01, 2.16630280e-01, 2.93496270e-02, 4.12091076e-01],
              [1.90662533e-01, 1.87230974e-01, 3.72123234e-02, 3.46910238e-01],
              [2.28698875e-04, 2.24817486e-04, 1.89024522e-05, 4.43404075e-04],
              [6.55878102e-05, 6.56323100e-05, 1.19230390e-05, 1.19135766e-04],
          ]),
          expected_mroi=np.array([
              [2.2565181, 2.2301586, 1.8964428, 2.6395781],
              [0.94213951, 0.93556255, 0.11815508, 1.788488],
              [0.83693916, 0.82193178, 0.16094992, 1.5251143],
              [2.7954752, 2.7480135, 0.23105256, 5.4198098],
              [0.78477883, 0.78531361, 0.14266238, 1.4254932],
          ]),
          expected_cpik=np.array([
              [0.30967271, 0.31123558, 0.1842429, 0.43447813],
              [3.6670041, 3.6617799, 0.48845062, 6.8582044],
              [2.9841344, 2.9877834, 0.57794607, 5.3878775],
              [2.2480495, 2.2456088, 0.18450478, 4.3280187],
              [3.8166664, 3.7508926, 0.70150936, 7.0095243],
          ]),
      ),
  )
  def test_optimized_data_use_optimal_frequency(
      self,
      use_optimal_frequency,
      expected_spend,
      expected_incremental_outcome,
      expected_effectiveness,
      expected_mroi,
      expected_cpik,
  ):
    expected_data = _create_budget_data(
        spend=expected_spend,
        inc_outcome=expected_incremental_outcome,
        effectiveness=expected_effectiveness,
        explicit_mroi=expected_mroi,
        explicit_cpik=expected_cpik,
        channels=self.input_data_media_and_rf.get_all_channels(),
        attrs={c.FIXED_BUDGET: True},
    )

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        use_optimal_frequency=use_optimal_frequency
    )

    actual_data = optimization_results.optimized_data
    _verify_actual_vs_expected_budget_data(actual_data, expected_data)

  @parameterized.named_parameters(
      dict(
          testcase_name='lagged',
          max_lag=15,
          meridian_key='meridian_media_and_rf',
          budget_optimizer_key='budget_optimizer_media_and_rf',
      ),
      dict(
          testcase_name='no_lag',
          max_lag=0,
          meridian_key='meridian_media_and_rf_no_lag',
          budget_optimizer_key='budget_optimizer_media_and_rf_no_lag',
      ),
  )
  def test_optimized_data_new_data(
      self, max_lag: int, meridian_key: str, budget_optimizer_key: str
  ):
    meridian_media_and_rf = getattr(self, meridian_key)
    budget_optimizer_media_and_rf = getattr(self, budget_optimizer_key)
    n_new_times = 15
    total_times = max_lag + n_new_times
    weekly_step = np.timedelta64(1, 'W')
    new_times = np.datetime_as_string(
        np.arange(
            np.datetime64('2025-01-06'),
            np.datetime64('2025-01-06') + total_times * weekly_step,
            weekly_step,
        )
    ).tolist()
    new_data = tensors.DataTensors(
        media=meridian_media_and_rf.media_tensors.media[..., -total_times:, :],
        media_spend=meridian_media_and_rf.media_tensors.media_spend[
            ..., -total_times:, :
        ],
        reach=meridian_media_and_rf.rf_tensors.reach[..., -total_times:, :],
        frequency=meridian_media_and_rf.rf_tensors.frequency[
            ..., -total_times:, :
        ],
        rf_spend=meridian_media_and_rf.rf_tensors.rf_spend[
            ..., -total_times:, :
        ],
        revenue_per_kpi=meridian_media_and_rf.revenue_per_kpi[
            ..., -total_times:
        ],
        time=new_times,
    )
    actual = budget_optimizer_media_and_rf.optimize(
        new_data=new_data,
        start_date=new_times[-n_new_times],
        end_date=new_times[-1],
    )
    times = meridian_media_and_rf.input_data.time.to_numpy().tolist()
    start_date = times[-n_new_times]
    end_date = times[-1]
    expected = budget_optimizer_media_and_rf.optimize(
        start_date=start_date,
        end_date=end_date,
    )
    expected.nonoptimized_data.attrs[c.START_DATE] = new_times[-n_new_times]
    expected.nonoptimized_data.attrs[c.END_DATE] = new_times[-1]
    expected._nonoptimized_data_with_optimal_freq.attrs[c.START_DATE] = (
        new_times[-n_new_times]
    )
    expected._nonoptimized_data_with_optimal_freq.attrs[c.END_DATE] = new_times[
        -1
    ]
    expected.optimized_data.attrs[c.START_DATE] = new_times[-n_new_times]
    expected.optimized_data.attrs[c.END_DATE] = new_times[-1]
    _verify_actual_vs_expected_budget_data(
        actual.nonoptimized_data, expected.nonoptimized_data
    )
    _verify_actual_vs_expected_budget_data(
        actual._nonoptimized_data_with_optimal_freq,
        expected._nonoptimized_data_with_optimal_freq,
    )
    _verify_actual_vs_expected_budget_data(
        actual.optimized_data, expected.optimized_data
    )
    np.testing.assert_allclose(
        actual.optimization_grid.spend_grid,
        expected.optimization_grid.spend_grid,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        actual.optimization_grid.incremental_outcome_grid,
        expected.optimization_grid.incremental_outcome_grid,
        equal_nan=True,
        atol=0.01,
    )

  def test_get_round_factor_gtol_raise_error(self):
    with self.assertRaisesWithLiteralMatch(
        expected_exception=ValueError,
        expected_exception_message='gtol must be less than one.',
    ):
      self.budget_optimizer_media_and_rf.optimize(gtol=1.0)

  def test_get_round_factor_budget_raise_error(self):
    with self.assertRaisesWithLiteralMatch(
        expected_exception=ValueError,
        expected_exception_message='`budget` must be greater than zero.',
    ):
      self.budget_optimizer_media_and_rf.optimize(budget=-10_000)

  def test_get_optimization_bounds_correct(self):
    lower_bound, upper_bound = optimizer.get_optimization_bounds(
        n_channels=5,
        spend=np.array([10642.5, 22222.0, 33333.0, 44444.0, 55555.0]),
        round_factor=-2,
        spend_constraint_lower=[0.5, 0.4, 0.3, 0.2, 0.1],
        spend_constraint_upper=[0.2544, 0.4, 0.5, 0.6, 0.7],
    )
    np.testing.assert_array_equal(
        lower_bound,
        np.array([5300, 13300, 23300, 35600, 50000]),
    )
    np.testing.assert_array_equal(
        upper_bound,
        np.array([13300, 31100, 50000, 71100, 94400]),
    )

  def test_get_optimization_bounds_rounds_scaled_spend(self):
    # Bounds are round(1.3 * 1500) and round(0.7 * 1500) to the nearest 1000.
    lower_bound, upper_bound = optimizer.get_optimization_bounds(
        n_channels=1,
        spend=np.array([1500.0]),
        round_factor=-3,
        spend_constraint_lower=0.3,
        spend_constraint_upper=0.3,
    )
    np.testing.assert_array_equal(lower_bound, np.array([1000]))
    np.testing.assert_array_equal(upper_bound, np.array([2000]))

  def test_optimization_grid_media_and_rf_correct(self):
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf,
            '_compute_media_incremental_outcome_grid',
            autospec=True,
            spec_set=True,
            side_effect=lambda multipliers_grid, **kwargs: np.where(
                np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
                np.nan,
                1.0,
            ),
        )
    )
    mock_incremental_outcome = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'incremental_outcome',
            autospec=True,
            return_value=backend.ones((
                _N_CHAINS,
                _N_DRAWS,
                _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
            )),
        )
    )
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data_media_and_rf
    )
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'get_aggregated_spend',
            return_value=mock.MagicMock(
                data=np.array([1000, 1000, 1000, 1000, 1000])
            ),
        )
    )
    spend_constraint_lower = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    spend_constraint_upper = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    start_date = '2021-01-25'
    end_date = '2021-02-01'
    selected_geos = ['geo 0']
    optimization_grid = (
        self.budget_optimizer_media_and_rf.create_optimization_grid(
            selected_geos=selected_geos,
            start_date=start_date,
            end_date=end_date,
            spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
            spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
            gtol=0.01,
            use_optimal_frequency=False,
        )
    )
    expected_spend_grid = np.array(
        [
            [500.0, 600.0, 700.0, 800.0, 900.0],
            [600.0, 700.0, 800.0, 900.0, 1000.0],
            [700.0, 800.0, 900.0, 1000.0, 1100.0],
            [800.0, 900.0, 1000.0, 1100.0, np.nan],
            [900.0, 1000.0, 1100.0, 1200.0, np.nan],
            [1000.0, 1100.0, 1200.0, np.nan, np.nan],
            [1100.0, 1200.0, 1300.0, np.nan, np.nan],
            [1200.0, 1300.0, np.nan, np.nan, np.nan],
            [1300.0, 1400.0, np.nan, np.nan, np.nan],
            [1400.0, np.nan, np.nan, np.nan, np.nan],
            [1500.0, np.nan, np.nan, np.nan, np.nan],
        ],
    )
    expected_incremental_outcome_grid = np.array(
        [
            [1.0, 1.0, 1.0, 0.67, 0.82],
            [1.0, 1.0, 1.0, 0.75, 0.91],
            [1.0, 1.0, 1.0, 0.83, 1.0],
            [1.0, 1.0, 1.0, 0.92, np.nan],
            [1.0, 1.0, 1.0, 1.0, np.nan],
            [1.0, 1.0, 1.0, np.nan, np.nan],
            [1.0, 1.0, 1.0, np.nan, np.nan],
            [1.0, 1.0, np.nan, np.nan, np.nan],
            [1.0, 1.0, np.nan, np.nan, np.nan],
            [1.0, np.nan, np.nan, np.nan, np.nan],
            [1.0, np.nan, np.nan, np.nan, np.nan],
        ],
    )
    mock_incremental_outcome.assert_called_with(
        use_posterior=True,
        new_data=mock.ANY,
        selected_geos=selected_geos,
        selected_times=['2021-01-25', '2021-02-01'],
        use_kpi=False,
        batch_size=c.DEFAULT_BATCH_SIZE,
        include_non_paid_channels=False,
    )
    # Using `assert_called_with` doesn't work with array comparison.
    _, mock_kwargs = mock_incremental_outcome.call_args
    np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
        mock_kwargs['new_data'].frequency,
        self.meridian_media_and_rf.rf_tensors.frequency,
    )
    self.assertEqual(optimization_grid.spend_step_size, 100)
    np.testing.assert_allclose(
        optimization_grid.spend_grid, expected_spend_grid, equal_nan=True
    )
    np.testing.assert_allclose(
        optimization_grid.incremental_outcome_grid,
        expected_incremental_outcome_grid,
        equal_nan=True,
        atol=0.01,
    )

  def test_optimization_grid_media_only_correct(self):
    mock_compute_media_grid = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_only,
            '_compute_media_incremental_outcome_grid',
            autospec=True,
            spec_set=True,
            side_effect=lambda multipliers_grid, **kwargs: np.where(
                np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
                np.nan,
                1.0,
            ),
        )
    )
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data_media_only
    )
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_only._analyzer,
            'get_aggregated_spend',
            return_value=mock.MagicMock(data=np.array([1000, 1000, 1000])),
        )
    )
    spend_constraint_lower = np.array([0.5, 0.4, 0.3])
    spend_constraint_upper = np.array([0.5, 0.4, 0.3])
    start_date = '2021-01-25'
    end_date = '2021-02-01'
    optimization_grid = (
        self.budget_optimizer_media_only.create_optimization_grid(
            start_date=start_date,
            end_date=end_date,
            spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
            spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
            gtol=0.01,
        )
    )
    expected_spend_grid = np.array(
        [
            [500.0, 600.0, 700.0],
            [600.0, 700.0, 800.0],
            [700.0, 800.0, 900.0],
            [800.0, 900.0, 1000.0],
            [900.0, 1000.0, 1100.0],
            [1000.0, 1100.0, 1200.0],
            [1100.0, 1200.0, 1300.0],
            [1200.0, 1300.0, np.nan],
            [1300.0, 1400.0, np.nan],
            [1400.0, np.nan, np.nan],
            [1500.0, np.nan, np.nan],
        ],
    )
    expected_incremental_outcome_grid = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, np.nan],
            [1.0, 1.0, np.nan],
            [1.0, np.nan, np.nan],
            [1.0, np.nan, np.nan],
        ],
    )
    mock_compute_media_grid.assert_called_with(
        multipliers_grid=mock.ANY,
        filled_data=mock.ANY,
        selected_geos=None,
        selected_times=['2021-01-25', '2021-02-01'],
        use_posterior=True,
        use_kpi=False,
        batch_size=c.DEFAULT_BATCH_SIZE,
    )
    self.assertEqual(optimization_grid.spend_step_size, 100)
    np.testing.assert_allclose(
        optimization_grid.spend_grid, expected_spend_grid, equal_nan=True
    )
    np.testing.assert_allclose(
        optimization_grid.incremental_outcome_grid,
        expected_incremental_outcome_grid,
        equal_nan=True,
        atol=0.01,
    )

  def test_optimization_grid_rf_only_correct(self):
    mock_incremental_outcome = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_rf_only._analyzer,
            'incremental_outcome',
            autospec=True,
            return_value=backend.ones((
                _N_CHAINS,
                _N_DRAWS,
                _N_RF_CHANNELS,
            )),
        )
    )
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data_rf_only
    )
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_rf_only._analyzer,
            'get_aggregated_spend',
            return_value=mock.MagicMock(data=np.array([1000, 1000])),
        )
    )
    spend_constraint_lower = np.array([0.5, 0.4])
    spend_constraint_upper = np.array([0.5, 0.4])
    start_date = '2021-01-25'
    end_date = '2021-02-01'
    optimization_grid = self.budget_optimizer_rf_only.create_optimization_grid(
        start_date=start_date,
        end_date=end_date,
        spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
        spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
        gtol=0.01,
        use_optimal_frequency=False,
    )
    expected_spend_grid = np.array(
        [
            [500.0, 600.0],
            [600.0, 700.0],
            [700.0, 800.0],
            [800.0, 900.0],
            [900.0, 1000.0],
            [1000.0, 1100.0],
            [1100.0, 1200.0],
            [1200.0, 1300.0],
            [1300.0, 1400.0],
            [1400.0, np.nan],
            [1500.0, np.nan],
        ],
    )
    expected_incremental_outcome_grid = np.array(
        [
            [0.33, 0.43],
            [0.4, 0.5],
            [0.47, 0.57],
            [0.53, 0.64],
            [0.6, 0.71],
            [0.67, 0.79],
            [0.73, 0.86],
            [0.8, 0.93],
            [0.87, 1.0],
            [0.93, np.nan],
            [1.0, np.nan],
        ],
    )
    mock_incremental_outcome.assert_called_with(
        use_posterior=True,
        new_data=mock.ANY,
        selected_geos=None,
        selected_times=['2021-01-25', '2021-02-01'],
        batch_size=c.DEFAULT_BATCH_SIZE,
        use_kpi=False,
        include_non_paid_channels=False,
    )
    # Using `assert_called_with` doesn't work with array comparison.
    _, mock_kwargs = mock_incremental_outcome.call_args
    self.assertEqual(
        mock_kwargs['selected_times'],
        ['2021-01-25', '2021-02-01'],
    )
    np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
        mock_kwargs['new_data'].frequency,
        self.meridian_media_and_rf.rf_tensors.frequency,
    )
    self.assertEqual(optimization_grid.spend_step_size, 100)
    np.testing.assert_allclose(
        optimization_grid.spend_grid, expected_spend_grid, equal_nan=True
    )
    np.testing.assert_allclose(
        optimization_grid.incremental_outcome_grid,
        expected_incremental_outcome_grid,
        equal_nan=True,
        atol=0.01,
    )

  def test_optimization_grid_with_optimal_frequency_media_and_rf_correct(self):
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf,
            '_compute_media_incremental_outcome_grid',
            autospec=True,
            spec_set=True,
            side_effect=lambda multipliers_grid, **kwargs: np.where(
                np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
                np.nan,
                1.0,
            ),
        )
    )
    mock_incremental_outcome = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'incremental_outcome',
            autospec=True,
            return_value=backend.ones((
                _N_CHAINS,
                _N_DRAWS,
                _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
            )),
        )
    )
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'get_aggregated_spend',
            return_value=mock.MagicMock(
                data=np.array([1000, 1000, 1000, 1000, 1000])
            ),
        )
    )
    optimal_frequency = xr.DataArray(data=[2.5, 3.1])
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'optimal_freq',
            return_value=xr.Dataset(
                data_vars=dict(optimal_frequency=optimal_frequency),
            ),
        )
    )
    spend_constraint_lower = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    spend_constraint_upper = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    start_date = '2021-01-25'
    end_date = '2021-02-01'
    optimization_grid = (
        self.budget_optimizer_media_and_rf.create_optimization_grid(
            start_date=start_date,
            end_date=end_date,
            spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
            spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
            gtol=0.01,
        )
    )
    expected_spend_grid = np.array(
        [
            [500.0, 600.0, 700.0, 800.0, 900.0],
            [600.0, 700.0, 800.0, 900.0, 1000.0],
            [700.0, 800.0, 900.0, 1000.0, 1100.0],
            [800.0, 900.0, 1000.0, 1100.0, np.nan],
            [900.0, 1000.0, 1100.0, 1200.0, np.nan],
            [1000.0, 1100.0, 1200.0, np.nan, np.nan],
            [1100.0, 1200.0, 1300.0, np.nan, np.nan],
            [1200.0, 1300.0, np.nan, np.nan, np.nan],
            [1300.0, 1400.0, np.nan, np.nan, np.nan],
            [1400.0, np.nan, np.nan, np.nan, np.nan],
            [1500.0, np.nan, np.nan, np.nan, np.nan],
        ],
    )
    expected_incremental_outcome_grid = np.array(
        [
            [1.0, 1.0, 1.0, 0.67, 0.82],
            [1.0, 1.0, 1.0, 0.75, 0.91],
            [1.0, 1.0, 1.0, 0.83, 1.0],
            [1.0, 1.0, 1.0, 0.92, np.nan],
            [1.0, 1.0, 1.0, 1.0, np.nan],
            [1.0, 1.0, 1.0, np.nan, np.nan],
            [1.0, 1.0, 1.0, np.nan, np.nan],
            [1.0, 1.0, np.nan, np.nan, np.nan],
            [1.0, 1.0, np.nan, np.nan, np.nan],
            [1.0, np.nan, np.nan, np.nan, np.nan],
            [1.0, np.nan, np.nan, np.nan, np.nan],
        ],
    )
    new_frequency = backend.ones_like(
        self.meridian_media_and_rf.rf_tensors.frequency  # pyrefly: ignore[bad-argument-type]
    ) * backend.to_tensor(optimal_frequency.values, dtype=backend.float_dtype)
    mock_incremental_outcome.assert_called_with(
        use_posterior=True,
        new_data=mock.ANY,
        selected_geos=None,
        selected_times=['2021-01-25', '2021-02-01'],
        batch_size=c.DEFAULT_BATCH_SIZE,
        use_kpi=False,
        include_non_paid_channels=False,
    )
    # Using `assert_called_with` doesn't work with array comparison.
    _, mock_kwargs = mock_incremental_outcome.call_args
    np.testing.assert_allclose(mock_kwargs['new_data'].frequency, new_frequency)
    self.assertEqual(optimization_grid.spend_step_size, 100)
    np.testing.assert_allclose(
        optimization_grid.spend_grid, expected_spend_grid, equal_nan=True
    )
    np.testing.assert_allclose(
        optimization_grid.incremental_outcome_grid,
        expected_incremental_outcome_grid,
        equal_nan=True,
        atol=0.01,
    )

  def test_optimization_grid_with_optimal_frequency_rf_only_correct(
      self,
  ):
    mock_incremental_outcome = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_rf_only._analyzer,
            'incremental_outcome',
            autospec=True,
            return_value=backend.ones((_N_CHAINS, _N_DRAWS, _N_RF_CHANNELS)),
        )
    )
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data_rf_only
    )
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_rf_only._analyzer,
            'get_aggregated_spend',
            return_value=mock.MagicMock(data=np.array([1000, 1000])),
        )
    )
    optimal_frequency = xr.DataArray(data=[2.5, 3.1])
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_rf_only._analyzer,
            'optimal_freq',
            return_value=xr.Dataset(
                data_vars=dict(optimal_frequency=optimal_frequency),
            ),
        )
    )
    spend_constraint_lower = np.array([0.5, 0.4])
    spend_constraint_upper = np.array([0.5, 0.4])
    start_date = '2021-01-25'
    end_date = '2021-02-01'
    optimization_grid = self.budget_optimizer_rf_only.create_optimization_grid(
        start_date=start_date,
        end_date=end_date,
        spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
        spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
        gtol=0.01,
    )
    expected_spend_grid = np.array(
        [
            [500.0, 600.0],
            [600.0, 700.0],
            [700.0, 800.0],
            [800.0, 900.0],
            [900.0, 1000.0],
            [1000.0, 1100.0],
            [1100.0, 1200.0],
            [1200.0, 1300.0],
            [1300.0, 1400.0],
            [1400.0, np.nan],
            [1500.0, np.nan],
        ],
    )
    expected_incremental_outcome_grid = np.array(
        [
            [0.33, 0.43],
            [0.4, 0.5],
            [0.47, 0.57],
            [0.53, 0.64],
            [0.6, 0.71],
            [0.67, 0.79],
            [0.73, 0.86],
            [0.8, 0.93],
            [0.87, 1.0],
            [0.93, np.nan],
            [1.0, np.nan],
        ],
    )
    new_frequency = backend.ones_like(
        self.meridian_media_and_rf.rf_tensors.frequency  # pyrefly: ignore[bad-argument-type]
    ) * backend.to_tensor(optimal_frequency.values, dtype=backend.float_dtype)
    mock_incremental_outcome.assert_called_with(
        use_posterior=True,
        new_data=mock.ANY,
        selected_geos=None,
        selected_times=['2021-01-25', '2021-02-01'],
        batch_size=c.DEFAULT_BATCH_SIZE,
        use_kpi=False,
        include_non_paid_channels=False,
    )
    # Using `assert_called_with` doesn't work with array comparison.
    _, mock_kwargs = mock_incremental_outcome.call_args
    self.assertEqual(optimization_grid.spend_step_size, 100)
    np.testing.assert_allclose(mock_kwargs['new_data'].frequency, new_frequency)
    np.testing.assert_allclose(
        optimization_grid.spend_grid, expected_spend_grid, equal_nan=True
    )
    np.testing.assert_allclose(
        optimization_grid.incremental_outcome_grid,
        expected_incremental_outcome_grid,
        equal_nan=True,
        atol=0.01,
    )

  @parameterized.named_parameters(
      {
          'testcase_name': 'default_budget_scenario',
          'scenario': optimizer.FixedBudgetScenario(),
          'expected_optimal_spend': np.array([800, 900, 1000, 1200, 1100]),
      },
      {
          'testcase_name': 'fixed_budget_scenario_with_new_budget',
          'scenario': optimizer.FixedBudgetScenario(total_budget=6000),
          'expected_optimal_spend': np.array([1000, 1100, 1200, 1400, 1300]),
      },
      {
          'testcase_name': 'flexible_budget_target_roi_scenario',
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.ROI, target_value=2.0
          ),
          'expected_optimal_spend': np.array([500, 600, 700, 800, 900]),
      },
      {
          'testcase_name': 'flexible_budget_target_mroi_scenario',
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.MROI, target_value=2.0
          ),
          'expected_optimal_spend': np.array([500, 600, 700, 800, 900]),
      },
  )
  @mock.patch.object(
      optimizer.BudgetOptimizer,
      '_compute_media_incremental_outcome_grid',
      autospec=True,
      spec_set=True,
  )
  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_optimize_grid_correct(
      self,
      mock_incremental_outcome,
      mock_compute_media_grid,
      scenario,
      expected_optimal_spend,
  ):
    mock_compute_media_grid.side_effect = (
        lambda _, multipliers_grid, **kwargs: np.where(
            np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]),
            np.nan,
            1.0,
        )
    )
    mock_incremental_outcome.return_value = backend.ones((
        _N_CHAINS,
        _N_DRAWS,
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    ))
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'get_aggregated_spend',
            return_value=mock.MagicMock(
                data=np.array([1000, 1000, 1000, 1000, 1000])
            ),
        )
    )
    spend_constraint_lower = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    spend_constraint_upper = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    budget = (
        scenario.total_budget
        if isinstance(scenario, optimizer.FixedBudgetScenario)
        else None
    )
    spend = self.budget_optimizer_media_and_rf.create_optimization_grid(
        budget=budget,
        gtol=0.01,
    ).optimize(
        scenario=scenario,
        spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
        spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
    )

    np.testing.assert_array_equal(spend.optimized, expected_optimal_spend)

  def test_trim_grid(self):
    channels = np.array(['ch1', 'ch2', 'ch3', 'ch4', 'ch5'])
    grid = optimizer.OptimizationGrid(
        historical_spend=mock.MagicMock(),
        use_kpi=False,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.1,
        round_factor=-2,
        optimal_frequency=None,
        selected_times=mock.MagicMock(),
        _grid_dataset=mock.MagicMock(
            channel=mock.MagicMock(data=channels),
            spend_grid=xr.DataArray(
                np.array([
                    [100, 0, 300, 0, 200],
                    [200, 100, 400, 100, 300],
                    [300, 200, 500, 200, np.nan],
                    [400, 300, np.nan, np.nan, np.nan],
                    [500, np.nan, np.nan, np.nan, np.nan],
                ]),
                coords={
                    c.GRID_SPEND_INDEX: np.arange(0, 5),
                    c.CHANNEL: channels,
                },
                dims=[c.GRID_SPEND_INDEX, c.CHANNEL],
            ),
            incremental_outcome_grid=xr.DataArray(
                np.array([
                    [1.1, 0.0, 3.3, 0.0, 5.2],
                    [1.2, 2.1, 3.4, 4.1, 5.3],
                    [1.3, 2.2, 3.5, 4.2, np.nan],
                    [1.4, 2.3, np.nan, np.nan, np.nan],
                    [1.5, np.nan, np.nan, np.nan, np.nan],
                ]),
                coords={
                    c.GRID_SPEND_INDEX: np.arange(0, 5),
                    c.CHANNEL: channels,
                },
                dims=[c.GRID_SPEND_INDEX, c.CHANNEL],
            ),
        ),
    )
    updated_spend, updated_incremental_outcome = grid.trim_grids(
        spend_bound_lower=np.array([100, 100, 400, 0, 200]),
        spend_bound_upper=np.array([400, 300, 400, 100, 300]),
    )
    np.testing.assert_array_equal(
        updated_spend,
        np.array([
            [100, 100, 400, 0, 200],
            [200, 200, np.nan, 100, 300],
            [300, 300, np.nan, np.nan, np.nan],
            [400, np.nan, np.nan, np.nan, np.nan],
        ]),
    )
    np.testing.assert_array_equal(
        updated_incremental_outcome,
        np.array([
            [1.1, 2.1, 3.4, 0.0, 5.2],
            [1.2, 2.2, np.nan, 4.1, 5.3],
            [1.3, 2.3, np.nan, np.nan, np.nan],
            [1.4, np.nan, np.nan, np.nan, np.nan],
        ]),
    )

  @parameterized.named_parameters(
      {
          'testcase_name': 'default_budget_scenario_pct_of_spend_exceeds_grid',
          'scenario': optimizer.FixedBudgetScenario(),
          'pct_of_spend': np.array([0.0, 0.1, 0.2, 0.3, 0.4]),
          'spend_constraint_lower': None,
          'spend_constraint_upper': None,
          'error_details': (
              'Lower bound 0 for channel ch_0 is below the mimimum spend of the'
              ' grid 31.0.\nUpper bound 574 for channel rf_ch_0 is above the'
              ' maximum spend of the grid 548.0.\nUpper bound 765 for channel'
              ' rf_ch_1 is above the maximum spend of the grid 584.0.'
          ),
      },
      {
          'testcase_name': 'default_budget_scenario_constraints_exceed_grid',
          'scenario': optimizer.FixedBudgetScenario(),
          'pct_of_spend': None,
          'spend_constraint_lower': np.array([1.0, 0.9, 0.8, 0.7, 0.6]),
          'spend_constraint_upper': np.array([1.0, 0.9, 0.8, 0.7, 0.6]),
          'error_details': (
              'Lower bound 0 for channel ch_0 is below the mimimum spend of the'
              ' grid 31.0.\nUpper bound 624 for channel ch_0 is above the'
              ' maximum spend of the grid 592.0.'
          ),
      },
      {
          'testcase_name': 'fixed_budget_scenario_budget_too_large',
          'scenario': optimizer.FixedBudgetScenario(total_budget=90_000),
          'pct_of_spend': None,
          'spend_constraint_lower': None,
          'spend_constraint_upper': None,
          'error_details': (
              'Upper bound 24790 for channel ch_0 is above the maximum spend of'
              ' the grid 592.0.\nUpper bound 23239 for channel ch_1 is above'
              ' the maximum spend of the grid 555.0.\nUpper bound 21570 for'
              ' channel ch_2 is above the maximum spend of the grid'
              ' 515.0.\nUpper bound 22951 for channel rf_ch_0 is above the'
              ' maximum spend of the grid 548.0.\nUpper bound 24450 for channel'
              ' rf_ch_1 is above the maximum spend of the grid 584.0.'
          ),
      },
      {
          'testcase_name': 'fixed_budget_scenario_budget_too_small',
          'scenario': optimizer.FixedBudgetScenario(total_budget=100),
          'pct_of_spend': None,
          'spend_constraint_lower': None,
          'spend_constraint_upper': None,
          'error_details': (
              'Lower bound 15 for channel ch_0 is below the mimimum spend of'
              ' the grid 31.0.\nLower bound 14 for channel ch_1 is below the'
              ' mimimum spend of the grid 29.0.\nLower bound 13 for channel'
              ' ch_2 is below the mimimum spend of the grid 27.0.\nLower bound'
              ' 14 for channel rf_ch_0 is below the mimimum spend of the grid'
              ' 29.0.\nLower bound 15 for channel rf_ch_1 is below the mimimum'
              ' spend of the grid 31.0.'
          ),
      },
      {
          'testcase_name': (
              'flexible_budget_target_roi_scenario_constraints_exceed_grid'
          ),
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.ROI, target_value=1.0
          ),
          'pct_of_spend': None,
          'spend_constraint_lower': None,
          'spend_constraint_upper': None,
          'error_details': (
              'Lower bound 0 for channel ch_0 is below the mimimum spend of the'
              ' grid 31.0.\nLower bound 0 for channel ch_1 is below the mimimum'
              ' spend of the grid 29.0.\nLower bound 0 for channel ch_2 is'
              ' below the mimimum spend of the grid 27.0.\nLower bound 0 for'
              ' channel rf_ch_0 is below the mimimum spend of the grid'
              ' 29.0.\nLower bound 0 for channel rf_ch_1 is below the mimimum'
              ' spend of the grid 31.0.\nUpper bound 624 for channel ch_0 is'
              ' above the maximum spend of the grid 592.0.\nUpper bound 585 for'
              ' channel ch_1 is above the maximum spend of the grid'
              ' 555.0.\nUpper bound 543 for channel ch_2 is above the maximum'
              ' spend of the grid 515.0.\nUpper bound 577 for channel rf_ch_0'
              ' is above the maximum spend of the grid 548.0.\nUpper bound 615'
              ' for channel rf_ch_1 is above the maximum spend of the grid'
              ' 584.0.'
          ),
      },
      {
          'testcase_name': (
              'flexible_budget_target_mroi_scenario_constraints_exceed_grid'
          ),
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.MROI, target_value=1.0
          ),
          'pct_of_spend': None,
          'spend_constraint_lower': None,
          'spend_constraint_upper': None,
          'error_details': (
              'Lower bound 0 for channel ch_0 is below the mimimum spend of the'
              ' grid 31.0.\nLower bound 0 for channel ch_1 is below the mimimum'
              ' spend of the grid 29.0.\nLower bound 0 for channel ch_2 is'
              ' below the mimimum spend of the grid 27.0.\nLower bound 0 for'
              ' channel rf_ch_0 is below the mimimum spend of the grid'
              ' 29.0.\nLower bound 0 for channel rf_ch_1 is below the mimimum'
              ' spend of the grid 31.0.\nUpper bound 624 for channel ch_0 is'
              ' above the maximum spend of the grid 592.0.\nUpper bound 585 for'
              ' channel ch_1 is above the maximum spend of the grid'
              ' 555.0.\nUpper bound 543 for channel ch_2 is above the maximum'
              ' spend of the grid 515.0.\nUpper bound 577 for channel rf_ch_0'
              ' is above the maximum spend of the grid 548.0.\nUpper bound 615'
              ' for channel rf_ch_1 is above the maximum spend of the grid'
              ' 584.0.'
          ),
      },
  )
  def test_optimize_grid_exceeds_spend_constraint(
      self,
      scenario,
      pct_of_spend,
      spend_constraint_lower,
      spend_constraint_upper,
      error_details,
  ):
    grid = self.budget_optimizer_media_and_rf.create_optimization_grid(
        spend_constraint_lower=0.9, spend_constraint_upper=0.9
    )
    error_message = (
        'Spend allocation is not within the grid coverage:\n' + error_details
    )
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        error_message,
    ):
      grid.optimize(
          scenario=scenario,
          pct_of_spend=pct_of_spend,
          spend_constraint_lower=spend_constraint_lower,
          spend_constraint_upper=spend_constraint_upper,
      )

  def test_optimize_grid_accuracy_raises_warning(self):
    grid = self.budget_optimizer_media_and_rf.create_optimization_grid(
        budget=1_000_000
    )
    with self.assertWarnsRegex(
        UserWarning,
        'Optimization accuracy may suffer owing to budget level differences.'
        ' Consider creating a new grid with smaller `gtol` if you intend to'
        ' shrink total budget significantly across optimization runs.'
        ' It is only a problem when you use a much smaller budget, '
        ' for which the intended step size is smaller. ',
    ):
      grid.optimize(
          scenario=optimizer.FixedBudgetScenario(total_budget=12),
      )

  @parameterized.named_parameters(
      {
          'testcase_name': 'only_selected_times',
          'selected_times': ('2021-01-25', '2021-02-22'),
          'start_date': None,
          'end_date': None,
          'expected_start_date': '2021-01-25',
          'expected_end_date': '2021-02-22',
      },
      {
          'testcase_name': 'selected_times_and_start_date_and_end_date',
          'selected_times': ('2021-01-25', '2021-02-22'),
          'start_date': '2021-02-01',
          'end_date': '2021-02-15',
          'expected_start_date': '2021-02-01',
          'expected_end_date': '2021-02-15',
      },
  )
  def test_create_optimization_grid_selected_times_deprecated_warning(
      self,
      selected_times,
      start_date,
      end_date,
      expected_start_date,
      expected_end_date,
  ):
    mock_expand_selected_times = self.enter_context(
        mock.patch.object(
            optimizer,
            '_expand_selected_times',
            side_effect=optimizer._expand_selected_times,
        )
    )
    with self.assertWarnsRegex(
        DeprecationWarning,
        '`selected_times` is deprecated. Please use `start_date` and'
        ' `end_date` instead.',
    ):
      self.budget_optimizer_media_and_rf.create_optimization_grid(
          selected_times=selected_times,
          start_date=start_date,
          end_date=end_date,
          # Set larger gtol to avoid timeouts.
          gtol=0.1,
      )
      mock_expand_selected_times.assert_called_with(
          model_context=mock.ANY,
          start_date=expected_start_date,
          end_date=expected_end_date,
          new_data=mock.ANY,
      )

  @parameterized.named_parameters(
      {
          'testcase_name': 'only_selected_times',
          'selected_times': ('2021-01-25', '2021-02-22'),
          'start_date': None,
          'end_date': None,
          'expected_start_date': '2021-01-25',
          'expected_end_date': '2021-02-22',
      },
      {
          'testcase_name': 'selected_times_and_start_date_and_end_date',
          'selected_times': ('2021-01-25', '2021-02-22'),
          'start_date': '2021-02-01',
          'end_date': '2021-02-15',
          'expected_start_date': '2021-02-01',
          'expected_end_date': '2021-02-15',
      },
  )
  def test_optimize_selected_times_deprecated_warning(
      self,
      selected_times,
      start_date,
      end_date,
      expected_start_date,
      expected_end_date,
  ):
    mock_expand_selected_times = self.enter_context(
        mock.patch.object(
            optimizer,
            '_expand_selected_times',
            side_effect=optimizer._expand_selected_times,
        )
    )
    with self.assertWarnsRegex(
        DeprecationWarning,
        '`selected_times` is deprecated. Please use `start_date` and'
        ' `end_date` instead.',
    ):
      self.budget_optimizer_media_only.optimize(
          selected_times=selected_times,
          start_date=start_date,
          end_date=end_date,
          # Set larger gtol to avoid timeouts.
          gtol=0.1,
      )
      mock_expand_selected_times.assert_called_with(
          model_context=mock.ANY,
          start_date=expected_start_date,
          end_date=expected_end_date,
          new_data=mock.ANY,
      )

  @parameterized.named_parameters(
      {
          'testcase_name': 'default_fixed_budget_scenario',
          'scenario': optimizer.FixedBudgetScenario(),
          'fixed_budget': True,
          'budget': None,
          'target_roi': None,
          'target_mroi': None,
      },
      {
          'testcase_name': 'fixed_budget_scenario_with_new_budget',
          'scenario': optimizer.FixedBudgetScenario(total_budget=6000),
          'fixed_budget': True,
          'budget': 6000,
          'target_roi': None,
          'target_mroi': None,
      },
      {
          'testcase_name': 'flexible_budget_target_roi_scenario',
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.ROI, target_value=1.0
          ),
          'fixed_budget': False,
          'budget': None,
          'target_roi': 1.0,
          'target_mroi': None,
      },
      {
          'testcase_name': 'flexible_budget_target_mroi_scenario',
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.MROI, target_value=1.0
          ),
          'fixed_budget': False,
          'budget': None,
          'target_roi': None,
          'target_mroi': 1.0,
      },
  )
  def test_optimize_grid_matches_optimize(
      self,
      scenario,
      fixed_budget,
      budget,
      target_roi,
      target_mroi,
  ):
    spend_constraint_lower = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    spend_constraint_upper = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    grid = self.budget_optimizer_media_and_rf.create_optimization_grid(
        budget=budget,
    )
    spend = grid.optimize(
        scenario=scenario,
        spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
        spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
    )
    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        fixed_budget=fixed_budget,
        budget=budget,
        target_roi=target_roi,
        target_mroi=target_mroi,
        spend_constraint_lower=spend_constraint_lower,  # pyrefly: ignore[bad-argument-type]
        spend_constraint_upper=spend_constraint_upper,  # pyrefly: ignore[bad-argument-type]
    )

    np.testing.assert_array_equal(
        spend.optimized, optimization_results.optimized_data.spend
    )
    np.testing.assert_array_equal(
        spend.non_optimized, optimization_results.nonoptimized_data.spend
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='start_date',
          create_optimization_grid_args={'start_date': None},
          optimize_args={'start_date': '2021-02-01'},
          warning_regex=(
              'Given optimization grid was created with `start_date` ='
              ' 2021-01-25 and `end_date` = 2022-01-17, but optimization was'
              ' called with `start_date` = 2021-02-01 and `end_date` ='
              ' 2022-01-17\\. A new grid will be created\\.'
          ),
      ),
      dict(
          testcase_name='end_date',
          create_optimization_grid_args={'end_date': None},
          optimize_args={'end_date': '2021-02-01'},
          warning_regex=(
              'Given optimization grid was created with `start_date` ='
              ' 2021-01-25 and `end_date` = 2022-01-17, but optimization was'
              ' called with `start_date` = 2021-01-25 and `end_date` ='
              ' 2021-02-01\\. A new grid will be created\\.'
          ),
      ),
      dict(
          testcase_name='use_posterior',
          create_optimization_grid_args={'use_posterior': False},
          optimize_args={'use_posterior': True},
          warning_regex=(
              'Given optimization grid was created with `use_posterior` ='
              ' False, but optimization was called with `use_posterior` = True.'
              ' A new grid will be created.'
          ),
      ),
      dict(
          testcase_name='use_kpi',
          create_optimization_grid_args={'use_kpi': True},
          optimize_args={'use_kpi': False},
          warning_regex=(
              'Given optimization grid was created with `use_kpi` = True, but'
              ' optimization was called with `use_kpi` = False. A new grid will'
              ' be created.'
          ),
      ),
      dict(
          testcase_name='use_optimal_frequency',
          create_optimization_grid_args={'use_optimal_frequency': False},
          optimize_args={'use_optimal_frequency': True},
          warning_regex=(
              'Given optimization grid was created with `use_optimal_frequency`'
              ' = False, but optimization was called with'
              ' `use_optimal_frequency` = True. A new grid will be created.'
          ),
      ),
      dict(
          testcase_name='selected_geos',
          create_optimization_grid_args={'selected_geos': ['geo_0']},
          optimize_args={'selected_geos': ['geo_1']},
          warning_regex=(
              'Given optimization grid was created with `selected_geos` ='
              " \\['geo_0'\\], but optimization request was called with"
              " `selected_geos` = \\['geo_1'\\]. A new grid will be created."
          ),
      ),
      dict(
          testcase_name='selected_geos_none_in_grid',
          create_optimization_grid_args={'selected_geos': None},
          optimize_args={'selected_geos': ['geo_1']},
          warning_regex=(
              'Given optimization grid was created with `selected_geos` ='
              ' None, but optimization request was called with'
              " `selected_geos` = \\['geo_1'\\]. A new grid will be created."
          ),
      ),
      dict(
          testcase_name='selected_geos_none_in_optimize',
          create_optimization_grid_args={'selected_geos': ['geo_0']},
          optimize_args={'selected_geos': None},
          warning_regex=(
              'Given optimization grid was created with `selected_geos` ='
              " \\['geo_0'\\], but optimization request was called with"
              ' `selected_geos` = None. A new grid will be created.'
          ),
      ),
      dict(
          testcase_name='pct_of_spend',
          create_optimization_grid_args={
              'pct_of_spend': np.array([0.3, 0.3, 0.2, 0.1, 0.1])
          },
          optimize_args={'pct_of_spend': np.array([0.1, 0.2, 0.3, 0.3, 0.1])},
          warning_regex=(
              'Optimization called with bounds that are not within the grid.'
          ),
      ),
  )
  def test_optimize_with_wrong_grid_new_grid_created(
      self, create_optimization_grid_args, optimize_args, warning_regex
  ):
    budget_optimizer = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid = self.enter_context(
        mock.patch.object(
            budget_optimizer,
            'create_optimization_grid',
            side_effect=budget_optimizer.create_optimization_grid,
            autospec=True,
        )
    )
    # Set larger gtol to avoid timeouts.
    gtol = 0.01
    create_optimization_grid_args.update({'gtol': gtol})
    optimize_args.update({'gtol': gtol})
    grid = budget_optimizer.create_optimization_grid(
        **create_optimization_grid_args
    )
    with self.assertWarnsRegex(UserWarning, warning_regex):
      budget_optimizer.optimize(optimization_grid=grid, **optimize_args)
    default_optimization_args = {
        'new_data': None,
        'selected_geos': None,
        'start_date': None,
        'end_date': None,
        'budget': None,
        'pct_of_spend': None,
        'spend_constraint_lower': 0.3,
        'spend_constraint_upper': 0.3,
        'gtol': 0.0001,
        'use_posterior': True,
        'use_kpi': False,
        'use_optimal_frequency': True,
        'max_frequency': None,
        'batch_size': 100,
        '_changepoint_effect': None,
    }
    default_optimization_args.update(optimize_args)

    mock_create_optimization_grid.assert_has_calls([
        # First call in the test intself.
        mock.call(**create_optimization_grid_args),
        # Second call from the `optimize` function.
        mock.call(**default_optimization_args),
    ])

  def test_optimize_with_wrong_channels_grid_new_grid_created(self):
    budget_optimizer_media_and_rf = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid_media_and_rf = self.enter_context(
        mock.patch.object(
            budget_optimizer_media_and_rf,
            'create_optimization_grid',
            side_effect=budget_optimizer_media_and_rf.create_optimization_grid,
            autospec=True,
        )
    )
    grid = self.budget_optimizer_media_only.create_optimization_grid()
    with self.assertWarnsRegex(
        UserWarning,
        'Given optimization grid was created with `channels`',
    ):
      budget_optimizer_media_and_rf.optimize(optimization_grid=grid)

    mock_create_optimization_grid_media_and_rf.assert_called_once()

  def test_optimize_with_wrong_new_data_grid_new_grid_created(self):
    start_date = '2025-04-07'  # new_data start date
    end_date = '2025-04-28'
    new_times = [
        '2025-03-31',
        '2025-04-07',
        '2025-04-14',
        '2025-04-21',
        '2025-04-28',
    ]
    new_data = tensors.DataTensors(
        media=self.meridian_media_and_rf.media_tensors.media[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        reach=self.meridian_media_and_rf.rf_tensors.reach[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        frequency=self.meridian_media_and_rf.rf_tensors.frequency[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        media_spend=self.meridian_media_and_rf.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
            ..., -5:, :
        ],
        rf_spend=self.meridian_media_and_rf.rf_tensors.rf_spend[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=self.meridian_media_and_rf.revenue_per_kpi[..., -5:],  # pyrefly: ignore[unsupported-operation]
        time=new_times,
    )
    budget_optimizer = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid = self.enter_context(
        mock.patch.object(
            budget_optimizer,
            'create_optimization_grid',
            side_effect=budget_optimizer.create_optimization_grid,
            autospec=True,
        )
    )
    create_optimization_grid_args = {
        'new_data': new_data,
        'start_date': '2025-04-07',
        'end_date': '2025-04-21',
        'gtol': 0.01,
    }
    grid = budget_optimizer.create_optimization_grid(
        **create_optimization_grid_args
    )
    optimization_args = {
        'new_data': new_data,
        'selected_geos': None,
        'start_date': start_date,
        'end_date': end_date,
        'budget': None,
        'pct_of_spend': None,
        'spend_constraint_lower': 0.3,
        'spend_constraint_upper': 0.3,
        'gtol': 0.01,
        'use_posterior': True,
        'use_kpi': False,
        'use_optimal_frequency': True,
        'max_frequency': None,
        'batch_size': 100,
        '_changepoint_effect': None,
    }
    with self.assertWarnsRegex(
        UserWarning,
        'Given optimization grid was created with `start_date` ='
        ' 2025-04-07 and `end_date` ='
        ' 2025-04-21, but optimization was called with'
        ' `start_date` = 2025-04-07 and `end_date` ='
        ' 2025-04-28\\. A new grid will be created\\.',
    ):
      budget_optimizer.optimize(optimization_grid=grid, **optimization_args)

    mock_create_optimization_grid.assert_has_calls([
        # First call in the test intself.
        mock.call(**create_optimization_grid_args),
        # Second call from the `optimize` function.
        mock.call(**optimization_args),
    ])

  def test_optimize_with_none_grid_new_grid_created(self):
    budget_optimizer = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid = self.enter_context(
        mock.patch.object(
            budget_optimizer,
            'create_optimization_grid',
            side_effect=budget_optimizer.create_optimization_grid,
            autospec=True,
        )
    )
    # Set larger gtol to avoid timeouts.
    gtol = 0.01
    budget_optimizer.optimize(optimization_grid=None, gtol=gtol)

    mock_create_optimization_grid.assert_called_once()

  def test_optimize_with_correct_grid_new_grid_not_created(self):
    budget_optimizer = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf,
            'create_optimization_grid',
            side_effect=budget_optimizer.create_optimization_grid,
            autospec=True,
        )
    )
    # Set larger gtol to avoid timeouts.
    gtol = 0.01
    grid = budget_optimizer.create_optimization_grid(gtol=gtol)
    budget_optimizer.optimize(optimization_grid=grid, gtol=gtol)

    # Only called once in the test itself.
    mock_create_optimization_grid.assert_called_once()

  @parameterized.named_parameters((name, name) for name in c.PERFORMANCE_DATA)
  def test_optimize_rebuilds_grid_when_scenario_data_changes(self, field):
    budget_optimizer = self.budget_optimizer_media_and_rf
    filled_data = tensors.DataTensors().validate_and_fill_missing_data(
        required_tensors_names=c.PERFORMANCE_DATA + (c.TIME,),
        model_context=budget_optimizer._analyzer.model_context,
    )
    new_data = tensors.DataTensors(**{field: getattr(filled_data, field) * 1.1})
    grid = budget_optimizer.create_optimization_grid(
        gtol=0.01, use_optimal_frequency=False
    )
    options = dict(
        new_data=new_data,
        budget=float(np.sum(grid.historical_spend)),
        gtol=0.01,
        use_optimal_frequency=False,
        spend_constraint_lower=0.1,
        spend_constraint_upper=0.1,
    )
    with self.assertWarnsRegex(UserWarning, 'different scenario data'):
      reused = budget_optimizer.optimize(optimization_grid=grid, **options)
    fresh = budget_optimizer.optimize(**options)

    self.assertIsNot(reused.optimization_grid, grid)
    xr.testing.assert_allclose(reused.optimized_data, fresh.optimized_data)
    xr.testing.assert_allclose(
        reused.optimization_grid.grid_dataset,
        fresh.optimization_grid.grid_dataset,
    )

  def test_optimize_rebuilds_scenario_grid_for_historical_data(self):
    budget_optimizer = self.budget_optimizer_media_and_rf
    new_data = tensors.DataTensors(
        media=self.meridian_media_and_rf.media_tensors.media * 1.1
    )
    grid = budget_optimizer.create_optimization_grid(
        new_data=new_data, gtol=0.01, use_optimal_frequency=False
    )
    with self.assertWarnsRegex(UserWarning, 'different scenario data'):
      result = budget_optimizer.optimize(
          optimization_grid=grid, gtol=0.01, use_optimal_frequency=False
      )
    self.assertIsNot(result.optimization_grid, grid)

  def test_optimize_reuses_grid_with_equivalent_explicit_data(self):
    budget_optimizer = self.budget_optimizer_media_and_rf
    grid = budget_optimizer.create_optimization_grid(gtol=0.01)
    filled_data = tensors.DataTensors().validate_and_fill_missing_data(
        required_tensors_names=c.PERFORMANCE_DATA + (c.TIME,),
        model_context=budget_optimizer._analyzer.model_context,
    )
    result = budget_optimizer.optimize(
        optimization_grid=grid, new_data=filled_data, gtol=0.01
    )
    self.assertIs(result.optimization_grid, grid)

  def test_optimize_rebuilds_grid_without_scenario_fingerprint(self):
    budget_optimizer = self.budget_optimizer_media_and_rf
    grid = dataclasses.replace(
        budget_optimizer.create_optimization_grid(gtol=0.01),
        _data_fingerprint=None,
    )
    with self.assertWarnsRegex(UserWarning, 'no scenario data fingerprint'):
      result = budget_optimizer.optimize(optimization_grid=grid, gtol=0.01)
    self.assertIsNot(result.optimization_grid, grid)

  def test_optimize_with_different_date_types_grid_reuses_grid(self):
    budget_optimizer = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid = self.enter_context(
        mock.patch.object(
            budget_optimizer,
            'create_optimization_grid',
            side_effect=budget_optimizer.create_optimization_grid,
            autospec=True,
        )
    )
    # Set larger gtol to avoid timeouts.
    gtol = 0.01
    grid = budget_optimizer.create_optimization_grid(
        start_date=datetime.date(2021, 5, 17),
        end_date=datetime.date(2021, 6, 14),
        gtol=gtol,
    )
    budget_optimizer.optimize(
        optimization_grid=grid,
        start_date='2021-05-17',
        end_date='2021-06-14',
        gtol=gtol,
    )

    # Only called once in the test itself.
    mock_create_optimization_grid.assert_called_once()

  @parameterized.named_parameters(
      dict(
          testcase_name='grid_none_dates_optimize_first_last_dates',
          grid_start_date=None,
          grid_end_date=None,
          optimize_start_date='2021-01-25',
          optimize_end_date='2022-01-17',
      ),
      dict(
          testcase_name='grid_first_last_dates_optimize_none_dates',
          grid_start_date='2021-01-25',
          grid_end_date='2022-01-17',
          optimize_start_date=None,
          optimize_end_date=None,
      ),
      dict(
          testcase_name='grid_first_date_optimize_none_start_date',
          grid_start_date='2021-01-25',
          grid_end_date='2021-06-14',
          optimize_start_date=None,
          optimize_end_date='2021-06-14',
      ),
      dict(
          testcase_name='grid_none_start_date_optimize_first_date',
          grid_start_date=None,
          grid_end_date='2021-06-14',
          optimize_start_date='2021-01-25',
          optimize_end_date='2021-06-14',
      ),
      dict(
          testcase_name='grid_last_date_optimize_none_end_date',
          grid_start_date='2021-05-17',
          grid_end_date='2022-01-17',
          optimize_start_date='2021-05-17',
          optimize_end_date=None,
      ),
      dict(
          testcase_name='grid_none_end_date_optimize_last_date',
          grid_start_date='2021-05-17',
          grid_end_date=None,
          optimize_start_date='2021-05-17',
          optimize_end_date='2022-01-17',
      ),
  )
  def test_optimize_with_first_last_dates_or_none_reuses_grid(
      self,
      grid_start_date,
      grid_end_date,
      optimize_start_date,
      optimize_end_date,
  ):
    budget_optimizer = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid = self.enter_context(
        mock.patch.object(
            budget_optimizer,
            'create_optimization_grid',
            side_effect=budget_optimizer.create_optimization_grid,
            autospec=True,
            spec_set=True,
        )
    )
    # Set larger gtol to avoid timeouts.
    gtol = 0.01
    grid = budget_optimizer.create_optimization_grid(
        start_date=grid_start_date,
        end_date=grid_end_date,
        gtol=gtol,
    )
    budget_optimizer.optimize(
        optimization_grid=grid,
        start_date=optimize_start_date,
        end_date=optimize_end_date,
        gtol=gtol,
    )

    # Only called once in the test itself.
    mock_create_optimization_grid.assert_called_once()

  @parameterized.named_parameters(
      dict(
          testcase_name='grid_none_dates_optimize_first_last_dates',
          grid_start_date=None,
          grid_end_date=None,
          optimize_start_date='2025-03-31',
          optimize_end_date='2025-04-28',
      ),
      dict(
          testcase_name='grid_first_last_dates_optimize_none_dates',
          grid_start_date='2025-03-31',
          grid_end_date='2025-04-28',
          optimize_start_date=None,
          optimize_end_date=None,
      ),
  )
  def test_optimize_with_first_last_dates_or_none_new_data_reuses_grid(
      self,
      grid_start_date,
      grid_end_date,
      optimize_start_date,
      optimize_end_date,
  ):
    new_times = [
        '2025-03-31',
        '2025-04-07',
        '2025-04-14',
        '2025-04-21',
        '2025-04-28',
    ]
    new_data = tensors.DataTensors(
        media=self.meridian_media_and_rf.media_tensors.media[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        reach=self.meridian_media_and_rf.rf_tensors.reach[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        frequency=self.meridian_media_and_rf.rf_tensors.frequency[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        media_spend=self.meridian_media_and_rf.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
            ..., -5:, :
        ],
        rf_spend=self.meridian_media_and_rf.rf_tensors.rf_spend[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=self.meridian_media_and_rf.revenue_per_kpi[..., -5:],  # pyrefly: ignore[unsupported-operation]
        time=new_times,
    )
    budget_optimizer = self.budget_optimizer_media_and_rf
    mock_create_optimization_grid = self.enter_context(
        mock.patch.object(
            budget_optimizer,
            'create_optimization_grid',
            side_effect=budget_optimizer.create_optimization_grid,
            autospec=True,
            spec_set=True,
        )
    )
    # Set larger gtol to avoid timeouts.
    gtol = 0.01
    grid = budget_optimizer.create_optimization_grid(
        new_data=new_data,
        start_date=grid_start_date,
        end_date=grid_end_date,
        gtol=gtol,
    )
    budget_optimizer.optimize(
        new_data=new_data,
        optimization_grid=grid,
        start_date=optimize_start_date,
        end_date=optimize_end_date,
        gtol=gtol,
    )

    # Only called once in the test itself.
    mock_create_optimization_grid.assert_called_once()

  def test_optimize_with_grid_correct(self):
    # Set larger gtol to avoid timeouts.
    gtol = 0.01
    grid = self.budget_optimizer_media_and_rf.create_optimization_grid(
        gtol=gtol
    )
    opt_result_1 = self.budget_optimizer_media_and_rf.optimize(
        optimization_grid=grid, gtol=gtol
    )
    opt_result_2 = self.budget_optimizer_media_and_rf.optimize(gtol=gtol)

    _verify_actual_vs_expected_budget_data(
        opt_result_1.optimized_data, opt_result_2.optimized_data
    )
    _verify_actual_vs_expected_budget_data(
        opt_result_1.nonoptimized_data, opt_result_2.nonoptimized_data
    )
    _verify_actual_vs_expected_budget_data(
        opt_result_1.nonoptimized_data_with_optimal_freq,
        opt_result_2.nonoptimized_data_with_optimal_freq,
    )

  def test_optimize_reuses_nonoptimized_data_when_optimal_frequency_is_none(
      self,
  ):
    gtol = 0.01
    grid = self.budget_optimizer_media_only.create_optimization_grid(gtol=gtol)
    self.assertIsNone(grid.optimal_frequency)
    with mock.patch.object(
        self.budget_optimizer_media_only,
        '_create_budget_dataset',
        wraps=self.budget_optimizer_media_only._create_budget_dataset,
    ) as mock_create_dataset:
      opt_result = self.budget_optimizer_media_only.optimize(
          optimization_grid=grid, gtol=gtol
      )
    self.assertEqual(mock_create_dataset.call_count, 2)
    self.assertIs(
        opt_result.nonoptimized_data_with_optimal_freq,
        opt_result.nonoptimized_data,
    )

  def test_optimize_with_wrong_granularity_raises_warning(self):
    grid = self.budget_optimizer_media_and_rf.create_optimization_grid(
        budget=10_000
    )
    with self.assertWarnsRegex(
        UserWarning,
        'Optimization accuracy may suffer owing to budget level differences.'
        ' Consider creating a new grid with smaller `gtol` if you intend to'
        ' shrink total budget significantly across optimization runs.'
        ' It is only a problem when you use a much smaller budget, '
        ' for which the intended step size is smaller.',
    ):
      self.budget_optimizer_media_and_rf.optimize(
          budget=100, optimization_grid=grid
      )

  def test_optimization_grid_nans_match(self):
    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'get_aggregated_spend',
            return_value=mock.MagicMock(data=np.array([100, 200, 0, 400, 0])),
        )
    )

    opt_results = self.budget_optimizer_media_and_rf.optimize(gtol=0.01)
    np.testing.assert_array_equal(
        np.isnan(opt_results.optimization_grid.spend_grid),
        np.isnan(opt_results.optimization_grid.incremental_outcome_grid),
    )

  def test_grid_search_with_target_roi_correct(self):
    spend = (
        self.budget_optimizer_media_and_rf.create_optimization_grid().optimize(
            scenario=optimizer.FlexibleBudgetScenario(
                target_metric=c.ROI, target_value=1.0
            )
        )
    )
    expected_optimal_spend = np.array([624, 585, 543, 577, 615])

    np.testing.assert_array_equal(spend.optimized, expected_optimal_spend)

  def test_grid_search_skips_step_exceeding_budget_and_continues(self):
    # The highest-ROI step (ch1 jumping straight to 300) exceeds the budget of
    # 200. The search should discard that step and continue allocating the
    # remaining budget to smaller steps, rather than stopping with the entire
    # budget unspent.
    channels = np.array(['ch1', 'ch2'])
    coords = {
        c.GRID_SPEND_INDEX: np.arange(0, 4),
        c.CHANNEL: channels,
    }
    dims = [c.GRID_SPEND_INDEX, c.CHANNEL]
    spend_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [100.0, 100.0],
            [200.0, 200.0],
            [300.0, 300.0],
        ]),
        coords=coords,
        dims=dims,
    )
    incremental_outcome_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [0.0, 150.0],
            [0.0, 250.0],
            [900.0, 300.0],
        ]),
        coords=coords,
        dims=dims,
    )
    grid = optimizer.OptimizationGrid(
        historical_spend=np.zeros(len(channels)),
        use_kpi=False,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.1,
        round_factor=-2,
        optimal_frequency=None,
        selected_times=None,
        _grid_dataset=xr.Dataset({
            c.SPEND_GRID: spend_grid,
            c.INCREMENTAL_OUTCOME_GRID: incremental_outcome_grid,
        }),
    )

    optimal_spend = grid._grid_search(
        spend_grid=spend_grid,
        incremental_outcome_grid=incremental_outcome_grid,
        scenario=optimizer.FixedBudgetScenario(total_budget=200),
    )

    np.testing.assert_array_equal(optimal_spend, np.array([0, 200]))

  def test_grid_search_preserves_ordering_of_small_marginal_rois(self):
    # Large-unit currency spend with a small KPI outcome yields marginal ROIs
    # around 1e-8. ch2's marginal ROI (~1.27e-8) is about twice ch1's
    # (~6.5e-9); both would round to 1e-8 with a fixed 8-decimal precision,
    # which would tie them and pick ch1.
    channels = np.array(['ch1', 'ch2'])
    coords = {
        c.GRID_SPEND_INDEX: np.arange(0, 3),
        c.CHANNEL: channels,
    }
    dims = [c.GRID_SPEND_INDEX, c.CHANNEL]
    spend_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [2e7, 2e7],
            [4e7, 4e7],
        ]),
        coords=coords,
        dims=dims,
    )
    incremental_outcome_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [0.1301, 0.2534],
            [0.2, 0.3],
        ]),
        coords=coords,
        dims=dims,
    )
    grid = optimizer.OptimizationGrid(
        historical_spend=np.zeros(len(channels)),
        use_kpi=True,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.5,
        round_factor=-7,
        optimal_frequency=None,
        selected_times=None,
        _grid_dataset=xr.Dataset({
            c.SPEND_GRID: spend_grid,
            c.INCREMENTAL_OUTCOME_GRID: incremental_outcome_grid,
        }),
    )

    optimal_spend = grid._grid_search(
        spend_grid=spend_grid,
        incremental_outcome_grid=incremental_outcome_grid,
        scenario=optimizer.FixedBudgetScenario(total_budget=2e7),
    )

    np.testing.assert_array_equal(optimal_spend, np.array([0, 20_000_000]))

  def test_grid_search_target_roi_first_step_not_rejected_by_rounding(self):
    # The target ROI (0.9) is unattainable. The first step's ROI (1/3) rounds
    # down, so comparing the rounded step ROI against the exact total ROI would
    # reject the first step and return zero spend. The best step must be taken.
    channels = np.array(['ch1', 'ch2'])
    coords = {
        c.GRID_SPEND_INDEX: np.arange(0, 3),
        c.CHANNEL: channels,
    }
    dims = [c.GRID_SPEND_INDEX, c.CHANNEL]
    spend_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [300.0, 300.0],
            [600.0, 600.0],
        ]),
        coords=coords,
        dims=dims,
    )
    incremental_outcome_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [100.0, 0.0],
            [150.0, 0.0],
        ]),
        coords=coords,
        dims=dims,
    )
    grid = optimizer.OptimizationGrid(
        historical_spend=np.zeros(len(channels)),
        use_kpi=False,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.5,
        round_factor=-2,
        optimal_frequency=None,
        selected_times=None,
        _grid_dataset=xr.Dataset({
            c.SPEND_GRID: spend_grid,
            c.INCREMENTAL_OUTCOME_GRID: incremental_outcome_grid,
        }),
    )

    optimal_spend = grid._grid_search(
        spend_grid=spend_grid,
        incremental_outcome_grid=incremental_outcome_grid,
        scenario=optimizer.FlexibleBudgetScenario(
            target_metric=c.ROI, target_value=0.9
        ),
    )

    np.testing.assert_array_equal(optimal_spend, np.array([300, 0]))

  def test_grid_search_target_roi_continues_along_nearly_linear_curve(self):
    # The target ROI (0.9) is unattainable. ch1's response curve is linear up
    # to floating-point noise far below the grid's ROI precision, so this noise
    # must not stop the search early.
    channels = np.array(['ch1', 'ch2'])
    coords = {
        c.GRID_SPEND_INDEX: np.arange(0, 4),
        c.CHANNEL: channels,
    }
    dims = [c.GRID_SPEND_INDEX, c.CHANNEL]
    spend_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [100.0, 100.0],
            [200.0, 200.0],
            [300.0, 300.0],
        ]),
        coords=coords,
        dims=dims,
    )
    incremental_outcome_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [50.0, 0.0],
            [99.999999999, 0.0],
            [149.999999998, 0.0],
        ]),
        coords=coords,
        dims=dims,
    )
    grid = optimizer.OptimizationGrid(
        historical_spend=np.zeros(len(channels)),
        use_kpi=False,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.1,
        round_factor=-2,
        optimal_frequency=None,
        selected_times=None,
        _grid_dataset=xr.Dataset({
            c.SPEND_GRID: spend_grid,
            c.INCREMENTAL_OUTCOME_GRID: incremental_outcome_grid,
        }),
    )

    optimal_spend = grid._grid_search(
        spend_grid=spend_grid,
        incremental_outcome_grid=incremental_outcome_grid,
        scenario=optimizer.FlexibleBudgetScenario(
            target_metric=c.ROI, target_value=0.9
        ),
    )

    np.testing.assert_array_equal(optimal_spend, np.array([300, 0]))

  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_optimizer_budget_with_specified_budget(
      self, mock_incremental_outcome
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_OPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    budget = 2000

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        budget=budget, fixed_budget=True
    )

    self.assertEqual(
        optimization_results.nonoptimized_data.budget,
        budget,
    )
    self.assertFalse(
        optimization_results.nonoptimized_data.attrs[c.USE_HISTORICAL_BUDGET]
    )
    self.assertEqual(
        optimization_results.optimized_data.budget,
        budget,
    )
    self.assertFalse(
        optimization_results.optimized_data.attrs[c.USE_HISTORICAL_BUDGET]
    )

  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_budget_data_with_specified_pct_of_spend(
      self, mock_incremental_outcome
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    expected_pct_of_spend = [0.1, 0.2, 0.3, 0.3, 0.1]

    idata = (
        self.budget_optimizer_media_and_rf._analyzer.model_context.input_data
    )
    paid_channels = list(idata.get_all_paid_channels())
    pct_of_spend = idata.get_paid_channels_argument_builder()(**{
        paid_channels[0]: 0.1,
        paid_channels[1]: 0.2,
        paid_channels[2]: 0.3,
        paid_channels[3]: 0.3,
        paid_channels[4]: 0.1,
    })

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        pct_of_spend=pct_of_spend, fixed_budget=True, budget=1000
    )

    actual_spend = optimization_results.nonoptimized_data.spend
    actual_budget = optimization_results.nonoptimized_data.budget
    np.testing.assert_almost_equal(
        optimization_results.nonoptimized_data.pct_of_spend,
        expected_pct_of_spend,
        decimal=7,
    )
    np.testing.assert_array_equal(
        optimization_results.nonoptimized_data.budget,
        optimization_results.optimized_data.budget,
    )
    np.testing.assert_almost_equal(
        expected_pct_of_spend,
        actual_spend / actual_budget,
        decimal=7,
    )

  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_budget_data_with_new_data_with_specified_pct_of_spend(
      self, mock_incremental_outcome
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    expected_pct_of_spend = [0.1, 0.2, 0.3, 0.3, 0.1]

    idata = (
        self.budget_optimizer_media_and_rf._analyzer.model_context.input_data
    )
    paid_channels = list(idata.get_all_paid_channels())
    pct_of_spend = idata.get_paid_channels_argument_builder()(**{
        paid_channels[0]: 0.1,
        paid_channels[1]: 0.2,
        paid_channels[2]: 0.3,
        paid_channels[3]: 0.3,
        paid_channels[4]: 0.1,
    })

    optimization_results = self.budget_optimizer_media_and_rf.optimize(
        pct_of_spend=pct_of_spend,
        new_data=tensors.DataTensors(
            media=self.meridian_media_and_rf.media_tensors.media[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            reach=self.meridian_media_and_rf.rf_tensors.reach[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian_media_and_rf.rf_tensors.frequency[  # pyrefly: ignore[unsupported-operation]
                ..., -10:, :
            ],
            media_spend=self.meridian_media_and_rf.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -10:, :
            ],
            rf_spend=self.meridian_media_and_rf.rf_tensors.rf_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -10:, :
            ],
            revenue_per_kpi=self.meridian_media_and_rf.revenue_per_kpi[  # pyrefly: ignore[unsupported-operation]
                ..., -10:
            ],
            time=self.meridian_media_and_rf.input_data.time[
                -10:
            ].values.tolist(),
        ),
        fixed_budget=True,
        budget=1000,
    )

    actual_spend = optimization_results.nonoptimized_data.spend
    actual_budget = optimization_results.nonoptimized_data.budget
    np.testing.assert_almost_equal(
        optimization_results.nonoptimized_data.pct_of_spend,
        expected_pct_of_spend,
        decimal=7,
    )
    np.testing.assert_array_equal(
        optimization_results.nonoptimized_data.budget,
        optimization_results.optimized_data.budget,
    )
    np.testing.assert_almost_equal(
        expected_pct_of_spend,
        actual_spend / actual_budget,
        decimal=7,
    )

  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_budget_data_with_specified_pct_of_spend_size_incorrect(
      self, mock_incremental_outcome
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Percent of spend must be specified for all channels.',
    ):
      pct_of_spend = np.array([0.1, 0.2, 0.3, 0.3])
      self.budget_optimizer_media_and_rf.optimize(
          pct_of_spend=pct_of_spend, fixed_budget=True  # pyrefly: ignore[bad-argument-type]
      )

  @mock.patch.object(analyzer.Analyzer, 'incremental_outcome', autospec=True)
  def test_budget_data_with_specified_pct_of_spend_value_incorrect(
      self, mock_incremental_outcome
  ):
    mock_incremental_outcome.return_value = backend.to_tensor(
        [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
    )
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Percent of spend must sum to one.',
    ):
      pct_of_spend = np.array(
          [0.1, 0.2, 0.3, 0.3, 0.5], dtype=backend.np_float_dtype
      )
      self.budget_optimizer_media_and_rf.optimize(
          pct_of_spend=pct_of_spend, fixed_budget=True  # pyrefly: ignore[bad-argument-type]
      )

  def test_batch_size(self):
    batch_size = 500
    mock_incremental_outcome = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf._analyzer,
            'incremental_outcome',
            autospec=True,
            return_value=backend.to_tensor(
                [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
            ),
        )
    )
    self.budget_optimizer_media_and_rf.optimize(batch_size=batch_size)
    _, mock_kwargs = mock_incremental_outcome.call_args
    self.assertEqual(mock_kwargs['batch_size'], batch_size)

  def test_optimize_with_non_paid_channels_returns_correct_shape(self):
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'inference_data',
            new=property(lambda unused_self: self.inference_data_all_channels),
        )
    )
    optimization_results = self.budget_optimizer_all_channels.optimize()
    self.assertLen(
        optimization_results.spend_ratio, _N_MEDIA_CHANNELS + _N_RF_CHANNELS
    )

  def test_optimize_when_target_roi_not_met_raises_warning(self):
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'incremental_outcome',
            autospec=True,
            return_value=backend.to_tensor(
                [[_NONOPTIMIZED_INCREMENTAL_OUTCOME]], backend.float_dtype
            ),
        )
    )
    # Mock the grid to return historical spend. This ensures a finite, low ROI
    # that triggers the warning.
    mock_grid = mock.create_autospec(optimizer.OptimizationGrid, instance=True)
    mock_grid.historical_spend = _NONOPTIMIZED_SPEND
    mock_grid.optimal_frequency = None

    channels = self.input_data_media_and_rf.get_all_channels()
    spend_ds = xr.Dataset(
        coords={c.CHANNEL: channels},
        data_vars={
            c.OPTIMIZED: ([c.CHANNEL], _NONOPTIMIZED_SPEND),
            c.NON_OPTIMIZED: ([c.CHANNEL], _NONOPTIMIZED_SPEND),
        },
    )
    mock_grid.optimize.return_value = spend_ds

    self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf,
            'create_optimization_grid',
            return_value=mock_grid,
            autospec=True,
        )
    )

    with self.assertWarnsRegex(
        UserWarning, 'Target ROI constraint was not met.'
    ):
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=False, target_roi=1000
      )

  def test_optimize_when_no_warning_raised_for_roi_constraint(self):
    with warnings.catch_warnings(record=True) as w_list:
      # Ensure only warnings in the analyzer module are not captured
      warnings.filterwarnings(action='ignore', module=analyzer.__name__)
      warnings.filterwarnings(action='ignore', category=DeprecationWarning)
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=False, target_roi=1e-6
      )
      # Check that no warnings were raised
      self.assertEmpty(w_list, '\n'.join([str(w.message) for w in w_list]))

  def test_optimize_when_target_mroi_not_met_raises_warning(self):
    with self.assertWarnsRegex(
        UserWarning, 'Target marginal ROI constraint was not met.'
    ):
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=False, target_mroi=1000
      )

  def test_optimize_when_no_warning_raised_for_mroi_constraint(self):
    with warnings.catch_warnings(record=True) as w_list:
      # Ensure only warnings in the analyzer module are not captured
      warnings.filterwarnings(action='ignore', module=analyzer.__name__)
      warnings.filterwarnings(action='ignore', category=DeprecationWarning)
      self.budget_optimizer_media_and_rf.optimize(
          fixed_budget=False, target_mroi=1e-6
      )
      # Check that no warnings were raised
      self.assertEmpty(w_list, '\n'.join([str(w.message) for w in w_list]))

  def _create_grid_for_monotonicity_test(
      self, incremental_outcome_grid: np.ndarray
  ) -> optimizer.OptimizationGrid:
    channels = np.array(['ch1', 'ch2'])
    coords = {
        c.GRID_SPEND_INDEX: np.arange(0, 4),
        c.CHANNEL: channels,
    }
    dims = [c.GRID_SPEND_INDEX, c.CHANNEL]
    spend_grid = xr.DataArray(
        np.array([
            [0.0, 0.0],
            [100.0, 100.0],
            [200.0, 200.0],
            [300.0, 300.0],
        ]),
        coords=coords,
        dims=dims,
    )
    return optimizer.OptimizationGrid(
        historical_spend=np.array([100.0, 100.0]),
        use_kpi=False,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.1,
        round_factor=-2,
        optimal_frequency=None,
        selected_times=None,
        _grid_dataset=xr.Dataset(
            {
                c.SPEND_GRID: spend_grid,
                c.INCREMENTAL_OUTCOME_GRID: xr.DataArray(
                    incremental_outcome_grid, coords=coords, dims=dims
                ),
            },
            attrs={c.SPEND_STEP_SIZE: 100.0},
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='fixed_budget',
          scenario=optimizer.FixedBudgetScenario(total_budget=200),
      ),
      dict(
          testcase_name='flexible_budget_target_roi',
          scenario=optimizer.FlexibleBudgetScenario(
              target_metric=c.ROI, target_value=1.0
          ),
      ),
      dict(
          testcase_name='flexible_budget_target_mroi',
          scenario=optimizer.FlexibleBudgetScenario(
              target_metric=c.MROI, target_value=1.0
          ),
      ),
  )
  def test_grid_optimize_warns_when_response_curve_non_monotonic(
      self, scenario
  ):
    grid = self._create_grid_for_monotonicity_test(
        np.array([
            [0.0, 0.0],
            [100.0, 150.0],
            [200.0, 120.0],
            [300.0, 180.0],
        ])
    )
    with self.assertWarnsRegex(
        UserWarning,
        r'Optimizer may not find the global optimum due to non-monotonic'
        r" response curves for channels: \['ch2'\]",
    ):
      grid.optimize(
          scenario=scenario,
          spend_constraint_lower=1.0,
          spend_constraint_upper=1.0,
      )

  def test_grid_optimize_warns_when_small_consecutive_drops_accumulate(self):
    # Each individual drop is below the tolerance, but the cumulative drop from
    # the running maximum is not.
    tolerance = optimizer._MONOTONICITY_RTOL * 100.0
    grid = self._create_grid_for_monotonicity_test(
        np.array([
            [0.0, 100.0],
            [100.0, 100.0 - 0.6 * tolerance],
            [200.0, 100.0 - 1.2 * tolerance],
            [300.0, 100.0 - 1.8 * tolerance],
        ])
    )
    with self.assertWarnsRegex(
        UserWarning,
        r'Optimizer may not find the global optimum due to non-monotonic'
        r" response curves for channels: \['ch2'\]",
    ):
      grid.optimize(
          scenario=optimizer.FixedBudgetScenario(total_budget=200),
          spend_constraint_lower=1.0,
          spend_constraint_upper=1.0,
      )

  def test_grid_optimize_no_warning_when_response_curves_monotonic(self):
    grid = self._create_grid_for_monotonicity_test(
        np.array([
            [0.0, 0.0],
            [100.0, 150.0],
            [200.0, 250.0],
            [300.0, 300.0],
        ])
    )
    with warnings.catch_warnings(record=True) as w_list:
      warnings.simplefilter('always')
      grid.optimize(
          scenario=optimizer.FixedBudgetScenario(total_budget=200),
          spend_constraint_lower=1.0,
          spend_constraint_upper=1.0,
      )
    self.assertEmpty(w_list, '\n'.join([str(w.message) for w in w_list]))

  def test_grid_optimize_no_warning_when_non_monotonic_outside_bounds(self):
    # The response curve of `ch2` decreases only between spend 200 and 300,
    # which is outside the optimization bounds [0, 200].
    grid = self._create_grid_for_monotonicity_test(
        np.array([
            [0.0, 0.0],
            [100.0, 150.0],
            [200.0, 250.0],
            [300.0, 200.0],
        ])
    )
    with warnings.catch_warnings(record=True) as w_list:
      warnings.simplefilter('always')
      grid.optimize(
          scenario=optimizer.FixedBudgetScenario(total_budget=200),
          spend_constraint_lower=1.0,
          spend_constraint_upper=1.0,
      )
    self.assertEmpty(w_list, '\n'.join([str(w.message) for w in w_list]))

  @parameterized.named_parameters(
      dict(
          testcase_name='posterior_optimize',
          use_posterior=True,
          use_create_optimization_grid=False,
      ),
      dict(
          testcase_name='prior_optimize',
          use_posterior=False,
          use_create_optimization_grid=False,
      ),
      dict(
          testcase_name='posterior_create_optimization_grid',
          use_posterior=True,
          use_create_optimization_grid=True,
      ),
      dict(
          testcase_name='prior_create_optimization_grid',
          use_posterior=False,
          use_create_optimization_grid=True,
      ),
  )
  def test_optimize_warns_when_slope_m_greater_than_one(
      self, use_posterior, use_create_optimization_grid
  ):
    dist_type = c.POSTERIOR if use_posterior else c.PRIOR
    dist = getattr(self.inference_data_media_and_rf, dist_type)
    slope_m = dist[c.SLOPE_M].copy()
    slope_m.values[..., 0] = 1.5
    dist[c.SLOPE_M] = slope_m

    with self.assertWarnsRegex(
        UserWarning,
        'Optimizer may not find the global optimum due to potentially'
        f' non-concave response curves: the {dist_type} distribution of'
        ' `slope_m` contains values greater than 1.',
    ):
      if use_create_optimization_grid:
        self.budget_optimizer_media_and_rf.create_optimization_grid(
            use_posterior=use_posterior
        )
      else:
        self.budget_optimizer_media_and_rf.optimize(
            use_posterior=use_posterior
        )

  def test_optimize_no_slope_m_warning_when_slope_m_at_most_one(self):
    dist = getattr(self.inference_data_media_and_rf, c.POSTERIOR)
    slope_m = dist[c.SLOPE_M].copy()
    slope_m.values[...] = 1.0
    dist[c.SLOPE_M] = slope_m

    with warnings.catch_warnings(record=True) as w_list:
      warnings.simplefilter('always')
      self.budget_optimizer_media_and_rf.optimize()
    self.assertEmpty([
        str(w.message)
        for w in w_list
        if 'non-concave response curves' in str(w.message)
    ])

  def test_optimize_no_slope_m_warning_for_linear_media_channels(self):
    dist = getattr(self.inference_data_media_and_rf, c.POSTERIOR)
    slope_m = dist[c.SLOPE_M].copy()
    slope_m.values[...] = 1.5
    dist[c.SLOPE_M] = slope_m
    meridian = model.Meridian(
        input_data=self.input_data_media_and_rf,
        model_spec=spec.ModelSpec(saturation_spec=c.NONE),
    )
    budget_optimizer = optimizer.BudgetOptimizer(meridian)

    with warnings.catch_warnings(record=True) as w_list:
      warnings.simplefilter('always')
      budget_optimizer.optimize()
    self.assertEmpty([
        str(w.message)
        for w in w_list
        if 'non-concave response curves' in str(w.message)
    ])

  def test_get_response_curves_new_times_data_correct(self):
    ctx = self.budget_optimizer_media_and_rf._analyzer.model_context
    max_lag = ctx.model_spec.max_lag
    n_new_times = 15
    total_times = max_lag + n_new_times
    new_data_end_date = ctx.input_data.time.values[-1]
    selected_times_start_date = ctx.input_data.time.values[-n_new_times]
    selected_times = ctx.input_data.time.values[-n_new_times:].tolist()

    new_data_times = ctx.input_data.time.values[-total_times:].tolist()
    new_data = tensors.DataTensors(
        media=ctx.media_tensors.media[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        media_spend=ctx.media_tensors.media_spend[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        reach=ctx.rf_tensors.reach[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        frequency=ctx.rf_tensors.frequency[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        rf_spend=ctx.rf_tensors.rf_spend[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=ctx.revenue_per_kpi[..., -total_times:],  # pyrefly: ignore[unsupported-operation]
        time=new_data_times,
    )

    with mock.patch.object(
        analyzer.Analyzer,
        'response_curves',
        wraps=self.budget_optimizer_media_and_rf._analyzer.response_curves,
    ) as mock_response_curves:
      # Create OptimizationResults with new_data and selected_times
      optimization_results_new_data = (
          self.budget_optimizer_media_and_rf.optimize(
              new_data=new_data,
              start_date=selected_times_start_date,
              end_date=new_data_end_date,
          )
      )
      optimization_results_new_data.get_response_curves()
      mock_response_curves.assert_called_once()
      _, kwargs = mock_response_curves.call_args
      kwargs_new_data_times = (
          np.asarray(kwargs['new_data'].time).astype(str).tolist()
      )
      self.assertEqual(kwargs_new_data_times, new_data_times)
      self.assertEqual(
          kwargs['selected_times'],
          selected_times,
      )

      mock_response_curves.reset_mock()

      # Create OptimizationResults with old data and selected_times
      optimization_results_old_data = (
          self.budget_optimizer_media_and_rf.optimize(
              start_date=selected_times_start_date,
              end_date=new_data_end_date,
          )
      )
      optimization_results_old_data.get_response_curves()
      mock_response_curves.assert_called_once()
      _, kwargs = mock_response_curves.call_args
      self.assertEqual(kwargs['selected_times'], selected_times)

  def test_create_budget_dataset_selected_geos_correct(self):
    selected_geos = self.budget_optimizer_media_and_rf._analyzer.model_context.input_data.geo.values.tolist()[
        :2
    ]
    with mock.patch.object(
        self.budget_optimizer_media_and_rf,
        '_create_budget_dataset',
        autospec=True,
        wraps=self.budget_optimizer_media_and_rf._create_budget_dataset,
    ) as mock_create_budget_dataset:
      self.budget_optimizer_media_and_rf.optimize(selected_geos=selected_geos)
      self.assertLen(
          mock_create_budget_dataset.call_args_list,
          3,
          'Expected create_budget_dataset to be called 3 times.',
      )
      for _, kwargs in mock_create_budget_dataset.call_args_list:
        self.assertEqual(
            kwargs['selected_geos'],
            selected_geos,
        )

  def test_get_response_curves_selected_geos_correct(self):
    selected_geos = self.budget_optimizer_media_and_rf._analyzer.model_context.input_data.geo.values.tolist()[
        :2
    ]
    with mock.patch.object(
        analyzer.Analyzer,
        'response_curves',
        wraps=self.budget_optimizer_media_and_rf._analyzer.response_curves,
    ) as mock_response_curves:
      # Create OptimizationResults with selected_geos
      optimization_results = self.budget_optimizer_media_and_rf.optimize(
          selected_geos=selected_geos
      )

      optimization_results.get_response_curves()
      mock_response_curves.assert_called_once()
      _, kwargs = mock_response_curves.call_args
      self.assertEqual(kwargs['selected_geos'], selected_geos)

  @parameterized.named_parameters(
      dict(
          testcase_name='default_adstock_first',
          hill_before_adstock=False,
          saturation_spec=c.HILL,
          use_posterior=True,
          use_kpi=False,
          selected_geos=None,
          selected_times=None,
          batch_size=100,
      ),
      dict(
          testcase_name='hill_before_adstock',
          hill_before_adstock=True,
          saturation_spec=c.HILL,
          use_posterior=True,
          use_kpi=False,
          selected_geos=None,
          selected_times=None,
          batch_size=100,
      ),
      dict(
          testcase_name='mixed_saturation_spec',
          hill_before_adstock=False,
          saturation_spec={'ch_0': c.HILL, 'ch_1': c.NONE, 'ch_2': c.HILL},
          use_posterior=True,
          use_kpi=False,
          selected_geos=None,
          selected_times=None,
          batch_size=100,
      ),
      dict(
          testcase_name='selected_geos_times_prior_kpi_batched',
          hill_before_adstock=False,
          saturation_spec=c.HILL,
          use_posterior=False,
          use_kpi=True,
          selected_geos=['geo_0', 'geo_2'],
          selected_times=['2021-02-01', '2021-02-08', '2021-02-15'],
          batch_size=3,
      ),
  )
  def test_compute_media_incremental_outcome_grid_matches_incremental_outcome(
      self,
      hill_before_adstock: bool,
      saturation_spec: str | Mapping[str, str],
      use_posterior: bool,
      use_kpi: bool,
      selected_geos: list[str] | None,
      selected_times: list[str] | None,
      batch_size: int,
  ):
    meridian_model = model.Meridian(
        input_data=self.input_data_media_and_rf,
        model_spec=spec.ModelSpec(
            hill_before_adstock=hill_before_adstock,
            saturation_spec=saturation_spec,
        ),
    )
    budget_optimizer = optimizer.BudgetOptimizer(meridian_model)
    multipliers_grid = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.8, 1.0, 1.0, 1.0],
        [1.0, 1.2, np.nan, 1.0, 1.0],
        [1.5, np.nan, np.nan, 1.0, 1.0],
        [np.nan, np.nan, np.nan, 1.0, 1.0],
    ])
    filled_data = tensors.DataTensors().validate_and_fill_missing_data(
        required_tensors_names=c.PAID_DATA,
        model_context=budget_optimizer._analyzer.model_context,
    )
    grid_kwargs = dict(
        multipliers_grid=multipliers_grid,
        filled_data=filled_data,
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_posterior=use_posterior,
        use_kpi=use_kpi,
        batch_size=batch_size,
    )
    actual = budget_optimizer._compute_media_incremental_outcome_grid(
        **grid_kwargs
    )
    actual_per_row = (
        budget_optimizer._compute_media_incremental_outcome_grid_per_row(
            **grid_kwargs
        )
    )

    n_media_channels = budget_optimizer._analyzer.model_context.n_media_channels
    expected = np.full((len(multipliers_grid), n_media_channels), np.nan)
    for idx in range(len(multipliers_grid)):
      multiplier_row = backend.to_tensor(
          np.nan_to_num(multipliers_grid[idx, :n_media_channels], nan=0.0),
          dtype=backend.float_dtype,
      )
      row_outcome = np.mean(
          np.asarray(
              budget_optimizer._analyzer.incremental_outcome(
                  use_posterior=use_posterior,
                  new_data=tensors.DataTensors(
                      media=multiplier_row * filled_data.media,  # pyrefly: ignore[unsupported-operation]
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
          )[..., :n_media_channels],
          axis=(0, 1),
      )
      expected[idx] = np.where(
          np.isnan(multipliers_grid[idx, :n_media_channels]),
          np.nan,
          row_outcome,
      )

    np.testing.assert_array_equal(actual[0], np.zeros(n_media_channels))
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(actual_per_row, expected, rtol=1e-4, atol=1e-3)


class OptimizerPlotsTest(parameterized.TestCase):

  def setUp(self):
    super(OptimizerPlotsTest, self).setUp()
    mock_data = mock.create_autospec(input_data.InputData, instance=True)
    mock_time = analysis_test_utils.generate_selected_times('2020-01-05', 52)
    type(mock_data).time = mock.PropertyMock(
        return_value=xr.DataArray(data=mock_time, coords=dict(time=mock_time))
    )
    meridian = mock.create_autospec(
        model.Meridian, instance=True, input_data=mock_data
    )
    meridian.model_context = mock.create_autospec(
        context.ModelContext, instance=True, input_data=mock_data
    )
    n_times = 149
    n_geos = 10
    self.revenue_per_kpi = data_test_utils.constant_revenue_per_kpi(
        n_geos=n_geos, n_times=n_times, value=1.0
    )
    # TODO: Remove mocking `Meridian` class.
    meridian.input_data.kpi_type = c.REVENUE
    meridian.input_data.revenue_per_kpi = self.revenue_per_kpi
    meridian.rf_tensors.rf_impressions = mock.create_autospec(
        backend.Tensor, instance=True, shape=(n_geos, n_times, _N_RF_CHANNELS)
    )

    meridian.model_context.input_data.kpi_type = c.REVENUE
    meridian.model_context.input_data.revenue_per_kpi = self.revenue_per_kpi
    meridian.model_context.rf_tensors.rf_impressions = mock.create_autospec(
        backend.Tensor, instance=True, shape=(n_geos, n_times, _N_RF_CHANNELS)
    )

    self.meridian = meridian
    self.budget_optimizer = optimizer.BudgetOptimizer(meridian)
    self.optimization_grid = optimizer.OptimizationGrid(
        _grid_dataset=mock.MagicMock(),
        historical_spend=np.array([0, 0, 0]),
        use_kpi=False,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.1,
        round_factor=1,
        optimal_frequency=None,
        selected_times=self.meridian.expand_selected_time_dims(),
    )
    self.sample_non_optimized_data = _get_sample_non_optimized_data(
        is_revenue_kpi=True
    )
    self.sample_optimized_data = _get_sample_optimized_data(is_revenue_kpi=True)

    self.optimization_results = optimizer.OptimizationResults(
        meridian=self.budget_optimizer._meridian,
        analyzer=self.budget_optimizer._analyzer,
        spend_ratio=np.array([1.0, 1.0, 1.0]),
        spend_bounds=(
            np.array([0.7, 0.5, 0.7]),
            np.array([1.3]),
        ),
        _nonoptimized_data=self.sample_non_optimized_data,
        _nonoptimized_data_with_optimal_freq=self.sample_non_optimized_data,
        _optimized_data=self.sample_optimized_data,
        _optimization_grid=self.optimization_grid,
    )

    spend_multiplier = np.arange(0, 2, 0.01)
    self.mock_response_curves = self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'response_curves',
            return_value=analysis_test_utils.generate_response_curve_data(
                n_channels=3, spend_multiplier=spend_multiplier  # pyrefly: ignore[bad-argument-type]
            ),
            autospec=True,
        )
    )

  @parameterized.parameters([True, False])
  def test_outcome_waterfall_chart_data_correct(self, is_vertical: bool):
    plot = self.optimization_results.plot_incremental_outcome_delta(
        is_vertical=is_vertical
    )
    df = plot.data
    self.assertEqual(list(df.columns), [c.CHANNEL, c.INCREMENTAL_OUTCOME])
    self.assertEqual(
        list(df.channel),
        ['non_optimized', 'channel 2', 'channel 0', 'channel 1', 'optimized'],
    )

  @parameterized.parameters([True, False])
  def test_outcome_waterfall_chart_correct_config(self, is_vertical: bool):
    plot = self.optimization_results.plot_incremental_outcome_delta(
        is_vertical=is_vertical
    )
    config = plot.config.to_dict()
    self.assertEqual(
        config['axis'],
        {
            'labelColor': c.GREY_700,
            'labelFont': c.FONT_ROBOTO,
            'labelFontSize': c.AXIS_FONT_SIZE,
            'titleColor': c.GREY_700,
            'titleFont': c.FONT_ROBOTO,
            'titleFontSize': c.AXIS_FONT_SIZE,
            'titleFontWeight': 'normal',
        },
    )
    self.assertEqual(config['view'], {'strokeOpacity': 0})

  @parameterized.named_parameters(
      dict(
          testcase_name='vertical',
          is_vertical=True,
          text_mark_props={
              'dy': -20,
              'baseline': 'top',
          },
      ),
      dict(
          testcase_name='horizontal',
          is_vertical=False,
          text_mark_props={
              'dx': 5,
              'align': 'left',
              'baseline': 'middle',
          },
      ),
  )
  def test_outcome_waterfall_chart_correct_mark(
      self, is_vertical: bool, text_mark_props: dict[str, Any]
  ):
    plot = self.optimization_results.plot_incremental_outcome_delta(
        is_vertical=is_vertical
    )
    self.assertEqual(
        plot.layer[0].mark.to_dict(),
        {
            'clip': True,
            'cornerRadius': c.CORNER_RADIUS,
            'size': c.BAR_SIZE,
            'type': 'bar',
        },
    )
    self.assertEqual(
        plot.layer[1].mark.to_dict(),
        {
            'color': c.GREY_800,
            'fontSize': c.AXIS_FONT_SIZE,
            'type': 'text',
            **text_mark_props,
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='vertical',
          is_vertical=True,
          quantitative_axis='y',
          quantitative_axis_title_props=formatter.Y_AXIS_TITLE_CONFIG,
      ),
      dict(
          testcase_name='horizontal',
          is_vertical=False,
          quantitative_axis='x',
          quantitative_axis_title_props=formatter.X_AXIS_TITLE_CONFIG,
      ),
  )
  def test_outcome_waterfall_chart_correct_bar_encoding(
      self,
      is_vertical: bool,
      quantitative_axis: str,
      quantitative_axis_title_props: dict[str, Any],
  ):
    plot = self.optimization_results.plot_incremental_outcome_delta(
        is_vertical=is_vertical
    )
    encoding = plot.layer[0].encoding.to_dict()
    self.assertEqual(
        encoding['color'],
        {
            'condition': [
                {
                    'value': c.BLUE_500,
                    'test': (
                        f"datum.channel === '{c.NON_OPTIMIZED}' ||"
                        f" datum.channel === '{c.OPTIMIZED}'"
                    ),
                },
                {'value': c.RED_300, 'test': 'datum.incremental_outcome < 0'},
            ],
            'value': c.CYAN_400,
        },
    )
    self.assertEqual(
        encoding[quantitative_axis],
        {
            'axis': {
                'domain': False,
                'labelExpr': "replace(format(datum.value, '.3~s'), 'G', 'B')",
                'labelPadding': c.PADDING_10,
                'tickCount': 5,
                'ticks': False,
                'title': summary_text.INC_REVENUE_LABEL,
                **quantitative_axis_title_props,
            },
            'field': 'prev_sum',
            'scale': {'domain': [690.0, 840.0]},
            'type': 'quantitative',
        },
    )
    self.assertEqual(
        encoding[f'{quantitative_axis}2'], {'field': 'sum_outcome'}
    )
    self.assertEqual(
        encoding['tooltip'],
        [
            {'field': c.CHANNEL, 'type': 'nominal'},
            {'field': c.INCREMENTAL_OUTCOME, 'type': 'quantitative'},
        ],
    )
    self.assertEqual(
        plot.title.text,
        summary_text.OUTCOME_DELTA_CHART_TITLE.format(outcome=c.REVENUE),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='vertical',
          is_vertical=True,
          channel_axis='x',
          quantitative_axis='y',
          channel_axis_props={'labelAngle': -45},
      ),
      dict(
          testcase_name='horizontal',
          is_vertical=False,
          channel_axis='y',
          quantitative_axis='x',
          channel_axis_props={},
      ),
  )
  def test_outcome_waterfall_chart_correct_text_encoding(
      self,
      is_vertical: bool,
      channel_axis: str,
      quantitative_axis: str,
      channel_axis_props: dict[str, Any],
  ):
    plot = self.optimization_results.plot_incremental_outcome_delta(
        is_vertical=is_vertical
    )
    encoding = plot.layer[1].encoding.to_dict()
    text = encoding['text']
    self.assertEqual(
        encoding[channel_axis],
        {
            'axis': {
                'domainColor': c.GREY_300,
                'labelPadding': c.PADDING_10,
                'ticks': False,
                **channel_axis_props,
            },
            'field': c.CHANNEL,
            'scale': {'paddingOuter': c.SCALED_PADDING},
            'sort': None,
            'title': None,
            'type': 'nominal',
        },
    )
    self.assertEqual(text, {'field': 'calc_amount', 'type': 'nominal'})
    self.assertEqual(
        encoding[quantitative_axis],
        {'field': 'text_pos', 'type': 'quantitative'},
    )

  def test_budget_allocation_optimized_data(self):
    plot = self.optimization_results.plot_budget_allocation()
    df = plot.data
    self.assertEqual(list(df.columns), [c.CHANNEL, c.SPEND])
    self.assertEqual(df.channel.size, 3)
    self.assertEqual(
        list(df.spend), list(self.sample_optimized_data.spend.values)
    )

  def test_budget_allocation_nonoptimized_data(self):
    plot = self.optimization_results.plot_budget_allocation(optimized=False)
    df = plot.data
    self.assertEqual(
        list(df.spend), list(self.sample_non_optimized_data.spend.values)
    )

  def test_budget_allocation_correct_encoding(self):
    plot = self.optimization_results.plot_budget_allocation()
    encoding = plot.encoding.to_dict()
    config = plot.config.to_dict()
    mark = plot.mark.to_dict()

    self.assertEqual(
        encoding,
        {
            'color': {
                'field': c.CHANNEL,
                'legend': {
                    'offset': -25,
                    'rowPadding': c.PADDING_10,
                    'title': None,
                },
                'type': 'nominal',
            },
            'theta': {'field': c.SPEND, 'type': 'quantitative'},
        },
    )
    self.assertEqual(config, {'view': {'stroke': None}})
    self.assertEqual(mark, {'padAngle': 0.02, 'tooltip': True, 'type': 'arc'})
    self.assertEqual(plot.title.text, summary_text.SPEND_ALLOCATION_CHART_TITLE)

  @parameterized.parameters([True, False])
  def test_plot_spend_delta_correct_data(self, is_vertical: bool):
    plot = self.optimization_results.plot_spend_delta(is_vertical=is_vertical)
    df = plot.data
    self.assertEqual(list(df.columns), [c.CHANNEL, c.SPEND])
    self.assertEqual(
        list(df.channel),
        [
            'channel 2',
            'channel 1',
            'channel 0',
        ],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='vertical',
          is_vertical=True,
          expected_width=formatter.bar_chart_width(5),  # n_channels + 2
          expected_height=400,
      ),
      dict(
          testcase_name='horizontal',
          is_vertical=False,
          expected_width=600,
          expected_height=formatter.bar_chart_width(5),  # n_channels + 2
      ),
  )
  def test_plot_spend_delta_correct_config(
      self, is_vertical: bool, expected_width: int, expected_height: int
  ):
    plot = self.optimization_results.plot_spend_delta(is_vertical=is_vertical)
    axis_config = plot.config.axis.to_dict()
    view_config = plot.config.view.to_dict()

    self.assertEqual(axis_config, formatter.TEXT_CONFIG)
    self.assertEqual(view_config, {'stroke': None})
    self.assertEqual(plot.width, expected_width)
    self.assertEqual(plot.height, expected_height)

  @parameterized.named_parameters(
      dict(
          testcase_name='vertical',
          is_vertical=True,
          text_mark_props={'baseline': 'top', 'dy': -20},
      ),
      dict(
          testcase_name='horizontal',
          is_vertical=False,
          text_mark_props={'baseline': 'middle', 'dx': 5, 'align': 'left'},
      ),
  )
  def test_plot_spend_delta_correct_mark(
      self,
      is_vertical: bool,
      text_mark_props: dict[str, Any],
  ):
    plot = self.optimization_results.plot_spend_delta(is_vertical=is_vertical)
    bar_mark = plot.layer[0].mark.to_dict()
    text_mark = plot.layer[1].mark.to_dict()
    self.assertEqual(
        bar_mark,
        {
            'cornerRadiusEnd': c.CORNER_RADIUS,
            'size': c.BAR_SIZE,
            'tooltip': True,
            'type': 'bar',
        },
    )
    self.assertEqual(
        text_mark,
        {
            'color': c.GREY_800,
            'fontSize': c.AXIS_FONT_SIZE,
            'type': 'text',
            **text_mark_props,
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='vertical',
          is_vertical=True,
          channel_axis='x',
          quantitative_axis='y',
          channel_axis_props={'labelAngle': -45},
          quantitative_axis_title_props=formatter.Y_AXIS_TITLE_CONFIG,
      ),
      dict(
          testcase_name='horizontal',
          is_vertical=False,
          channel_axis='y',
          quantitative_axis='x',
          channel_axis_props={},
          quantitative_axis_title_props=formatter.X_AXIS_TITLE_CONFIG,
      ),
  )
  def test_plot_spend_delta_correct_bar_encoding(
      self,
      is_vertical: bool,
      channel_axis: str,
      quantitative_axis: str,
      channel_axis_props: dict[str, Any],
      quantitative_axis_title_props: dict[str, Any],
  ):
    plot = self.optimization_results.plot_spend_delta(is_vertical=is_vertical)
    encoding = plot.layer[0].encoding.to_dict()
    self.assertEqual(
        encoding['color'],
        {
            'condition': {'test': '(datum.spend > 0)', 'value': c.CYAN_400},
            'value': c.RED_300,
        },
    )
    self.assertEqual(
        encoding[channel_axis],
        {
            'axis': {
                'title': None,
                **formatter.AXIS_CONFIG,
                **channel_axis_props,
            },
            'field': c.CHANNEL,
            'scale': {'padding': c.BAR_SIZE},
            'sort': None,
            'type': 'nominal',
        },
    )
    self.assertEqual(
        encoding[quantitative_axis],
        {
            'axis': {
                'domain': False,
                'labelExpr': formatter.compact_number_expr(),
                'title': '$',
                **formatter.AXIS_CONFIG,
                **quantitative_axis_title_props,
            },
            'field': c.SPEND,
            'type': 'quantitative',
        },
    )
    self.assertEqual(plot.title.text, summary_text.SPEND_DELTA_CHART_TITLE)

  def test_plot_spend_delta_with_currency_code(self):
    with mock.patch.object(
        self.optimization_results.analyzer.model_context.input_data,
        'currency_code',
        'EUR',
    ):
      plot = self.optimization_results.plot_spend_delta()
      encoding = plot.layer[0].encoding.to_dict()
      self.assertEqual(encoding['y']['axis']['title'], '€')

  def test_plot_spend_delta_currency_deprecation_warning(self):
    with warnings.catch_warnings(record=True) as warns:
      warnings.simplefilter('always')
      self.optimization_results.plot_spend_delta(currency='$')
      deprecation_warns = [
          w for w in warns if issubclass(w.category, DeprecationWarning)
      ]
      self.assertLen(deprecation_warns, 1)
      self.assertIn(
          'Passing `currency` explicitly is deprecated',
          str(deprecation_warns[0].message),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='vertical',
          is_vertical=True,
          channel_axis='x',
          quantitative_axis='y',
          channel_axis_props={'labelAngle': -45},
      ),
      dict(
          testcase_name='horizontal',
          is_vertical=False,
          channel_axis='y',
          quantitative_axis='x',
          channel_axis_props={},
      ),
  )
  def test_plot_spend_delta_correct_text_encoding(
      self,
      is_vertical: bool,
      channel_axis: str,
      quantitative_axis: str,
      channel_axis_props: dict[str, Any],
  ):
    plot = self.optimization_results.plot_spend_delta(is_vertical=is_vertical)
    encoding = plot.layer[1].encoding.to_dict()
    text_encoding = encoding['text']
    self.assertEqual(text_encoding, {'field': 'text_value', 'type': 'nominal'})
    self.assertEqual(
        encoding[quantitative_axis],
        {'field': 'text_pos', 'type': 'quantitative'},
    )
    self.assertEqual(
        encoding[channel_axis],
        {
            'axis': {
                'title': None,
                **formatter.AXIS_CONFIG,
                **channel_axis_props,
            },
            'field': c.CHANNEL,
            'scale': {'padding': c.BAR_SIZE},
            'sort': None,
            'type': 'nominal',
        },
    )

  def test_get_response_curves(self):
    ds = self.optimization_results.get_response_curves()
    self.assertEqual(
        list(ds.to_dataframe().reset_index().columns),
        [
            c.SPEND_MULTIPLIER,
            c.CHANNEL,
            c.METRIC,
            c.SPEND,
            c.INCREMENTAL_OUTCOME,
        ],
    )

    _, mock_kwargs = (
        self.meridian.model_context.expand_selected_time_dims.call_args
    )
    self.assertEqual(
        mock_kwargs,
        {
            'start_date': self.optimization_results.optimized_data.start_date,
            'end_date': self.optimization_results.optimized_data.end_date,
        },
    )

    self.mock_response_curves.assert_called_once()
    _, mock_kwargs = self.mock_response_curves.call_args
    # Check that the spend multiplier max is 2.
    multiplier = np.arange(0, 2, 0.01)
    np.testing.assert_array_equal(mock_kwargs['spend_multipliers'], multiplier)
    self.assertEqual(mock_kwargs['by_reach'], True)

  def test_plot_response_curves_correct_data(self):
    plot = self.optimization_results.plot_response_curves()
    df = plot.data
    self.mock_response_curves.assert_called_once()
    _, mock_kwargs = self.mock_response_curves.call_args
    # Check that the spend multiplier max is 2.
    multiplier = np.arange(0, 2, 0.01)
    np.testing.assert_array_equal(mock_kwargs['spend_multipliers'], multiplier)
    self.assertEqual(mock_kwargs['by_reach'], True)
    self.assertEqual(
        list(df.columns),
        [
            c.CHANNEL,
            c.SPEND,
            c.SPEND_MULTIPLIER,
            c.CI_HI,
            c.CI_LO,
            c.MEAN,
            c.SPEND_LEVEL,
            c.LOWER_BOUND,
            c.UPPER_BOUND,
        ],
    )
    # Check that the current and optimal points for each channel are included.
    self.assertEqual(
        set(df[c.SPEND_LEVEL].dropna()),
        {
            summary_text.OPTIMIZED_SPEND_LABEL,
            summary_text.NONOPTIMIZED_SPEND_LABEL,
        },
    )
    self.assertLen(
        df[df[c.SPEND_LEVEL] == summary_text.OPTIMIZED_SPEND_LABEL], 3
    )
    self.assertLen(
        df[df[c.SPEND_LEVEL] == summary_text.NONOPTIMIZED_SPEND_LABEL], 3
    )
    self.assertContainsSubset(
        self.optimization_results.spend_bounds[0], df[c.LOWER_BOUND]
    )
    self.assertContainsSubset(
        self.optimization_results.spend_bounds[1], df[c.UPPER_BOUND]
    )

  def test_plot_response_curves_modified_bounds(self):
    optimization_results = dataclasses.replace(
        self.optimization_results,
        spend_bounds=(np.array([0.7]), np.array([1.2, 1.3, 1.4])),
    )
    plot = optimization_results.plot_response_curves()
    df = plot.data
    self.assertContainsSubset(
        optimization_results.spend_bounds[0], df[c.LOWER_BOUND]
    )
    self.assertContainsSubset(
        optimization_results.spend_bounds[1], df[c.UPPER_BOUND]
    )

  def test_plot_response_curves_invalid_n_channels(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Top number of channels (5) by spend must be less than the total'
        ' number of channels (3)',
    ):
      self.optimization_results.plot_response_curves(5)

  def test_plot_response_curves_correct_selected_times(self):
    self.optimization_results.plot_response_curves()
    self.mock_response_curves.assert_called_once()
    _, mock_kwargs = (
        self.meridian.model_context.expand_selected_time_dims.call_args
    )
    self.assertEqual(
        mock_kwargs,
        {
            'start_date': self.optimization_results.optimized_data.start_date,
            'end_date': self.optimization_results.optimized_data.end_date,
        },
    )

  def test_plot_response_curves_n_top_channels(self):
    plot = self.optimization_results.plot_response_curves(2)
    channels = list(plot.data.channel.unique())
    self.assertEqual(channels, ['channel 2', 'channel 0'])

  def test_plot_response_curves_upper_limit(self):
    optimization_results = dataclasses.replace(
        self.optimization_results,
        spend_bounds=(np.array([0]), np.array([2])),
    )

    optimization_results.plot_response_curves()

    self.mock_response_curves.assert_called_once()
    _, mock_kwargs = self.mock_response_curves.call_args
    # Check that the spend multiplier max is the upper limit of the upper spend
    # bound + spend constraint padding.
    multiplier = np.arange(0, 2.5, 0.01)
    np.testing.assert_array_equal(mock_kwargs['spend_multipliers'], multiplier)
    self.assertEqual(mock_kwargs['by_reach'], True)

  def test_plot_response_curves_correct_config(self):
    plot = self.optimization_results.plot_response_curves()
    self.assertEqual(plot.config.axis.to_dict(), formatter.TEXT_CONFIG)

  def test_plot_response_curves_correct_facet_properties(self):
    plot = self.optimization_results.plot_response_curves()
    self.assertEqual(
        plot.facet.to_dict(),  # pyrefly: ignore[missing-attribute]
        {'field': c.CHANNEL, 'title': None, 'type': 'nominal', 'sort': None},
    )
    self.assertLen(plot.spec.layer, 3)
    self.assertEqual(plot.columns, 3)
    self.assertEqual(plot.resolve.scale.x, 'independent')
    self.assertEqual(plot.resolve.scale.y, 'independent')

  def test_plot_response_curves_correct_encoding(self):
    plot = self.optimization_results.plot_response_curves()
    base_encoding = {
        'color': {'field': c.CHANNEL, 'legend': None, 'type': 'nominal'},
        'x': {
            'axis': {
                'labelExpr': formatter.compact_number_expr(),
                **formatter.AXIS_CONFIG,
            },
            'field': c.SPEND,
            'title': 'Spend',
            'type': 'quantitative',
        },
        'y': {
            'field': c.MEAN,
            'title': summary_text.INC_REVENUE_LABEL,
            'type': 'quantitative',
            'axis': {
                'labelExpr': formatter.compact_number_expr(),
                **formatter.AXIS_CONFIG,
                **formatter.Y_AXIS_TITLE_CONFIG,
            },
        },
    }
    constraint_and_above_curve_encoding = {
        'strokeDash': {
            'field': c.SPEND_CONSTRAINT,
            'legend': {'title': None},
            'sort': 'descending',
            'type': 'nominal',
        }
    }
    points_encoding = {
        'shape': {
            'field': c.SPEND_LEVEL,
            'legend': {'title': None},
            'type': 'nominal',
        }
    }
    self.assertEqual(plot.spec.layer[0].encoding.to_dict(), base_encoding)
    self.assertEqual(
        plot.spec.layer[1].encoding.to_dict(),
        base_encoding | constraint_and_above_curve_encoding,
    )
    self.assertEqual(
        plot.spec.layer[2].encoding.to_dict(), base_encoding | points_encoding
    )

  def test_plot_response_curves_below_constraint_line_properties(self):
    plot = self.optimization_results.plot_response_curves()
    below_constraint_line = plot.spec.layer[0]
    self.assertEqual(
        below_constraint_line.mark.to_dict(),
        {'strokeDash': list(c.STROKE_DASH), 'type': 'line'},
    )
    self.assertEqual(
        below_constraint_line.transform[1].to_dict(),
        {
            'filter': (
                '(datum.spend_multiplier && (datum.spend_multiplier <='
                ' datum.lower_bound))'
            )
        },
    )

  def test_plot_response_curves_constraint_and_above_line_properties(self):
    plot = self.optimization_results.plot_response_curves()
    constraint_and_above_line = plot.spec.layer[1]
    self.assertEqual(constraint_and_above_line.mark, 'line')
    self.assertEqual(
        constraint_and_above_line.transform[0].to_dict(),
        {
            'as': c.SPEND_CONSTRAINT,
            'calculate': (
                'datum.spend_multiplier >= datum.lower_bound &&'
                ' datum.spend_multiplier <= datum.upper_bound ? "Within spend'
                ' constraint" : "Outside spend constraint"'
            ),
        },
    )
    self.assertEqual(
        constraint_and_above_line.transform[1].to_dict(),
        {
            'filter': (
                '(datum.spend_multiplier && (datum.spend_multiplier >='
                ' datum.lower_bound))'
            )
        },
    )

  def test_plot_response_curves_points_properties(self):
    plot = self.optimization_results.plot_response_curves()
    points = plot.spec.layer[2]
    self.assertEqual(
        points.mark.to_dict(),
        {
            'opacity': 1,
            'size': c.POINT_SIZE,
            'type': 'point',
            'filled': True,
            'tooltip': True,
        },
    )
    self.assertEqual(
        points.transform[1].to_dict(),
        {'filter': 'datum.spend_level'},
    )


class OptimizerOutputTest(parameterized.TestCase):

  def setUp(self):
    super(OptimizerOutputTest, self).setUp()
    mock_data = mock.create_autospec(input_data.InputData, instance=True)
    mock_data_kpi_output = mock.create_autospec(
        input_data.InputData, instance=True
    )
    model_context = mock.create_autospec(
        context.ModelContext, instance=True, input_data=mock_data
    )
    model_context_kpi_output = mock.create_autospec(
        context.ModelContext, instance=True, input_data=mock_data_kpi_output
    )
    n_times = 149
    n_geos = 10
    self.revenue_per_kpi = data_test_utils.constant_revenue_per_kpi(
        n_geos=n_geos, n_times=n_times, value=1.0
    )
    model_context.input_data.kpi_type = c.REVENUE
    model_context.input_data.revenue_per_kpi = self.revenue_per_kpi
    model_context.input_data.time_coordinates = tc.TimeCoordinates.from_dates(
        ['2021-12-20', '2021-12-27']
    )
    model_context_kpi_output.input_data.kpi_type = c.NON_REVENUE
    model_context_kpi_output.input_data.revenue_per_kpi = None
    model_context_kpi_output.input_data.time_coordinates = (
        tc.TimeCoordinates.from_dates(['2021-12-20', '2021-12-27'])
    )

    meridian_mock = mock.create_autospec(
        model.Meridian,
        instance=True,
        input_data=mock_data,
        model_context=model_context,
    )
    meridian_kpi_output_mock = mock.create_autospec(
        model.Meridian,
        instance=True,
        input_data=mock_data_kpi_output,
        model_context=model_context_kpi_output,
    )
    self.budget_optimizer = optimizer.BudgetOptimizer(meridian_mock)
    self.budget_optimizer_kpi_output = optimizer.BudgetOptimizer(
        meridian_kpi_output_mock
    )
    self.optimization_grid = optimizer.OptimizationGrid(
        _grid_dataset=mock.MagicMock(),
        historical_spend=np.array([0, 0, 0]),
        use_kpi=False,
        use_posterior=True,
        use_optimal_frequency=False,
        max_frequency=None,
        selected_geos=None,
        start_date=None,
        end_date=None,
        gtol=0.1,
        round_factor=1,
        optimal_frequency=None,
        selected_times=mock.MagicMock(),
    )
    self.sample_non_optimized_data = _get_sample_non_optimized_data(
        is_revenue_kpi=True
    )
    self.sample_optimized_data = _get_sample_optimized_data(is_revenue_kpi=True)
    self.sample_non_optimized_data_kpi = _get_sample_non_optimized_data(
        is_revenue_kpi=False
    )
    self.sample_optimized_data_kpi = _get_sample_optimized_data(
        is_revenue_kpi=False
    )

    self.optimization_results = optimizer.OptimizationResults(
        meridian=self.budget_optimizer._meridian,
        analyzer=self.budget_optimizer._analyzer,
        spend_ratio=np.array([1.0, 1.0, 1.0]),
        spend_bounds=(np.array([0.7]), np.array([1.3])),
        _nonoptimized_data=self.sample_non_optimized_data,
        _optimized_data=self.sample_optimized_data,
        _nonoptimized_data_with_optimal_freq=mock.MagicMock(),
        _optimization_grid=self.optimization_grid,
    )
    self.optimization_results_kpi_output = optimizer.OptimizationResults(
        meridian=self.budget_optimizer_kpi_output._meridian,
        analyzer=self.budget_optimizer_kpi_output._analyzer,
        spend_ratio=np.array([1.0, 1.0, 1.0]),
        spend_bounds=(np.array([0.7]), np.array([1.3])),
        _nonoptimized_data=self.sample_non_optimized_data_kpi,
        _optimized_data=self.sample_optimized_data_kpi,
        _nonoptimized_data_with_optimal_freq=mock.MagicMock(),
        _optimization_grid=self.optimization_grid,
    )
    self.mock_spend_delta = self.enter_context(
        mock.patch.object(
            optimizer.OptimizationResults,
            'plot_spend_delta',
            return_value=self._mock_chart(),
        )
    )
    self.mock_budget_allocation = self.enter_context(
        mock.patch.object(
            optimizer.OptimizationResults,
            'plot_budget_allocation',
            return_value=self._mock_chart(),
        )
    )
    self.mock_outcome_delta = self.enter_context(
        mock.patch.object(
            optimizer.OptimizationResults,
            'plot_incremental_outcome_delta',
            return_value=self._mock_chart(),
        )
    )
    self.mock_response_curves = self.enter_context(
        mock.patch.object(
            optimizer.OptimizationResults,
            'plot_response_curves',
            return_value=self._mock_chart(),
        )
    )

  def _mock_chart(self) -> alt.Chart:
    return alt.Chart(pd.DataFrame()).mark_point()

  def _get_output_summary_html_dom(
      self,
      optimization_results: optimizer.OptimizationResults,
      currency: str | None = None,
  ) -> ET.Element:
    outfile_path = tempfile.mkdtemp() + '/optimization'
    outfile_name = 'optimization.html'
    fpath = os.path.join(outfile_path, outfile_name)

    try:
      optimization_results.output_optimization_summary(
          outfile_name, outfile_path, currency=currency
      )
      with open(fpath, 'r') as f:
        written_html_dom = ET.parse(f)
    finally:
      os.remove(fpath)
      os.removedirs(outfile_path)

    root = written_html_dom.getroot()
    self.assertEqual(root.tag, 'html')
    return root

  def test_output_html_title(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    title = summary_html_dom.find('head/title')

    self.assertIsNotNone(title)
    title_text = title.text
    self.assertIsNotNone(title_text)
    self.assertEqual(title_text.strip(), summary_text.OPTIMIZATION_TITLE)

  def test_output_header_section(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    header_div = analysis_test_utils.get_child_element(
        summary_html_dom, 'body/div', {'class': 'header'}
    )
    _ = analysis_test_utils.get_child_element(
        header_div, 'div', {'class': 'logo'}
    )
    header_title_div = analysis_test_utils.get_child_element(
        header_div, 'div', {'class': 'title'}
    )

    header_title_div_text = header_title_div.text
    self.assertIsNotNone(header_title_div_text)
    self.assertEqual(
        header_title_div_text.strip(), summary_text.OPTIMIZATION_TITLE
    )

  def test_output_chips(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    chips_node = summary_html_dom.find('body/chips')
    self.assertIsNotNone(chips_node)
    chip_nodes = chips_node.findall('chip')

    self.assertLen(chip_nodes, 1)
    self.assertSequenceEqual(
        [chip.text.strip() for chip in chip_nodes if chip.text is not None],
        [
            'Time period: Jan 25, 2021 - Jan 24, 2022',
        ],
    )

  def test_output_chips_monthly_cadence(self):
    self.optimization_results.analyzer.model_context.input_data.time_coordinates = (
        tc.TimeCoordinates.from_dates(
            ['2024-01-01', '2024-02-01', '2024-03-01']
        )
    )
    monthly_optimized_data = self.sample_optimized_data.copy()
    monthly_optimized_data.attrs[c.START_DATE] = '2024-02-01'
    monthly_optimized_data.attrs[c.END_DATE] = '2024-02-01'
    monthly_results = dataclasses.replace(
        self.optimization_results,
        _optimized_data=monthly_optimized_data,
    )

    summary_html_dom = self._get_output_summary_html_dom(monthly_results)
    chip_nodes = summary_html_dom.findall('body/chips/chip')
    self.assertSequenceEqual(
        [chip.text.strip() for chip in chip_nodes if chip.text is not None],
        ['Time period: Feb 1, 2024 - Mar 1, 2024'],
    )

  def test_output_scenario_plan_card_text(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    card_title_text = analysis_test_utils.get_child_element(
        card, 'card-title'
    ).text
    self.assertIsNotNone(card_title_text)
    self.assertEqual(
        card_title_text.strip(), summary_text.SCENARIO_PLAN_CARD_TITLE
    )
    insights_text = analysis_test_utils.get_child_element(
        card, 'card-insights/p', {'class': 'insights-text'}
    ).text
    self.assertIsNotNone(insights_text)
    self.assertEqual(
        insights_text.strip(),
        summary_text.SCENARIO_PLAN_INSIGHTS_UNIFORM_SPEND_BOUNDS.format(
            scenario_type='fixed',
            lower_bound=30,
            upper_bound=30,
        )
        + ' '
        + summary_text.SCENARIO_PLAN_INSIGHTS_HISTORICAL_BUDGET.format(
            start_date='2021-01-25', end_date='2022-01-17'
        ),
    )

  def test_output_scenario_plan_card_text_new_budget(self):
    new_non_optimized_data = self.sample_non_optimized_data.copy()
    new_non_optimized_data.attrs[c.USE_HISTORICAL_BUDGET] = False
    new_budget_optimization_results = dataclasses.replace(
        self.optimization_results,
        _nonoptimized_data=new_non_optimized_data,
    )
    summary_html_dom = self._get_output_summary_html_dom(
        new_budget_optimization_results
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    card_title_text = analysis_test_utils.get_child_element(
        card, 'card-title'
    ).text
    self.assertIsNotNone(card_title_text)
    self.assertEqual(
        card_title_text.strip(), summary_text.SCENARIO_PLAN_CARD_TITLE
    )
    insights_text = analysis_test_utils.get_child_element(
        card, 'card-insights/p', {'class': 'insights-text'}
    ).text
    self.assertIsNotNone(insights_text)
    self.assertEqual(
        insights_text.strip(),
        summary_text.SCENARIO_PLAN_INSIGHTS_UNIFORM_SPEND_BOUNDS.format(
            scenario_type='fixed',
            lower_bound=30,
            upper_bound=30,
        )
        + ' '
        + summary_text.SCENARIO_PLAN_INSIGHTS_NEW_BUDGET.format(
            start_date='2021-01-25', end_date='2022-01-17'
        ),
    )

  def test_output_scenario_plan_card_custom_spend_constraint_upper(self):
    optimization_results = dataclasses.replace(
        self.optimization_results,
        spend_bounds=(np.array([0.7, 0.6, 0.7, 0.6, 0.7]), np.array([1.3])),
    )
    summary_html_dom = self._get_output_summary_html_dom(optimization_results)
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    insights_text = analysis_test_utils.get_child_element(
        card, 'card-insights/p', {'class': 'insights-text'}
    ).text
    self.assertIsNotNone(insights_text)
    self.assertEqual(
        insights_text.strip(),
        summary_text.SCENARIO_PLAN_INSIGHTS_VARIED_SPEND_BOUNDS.format(
            scenario_type='fixed',
        )
        + ' '
        + summary_text.SCENARIO_PLAN_INSIGHTS_HISTORICAL_BUDGET.format(
            start_date='2021-01-25',
            end_date='2022-01-17',
        ),
    )

  def test_output_scenario_plan_card_custom_spend_constraint_lower(self):
    optimization_results = dataclasses.replace(
        self.optimization_results,
        spend_bounds=(np.array([0.7]), np.array([1.3, 1.4, 1.3, 1.4, 1.3])),
    )

    summary_html_dom = self._get_output_summary_html_dom(optimization_results)
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    insights_text = analysis_test_utils.get_child_element(
        card, 'card-insights/p', {'class': 'insights-text'}
    ).text
    self.assertIsNotNone(insights_text)
    self.assertEqual(
        insights_text.strip(),
        summary_text.SCENARIO_PLAN_INSIGHTS_VARIED_SPEND_BOUNDS.format(
            scenario_type='fixed',
        )
        + ' '
        + summary_text.SCENARIO_PLAN_INSIGHTS_HISTORICAL_BUDGET.format(
            start_date='2021-01-25',
            end_date='2022-01-17',
        ),
    )

  def test_output_scenario_card_use_cpik_no_revenue_per_kpi(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results_kpi_output
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    stats_section = analysis_test_utils.get_child_element(card, 'stats-section')
    stats = stats_section.findall('stats')
    self.assertLen(stats, 6)

    title = analysis_test_utils.get_child_element(stats[0], 'stats-title').text
    self.assertIsNotNone(title)
    self.assertEqual(title.strip(), 'Non-optimized budget')
    title = analysis_test_utils.get_child_element(stats[1], 'stats-title').text
    self.assertIsNotNone(title)
    self.assertEqual(title.strip(), 'Optimized budget')
    title = analysis_test_utils.get_child_element(stats[2], 'stats-title').text
    self.assertIsNotNone(title)
    self.assertEqual(title.strip(), 'Non-optimized CPIK')
    title = analysis_test_utils.get_child_element(stats[3], 'stats-title').text
    self.assertIsNotNone(title)
    self.assertEqual(title.strip(), 'Optimized CPIK')
    title = analysis_test_utils.get_child_element(stats[4], 'stats-title').text
    self.assertIsNotNone(title)
    self.assertEqual(title.strip(), 'Non-optimized incremental KPI')
    title = analysis_test_utils.get_child_element(stats[5], 'stats-title').text
    self.assertIsNotNone(title)
    self.assertEqual(title.strip(), 'Optimized incremental KPI')

  @parameterized.named_parameters(
      (
          'non_optimized_budget',
          0,
          summary_text.NON_OPTIMIZED_BUDGET_LABEL,
          '$600',
          None,
      ),
      (
          'optimization_results',
          1,
          summary_text.OPTIMIZED_BUDGET_LABEL,
          '$600',
          '$0',
      ),
      (
          'non_optimized_roi',
          2,
          summary_text.NON_OPTIMIZED_ROI_LABEL,
          '1.3',
          None,
      ),
      ('optimized_roi', 3, summary_text.OPTIMIZED_ROI_LABEL, '1.4', '+0.1'),
      (
          'non_optimized_inc_outcome',
          4,
          summary_text.NON_OPTIMIZED_INC_OUTCOME_LABEL.format(
              outcome=c.REVENUE
          ),
          '$760',
          None,
      ),
      (
          'optimized_inc_outcome',
          5,
          summary_text.OPTIMIZED_INC_OUTCOME_LABEL.format(outcome=c.REVENUE),
          '$830',
          '+$70',
      ),
  )
  def test_output_scenario_plan_card_stats_text(
      self, index, expected_title, expected_stat, expected_delta
  ):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    stats_section = analysis_test_utils.get_child_element(card, 'stats-section')
    stats = stats_section.findall('stats')
    self.assertLen(stats, 6)

    title = analysis_test_utils.get_child_element(
        stats[index], 'stats-title'
    ).text
    self.assertIsNotNone(title)
    self.assertEqual(title.strip(), expected_title)
    stat = analysis_test_utils.get_child_element(stats[index], 'stat').text
    self.assertIsNotNone(stat)
    self.assertEqual(stat.strip(), expected_stat)
    if expected_delta:
      delta = analysis_test_utils.get_child_element(stats[index], 'delta').text
      self.assertIsNotNone(delta)
      self.assertEqual(delta.strip(), expected_delta)

  def test_output_scenario_plan_card_stats_text_with_euro_currency(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results, currency='€'
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    stats_section = analysis_test_utils.get_child_element(card, 'stats-section')
    stats = stats_section.findall('stats')
    self.assertLen(stats, 6)
    non_optimized_budget, optimized_budget, _, _, _, _ = stats

    with self.subTest('non_optimized_budget'):
      stat = analysis_test_utils.get_child_element(
          non_optimized_budget, 'stat'
      ).text
      self.assertIsNotNone(stat)
      self.assertEqual(stat.strip(), '€600')

    with self.subTest('optimized_budget'):
      stat = analysis_test_utils.get_child_element(
          optimized_budget, 'stat'
      ).text
      self.assertIsNotNone(stat)
      self.assertEqual(stat.strip(), '€600')
      delta = analysis_test_utils.get_child_element(
          optimized_budget, 'delta'
      ).text
      self.assertIsNotNone(delta)
      self.assertEqual(delta.strip(), '€0')

    # Check CPIK with kpi output
    summary_html_dom_kpi = self._get_output_summary_html_dom(
        self.optimization_results_kpi_output, currency='€'
    )
    card_kpi = analysis_test_utils.get_child_element(
        summary_html_dom_kpi,
        'body/cards/card',
        attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
    )
    stats_section_kpi = analysis_test_utils.get_child_element(
        card_kpi, 'stats-section'
    )
    stats_kpi = stats_section_kpi.findall('stats')
    self.assertLen(stats_kpi, 6)
    _, _, non_optimized_cpik, optimized_cpik, _, _ = stats_kpi

    with self.subTest('non_optimized_cpik'):
      stat = analysis_test_utils.get_child_element(
          non_optimized_cpik, 'stat'
      ).text
      self.assertIsNotNone(stat)
      self.assertEqual(stat.strip(), '€0.79')

    with self.subTest('optimized_cpik'):
      stat = analysis_test_utils.get_child_element(optimized_cpik, 'stat').text
      self.assertIsNotNone(stat)
      self.assertEqual(stat.strip(), '€0.72')

  def test_output_scenario_plan_card_stats_text_with_currency_code(self):
    with mock.patch.object(
        self.optimization_results.analyzer.model_context.input_data,
        'currency_code',
        'EUR',
    ):
      summary_html_dom = self._get_output_summary_html_dom(
          self.optimization_results
      )
      card = analysis_test_utils.get_child_element(
          summary_html_dom,
          'body/cards/card',
          attribs={'id': summary_text.SCENARIO_PLAN_CARD_ID},
      )
      stats_section = analysis_test_utils.get_child_element(
          card, 'stats-section'
      )
      stats = stats_section.findall('stats')
      self.assertLen(stats, 6)
      non_optimized_budget, optimized_budget, _, _, _, _ = stats

      with self.subTest('non_optimized_budget'):
        stat = analysis_test_utils.get_child_element(
            non_optimized_budget, 'stat'
        ).text
        self.assertIsNotNone(stat)
        self.assertEqual(stat.strip(), '€600')

      with self.subTest('optimized_budget'):
        stat = analysis_test_utils.get_child_element(
            optimized_budget, 'stat'
        ).text
        self.assertIsNotNone(stat)
        self.assertEqual(stat.strip(), '€600')
        delta = analysis_test_utils.get_child_element(
            optimized_budget, 'delta'
        ).text
        self.assertIsNotNone(delta)
        self.assertEqual(delta.strip(), '€0')

  def test_output_optimization_summary_currency_deprecation_warning(self):
    with warnings.catch_warnings(record=True) as warns:
      warnings.simplefilter('always')
      _ = self._get_output_summary_html_dom(
          self.optimization_results, currency='$'
      )
      deprecation_warns = [
          w for w in warns if issubclass(w.category, DeprecationWarning)
      ]
      self.assertLen(deprecation_warns, 1)
      self.assertIn(
          'Passing `currency` explicitly is deprecated',
          str(deprecation_warns[0].message),
      )

  def test_output_budget_allocation_card_text(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.BUDGET_ALLOCATION_CARD_ID},
    )
    card_title_text = analysis_test_utils.get_child_element(
        card, 'card-title'
    ).text
    self.assertIsNotNone(card_title_text)
    self.assertEqual(
        card_title_text.strip(), summary_text.BUDGET_ALLOCATION_CARD_TITLE
    )

    insights_text = analysis_test_utils.get_child_element(
        card, 'card-insights/p', {'class': 'insights-text'}
    ).text
    self.assertIsNotNone(insights_text)
    self.assertEqual(
        insights_text.strip(), summary_text.BUDGET_ALLOCATION_INSIGHTS
    )

  def test_output_budget_allocation_charts(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    self.mock_spend_delta.assert_called_once()
    self.mock_budget_allocation.assert_called_once()
    self.mock_outcome_delta.assert_called_once()

    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.BUDGET_ALLOCATION_CARD_ID},
    )
    charts = card.findall('charts/chart')
    self.assertLen(charts, 3)

    spend_delta_description_text = analysis_test_utils.get_child_element(
        charts[0], 'chart-description'
    ).text
    self.assertIsNotNone(spend_delta_description_text)
    self.assertEqual(
        spend_delta_description_text.strip(),
        summary_text.SPEND_DELTA_CHART_INSIGHTS,
    )

    outcome_delta_description_text = analysis_test_utils.get_child_element(
        charts[2], 'chart-description'
    ).text
    self.assertIsNotNone(outcome_delta_description_text)
    self.assertEqual(
        outcome_delta_description_text.strip(),
        summary_text.OUTCOME_DELTA_CHART_INSIGHTS_FORMAT.format(
            outcome=c.REVENUE
        ),
    )

  def test_output_budget_allocation_table(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.BUDGET_ALLOCATION_CARD_ID},
    )
    chart_table = analysis_test_utils.get_child_element(
        card, 'charts/chart-table'
    )
    self.assertEqual(
        chart_table.attrib['id'], summary_text.SPEND_ALLOCATION_TABLE_ID
    )
    title_text = analysis_test_utils.get_child_element(
        chart_table, 'div', attribs={'class': 'chart-table-title'}
    ).text
    self.assertEqual(title_text, summary_text.SPEND_ALLOCATION_CHART_TITLE)

    table = analysis_test_utils.get_child_element(chart_table, 'div/table')
    header_row = analysis_test_utils.get_child_element(
        table, 'tr', attribs={'class': 'chart-table-column-headers'}
    )
    header_values = analysis_test_utils.get_table_row_values(header_row, 'th')
    self.assertSequenceEqual(
        header_values,
        [
            summary_text.CHANNEL_LABEL,
            summary_text.NONOPTIMIZED_SPEND_LABEL,
            summary_text.OPTIMIZED_SPEND_LABEL,
        ],
    )

    value_rows = table.findall('tr')[1:]
    self.assertLen(value_rows, 3)  # Equal to the number of channels.
    row1 = analysis_test_utils.get_table_row_values(value_rows[0])
    row2 = analysis_test_utils.get_table_row_values(value_rows[1])
    row3 = analysis_test_utils.get_table_row_values(value_rows[2])
    self.assertLen(row1, 3)  # Equal to the number of columns.
    self.assertEqual(row1, ['channel 2', '50%', '40%'])
    self.assertEqual(row2, ['channel 0', '33%', '37%'])
    self.assertEqual(row3, ['channel 1', '17%', '23%'])

  def test_output_response_curves_card_text(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.OPTIMIZED_RESPONSE_CURVES_CARD_ID},
    )
    card_title_text = analysis_test_utils.get_child_element(
        card, 'card-title'
    ).text
    self.assertIsNotNone(card_title_text)
    self.assertEqual(
        card_title_text.strip(),
        summary_text.OPTIMIZED_RESPONSE_CURVES_CARD_TITLE,
    )

    insights_text = analysis_test_utils.get_child_element(
        card, 'card-insights/p', {'class': 'insights-text'}
    ).text
    self.assertIsNotNone(insights_text)
    self.assertEqual(
        insights_text.strip(),
        summary_text.OPTIMIZED_RESPONSE_CURVES_INSIGHTS_FORMAT.format(
            outcome=c.REVENUE
        ),
    )

  def test_output_response_curves_chart(self):
    summary_html_dom = self._get_output_summary_html_dom(
        self.optimization_results
    )
    self.mock_response_curves.assert_called_once_with(n_top_channels=3)

    card = analysis_test_utils.get_child_element(
        summary_html_dom,
        'body/cards/card',
        attribs={'id': summary_text.OPTIMIZED_RESPONSE_CURVES_CARD_ID},
    )

    charts = card.findall('charts/chart')
    self.assertLen(charts, 1)


class OptimizerHelperTest(parameterized.TestCase):

  @parameterized.named_parameters(
      {
          'testcase_name': 'tolerance_one_hundredth',
          'budget': 10_000,
          'gtol': 0.000001,
          'expected_round_factor': 0,
      },
      {
          'testcase_name': 'tolerance_one_tenth',
          'budget': 10_000,
          'gtol': 0.00001,
          'expected_round_factor': 0,
      },
      {
          'testcase_name': 'tolerance_1',
          'budget': 10_000,
          'gtol': 0.0001,
          'expected_round_factor': -1,
      },
      {
          'testcase_name': 'tolerance_10',
          'budget': 10_000,
          'gtol': 0.001,
          'expected_round_factor': -2,
      },
      {
          'testcase_name': 'tolerance_100',
          'budget': 10_000,
          'gtol': 0.01,
          'expected_round_factor': -3,
      },
  )
  def test_round_factor_correct(
      self,
      budget,
      gtol,
      expected_round_factor,
  ):
    round_factor = optimizer.get_round_factor(budget, gtol)
    self.assertEqual(round_factor, expected_round_factor)

  @parameterized.named_parameters(
      {
          'testcase_name': 'gtol_equals_one',
          'budget': 10_000,
          'gtol': 1.0,
          'error_message': 'gtol must be less than one.',
      },
      {
          'testcase_name': 'gtol_greater_than_one',
          'budget': 10_000,
          'gtol': 1.5,
          'error_message': 'gtol must be less than one.',
      },
      {
          'testcase_name': 'zero_budget',
          'budget': 0.0,
          'gtol': 0.01,
          'error_message': '`budget` must be greater than zero.',
      },
      {
          'testcase_name': 'negative_budget',
          'budget': -10_000.0,
          'gtol': 0.01,
          'error_message': '`budget` must be greater than zero.',
      },
  )
  def test_round_factor_raises_error(
      self,
      budget,
      gtol,
      error_message,
  ):
    with self.assertRaisesWithLiteralMatch(ValueError, error_message):
      optimizer.get_round_factor(budget, gtol)

  @parameterized.named_parameters(
      {
          'testcase_name': 'fixed_budget_under_budget',
          'spend': np.array([100, 100]),
          'incremental_outcome': np.array([100, 100]),
          'roi_grid_point': 0.0,
          'scenario': optimizer.FixedBudgetScenario(total_budget=1_000.0),
          'expected_output': False,
      },
      {
          'testcase_name': 'fixed_budget_over_budget',
          'spend': np.array([500, 600]),
          'incremental_outcome': np.array([100, 100]),
          'roi_grid_point': 0.0,
          'scenario': optimizer.FixedBudgetScenario(total_budget=1_000.0),
          'expected_output': True,
      },
      {
          'testcase_name': 'flexible_budget_under_target_roi',
          'spend': np.array([500, 500]),
          'incremental_outcome': np.array([100, 100]),
          'roi_grid_point': 0.0,
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.ROI, target_value=2.0
          ),
          'expected_output': True,
      },
      {
          'testcase_name': 'flexible_budget_over_target_roi',
          'spend': np.array([500, 500]),
          'incremental_outcome': np.array([1_000, 1_000]),
          'roi_grid_point': 0.0,
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.ROI, target_value=2.0
          ),
          'expected_output': False,
      },
      {
          'testcase_name': 'flexible_budget_under_target_mroi',
          'spend': np.array([500, 500]),
          'incremental_outcome': np.array([1_000, 1_000]),
          'roi_grid_point': 1.8,
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.MROI, target_value=2.0
          ),
          'expected_output': True,
      },
      {
          'testcase_name': 'flexible_budget_over_target_mroi',
          'spend': np.array([500, 500]),
          'incremental_outcome': np.array([1_000, 1_000]),
          'roi_grid_point': 2.1,
          'scenario': optimizer.FlexibleBudgetScenario(
              target_metric=c.MROI, target_value=2.0
          ),
          'expected_output': False,
      },
  )
  def test_exceeds_optimization_constraints(
      self,
      spend,
      incremental_outcome,
      roi_grid_point,
      scenario,
      expected_output,
  ):
    exceeds = optimizer._exceeds_optimization_constraints(
        spend,
        incremental_outcome,
        roi_grid_point,
        scenario,
        roi_decimals=8,
    )
    self.assertEqual(exceeds, expected_output)

  @parameterized.named_parameters(
      dict(
          testcase_name='max_abs_above_one_clamped',
          roi_grid=np.array([[5.0, 0.1], [2.0, 0.0]]),
          expected=8,
      ),
      dict(
          testcase_name='max_abs_exactly_one',
          roi_grid=np.array([[1.0, 0.5]]),
          expected=8,
      ),
      dict(
          testcase_name='max_abs_below_one',
          roi_grid=np.array([[0.5, 0.1]]),
          expected=9,
      ),
      dict(
          testcase_name='small_marginal_rois',
          roi_grid=np.array([[1.267e-8, 6.504e-9]]),
          expected=16,
      ),
      dict(
          testcase_name='negative_roi_sets_magnitude',
          roi_grid=np.array([[-3e-5, 1e-6]]),
          expected=13,
      ),
      dict(
          testcase_name='ignores_nan_and_inf',
          roi_grid=np.array([[np.nan, 0.5], [np.inf, -np.inf]]),
          expected=9,
      ),
      dict(
          testcase_name='all_zero',
          roi_grid=np.zeros((2, 2)),
          expected=8,
      ),
      dict(
          testcase_name='all_nan',
          roi_grid=np.full((2, 2), np.nan),
          expected=8,
      ),
      dict(
          testcase_name='empty',
          roi_grid=np.zeros((0, 2)),
          expected=8,
      ),
  )
  def test_roi_grid_rounding_decimals(self, roi_grid, expected):
    self.assertEqual(optimizer._roi_grid_rounding_decimals(roi_grid), expected)


class OptimizerKPITest(parameterized.TestCase):

  def setUp(self):
    super(OptimizerKPITest, self).setUp()
    # Input data resulting in KPI computation.
    self.input_data_media_and_rf_kpi = (
        data_test_utils.sample_input_data_non_revenue_no_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            seed=0,
        )
    )
    self.input_data_non_revenue_revenue_per_kpi = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            seed=0,
        )
    )
    custom_model_spec = spec.ModelSpec(
        prior=prior_distribution.PriorDistribution(
            knot_values=backend.tfd.Normal(
                backend.np_float_dtype(0.0),
                backend.np_float_dtype(5.0),
                name=c.KNOT_VALUES,
            ),
            roi_m=backend.tfd.LogNormal(
                backend.np_float_dtype(0.2),
                backend.np_float_dtype(0.8),
                name=c.ROI_M,
            ),
            roi_rf=backend.tfd.LogNormal(
                backend.np_float_dtype(0.2),
                backend.np_float_dtype(0.8),
                name=c.ROI_RF,
            ),
        )
    )
    self.inference_data_media_and_rf_kpi = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_media_and_rf.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_media_and_rf.nc')
        ),
    )
    self.meridian_media_and_rf_kpi = model.Meridian(
        input_data=self.input_data_media_and_rf_kpi,
        model_spec=custom_model_spec,
    )
    self.meridian_non_revenue_revenue_per_kpi = model.Meridian(
        input_data=self.input_data_non_revenue_revenue_per_kpi,
    )
    self.budget_optimizer_media_and_rf_kpi = optimizer.BudgetOptimizer(
        self.meridian_media_and_rf_kpi
    )
    self.budget_optimizer_non_revenue_revenue_per_kpi = (
        optimizer.BudgetOptimizer(self.meridian_non_revenue_revenue_per_kpi)
    )
    # TODO: Remove this patch once `meridian` is removed from
    # `Analyzer` and `BudgetOptimizer`.
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            'inference_data',
            new=property(
                lambda unused_self: self.inference_data_media_and_rf_kpi
            ),
        )
    )
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'inference_data',
            new=property(
                lambda unused_self: self.inference_data_media_and_rf_kpi
            ),
        )
    )
    self.enter_context(
        mock.patch.object(
            analyzer.Analyzer,
            'summary_metrics',
            return_value=analysis_test_utils.generate_paid_summary_metrics(),
        )
    )

  @parameterized.parameters([True, False])
  def test_incremental_outcome_called_correct_optimize(
      self, use_posterior: bool
  ):
    mock_incremental_outcome = self.enter_context(
        mock.patch.object(
            self.budget_optimizer_media_and_rf_kpi._analyzer,
            'incremental_outcome',
            autospec=True,
            return_value=backend.ones((
                _N_CHAINS,
                _N_DRAWS,
                _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
            )),
        )
    )

    self.budget_optimizer_media_and_rf_kpi.optimize(
        use_posterior=use_posterior, use_kpi=True
    )

    mock_incremental_outcome.assert_called_with(
        # marginal roi numerator computation requires the following arguments.
        selected_geos=None,
        selected_times=None,
        scaling_factor0=1.0,
        scaling_factor1=1.01,
        # Note that the above arguments also happen to be their default values.
        # All other direct incremental_outcome() calls use the following args.
        use_kpi=True,
        batch_size=c.DEFAULT_BATCH_SIZE,
        use_posterior=use_posterior,
        new_data=mock.ANY,
        include_non_paid_channels=False,
    )

  def test_results_kpi_only(self):
    optimization_results = self.budget_optimizer_media_and_rf_kpi.optimize(
        use_kpi=True
    )
    for var in (c.ROI, c.MROI, c.CPIK, c.EFFECTIVENESS):
      self.assertIsNotNone(optimization_results.optimized_data[var])
      self.assertIsNotNone(optimization_results.nonoptimized_data[var])
      self.assertIsNotNone(
          optimization_results.nonoptimized_data_with_optimal_freq[var]
      )
    for attr in (c.TOTAL_ROI, c.TOTAL_CPIK):
      self.assertIsNotNone(optimization_results.optimized_data.attrs[attr])
      self.assertIsNotNone(optimization_results.nonoptimized_data.attrs[attr])
      self.assertIsNotNone(
          optimization_results.nonoptimized_data_with_optimal_freq.attrs[attr]
      )
    self.assertFalse(
        optimization_results.optimized_data.attrs[c.IS_REVENUE_KPI]
    )
    self.assertTrue(
        optimization_results.optimized_data.attrs[c.USE_HISTORICAL_BUDGET]
    )
    self.assertFalse(
        optimization_results.nonoptimized_data.attrs[c.IS_REVENUE_KPI]
    )
    self.assertTrue(
        optimization_results.nonoptimized_data.attrs[c.USE_HISTORICAL_BUDGET]
    )
    self.assertFalse(
        optimization_results.nonoptimized_data_with_optimal_freq.attrs[
            c.IS_REVENUE_KPI
        ]
    )
    self.assertTrue(
        optimization_results.nonoptimized_data_with_optimal_freq.attrs[
            c.USE_HISTORICAL_BUDGET
        ]
    )

  @parameterized.parameters([True, False])
  def test_use_kpi_sets_is_revenue_kpi(self, use_kpi: bool):
    optimization_results = (
        self.budget_optimizer_non_revenue_revenue_per_kpi.optimize(
            use_kpi=use_kpi
        )
    )

    self.assertEqual(
        optimization_results.optimized_data.attrs[c.IS_REVENUE_KPI], not use_kpi
    )
    self.assertEqual(
        optimization_results.nonoptimized_data.attrs[c.IS_REVENUE_KPI],
        not use_kpi,
    )
    self.assertEqual(
        optimization_results.nonoptimized_data_with_optimal_freq.attrs[
            c.IS_REVENUE_KPI
        ],
        not use_kpi,
    )

  def test_optimize_no_use_kpi_no_revenue_per_kpi_raises_warning(self):
    with self.assertWarnsRegex(
        UserWarning,
        'Revenue analysis is not available when `revenue_per_kpi` is'
        ' unknown. Defaulting to KPI analysis.',
    ):
      self.budget_optimizer_media_and_rf_kpi.optimize(use_kpi=False)


class OptimizerNewDataTensorsTest(parameterized.TestCase):

  def setUp(self):
    """Set up common tensors for all tests."""
    super().setUp()
    self.time = ['2023-01-01', '2023-01-08']
    self.population = backend.to_tensor(
        [1000.0, 4000.0], dtype=backend.float_dtype
    )  # n_geos=2
    self.cpmu = backend.to_tensor(
        [
            [[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]],
            [[16.0, 17.0, 18.0], [19.0, 20.0, 21.0]],
        ],
        dtype=backend.float_dtype,
    )  # n_channels=3
    self.cprf = backend.to_tensor(
        [[[1.0], [1.0]], [[2.0], [2.0]]], dtype=backend.float_dtype
    )
    self.frequency = backend.to_tensor(
        [[[2.0], [2.0]], [[3.0], [3.0]]], dtype=backend.float_dtype
    )
    test_input_data = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=2,
            n_times=5,
            n_media_times=5,
            n_controls=1,
            n_media_channels=3,
            n_rf_channels=1,
            seed=0,
        )
    )
    test_input_data.population = self.population  # pyrefly: ignore[bad-assignment]
    self.meridian = model.Meridian(input_data=test_input_data)
    self.budget_optimizer = optimizer.BudgetOptimizer(self.meridian)

  def test_value_error_if_media_without_cpmu(self):
    with self.assertRaisesRegex(ValueError, 'cpmu` must also be provided'):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, media=backend.zeros((2, 2, 3))
      )

  def test_value_error_if_rf_without_cprf(self):
    with self.assertRaisesRegex(ValueError, 'cprf` must also be provided'):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, rf_impressions=backend.zeros((2, 2, 1))
      )

  def test_value_error_if_cpmu_is_provided_without_media(self):
    with self.assertRaisesRegex(
        ValueError,
        'If `cpmu` is provided, then one of `media` or `media_spend` must also'
        ' be provided.',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, cpmu=self.cpmu
      )

  def test_value_error_if_cprf_is_provided_without_rf(self):
    with self.assertRaisesRegex(
        ValueError,
        'If `cprf` is provided, then one of `rf_impressions` or `rf_spend` must'
        ' also be provided.',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, cprf=self.cprf
      )

  def test_value_error_if_media_and_media_spend_provided(self):
    with self.assertRaisesRegex(
        ValueError, 'Only one of `media` or `media_spend`'
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time,
          cpmu=self.cpmu,
          media=backend.zeros((2, 2, 3)),
          media_spend=backend.zeros((2, 2, 3)),
      )

  def test_value_error_if_reach_and_rf_spend_provided(self):
    with self.assertRaisesRegex(
        ValueError, 'Only one of `rf_impressions` or `rf_spend`'
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time,
          cprf=self.cprf,
          rf_impressions=backend.zeros((2, 2, 1)),
          rf_spend=backend.zeros((2, 2, 1)),
      )

  def test_value_error_if_frequency_not_provided_wo_optimal_frequency(self):
    with self.assertRaisesRegex(
        ValueError,
        'If `use_optimal_frequency` is `False`, then `frequency` must be'
        ' provided.',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time,
          cprf=self.cprf,
          rf_impressions=backend.zeros((2, 2, 1)),
          use_optimal_frequency=False,
      )

  def test_value_error_if_frequency_is_provided_with_optimal_frequency(self):
    with self.assertRaisesRegex(
        ValueError,
        'If `use_optimal_frequency` is `True`, then `frequency` must not be'
        ' provided.',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time,
          cprf=self.cprf,
          rf_spend=backend.ones((2, 2, 1)),
          frequency=backend.ones((2, 2, 1)),
          use_optimal_frequency=True,
      )

  def test_value_error_n_geos_not_matching(self):
    with self.assertRaisesRegex(
        ValueError,
        'All tensors with a geo dimension must have 2 geos',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, cpmu=self.cpmu, media=backend.zeros((4, 2, 3))
      )

  def test_value_error_n_times_not_matching(self):
    with self.assertRaisesRegex(
        ValueError,
        'All tensors with a time dimension must have 2 times',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, cpmu=self.cpmu, media=backend.zeros((2, 3, 3))
      )

  def test_value_error_n_times_not_matching_2d(self):
    with self.assertRaisesRegex(
        ValueError,
        'All tensors with a time dimension must have 2 times',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, cpmu=self.cpmu, media=backend.zeros((3, 3))
      )

  def test_value_error_n_times_not_matching_revenue_per_kpi_1d(self):
    with self.assertRaisesRegex(
        ValueError,
        'All tensors with a time dimension must have 2 times',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, revenue_per_kpi=backend.zeros((3,))
      )

  def test_value_error_n_times_not_matching_revenue_per_kpi_2d(self):
    with self.assertRaisesRegex(
        ValueError,
        'All tensors with a time dimension must have 2 times',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, revenue_per_kpi=backend.zeros((2, 3))
      )

  def test_value_error_n_geos_not_matching_revenue_per_kpi_2d(self):
    with self.assertRaisesRegex(
        ValueError,
        'All tensors with a geo dimension must have 2 geos',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, revenue_per_kpi=backend.zeros((4, 2))
      )

  def test_value_error_allocate_by_population_wrong_ndim(self):
    with self.assertRaisesRegex(
        ValueError,
        'Tensor must have 1 less than the required number of dimensions',
    ):
      self.budget_optimizer.create_optimization_tensors(
          time=self.time, cpmu=self.cpmu, media=backend.zeros((2, 2, 2, 3))
      )

  def test_media_units_flighting_calculates_spend(self):
    media = backend.to_tensor(
        [
            [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
            [[20.0, 20.0, 20.0], [20.0, 20.0, 20.0]],
        ],
        dtype=backend.float_dtype,
    )
    result = self.budget_optimizer.create_optimization_tensors(
        time=self.time, cpmu=self.cpmu, media=media
    )
    expected_spend = media * self.cpmu
    backend_test_utils.assert_allclose(result.media, media)
    backend_test_utils.assert_allclose(result.media_spend, expected_spend)

  def test_spend_flighting_calculates_media(self):
    media_spend = backend.to_tensor(
        [
            [[100.0, 110.0, 120.0], [130.0, 140.0, 150.0]],
            [[260.0, 270.0, 280.0], [290.0, 300.0, 310.0]],
        ],
        dtype=backend.float_dtype,
    )
    result = self.budget_optimizer.create_optimization_tensors(
        time=self.time, cpmu=self.cpmu, media_spend=media_spend
    )
    expected_media = media_spend / self.cpmu
    # Avoid the pytype check complaint.
    assert result.media is not None and result.media_spend is not None
    backend_test_utils.assert_allclose(result.media_spend, media_spend)
    backend_test_utils.assert_allclose(result.media, expected_media)

  def test_population_scaling_for_2d_media_spend(self):
    media_spend_2d = backend.to_tensor(
        [[500.0, 500.0, 500.0], [1000.0, 1000.0, 1000.0]],
        dtype=backend.float_dtype,
    )  # (time, channel)
    result = self.budget_optimizer.create_optimization_tensors(
        time=self.time,
        cpmu=self.cpmu,
        media_spend=media_spend_2d,
    )

    # Population proportions are [0.2, 0.8] for population [1000, 4000]
    expected_scaled_spend = backend.to_tensor(
        [
            [[100.0, 100.0, 100.0], [200.0, 200.0, 200.0]],
            [[400.0, 400.0, 400.0], [800.0, 800.0, 800.0]],
        ],  # Geo 1 (20%)  # Geo 2 (80%)
        dtype=backend.float_dtype,
    )

    # Avoid the pytype check complaint.
    assert result.media is not None and result.media_spend is not None
    # Check that the sum over geos equals the original 2D tensor
    backend_test_utils.assert_allclose(
        backend.reduce_sum(result.media_spend, axis=0), media_spend_2d  # pyrefly: ignore[bad-argument-type]
    )
    backend_test_utils.assert_allclose(
        result.media_spend, expected_scaled_spend
    )
    self.assertEqual(result.media.shape, (2, 2, 3))

  def test_rf_flighting_with_scaling(self):
    rf_spend_2d = backend.to_tensor(
        [[100.0], [200.0]], dtype=backend.float_dtype
    )
    result = self.budget_optimizer.create_optimization_tensors(
        time=self.time,
        cprf=self.cprf,
        rf_spend=rf_spend_2d,
    )

    # Avoid the pytype check complaint.
    assert (
        result.rf_spend is not None
        and result.frequency is not None
        and result.reach is not None
    )
    self.assertEqual(result.rf_spend.shape, (2, 2, 1))
    self.assertEqual(result.frequency.shape, (2, 2, 1))
    self.assertEqual(result.reach.shape, (2, 2, 1))

    calculated_rf_spend = result.reach * result.frequency * self.cprf
    backend_test_utils.assert_allclose(
        result.frequency, backend.ones((2, 2, 1))
    )
    backend_test_utils.assert_allclose(result.rf_spend, calculated_rf_spend)

  def test_frequency_with_expansion(self):
    frequency = backend.to_tensor(1.0, dtype=backend.float_dtype)
    rf_spend_2d = backend.to_tensor(
        [[100.0], [200.0]], dtype=backend.float_dtype
    )
    result = self.budget_optimizer.create_optimization_tensors(
        time=self.time,
        cprf=self.cprf,
        rf_spend=rf_spend_2d,
        frequency=frequency,
        use_optimal_frequency=False,
    )
    expected_scaled_frequency = backend.to_tensor(
        [[[1.0], [1.0]], [[1.0], [1.0]]],
        dtype=backend.float_dtype,
    )
    # Avoid the pytype check complaint.
    assert result.frequency is not None
    self.assertEqual(result.frequency.shape, (2, 2, 1))
    backend_test_utils.assert_allclose(
        result.frequency, expected_scaled_frequency
    )

  def test_scalar_revenue_per_kpi_with_expansion(self):
    revenue_per_kpi = backend.to_tensor(100.0, dtype=backend.float_dtype)
    result = self.budget_optimizer.create_optimization_tensors(
        time=self.time,
        revenue_per_kpi=revenue_per_kpi,
    )
    expected_scaled_revenue_per_kpi = backend.to_tensor(
        [[100.0, 100.0], [100.0, 100.0]],
        dtype=backend.float_dtype,
    )
    # Avoid the pytype check complaint.
    assert result.revenue_per_kpi is not None
    self.assertEqual(result.revenue_per_kpi.shape, (2, 2))
    backend_test_utils.assert_allclose(
        result.revenue_per_kpi, expected_scaled_revenue_per_kpi
    )

  def test_revenue_per_kpi_with_expansion(self):
    revenue_per_kpi = backend.to_tensor(
        [100.0, 200.0], dtype=backend.float_dtype
    )
    result = self.budget_optimizer.create_optimization_tensors(
        time=self.time,
        revenue_per_kpi=revenue_per_kpi,
    )
    expected_scaled_revenue_per_kpi = backend.to_tensor(
        [[100.0, 200.0], [100.0, 200.0]],
        dtype=backend.float_dtype,
    )
    # Avoid the pytype check complaint.
    assert result.revenue_per_kpi is not None
    self.assertEqual(result.revenue_per_kpi.shape, (2, 2))
    backend_test_utils.assert_allclose(
        result.revenue_per_kpi, expected_scaled_revenue_per_kpi
    )


class BudgetOptimizerInitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.input_data = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=2, n_times=5, n_media_channels=3, seed=0
        )
    )
    self.meridian = model.Meridian(input_data=self.input_data)
    # Mock inference data to avoid needing to fit the model
    self.inference_data = az.InferenceData(
        posterior=xr.Dataset(
            {c.ROI_M: (['chain', 'draw', 'media_channels'], np.ones((1, 1, 3)))}
        )
    )
    self.enter_context(
        mock.patch.object(
            type(self.meridian),
            'inference_data',
            new_callable=mock.PropertyMock,
            create=True,
        )
    ).return_value = self.inference_data

  def test_init_with_analyzer_works(self):
    custom_analyzer = analyzer.Analyzer(
        model_context=self.meridian.model_context,
        inference_data=self.meridian.inference_data,
    )
    opt = optimizer.BudgetOptimizer(analyzer=custom_analyzer)
    self.assertIs(opt._analyzer, custom_analyzer)
    self.assertIsNone(opt._meridian)

  def test_init_with_neither_raises_value_error(self):
    with self.assertRaisesRegex(
        ValueError, 'Either `analyzer` or `meridian` must be provided.'
    ):
      optimizer.BudgetOptimizer()

  def test_optimization_results_meridian_is_none(self):
    custom_analyzer = analyzer.Analyzer(
        model_context=self.meridian.model_context,
        inference_data=self.meridian.inference_data,
    )
    results = optimizer.OptimizationResults(
        analyzer=custom_analyzer,
        spend_ratio=np.ones(3),
        spend_bounds=(np.zeros(3), np.ones(3)),
        _nonoptimized_data=xr.Dataset(),
        _nonoptimized_data_with_optimal_freq=xr.Dataset(),
        _optimized_data=xr.Dataset(),
        _optimization_grid=mock.create_autospec(
            optimizer.OptimizationGrid, instance=True
        ),
        meridian=None,
    )

    self.assertIsNone(results.meridian)


class MediaGridPathTest(parameterized.TestCase):
  """Tests which media grid method `BudgetOptimizer` uses for an analyzer."""

  def setUp(self):
    super().setUp()
    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_controls=_N_CONTROLS,
        seed=0,
    )
    self.model_context = model.Meridian(input_data=data).model_context
    self.inference_data = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_media_only.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_media_only.nc')
        ),
    )

    def fake_media_grid(unused_self, multipliers_grid, **unused_kwargs):
      return np.where(
          np.isnan(multipliers_grid[:, :_N_MEDIA_CHANNELS]), np.nan, 1.0
      )

    self.mock_media_grid = self.enter_context(
        mock.patch.object(
            optimizer.BudgetOptimizer,
            '_compute_media_incremental_outcome_grid',
            autospec=True,
            side_effect=fake_media_grid,
        )
    )
    self.mock_media_grid_per_row = self.enter_context(
        mock.patch.object(
            optimizer.BudgetOptimizer,
            '_compute_media_incremental_outcome_grid_per_row',
            autospec=True,
            side_effect=fake_media_grid,
        )
    )

  @parameterized.named_parameters(
      dict(testcase_name='analyzer', analyzer_class=analyzer.Analyzer),
      dict(
          testcase_name='unrelated_override',
          analyzer_class=_AnalyzerWithUnrelatedOverride,
      ),
  )
  def test_create_optimization_grid_uses_fast_media_grid(
      self, analyzer_class: type[analyzer.Analyzer]
  ):
    budget_optimizer = optimizer.BudgetOptimizer(
        analyzer=analyzer_class(
            model_context=self.model_context,
            inference_data=self.inference_data,
        )
    )

    budget_optimizer.create_optimization_grid()

    self.mock_media_grid.assert_called_once()
    self.mock_media_grid_per_row.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name='override', analyzer_class=_BoostedAnalyzer),
      dict(
          testcase_name='inherited_override',
          analyzer_class=_BoostedAnalyzerSubclass,
      ),
  )
  def test_create_optimization_grid_uses_per_row_media_grid(
      self, analyzer_class: type[analyzer.Analyzer]
  ):
    budget_optimizer = optimizer.BudgetOptimizer(
        analyzer=analyzer_class(
            model_context=self.model_context,
            inference_data=self.inference_data,
        )
    )

    budget_optimizer.create_optimization_grid()

    self.mock_media_grid.assert_not_called()
    self.mock_media_grid_per_row.assert_called_once()


class OptimizerAnalyzerSubclassTest(parameterized.TestCase):
  """Tests optimization with an analyzer that overrides incremental outcome."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_controls=_N_CONTROLS,
        seed=0,
    )
    model_context = model.Meridian(input_data=data).model_context
    inference_data = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_media_only.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_media_only.nc')
        ),
    )
    # The grids are shared across tests, because building them with
    # `_BoostedAnalyzer` calls `incremental_outcome` for each spend level.
    cls.grid = _create_coarse_optimization_grid(
        analyzer.Analyzer(
            model_context=model_context, inference_data=inference_data
        )
    )
    cls.boosted_grid = _create_coarse_optimization_grid(
        _BoostedAnalyzer(
            model_context=model_context, inference_data=inference_data
        )
    )

  def assert_only_first_channel_boosted(
      self,
      grid: optimizer.OptimizationGrid,
      boosted_grid: optimizer.OptimizationGrid,
  ):
    """Asserts that `boosted_grid` boosts only `_BOOSTED_CHANNEL` of `grid`."""
    np.testing.assert_array_equal(
        boosted_grid.spend_grid.values, grid.spend_grid.values
    )
    outcome = grid.incremental_outcome_grid.values
    boosted_outcome = boosted_grid.incremental_outcome_grid.values
    expected_outcome = outcome.copy()
    expected_outcome[:, _BOOSTED_CHANNEL] *= _BOOST
    np.testing.assert_allclose(
        boosted_outcome, expected_outcome, rtol=1e-4, atol=1e-3
    )

  def test_create_optimization_grid_includes_override(self):
    self.assert_only_first_channel_boosted(self.grid, self.boosted_grid)

  def test_create_optimization_grid_media_and_rf_includes_override(self):
    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_controls=_N_CONTROLS,
        seed=0,
    )
    model_context = model.Meridian(input_data=data).model_context
    inference_data = az.InferenceData(
        prior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_prior_media_and_rf.nc')
        ),
        posterior=xr.open_dataset(
            os.path.join(_TEST_DATA_DIR, 'sample_posterior_media_and_rf.nc')
        ),
    )

    grid = _create_coarse_optimization_grid(
        analyzer.Analyzer(
            model_context=model_context, inference_data=inference_data
        )
    )
    boosted_grid = _create_coarse_optimization_grid(
        _BoostedAnalyzer(
            model_context=model_context, inference_data=inference_data
        )
    )

    self.assert_only_first_channel_boosted(grid, boosted_grid)

  def test_optimize_includes_override(self):
    scenario = optimizer.FixedBudgetScenario()
    expected_grid_dataset = self.grid.grid_dataset.copy(deep=True)
    expected_grid_dataset[c.INCREMENTAL_OUTCOME_GRID][:, _BOOSTED_CHANNEL] = (
        _BOOST
        * expected_grid_dataset[c.INCREMENTAL_OUTCOME_GRID][:, _BOOSTED_CHANNEL]
    )
    expected_grid = dataclasses.replace(
        self.grid, _grid_dataset=expected_grid_dataset
    )

    spend = self.grid.optimize(scenario=scenario).optimized.values
    boosted_spend = self.boosted_grid.optimize(
        scenario=scenario
    ).optimized.values
    expected_spend = expected_grid.optimize(scenario=scenario).optimized.values

    self.assertAlmostEqual(np.sum(boosted_spend), np.sum(spend))
    self.assertGreater(boosted_spend[_BOOSTED_CHANNEL], spend[_BOOSTED_CHANNEL])
    # Floating point differences between the grids can break near-ties either
    # way, so the allocations can differ by one spend step.
    np.testing.assert_allclose(
        boosted_spend, expected_spend, atol=self.grid.spend_step_size
    )


class BudgetOptimizerChangepointsTest(backend_test_utils.MeridianTestCase):
  """Tests budget optimization of a model with changepoints."""

  # pylint: disable=protected-access

  _N_TIMES = 10

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=2,
        n_times=cls._N_TIMES,
        n_media_times=12,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )
    assert cls.data.media_channel is not None
    assert cls.data.rf_channel is not None
    cls.dates = [str(date) for date in cls.data.time.values]
    cls.media_0 = str(cls.data.media_channel.values[0])
    cls.rf_channel = str(cls.data.rf_channel.values[0])
    # Media channel 0 has a changepoint at time period 5, and the RF channel at
    # 3 and 7. Media channel 1 has none.
    cls.mmm = model.Meridian(
        input_data=cls.data,
        model_spec=spec._ModelSpecWithChangepoints(
            changepoints={
                str(cls.data.media_channel.values[0]): [cls.dates[5]],
                str(cls.data.rf_channel.values[0]): [
                    cls.dates[3],
                    cls.dates[7],
                ],
            }
        ),
    )
    cls.mmm.sample_prior(n_draws=4, seed=1)
    cls.analyzer = analyzer.Analyzer(
        model_context=cls.mmm.model_context,
        inference_data=cls.mmm.inference_data,
    )
    cls.optimizer = optimizer.BudgetOptimizer(analyzer=cls.analyzer)
    # Results shared by several tests, by changepoint effect.
    cls._results_by_effect = {}
    cls._grids_by_effect = {}

  def _results(
      self, effect: optimizer._ChangepointEffectArg | None
  ) -> optimizer.OptimizationResults:
    """Optimizes with `effect`, or without the argument for `None`.

    The optimal frequency of RF channels isn't used, because
    `Analyzer.response_curves` finds it from the posterior, which this model
    doesn't have.

    Args:
      effect: The changepoint effect.

    Returns:
      The optimization results, computed once per effect.
    """
    # Mappings can't be dictionary keys, so effects are stored by description.
    key = changepoint_effects._describe(effect)
    if key not in self._results_by_effect:
      if effect is None:
        results = self.optimizer.optimize(
            use_posterior=False, use_optimal_frequency=False
        )
      else:
        results = self.optimizer.optimize(
            use_posterior=False,
            use_optimal_frequency=False,
            _changepoint_effect=effect,
        )
      self._results_by_effect[key] = results
    return self._results_by_effect[key]

  def _grid(
      self, effect: changepoint_effects.ChangepointEffect
  ) -> optimizer.OptimizationGrid:
    """The optimization grid for `effect`, computed once per effect.

    Like `_results`, the grid doesn't use the optimal frequency.

    Args:
      effect: The changepoint effect.

    Returns:
      The optimization grid.
    """
    if effect not in self._grids_by_effect:
      self._grids_by_effect[effect] = self.optimizer.create_optimization_grid(
          use_posterior=False,
          use_optimal_frequency=False,
          _changepoint_effect=effect,
      )
    return self._grids_by_effect[effect]

  def _incremental_outcome(
      self, effect: optimizer._ChangepointEffectArg | None
  ) -> np.ndarray:
    """The mean incremental outcome at historical spend, by channel."""
    return (
        self._results(effect)
        .nonoptimized_data.incremental_outcome.sel(metric=c.MEAN)
        .values
    )

  def _filled_data(self) -> tensors.DataTensors:
    return tensors.DataTensors().validate_and_fill_missing_data(
        required_tensors_names=c.PAID_DATA,
        model_context=self.mmm.model_context,
    )

  def test_optimize_uses_the_latest_interval_by_default(self):
    self.assertEqual(
        self._results(None).optimization_grid._changepoint_effect,
        changepoint_effects.Latest(),
    )
    backend_test_utils.assert_allclose(
        self._incremental_outcome(None),
        self._incremental_outcome(changepoint_effects.Latest()),
    )

  def test_history_matches_the_analyzer(self):
    results = self._results(changepoint_effects.History())
    # The non-optimized spend is rounded, so it can differ slightly from the
    # historical spend.
    spend_ratio = (
        results.nonoptimized_data.spend.values
        / results.optimization_grid.historical_spend
    )
    filled_data = self._filled_data()
    expected = np.mean(
        self.analyzer.incremental_outcome(
            use_posterior=False,
            new_data=tensors.DataTensors(
                media=filled_data.media * spend_ratio[:2],  # pyrefly: ignore[unsupported-operation]
                reach=filled_data.reach * spend_ratio[2:],  # pyrefly: ignore[unsupported-operation]
                frequency=filled_data.frequency,
                revenue_per_kpi=filled_data.revenue_per_kpi,
                time=filled_data.time,
            ),
            include_non_paid_channels=False,
        ),
        axis=(0, 1),
    )
    backend_test_utils.assert_allclose(
        self._incremental_outcome(changepoint_effects.History()),
        expected,
        rtol=1e-5,
    )

  def test_effect_only_changes_channels_with_changepoints(self):
    latest = self._incremental_outcome(changepoint_effects.Latest())
    history = self._incremental_outcome(changepoint_effects.History())
    # Media channel 1 has no changepoints.
    backend_test_utils.assert_allclose(latest[1], history[1], rtol=1e-5)
    for channel in (0, 2):
      with self.subTest(channel=channel):
        self.assertFalse(np.isclose(latest[channel], history[channel]))

  def _mapping(self) -> dict[str, changepoint_effects.Interval]:
    """Media channel 0 uses the interval of time period 2.

    The RF channel isn't in the mapping, so it uses its latest interval.

    Returns:
      The mapping from channel names to intervals.
    """
    return {self.media_0: changepoint_effects.Interval(date=self.dates[2])}

  def _describe_interval(self, channel: str, time_period: int) -> str:
    """Writes a mapping of one channel to an interval, as in messages."""
    date = tc.normalize_date(self.dates[time_period]).isoformat()
    return f'{{{channel!r}: changepoint_effects.Interval(date={date!r})}}'

  def test_mapping_gives_each_channel_its_own_interval(self):
    mapping = self._incremental_outcome(self._mapping())
    interval = self._incremental_outcome(
        changepoint_effects.Interval(date=self.dates[2])
    )
    latest = self._incremental_outcome(changepoint_effects.Latest())
    self.assertEqual(
        self._results(self._mapping()).optimization_grid._changepoint_effect,
        self._mapping(),
    )
    # Media channel 1 has no changepoints, so it matches both.
    backend_test_utils.assert_allclose(mapping[:2], interval[:2], rtol=1e-5)
    backend_test_utils.assert_allclose(mapping[2], latest[2], rtol=1e-5)
    self.assertFalse(np.isclose(interval[0], latest[0]))
    self.assertFalse(np.isclose(interval[2], latest[2]))

  def test_grid_with_another_mapping_is_rebuilt(self):
    grid = self._results(self._mapping()).optimization_grid
    other = {self.rf_channel: changepoint_effects.Interval(date=self.dates[4])}
    with self.assertWarnsRegex(
        UserWarning,
        re.escape(
            'Given optimization grid was created with `changepoint_effect` ='
            f' {self._describe_interval(self.media_0, 2)}, but optimization'
            ' was called with `changepoint_effect` ='
            f' {self._describe_interval(self.rf_channel, 4)}. A new grid will'
            ' be created.'
        ),
    ):
      results = self.optimizer.optimize(
          use_posterior=False,
          use_optimal_frequency=False,
          optimization_grid=grid,
          _changepoint_effect=other,
      )
    self.assertEqual(results.optimization_grid._changepoint_effect, other)

  def test_grid_with_an_equal_mapping_is_reused(self):
    grid = self._results(self._mapping()).optimization_grid
    # The same interval, with the date given as a `datetime.date`.
    equal = {
        self.media_0: changepoint_effects.Interval(
            date=tc.normalize_date(self.dates[2])
        )
    }
    with warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      results = self.optimizer.optimize(
          use_posterior=False,
          use_optimal_frequency=False,
          optimization_grid=grid,
          _changepoint_effect=equal,
      )
    self.assertIs(results.optimization_grid, grid)

  def test_mapping_with_channels_without_changepoints_raises(self):
    assert self.data.media_channel is not None
    media_1 = str(self.data.media_channel.values[1])
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'The `changepoint_effect` mapping has channels without changepoints:'
        f' [{media_1!r}]. Its keys must be channels with changepoints:'
        f' [{self.media_0!r}, {self.rf_channel!r}].',
    ):
      self.optimizer.optimize(
          use_posterior=False,
          _changepoint_effect={
              media_1: changepoint_effects.Interval(date=self.dates[2])
          },
      )

  def test_mapping_is_checked_before_the_effect_is_used(self):
    assert self.data.media_channel is not None
    media_1 = str(self.data.media_channel.values[1])
    effect = {media_1: changepoint_effects.Interval(date=self.dates[2])}
    with self.assertRaisesRegex(ValueError, 'channels without changepoints'):
      with self.optimizer._use_changepoint_effect(effect):
        self.fail('The mapping was used without being checked.')

  def test_mapping_to_non_interval_raises(self):
    effect: dict[str, Any] = {self.media_0: changepoint_effects.Latest()}
    with self.assertRaisesWithLiteralMatch(
        TypeError,
        f'`changepoint_effect[{self.media_0!r}]` must be'
        ' `changepoint_effects.Interval(date=...)`, got'
        f' {changepoint_effects.Latest()!r}.',
    ):
      self.optimizer.create_optimization_grid(
          use_posterior=False,
          _changepoint_effect=effect,
      )

  def test_mapping_with_a_date_after_the_training_data_raises(self):
    # The data is weekly, so its last day is 6 days after the last date.
    last_day = tc.normalize_date(self.dates[-1]) + datetime.timedelta(days=6)
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        f'`changepoint_effect[{self.rf_channel!r}]`,'
        " `changepoint_effects.Interval(date='2100-01-04')`, must be a date in"
        f' the training data ({self.dates[0]} to {last_day.isoformat()}). To'
        " use the effect of the channel's latest interval, leave"
        f' {self.rf_channel!r} out of the mapping.',
    ):
      self.optimizer.create_optimization_grid(
          use_posterior=False,
          _changepoint_effect={
              self.rf_channel: changepoint_effects.Interval(date='2100-01-04')
          },
      )

  def test_interval_of_the_last_date_matches_latest(self):
    backend_test_utils.assert_allclose(
        self._incremental_outcome(
            changepoint_effects.Interval(date=self.dates[-1])
        ),
        self._incremental_outcome(changepoint_effects.Latest()),
        rtol=1e-5,
    )

  @parameterized.product(
      name=['latest', 'history', 'interval', 'mapping'], selected=[False, True]
  )
  def test_media_grid_matches_the_analyzer(self, name: str, selected: bool):
    effect = {
        'latest': changepoint_effects.Latest(),
        'history': changepoint_effects.History(),
        'interval': changepoint_effects.Interval(date=self.dates[2]),
        'mapping': self._mapping(),
    }[name]
    selected_geos = [str(self.data.geo.values[0])] if selected else None
    selected_times = self.dates[4:8] if selected else None
    multipliers = np.array([[1.0, 1.0, 1.0], [0.5, 2.0, 1.0]])
    filled_data = self._filled_data()
    with self.optimizer._use_changepoint_effect(effect):
      grid = self.optimizer._compute_media_incremental_outcome_grid(
          multipliers_grid=multipliers,
          filled_data=filled_data,
          selected_geos=selected_geos,
          selected_times=selected_times,
          use_posterior=False,
      )
      for row, multiplier in enumerate(multipliers):
        with self.subTest(row=row):
          expected = np.mean(
              self.analyzer.incremental_outcome(
                  use_posterior=False,
                  new_data=tensors.DataTensors(
                      media=filled_data.media * multiplier[:2],  # pyrefly: ignore[unsupported-operation]
                      reach=filled_data.reach,
                      frequency=filled_data.frequency,
                      revenue_per_kpi=filled_data.revenue_per_kpi,
                      time=filled_data.time,
                  ),
                  include_non_paid_channels=False,
                  selected_geos=selected_geos,
                  selected_times=selected_times,
              ),
              axis=(0, 1),
          )
          backend_test_utils.assert_allclose(
              grid[row], expected[:2], rtol=1e-5
          )

  def _last_time_periods(self, dates: Sequence[str]) -> tensors.DataTensors:
    """The data of the last 4 time periods, with the given dates."""
    model_context = self.mmm.model_context
    media_tensors = model_context.media_tensors
    rf_tensors = model_context.rf_tensors
    last = slice(-4, None)
    return tensors.DataTensors(
        media=media_tensors.media[..., last, :],  # pyrefly: ignore[unsupported-operation]
        media_spend=media_tensors.media_spend[..., last, :],  # pyrefly: ignore[unsupported-operation]
        reach=rf_tensors.reach[..., last, :],  # pyrefly: ignore[unsupported-operation]
        frequency=rf_tensors.frequency[..., last, :],  # pyrefly: ignore[unsupported-operation]
        rf_spend=rf_tensors.rf_spend[..., last, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=model_context.revenue_per_kpi[..., last],  # pyrefly: ignore[unsupported-operation]
        time=dates,
    )

  def _future_data(self) -> tensors.DataTensors:
    """The last 4 time periods of the data, moved after the training data."""
    return self._last_time_periods([
        (tc.normalize_date(self.dates[-1]) + datetime.timedelta(weeks=i))
        .strftime(c.DATE_FORMAT)
        for i in range(1, 5)
    ])

  def test_latest_uses_the_same_effect_after_the_training_data(self):
    future = self.optimizer.optimize(
        use_posterior=False,
        use_optimal_frequency=False,
        new_data=self._future_data(),
    )
    training = self.optimizer.optimize(
        use_posterior=False,
        use_optimal_frequency=False,
        new_data=self._last_time_periods(self.dates[-4:]),
    )
    for dataset in ('nonoptimized_data', 'optimized_data'):
      with self.subTest(dataset=dataset):
        backend_test_utils.assert_allclose(
            getattr(future, dataset).incremental_outcome.values,
            getattr(training, dataset).incremental_outcome.values,
            rtol=1e-5,
        )

  def test_history_of_time_periods_after_the_training_data_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r"`changepoint_effects.History\(\)` uses each time period's own"
        ' effect',
    ):
      self.optimizer.optimize(
          use_posterior=False,
          new_data=self._future_data(),
          _changepoint_effect=changepoint_effects.History(),
      )

  def test_optimal_frequency_uses_the_effect(self):
    effect = changepoint_effects.Interval(date=self.dates[2])
    effects_used = []
    optimal_freq = self.analyzer.optimal_freq

    def record_effect(*args, **kwargs):
      effects_used.append(self.analyzer._changepoint_effect)
      return optimal_freq(*args, **kwargs)

    self.enter_context(
        mock.patch.object(
            self.analyzer,
            'optimal_freq',
            autospec=True,
            side_effect=record_effect,
        )
    )
    grid = self.optimizer.create_optimization_grid(
        use_posterior=False, _changepoint_effect=effect
    )
    self.assertEqual(effects_used, [effect])
    with self.analyzer._use_changepoint_effect(effect):
      expected = optimal_freq(use_posterior=False).optimal_frequency.values
    backend_test_utils.assert_allclose(grid.optimal_frequency, expected)

  def test_grid_with_another_effect_is_rebuilt(self):
    grid = self._grid(changepoint_effects.History())
    self.assertEqual(grid._changepoint_effect, changepoint_effects.History())
    with self.assertWarnsRegex(
        UserWarning,
        'Given optimization grid was created with `changepoint_effect` ='
        r' changepoint_effects.History\(\), but optimization was called with'
        r' `changepoint_effect` = changepoint_effects.Latest\(\). A new grid'
        ' will be created.',
    ):
      results = self.optimizer.optimize(
          use_posterior=False,
          use_optimal_frequency=False,
          optimization_grid=grid,
      )
    self.assertEqual(
        results.optimization_grid._changepoint_effect,
        changepoint_effects.Latest(),
    )

  def test_grid_with_the_same_effect_is_reused(self):
    grid = self._grid(changepoint_effects.History())
    with warnings.catch_warnings():
      warnings.simplefilter('error', UserWarning)
      results = self.optimizer.optimize(
          use_posterior=False,
          use_optimal_frequency=False,
          optimization_grid=grid,
          _changepoint_effect=changepoint_effects.History(),
      )
    self.assertIs(results.optimization_grid, grid)

  def test_response_curves_use_the_effect(self):
    latest = self._results(changepoint_effects.Latest()).get_response_curves()
    history = self._results(
        changepoint_effects.History()
    ).get_response_curves()
    media_0, media_1 = [str(name) for name in self.data.media_channel.values]  # pyrefly: ignore[missing-attribute]
    outcome = c.INCREMENTAL_OUTCOME
    backend_test_utils.assert_allclose(
        latest[outcome].sel(channel=media_1).values,
        history[outcome].sel(channel=media_1).values,
        rtol=1e-5,
    )
    self.assertFalse(
        np.allclose(
            latest[outcome].sel(channel=media_0).values,
            history[outcome].sel(channel=media_0).values,
        )
    )

  def test_non_effect_raises(self):
    with self.assertRaisesRegex(
        TypeError, r'Did you mean `changepoint_effects.Latest\(\)`\?'
    ):
      self.optimizer.optimize(
          use_posterior=False,
          _changepoint_effect='latest',  # pyrefly: ignore[bad-argument-type]
      )

  def test_interval_after_the_training_data_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r"`changepoint_effects.Interval\(date='2100-01-04'\)` must be a date"
        ' in the training data',
    ):
      self.optimizer.optimize(
          use_posterior=False,
          _changepoint_effect=changepoint_effects.Interval(date='2100-01-04'),
      )

  def test_model_without_changepoints_ignores_the_effect(self):
    mmm = model.Meridian(input_data=self.data, model_spec=spec.ModelSpec())
    mmm.sample_prior(n_draws=4, seed=1)
    budget_optimizer = optimizer.BudgetOptimizer(
        analyzer=analyzer.Analyzer(
            model_context=mmm.model_context,
            inference_data=mmm.inference_data,
        )
    )
    default = budget_optimizer.optimize(
        use_posterior=False, use_optimal_frequency=False
    )
    self.assertIsNone(default.optimization_grid._changepoint_effect)
    # Neither the channel nor the date of the mapping is checked.
    for effect in (
        changepoint_effects.History(),
        {'Search': changepoint_effects.Interval(date='2100-01-04')},
    ):
      with self.subTest(effect=changepoint_effects._describe(effect)):
        results = budget_optimizer.optimize(
            use_posterior=False,
            use_optimal_frequency=False,
            _changepoint_effect=effect,
        )
        self.assertIsNone(results.optimization_grid._changepoint_effect)
        np.testing.assert_array_equal(
            default.optimized_data.incremental_outcome.values,
            results.optimized_data.incremental_outcome.values,
        )


class RaiseIfChangepointsTest(parameterized.TestCase):
  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ('model_spec', spec.ModelSpec),
      ('no_changepoints', spec._ModelSpecWithChangepoints),
      (
          'empty_changepoints',
          lambda: spec._ModelSpecWithChangepoints(changepoints={}),
      ),
      ('mock', mock.MagicMock),
  )
  def test_model_without_changepoints_does_not_raise(self, make_model_spec):
    optimizer._raise_if_changepoints(make_model_spec(), '`Surface`')

  def test_model_with_changepoints_raises(self):
    model_spec = spec._ModelSpecWithChangepoints(
        changepoints={'tv': ['2024-01-08']}
    )
    with self.assertRaisesWithLiteralMatch(
        NotImplementedError,
        '`Surface` does not support models with `changepoints` yet: its'
        ' results would not reflect the time-varying effects. Use'
        ' `BudgetOptimizer.optimize` instead.',
    ):
      optimizer._raise_if_changepoints(model_spec, '`Surface`')


if __name__ == '__main__':
  absltest.main()
