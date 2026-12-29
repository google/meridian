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

from collections.abc import Sequence
import dataclasses
import itertools
import os
import re
from typing import Any
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import arviz as az
from meridian import analysis as meridian_analysis
from meridian import backend
from meridian import constants
from meridian.analysis import analyzer
from meridian.analysis import changepoint_effects
from meridian.analysis import tensors
from meridian.analysis import test_utils as analysis_test_utils
from meridian.backend import test_utils as backend_test_utils
from meridian.common import errors
from meridian.data import test_utils as data_test_utils
from meridian.model import context
from meridian.model import model
from meridian.model import spec
import numpy as np
import xarray as xr

_TEST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "model", "test_data"
)
_TEST_SAMPLE_PRIOR_MEDIA_AND_RF_PATH = os.path.join(
    _TEST_DIR,
    "sample_prior_media_and_rf.nc",
)
_TEST_SAMPLE_PRIOR_MEDIA_ONLY_PATH = os.path.join(
    _TEST_DIR,
    "sample_prior_media_only.nc",
)
_TEST_SAMPLE_PRIOR_MEDIA_ONLY_NO_CONTROLS_PATH = os.path.join(
    _TEST_DIR,
    "sample_prior_media_only_no_controls.nc",
)
_TEST_SAMPLE_PRIOR_RF_ONLY_PATH = os.path.join(
    _TEST_DIR,
    "sample_prior_rf_only.nc",
)
_TEST_SAMPLE_POSTERIOR_MEDIA_AND_RF_PATH = os.path.join(
    _TEST_DIR,
    "sample_posterior_media_and_rf.nc",
)
_TEST_SAMPLE_POSTERIOR_MEDIA_ONLY_PATH = os.path.join(
    _TEST_DIR,
    "sample_posterior_media_only.nc",
)
_TEST_SAMPLE_POSTERIOR_MEDIA_ONLY_NO_CONTROLS_PATH = os.path.join(
    _TEST_DIR,
    "sample_posterior_media_only_no_controls.nc",
)
_TEST_SAMPLE_POSTERIOR_RF_ONLY_PATH = os.path.join(
    _TEST_DIR,
    "sample_posterior_rf_only.nc",
)
_TEST_SAMPLE_PRIOR_NON_PAID_PATH = os.path.join(
    _TEST_DIR,
    "sample_prior_non_paid.nc",
)
_TEST_SAMPLE_POSTERIOR_NON_PAID_PATH = os.path.join(
    _TEST_DIR,
    "sample_posterior_non_paid.nc",
)
_TEST_SAMPLE_PRIOR_NATIONAL_PATH = os.path.join(
    _TEST_DIR,
    "sample_prior_national.nc",
)
_TEST_SAMPLE_POSTERIOR_NATIONAL_PATH = os.path.join(
    _TEST_DIR,
    "sample_posterior_national.nc",
)
_TEST_SAMPLE_TRACE_PATH = os.path.join(
    _TEST_DIR,
    "sample_trace.nc",
)

# Data dimensions for sample input.
_N_CHAINS = 2
_N_KEEP = 10
_N_DRAWS = 10
_N_GEOS = 5
_N_TIMES = 52
_N_MEDIA_TIMES = 55
_N_CONTROLS = 2
_N_MEDIA_CHANNELS = 3
_N_RF_CHANNELS = 2
_N_NON_MEDIA_CHANNELS = 4
_N_ORGANIC_MEDIA_CHANNELS = 4
_N_ORGANIC_RF_CHANNELS = 1

# Channel names expected in the sample input data, corresponding to the
# dimension constants above.
_SAMPLE_PAID_MEDIA_CHANNELS = frozenset({
    "ch_0",
    "ch_1",
    "ch_2",
})
_SAMPLE_RF_CHANNELS = frozenset({
    "rf_ch_0",
    "rf_ch_1",
})
_SAMPLE_ORGANIC_MEDIA_CHANNELS = frozenset({
    "organic_media_0",
    "organic_media_1",
    "organic_media_2",
    "organic_media_3",
})
_SAMPLE_ORGANIC_RF_CHANNELS = frozenset({
    "organic_rf_ch_0",
})
_SAMPLE_ALL_CHANNELS = (
    _SAMPLE_PAID_MEDIA_CHANNELS
    | _SAMPLE_RF_CHANNELS
    | _SAMPLE_ORGANIC_MEDIA_CHANNELS
    | _SAMPLE_ORGANIC_RF_CHANNELS
)


def _convert_with_swap(array: xr.DataArray) -> backend.Tensor:
  """Converts DataArray to backend.Tensor and swaps first two dimensions."""
  tensor = backend.to_tensor(array)
  perm = [1, 0] + [i for i in range(2, len(tensor.shape))]
  return backend.transpose(tensor, perm=perm)


def _build_inference_data(
    prior_path: str, posterior_path: str
) -> az.InferenceData:
  inference_data = az.InferenceData(
      prior=xr.open_dataset(prior_path),
      posterior=xr.open_dataset(posterior_path),
  )
  inference_data.groups = lambda: [
      constants.PRIOR,
      constants.POSTERIOR,
  ]
  return inference_data


class AnalyzerNationalTest(backend_test_utils.MeridianTestCase):

  @classmethod
  def setUpClass(cls):
    super(AnalyzerNationalTest, cls).setUpClass()
    cls.input_data_national = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=1,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            n_non_media_channels=_N_NON_MEDIA_CHANNELS,
            n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
            n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
            seed=0,
        )
    )
    n_times = len(cls.input_data_national.time)
    holdout_id = np.full([n_times], False)
    holdout_id[np.random.choice(n_times, int(np.round(0.2 * n_times)))] = True
    model_spec = spec.ModelSpec(holdout_id=holdout_id)
    cls.meridian_national = model.Meridian(
        input_data=cls.input_data_national, model_spec=model_spec
    )

    cls.inference_data_national = _build_inference_data(
        _TEST_SAMPLE_PRIOR_NATIONAL_PATH,
        _TEST_SAMPLE_POSTERIOR_NATIONAL_PATH,
    )
    cls.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: cls.inference_data_national),
        )
    )
    cls.analyzer_national = analyzer.Analyzer(
        model_context=cls.meridian_national.model_context,
        inference_data=cls.inference_data_national,
    )

  def test_rhat_summary_national_correct(self):
    rhat_summary = self.analyzer_national.rhat_summary()
    expected_param_names = set(
        itertools.chain.from_iterable((
            constants.COMMON_PARAMETER_NAMES,
            constants.MEDIA_PARAMETER_NAMES,
            constants.RF_PARAMETER_NAMES,
            constants.ORGANIC_MEDIA_PARAMETER_NAMES,
            constants.ORGANIC_RF_PARAMETER_NAMES,
            constants.NON_MEDIA_PARAMETER_NAMES,
        ))
    ) - set(constants.ALL_NATIONAL_DETERMINISTIC_PARAMETER_NAMES)
    with self.subTest("test_shape"):
      self.assertEqual(rhat_summary.shape, (len(expected_param_names), 7))
    with self.subTest("test_param_names"):
      self.assertSetEqual(
          set(rhat_summary.param),
          expected_param_names,
      )
    with self.subTest("test_backward_compatible_columns"):
      np.testing.assert_array_equal(
          rhat_summary["max_rhat"], rhat_summary[constants.MAX_R_HAT]
      )
      np.testing.assert_array_equal(
          rhat_summary["avg_rhat"], rhat_summary[constants.AVG_R_HAT]
      )
      np.testing.assert_array_equal(
          rhat_summary[["max_rhat", "avg_rhat"]],
          rhat_summary[[constants.MAX_R_HAT, constants.AVG_R_HAT]],
      )

  @parameterized.product(
      selected_geos=[None, ["geo_0"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
  )
  def test_predictive_accuracy_with_holdout_id_national_correct(
      self, selected_geos, selected_times
  ):
    predictive_accuracy_dims_kwargs = {
        "selected_geos": selected_geos,
        "selected_times": selected_times,
    }
    predictive_accuracy_dataset = self.analyzer_national.predictive_accuracy(
        **predictive_accuracy_dims_kwargs,
    )
    df = (
        predictive_accuracy_dataset[constants.VALUE]
        .to_dataframe()
        .reset_index()
    )

    if not selected_times:
      expected_values = (
          analysis_test_utils.PREDICTIVE_ACCURACY_HOLDOUT_ID_NATIONAL_NO_TIMES
      )
    else:
      expected_values = (
          analysis_test_utils.PREDICTIVE_ACCURACY_HOLDOUT_ID_NATIONAL_TIMES
      )

    backend_test_utils.assert_allclose(
        list(df[constants.VALUE]),
        expected_values,
        atol=2e-3,
    )


class AnalyzerMediaOnlyTest(backend_test_utils.MeridianTestCase):

  @classmethod
  def setUpClass(cls):
    super(AnalyzerMediaOnlyTest, cls).setUpClass()

    cls.input_data_media_only = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            seed=0,
        )
    )

    model_spec = spec.ModelSpec(max_lag=15)
    cls.meridian_media_only = model.Meridian(
        input_data=cls.input_data_media_only, model_spec=model_spec
    )

    cls.inference_data_media_only = _build_inference_data(
        _TEST_SAMPLE_PRIOR_MEDIA_ONLY_PATH,
        _TEST_SAMPLE_POSTERIOR_MEDIA_ONLY_PATH,
    )

    cls.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: cls.inference_data_media_only),
        )
    )
    cls.analyzer_media_only = analyzer.Analyzer(
        model_context=cls.meridian_media_only.model_context,
        inference_data=cls.inference_data_media_only,
    )

  def test_filter_and_aggregate_geos_and_times_incorrect_n_dim(self):
    with self.assertRaisesRegex(
        ValueError,
        r"The tensor must have at least 3 dimensions if `has_media_dim=True` or"
        r" at least 2 dimensions if `has_media_dim=False`\.",
    ):
      self.analyzer_media_only.filter_and_aggregate_geos_and_times(
          backend.to_tensor(self.input_data_media_only.population),
          flexible_time_dim=True,
          has_media_dim=False,
      )

  @parameterized.named_parameters(
      (
          "not_flexible_time_dim",
          False,
          True,
          (
              "The tensor must have shape [..., n_geos, n_times, n_channels] or"
              " [..., n_geos, n_times] if `flexible_time_dim=False`."
          ),
      ),
      (
          "flexible_time_dim_w_media",
          True,
          True,
          (
              "If `has_media_dim=True`, the tensor must have shape"
              " `[..., n_geos, n_times, n_channels]`, where the time dimension"
              " is flexible."
          ),
      ),
      (
          "flexible_time_dim_wo_media",
          True,
          False,
          (
              "If `has_media_dim=False`, the tensor must have shape"
              " `[..., n_geos, n_times]`, where the time dimension is flexible."
          ),
      ),
  )
  def test_filter_and_aggregate_geos_and_times_incorrect_tensor_shape(
      self, flexible_time_dim: bool, has_media_dim: bool, error_message: str
  ):
    with self.assertRaisesWithLiteralMatch(ValueError, error_message):
      self.analyzer_media_only.filter_and_aggregate_geos_and_times(
          backend.to_tensor(
              self.input_data_media_only.media_spend[..., :-1, :-1]  # pyrefly: ignore[unsupported-operation]
          ),
          flexible_time_dim=flexible_time_dim,
          has_media_dim=has_media_dim,
      )

  def test_filter_and_aggregate_geos_and_times_empty_geos(self):
    tensor = backend.to_tensor(self.input_data_media_only.media_spend)
    modified_tensor = (
        self.analyzer_media_only.filter_and_aggregate_geos_and_times(
            tensor,
            selected_geos=[],
        )
    )
    backend_test_utils.assert_allequal(modified_tensor, backend.zeros([3]))

  def test_filter_and_aggregate_geos_and_times_empty_times(self):
    tensor = backend.to_tensor(self.input_data_media_only.media_spend)
    modified_tensor = (
        self.analyzer_media_only.filter_and_aggregate_geos_and_times(
            tensor,
            selected_times=[],
        )
    )
    backend_test_utils.assert_allequal(modified_tensor, backend.zeros([3]))

  def test_filter_and_aggregate_geos_and_times_incorrect_geos(self):
    with self.assertRaisesRegex(
        ValueError,
        r"`selected_geos` must match the geo dimension names from "
        r"meridian\.InputData\.",
    ):
      self.analyzer_media_only.filter_and_aggregate_geos_and_times(
          backend.to_tensor(self.input_data_media_only.media_spend),
          selected_geos=["random_geo"],
      )

  def test_filter_and_aggregate_geos_and_times_incorrect_time_dim_names(self):
    with self.assertRaisesRegex(
        ValueError,
        r"`selected_times` must match the time dimension coordinates from",
    ):
      self.analyzer_media_only.filter_and_aggregate_geos_and_times(
          backend.to_tensor(self.input_data_media_only.media_spend),
          selected_times=["random_time"],
      )

  def test_filter_and_aggregate_geos_and_times_incorrect_time_bool(self):
    with self.assertRaisesRegex(
        ValueError,
        r"`selected_times` must be a list of strings\.",
    ):
      self.analyzer_media_only.filter_and_aggregate_geos_and_times(
          backend.to_tensor(self.input_data_media_only.media_spend),
          selected_times=[True] + [False] * (_N_MEDIA_TIMES - 1),  # pyrefly: ignore[bad-argument-type]
      )

  def test_filter_and_aggregate_geos_and_times_incorrect_selected_times_type(
      self,
  ):
    with self.assertRaisesRegex(
        ValueError,
        r"`selected_times` must be a list of strings\.",
    ):
      self.analyzer_media_only.filter_and_aggregate_geos_and_times(
          backend.to_tensor(self.input_data_media_only.media_spend),
          selected_times=["random_time", False, True],  # pyrefly: ignore[bad-argument-type]
      )

  # The purpose of this test is to prevent accidental logic change.
  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          expected_outcome=analysis_test_utils.INC_OUTCOME_MEDIA_ONLY_USE_PRIOR,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          expected_outcome=analysis_test_utils.INC_OUTCOME_MEDIA_ONLY_USE_POSTERIOR,
      ),
  )
  def test_incremental_outcome_media_only(
      self,
      use_posterior: bool,
      expected_outcome: tuple[float, ...],
  ):
    outcome = self.analyzer_media_only.incremental_outcome(
        use_posterior=use_posterior,
    )
    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(expected_outcome),
        rtol=1e-3,
        atol=1e-3,
    )

  # The purpose of this test is to prevent accidental logic change.
  def test_incremental_outcome_media_only_new_params(self):
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data_media_only
    )
    outcome = self.analyzer_media_only.incremental_outcome(
        new_data=tensors.DataTensors(
            media=self.meridian_media_only.media_tensors.media[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian_media_only.revenue_per_kpi[..., -10:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian_media_only.input_data.time.values[-10:]),
        ),
    )
    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(
            analysis_test_utils.INC_OUTCOME_MEDIA_ONLY_NEW_PARAMS
        ),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_incremental_outcome_skips_inputs0_generation_when_zero_scaling_all_times(
      self,
  ):
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data_media_only
    )
    with mock.patch.object(
        tensors.DataTensorsBuilder,
        "build_counterfactual_inputs",
        wraps=tensors.DataTensorsBuilder(
            self.meridian_media_only.model_context
        ).build_counterfactual_inputs,
    ) as mock_build:
      _ = self.analyzer_media_only.incremental_outcome(
          scaling_factor0=0.0,
      )
      self.assertEqual(mock_build.call_count, 1)

  # The purpose of this test is to prevent accidental logic change.
  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          by_reach=False,
          expected_mroi=analysis_test_utils.MROI_MEDIA_ONLY_USE_PRIOR,
      ),
      dict(
          testcase_name="use_prior_by_reach",
          use_posterior=False,
          by_reach=True,
          expected_mroi=analysis_test_utils.MROI_MEDIA_ONLY_USE_PRIOR,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          by_reach=False,
          expected_mroi=analysis_test_utils.MROI_MEDIA_ONLY_USE_POSTERIOR,
      ),
      dict(
          testcase_name="use_posterior_by_reach",
          use_posterior=True,
          by_reach=True,
          expected_mroi=analysis_test_utils.MROI_MEDIA_ONLY_USE_POSTERIOR,
      ),
  )
  def test_marginal_roi_media_only(
      self, use_posterior: bool, by_reach: bool, expected_mroi: np.ndarray
  ):
    mroi = self.analyzer_media_only.marginal_roi(
        by_reach=by_reach,
        use_posterior=use_posterior,
    )
    backend_test_utils.assert_allclose(
        mroi,
        backend.to_tensor(expected_mroi),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_marginal_roi_zero_media_spend_returns_inf(self):
    new_media_spend = backend.zeros_like(
        self.meridian_media_only.media_tensors.media_spend,  # pyrefly: ignore[bad-argument-type]
        dtype=backend.float_dtype,
    )
    mroi = self.analyzer_media_only.marginal_roi(
        new_data=tensors.DataTensors(
            media_spend=new_media_spend,
        )
    )
    np.testing.assert_array_equal(np.isinf(mroi), np.full(mroi.shape, True))  # pyrefly: ignore[no-matching-overload]

  def test_cpik_zero_media_spend_returns_zero(self):
    new_media_spend = backend.zeros_like(
        self.meridian_media_only.media_tensors.media_spend,  # pyrefly: ignore[bad-argument-type]
        dtype=backend.float_dtype,
    )
    cpik = self.analyzer_media_only.cpik(
        new_data=tensors.DataTensors(
            media_spend=new_media_spend,
        )
    )
    backend_test_utils.assert_allclose(
        cpik, backend.zeros((_N_CHAINS, _N_KEEP, _N_MEDIA_CHANNELS)), atol=2e-6
    )

  def test_optimal_frequency_data_media_only_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        r"Must have at least one channel with reach and frequency data\.",
    ):
      self.analyzer_media_only.optimal_freq()

  def test_rhat_media_only_correct(self):
    rhat = self.analyzer_media_only.get_rhat()
    self.assertSetEqual(
        set(rhat.keys()),
        set(constants.COMMON_PARAMETER_NAMES + constants.MEDIA_PARAMETER_NAMES),
    )

  def test_get_rhat_linear_channels_returns_nan(self):
    mock_context = mock.Mock()
    mock_context.saturation_spec.media = ["none", "hill", "hill"]
    mock_context.input_data.media_channel.values = ["ch_0", "ch_1", "ch_2"]

    mock_inference_data = mock.Mock()
    mock_inference_data.groups.return_value = [constants.POSTERIOR]
    mock_inference_data.posterior.data_vars = {
        constants.EC_M: xr.DataArray(np.ones((2, 10, 3))),
        constants.SLOPE_M: xr.DataArray(np.ones((2, 10, 3))),
    }

    analyzer_obj = analyzer.Analyzer(
        model_context=mock_context, inference_data=mock_inference_data
    )

    mock_rhats = {
        constants.EC_M: backend.ones(3),
        constants.SLOPE_M: backend.ones(3),
    }

    with mock.patch.object(
        backend.mcmc,
        "potential_scale_reduction",
        return_value=mock_rhats,
        autospec=True,
    ):
      rhat = analyzer_obj.get_rhat()

    np.testing.assert_array_equal(
        np.isnan(np.asarray(rhat[constants.EC_M])), [True, False, False]
    )
    np.testing.assert_array_equal(
        np.isnan(np.asarray(rhat[constants.SLOPE_M])), [True, False, False]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="two_chains_two_draws",
          n_chains=2,
          n_draws=2,
          expected=True,
      ),
      dict(testcase_name="one_chain", n_chains=1, n_draws=10, expected=False),
      dict(testcase_name="one_draw", n_chains=4, n_draws=1, expected=False),
  )
  def test_has_assessable_rhat_dims(
      self, n_chains: int, n_draws: int, expected: bool
  ):
    posterior = xr.Dataset(
        coords={
            constants.CHAIN: np.arange(n_chains),
            constants.DRAW: np.arange(n_draws),
        }
    )
    self.assertEqual(analyzer.has_assessable_rhat_dims(posterior), expected)

  def test_rhat_summary_media_only_correct(self):
    rhat_summary = self.analyzer_media_only.rhat_summary()
    self.assertEqual(rhat_summary.shape, (13, 7))
    self.assertSetEqual(
        set(rhat_summary.param),
        set(constants.COMMON_PARAMETER_NAMES + constants.MEDIA_PARAMETER_NAMES)
        - set([constants.SLOPE_M]),
    )

  def test_get_aggregated_spend_requests_rf_when_no_rf_throws_warning(self):
    with self.assertWarnsRegex(
        UserWarning,
        "Requested spends for paid media channels with R&F data, but the"
        " channels are not available.",
    ):
      self.analyzer_media_only.get_aggregated_spend()

  def test_get_aggregated_spend_requests_rf_when_no_rf_outputs_empty_data_array(
      self,
  ):
    actual = self.analyzer_media_only.get_aggregated_spend(include_media=False)
    backend_test_utils.assert_allequal(actual.data, [])


class AnalyzerRFOnlyTest(backend_test_utils.MeridianTestCase):

  @classmethod
  def setUpClass(cls):
    super(AnalyzerRFOnlyTest, cls).setUpClass()

    cls.input_data_rf_only = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_rf_channels=_N_RF_CHANNELS,
            seed=0,
        )
    )
    model_spec = spec.ModelSpec(max_lag=15)
    cls.meridian_rf_only = model.Meridian(
        input_data=cls.input_data_rf_only, model_spec=model_spec
    )

    cls.inference_data_rf_only = _build_inference_data(
        _TEST_SAMPLE_PRIOR_RF_ONLY_PATH,
        _TEST_SAMPLE_POSTERIOR_RF_ONLY_PATH,
    )

    cls.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: cls.inference_data_rf_only),
        )
    )
    cls.analyzer_rf_only = analyzer.Analyzer(
        model_context=cls.meridian_rf_only.model_context,
        inference_data=cls.inference_data_rf_only,
    )

  # The purpose of this test is to prevent accidental logic change.
  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          expected_outcome=analysis_test_utils.INC_OUTCOME_RF_ONLY_USE_PRIOR,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          expected_outcome=analysis_test_utils.INC_OUTCOME_RF_ONLY_USE_POSTERIOR,
      ),
  )
  def test_incremental_outcome_rf_only(
      self,
      use_posterior: bool,
      expected_outcome: tuple[float, ...],
  ):
    outcome = self.analyzer_rf_only.incremental_outcome(
        use_posterior=use_posterior,
    )
    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(expected_outcome),
        rtol=1e-3,
        atol=1e-3,
    )

  # The purpose of this test is to prevent accidental logic change.
  def test_incremental_outcome_rf_only_new_params(self):
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data_rf_only
    )
    outcome = self.analyzer_rf_only.incremental_outcome(
        new_data=tensors.DataTensors(
            reach=self.meridian_rf_only.rf_tensors.reach[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian_rf_only.rf_tensors.frequency[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian_rf_only.revenue_per_kpi[..., -10:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian_rf_only.input_data.time.values[-10:]),
        )
    )
    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(analysis_test_utils.INC_OUTCOME_RF_ONLY_NEW_PARAMS),
        rtol=1e-3,
        atol=1e-3,
    )

  # The purpose of this test is to prevent accidental logic change.
  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          by_reach=False,
          expected_mroi=analysis_test_utils.MROI_RF_ONLY_USE_PRIOR,
      ),
      dict(
          testcase_name="use_prior_by_reach",
          use_posterior=False,
          by_reach=True,
          expected_mroi=analysis_test_utils.MROI_RF_ONLY_USE_PRIOR_BY_REACH,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          by_reach=False,
          expected_mroi=analysis_test_utils.MROI_RF_ONLY_USE_POSTERIOR,
      ),
      dict(
          testcase_name="use_posterior_by_reach",
          use_posterior=True,
          by_reach=True,
          expected_mroi=analysis_test_utils.MROI_RF_ONLY_USE_POSTERIOR_BY_REACH,
      ),
  )
  def test_marginal_roi_rf_only(
      self,
      use_posterior: bool,
      by_reach: bool,
      expected_mroi: tuple[float, ...],
  ):
    mroi = self.analyzer_rf_only.marginal_roi(
        by_reach=by_reach,
        use_posterior=use_posterior,
    )
    backend_test_utils.assert_allclose(
        mroi,
        backend.to_tensor(expected_mroi),
        rtol=0.05,
        atol=0.02,
    )

  def test_rhat_rf_only_correct(self):
    rhat = self.analyzer_rf_only.get_rhat()
    self.assertSetEqual(
        set(rhat.keys()),
        set(constants.COMMON_PARAMETER_NAMES + constants.RF_PARAMETER_NAMES),
    )

  def test_rhat_summary_rf_only_correct(self):
    rhat_summary = self.analyzer_rf_only.rhat_summary()
    self.assertEqual(rhat_summary.shape, (14, 7))
    self.assertSetEqual(
        set(rhat_summary.param),
        set(constants.COMMON_PARAMETER_NAMES + constants.RF_PARAMETER_NAMES),
    )

  def test_get_aggregated_spend_requests_media_when_no_media_throws_warning(
      self,
  ):
    with self.assertWarnsRegex(
        UserWarning,
        "Requested spends for paid media channels that do not have R&F data,"
        " but the channels are not available.",
    ):
      self.analyzer_rf_only.get_aggregated_spend()

  def test_get_aggregated_spend_requests_rf_when_no_rf_outputs_empty_data_array(
      self,
  ):
    actual = self.analyzer_rf_only.get_aggregated_spend(include_rf=False)
    backend_test_utils.assert_allequal(actual.data, [])


class AnalyzerTest(backend_test_utils.MeridianTestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # This generates data with Media, RF, Non-Media, Organic Media, and Organic
    # RF
    cls.input_data = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            n_non_media_channels=_N_NON_MEDIA_CHANNELS,
            n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
            n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
            seed=0,
            nonzero_shift=1.0,
        )
    )
    cls.not_lagged_input_data = (
        data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            n_non_media_channels=_N_NON_MEDIA_CHANNELS,
            n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
            n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
            seed=0,
            nonzero_shift=1.0,
        )
    )
    model_spec = spec.ModelSpec(max_lag=15)
    cls.meridian = model.Meridian(
        input_data=cls.input_data, model_spec=model_spec
    )

    cls.inference_data = _build_inference_data(
        _TEST_SAMPLE_PRIOR_NON_PAID_PATH,
        _TEST_SAMPLE_POSTERIOR_NON_PAID_PATH,
    )
    cls.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: cls.inference_data),
        )
    )
    cls.analyzer = analyzer.Analyzer(
        model_context=cls.meridian.model_context,
        inference_data=cls.inference_data,
    )

  def test_get_kpi_means_parity_with_private_method(self):
    builder = tensors.DataTensorsBuilder(self.meridian.model_context)
    inputs = builder.build_scaled_inputs(include_non_paid_channels=True)
    data_tensors = dataclasses.replace(inputs.tensors, time=None)

    param_list = (
        [
            constants.MU_T,
            constants.TAU_G,
        ]
        + (
            [constants.GAMMA_GC]
            if self.meridian.model_context.n_controls
            else []
        )
        + self.analyzer._get_causal_param_names(include_non_paid_channels=True)
    )

    dist_tensors = next(
        self.analyzer._yield_batched_distribution_tensors(
            param_list=param_list,
            use_posterior=True,
            batch_size=2,
        )
    )

    public_result = self.analyzer.get_kpi_means(data_tensors, dist_tensors)
    private_result = self.analyzer._get_kpi_means(data_tensors, dist_tensors)

    backend_test_utils.assert_allequal(public_result, private_result)

  def test_get_kpi_means_math_media_only(self):
    tau_g = backend.to_tensor([[1.0, 1.5], [2.0, 2.5]])
    mu_t = backend.to_tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    media = backend.to_tensor([
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
    ])
    beta_gm = backend.to_tensor(
        [[[0.5, 0.6], [0.7, 0.8]], [[0.9, 1.0], [1.1, 1.2]]]
    )

    data_tensors = tensors.DataTensors(
        media=media,
        time=backend.to_tensor(["2021-01-01", "2021-01-08", "2021-01-15"]),
    )
    dist_tensors = tensors.DistributionTensors(
        tau_g=tau_g,
        mu_t=mu_t,
        beta_gm=beta_gm,
        alpha_m=backend.zeros((2, 2)),
        ec_m=backend.zeros((2, 2)),
        slope_m=backend.zeros((2, 2)),
    )

    with mock.patch.object(
        self.analyzer._model_equations,
        "adstock_hill_media",
        side_effect=lambda media, **kwargs: media,
    ):
      with mock.patch.object(
          type(self.analyzer.model_context),
          "controls",
          new_callable=mock.PropertyMock,
      ) as mock_controls:
        mock_controls.return_value = None

        actual = self.analyzer.get_kpi_means(data_tensors, dist_tensors)

    tau_gt = backend.expand_dims(tau_g, -1) + backend.expand_dims(mu_t, -2)  # pyrefly: ignore[bad-argument-type]
    media_expanded = backend.expand_dims(media, 0)  # pyrefly: ignore[bad-argument-type]
    beta_expanded = backend.expand_dims(beta_gm, 2)  # pyrefly: ignore[bad-argument-type]
    media_term = backend.reduce_sum(media_expanded * beta_expanded, axis=-1)
    expected = tau_gt + media_term

    backend_test_utils.assert_allclose(actual, expected)

  def test_get_kpi_means_math_full_graph(self):
    tau_g = backend.to_tensor([[1.0, 1.5], [2.0, 2.5]])
    mu_t = backend.to_tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    media = backend.to_tensor([
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
    ])
    beta_gm = backend.to_tensor(
        [[[0.5, 0.6], [0.7, 0.8]], [[0.9, 1.0], [1.1, 1.2]]]
    )

    controls = backend.ones((2, 3, 2))
    gamma_gc = backend.ones((2, 2, 2)) * 0.5
    non_media_treatments = backend.ones((2, 3, 1)) * 2.0
    gamma_gn = backend.ones((2, 2, 1)) * 0.2

    data_tensors = tensors.DataTensors(
        media=media,
        controls=controls,
        non_media_treatments=non_media_treatments,
        time=backend.to_tensor(["2021-01-01", "2021-01-08", "2021-01-15"]),
    )
    dist_tensors = tensors.DistributionTensors(
        tau_g=tau_g,
        mu_t=mu_t,
        beta_gm=beta_gm,
        gamma_gc=gamma_gc,
        gamma_gn=gamma_gn,
        alpha_m=backend.zeros((2, 2)),
        ec_m=backend.zeros((2, 2)),
        slope_m=backend.zeros((2, 2)),
    )

    with mock.patch.object(
        self.analyzer._model_equations,
        "adstock_hill_media",
        side_effect=lambda media, **kwargs: media,
    ):
      with mock.patch.object(
          type(self.analyzer.model_context),
          "controls",
          new_callable=mock.PropertyMock,
      ) as mock_controls:
        mock_controls.return_value = backend.ones((2, 3, 2))

        actual = self.analyzer.get_kpi_means(data_tensors, dist_tensors)

    tau_gt = backend.expand_dims(tau_g, -1) + backend.expand_dims(mu_t, -2)  # pyrefly: ignore[bad-argument-type]
    media_expanded = backend.expand_dims(media, 0)  # pyrefly: ignore[bad-argument-type]
    beta_expanded = backend.expand_dims(beta_gm, 2)  # pyrefly: ignore[bad-argument-type]
    media_term = backend.reduce_sum(media_expanded * beta_expanded, axis=-1)
    base_kpi_means = tau_gt + media_term

    controls_term = backend.einsum("...gtc,...gc->...gt", controls, gamma_gc)
    non_media_term = backend.einsum(
        "...gtm,...gm->...gt", non_media_treatments, gamma_gn
    )

    expected = base_kpi_means + controls_term + non_media_term

    backend_test_utils.assert_allclose(actual, expected)

  def test_init_populates_cached_properties(self):
    with mock.patch.object(
        context.ModelContext,
        "populate_cached_properties",
        autospec=True,
        spec_set=True,
    ) as mock_populate:
      analyzer.Analyzer(
          model_context=self.meridian.model_context,
          inference_data=self.inference_data,
      )
      mock_populate.assert_called_once()

  def test_response_curves_with_linear_channel_is_linear(self):
    saturation_spec = {
        "ch_0": "none",
        "ch_1": "hill",
        "ch_2": "hill",
    }
    model_spec = spec.ModelSpec(max_lag=15, saturation_spec=saturation_spec)
    m = model.Meridian(input_data=self.input_data, model_spec=model_spec)

    inference_data = _build_inference_data(
        _TEST_SAMPLE_PRIOR_NON_PAID_PATH,
        _TEST_SAMPLE_POSTERIOR_NON_PAID_PATH,
    )

    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: inference_data),
        )
    )
    a = analyzer.Analyzer(
        model_context=m.model_context, inference_data=inference_data
    )
    multipliers = [0.5, 1.0, 1.5, 2.0]
    rc_dataset = a.response_curves(
        spend_multipliers=multipliers, use_posterior=True
    )

    df_rc = rc_dataset.to_dataframe().reset_index()
    df_rc = df_rc[df_rc[constants.METRIC] == constants.MEAN]
    channel_df = df_rc[df_rc[constants.CHANNEL] == "ch_0"]
    spends = channel_df[constants.SPEND].values
    outcomes = channel_df[constants.INCREMENTAL_OUTCOME].values

    outcome_per_spend = outcomes / spends
    np.testing.assert_allclose(
        outcome_per_spend,
        outcome_per_spend[0],
        rtol=1e-5,
        err_msg=f"ch_0 does not scale perfectly! Rates: {outcome_per_spend}",
    )

  def test_use_kpi_direct_calls_non_revenue_with_revenue_per_kpi(self):
    # `use_kpi` is respected
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      self.assertTrue(self.analyzer._use_kpi(use_kpi=True))
      self.assertEmpty(w)

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      self.assertFalse(self.analyzer._use_kpi(use_kpi=False))
      self.assertEmpty(w)

  def test_use_kpi_direct_calls_revenue(self):
    input_data_revenue = data_test_utils.sample_input_data_revenue(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_controls=_N_CONTROLS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        seed=0,
    )
    mmm_revenue = model.Meridian(input_data=input_data_revenue)
    analyzer_revenue = analyzer.Analyzer(
        model_context=mmm_revenue.model_context,
        inference_data=mmm_revenue.inference_data,
    )

    with self.assertWarnsRegex(
        UserWarning,
        "Setting `use_kpi=True` has no effect when `kpi_type=REVENUE`",
    ):
      self.assertFalse(analyzer_revenue._use_kpi(use_kpi=True))

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      self.assertFalse(analyzer_revenue._use_kpi(use_kpi=False))
      self.assertEmpty(w)

  def test_use_kpi_direct_calls_non_revenue_no_revenue_per_kpi(self):
    input_data_non_revenue_no_revenue_per_kpi = (
        data_test_utils.sample_input_data_non_revenue_no_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            n_non_media_channels=_N_NON_MEDIA_CHANNELS,
            n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
            n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
            seed=0,
        )
    )
    mmm_non_revenue = model.Meridian(
        input_data=input_data_non_revenue_no_revenue_per_kpi
    )
    analyzer_non_revenue = analyzer.Analyzer(
        model_context=mmm_non_revenue.model_context,
        inference_data=mmm_non_revenue.inference_data,
    )

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      self.assertTrue(analyzer_non_revenue._use_kpi(use_kpi=True))
      self.assertEmpty(w)

    with self.assertWarnsRegex(
        UserWarning,
        "Revenue analysis is not available when `revenue_per_kpi` is"
        r" unknown\. Defaulting to KPI analysis\.",
    ):
      self.assertTrue(analyzer_non_revenue._use_kpi(use_kpi=False))

  @parameterized.named_parameters(
      ("marginal_roi", "marginal_roi"),
      ("roi", "roi"),
      ("summary_metrics", "summary_metrics"),
      ("predictive_accuracy", "predictive_accuracy"),
  )
  def test_no_revenue_data_use_kpi_false_warning_and_fallback(
      self, method_name
  ):
    input_data = (
        data_test_utils.sample_input_data_non_revenue_no_revenue_per_kpi(
            n_geos=_N_GEOS,
            n_times=_N_TIMES,
            n_media_times=_N_MEDIA_TIMES,
            n_controls=_N_CONTROLS,
            n_media_channels=_N_MEDIA_CHANNELS,
            n_rf_channels=_N_RF_CHANNELS,
            n_non_media_channels=_N_NON_MEDIA_CHANNELS,
            n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
            n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
            seed=0,
        )
    )
    mmm = model.Meridian(input_data=input_data)
    type(mmm).inference_data = mock.PropertyMock(
        return_value=self.inference_data
    )
    analyzer_no_rev = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )

    method = getattr(analyzer_no_rev, method_name)

    with self.assertWarnsRegex(
        UserWarning,
        "Revenue analysis is not available when `revenue_per_kpi` is"
        r" unknown\. Defaulting to KPI analysis\.",
    ):
      result_false = method(use_kpi=False)

    result_true = method(use_kpi=True)

    if isinstance(result_false, xr.Dataset):
      xr.testing.assert_allclose(result_false, result_true)
    else:
      backend_test_utils.assert_allclose(result_false, result_true)

  def test_public_methods_revenue_type_use_kpi_true_has_no_effect(self):
    input_data = data_test_utils.sample_input_data_revenue(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_controls=_N_CONTROLS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        seed=0,
    )
    mmm = model.Meridian(input_data=input_data)
    type(mmm).inference_data = mock.PropertyMock(
        return_value=self.inference_data
    )
    analyzer_rev = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )

    with self.assertWarnsRegex(
        UserWarning,
        "Setting `use_kpi=True` has no effect when `kpi_type=REVENUE`",
    ):
      res_true = analyzer_rev.expected_outcome(use_kpi=True)

    res_false = analyzer_rev.expected_outcome(use_kpi=False)
    backend_test_utils.assert_allclose(res_true, res_false)

  def test_get_central_tendency_and_ci(self):
    data = np.array([[[10.0, 7, 4], [3, 2, 1]], [[1, 2, 3], [4, 5, 6.0]]])
    result = analyzer.get_central_tendency_and_ci(data, confidence_level=0.9)
    np.testing.assert_allclose(
        result,
        np.array([[4.5, 1.3, 9.1], [4.0, 2.0, 6.7], [3.5, 1.3, 5.7]]),
        atol=0.1,
    )

  def test_get_central_tendency_and_ci_returns_median(self):
    data = np.array([[[10.0, 7, 4], [3, 2, 1]], [[1, 2, 3], [4, 5, 6.0]]])
    result = analyzer.get_central_tendency_and_ci(
        data, confidence_level=0.9, include_median=True
    )
    np.testing.assert_allclose(
        result,
        np.array(
            [[4.5, 3.5, 1.3, 9.1], [4.0, 3.5, 2.0, 6.7], [3.5, 3.5, 1.3, 5.7]]
        ),
        atol=0.1,
    )

  @parameterized.named_parameters(
      dict(testcase_name="expected_outcome", method_name="expected_outcome"),
      dict(
          testcase_name="incremental_outcome", method_name="incremental_outcome"
      ),
  )
  def test_wrong_kpi_transformation_error(self, method_name):
    method = getattr(self.analyzer, method_name)
    with self.assertRaisesRegex(
        ValueError,
        r"use_kpi=False is only supported when"
        r" inverse_transform_outcome=True\.",
    ):
      method(inverse_transform_outcome=False, use_kpi=False)

  @parameterized.named_parameters(
      dict(
          testcase_name="use_kpi_true",
          use_kpi=True,
          pass_revenue_per_kpi=False,
      ),
      dict(
          testcase_name="use_kpi_false",
          use_kpi=False,
          pass_revenue_per_kpi=True,
      ),
  )
  def test_inverse_outcome(self, use_kpi: bool, pass_revenue_per_kpi: bool):
    scale_factor = 2.0
    revenue_multiplier = 3.0

    mock_transformer = mock.create_autospec(
        self.analyzer.model_context.kpi_transformer, spec_set=True
    )
    mock_transformer.population_scaled_stdev = backend.to_tensor(
        scale_factor, dtype=backend.float_dtype
    )

    with mock.patch.object(
        self.analyzer.model_context, "kpi_transformer", mock_transformer
    ):
      # Shape: (chains, draws, geos, times, channels)
      mock_outcome = backend.ones((2, 3, _N_GEOS, _N_TIMES, 1))

      revenue_per_kpi = (
          backend.ones((_N_GEOS, _N_TIMES)) * revenue_multiplier
          if pass_revenue_per_kpi
          else None
      )

      outcome = self.analyzer.inverse_outcome(
          mock_outcome, use_kpi=use_kpi, revenue_per_kpi=revenue_per_kpi
      )

      base_outcome = (
          mock_outcome
          * scale_factor
          * self.analyzer.model_context.population[
              :, backend.newaxis, backend.newaxis
          ]
      )
      expected_outcome = (
          base_outcome * revenue_multiplier if not use_kpi else base_outcome
      )

      backend_test_utils.assert_allclose(
          outcome,
          expected_outcome,
          rtol=1e-5,
          atol=1e-5,
      )

  @parameterized.named_parameters(
      dict(testcase_name="geo", is_national=False),
      dict(testcase_name="national", is_national=True),
  )
  def test_inverse_outcome_avoids_float32_cancellation(self, is_national: bool):
    n_geos = 1 if is_national else _N_GEOS
    scale_factor = backend.to_tensor(2.0, dtype=np.float32)
    large_mean = backend.to_tensor(1e7, dtype=np.float32)
    small_modeled_outcome = backend.to_tensor(
        np.full((2, 3, n_geos, _N_TIMES, 1), 1e-4, dtype=np.float32),
        dtype=np.float32,
    )
    population_f32 = (
        backend.to_tensor([1.0], dtype=np.float32)
        if is_national
        else backend.cast(self.analyzer.model_context.population, np.float32)
    )

    with (
        mock.patch.object(
            self.analyzer.model_context.kpi_transformer,
            "_population_scaled_mean",
            large_mean,
        ),
        mock.patch.object(
            self.analyzer.model_context.kpi_transformer,
            "_population_scaled_stdev",
            scale_factor,
        ),
        mock.patch.object(
            self.analyzer.model_context,
            "population",
            population_f32,
        ),
    ):
      outcome = self.analyzer.inverse_outcome(
          small_modeled_outcome, use_kpi=True, revenue_per_kpi=None
      )
      expected_outcome = (
          small_modeled_outcome
          * scale_factor
          * population_f32[:, backend.newaxis, backend.newaxis]
      )
      backend_test_utils.assert_allclose(
          outcome,
          expected_outcome,
          rtol=1e-6,
          atol=0.0,
      )

  @parameterized.product(
      use_posterior=[False, True],
      aggregate_geos=[False, True],
      aggregate_times=[False, True],
      geos_to_include=[None, ["geo_1", "geo_3"]],
      times_to_include=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
      use_kpi=[False, True],
  )
  def test_expected_outcome_returns_correct_shape(
      self,
      use_posterior: bool,
      aggregate_geos: bool,
      aggregate_times: bool,
      geos_to_include: Sequence[str] | None,
      times_to_include: Sequence[str] | None,
      use_kpi: bool,
  ):
    outcome = self.analyzer.expected_outcome(
        use_posterior=use_posterior,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        selected_geos=geos_to_include,
        selected_times=times_to_include,
        use_kpi=use_kpi,
    )
    expected_shape = (_N_CHAINS, _N_KEEP) if use_posterior else (1, _N_DRAWS)
    if not aggregate_geos:
      expected_shape += (
          (len(geos_to_include),) if geos_to_include is not None else (_N_GEOS,)
      )
    if not aggregate_times:
      expected_shape += (
          (len(times_to_include),)
          if times_to_include is not None
          else (_N_TIMES,)
      )
    self.assertEqual(outcome.shape, expected_shape)

  def test_expected_outcome_new_data(self):
    expected = self.analyzer.expected_outcome()
    # Set new data with only certain param overrides matching the existing data.
    # The params not provided should use the existing data and the result will
    # be overridden. Using the same training data should result in the same
    # expected outcome as the original data.
    outcome = self.analyzer.expected_outcome(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media,
            frequency=self.meridian.rf_tensors.frequency,
            revenue_per_kpi=self.meridian.revenue_per_kpi,
        ),
    )
    backend_test_utils.assert_allclose(
        outcome,
        expected,
        rtol=1e-3,
        atol=1e-3,
    )

  def test_expected_outcome_new_data_result(self):
    default = self.analyzer.expected_outcome()
    outcome = self.analyzer.expected_outcome(
        new_data=tensors.DataTensors(
            revenue_per_kpi=self.meridian.revenue_per_kpi * 2.0,  # pyrefly: ignore[bad-argument-type, unsupported-operation]
        ),
        use_kpi=False,
    )
    backend_test_utils.assert_allclose(
        outcome,
        default * 2.0,
        rtol=1e-3,
        atol=1e-3,
    )
    backend_test_utils.assert_allclose(
        outcome,
        analysis_test_utils.EXP_OUTCOME_MEDIA_AND_RF,
        rtol=1e-3,
        atol=1e-3,
    )

  @parameterized.named_parameters(
      ("scaling_factor0", "scaling_factor0"),
      ("scaling_factor1", "scaling_factor1"),
  )
  def test_incremental_outcome_negative_scaling_factors(self, factor_name):
    kwargs = {factor_name: -0.01}
    with self.assertRaisesRegex(
        ValueError, rf"{factor_name} must be non-negative\."
    ):
      self.analyzer.incremental_outcome(**kwargs)  # pyrefly: ignore[bad-argument-type]

  def test_incremental_outcome_scaling_factor1_less_than_scaling_factor0(self):
    with self.assertRaisesRegex(
        ValueError,
        r"scaling_factor1 must be greater than scaling_factor0\. Got"
        r" scaling_factor1=1\.0 and scaling_factor0=1\.1\.",
    ):
      self.analyzer.incremental_outcome(
          scaling_factor0=1.1, scaling_factor1=1.0
      )

  def test_incremental_outcome_flexible_times_selected_times_wrong_type(self):
    new_time = [
        "2021-01-01",
        "2021-01-08",
        "2021-01-15",
        "2021-01-22",
        "2021-01-29",
        "2021-02-05",
        "2021-02-12",
        "2021-02-19",
        "2021-02-26",
        "2021-03-05",
    ]
    with self.assertRaisesRegex(
        ValueError,
        r"`selected_times` must match the time dimension coordinates from",
    ):
      self.analyzer.incremental_outcome(
          new_data=tensors.DataTensors(
              media=backend.ones((_N_GEOS, 10, _N_MEDIA_CHANNELS)),
              reach=backend.ones((_N_GEOS, 10, _N_RF_CHANNELS)),
              frequency=backend.ones((_N_GEOS, 10, _N_RF_CHANNELS)),
              organic_media=backend.ones(
                  (_N_GEOS, 10, _N_ORGANIC_MEDIA_CHANNELS)
              ),
              organic_reach=backend.ones((_N_GEOS, 10, _N_ORGANIC_RF_CHANNELS)),
              organic_frequency=backend.ones(
                  (_N_GEOS, 10, _N_ORGANIC_RF_CHANNELS)
              ),
              non_media_treatments=backend.ones(
                  (_N_GEOS, 10, _N_NON_MEDIA_CHANNELS)
              ),
              revenue_per_kpi=backend.ones((_N_GEOS, 10)),
              time=new_time,
          ),
          selected_times=["2021-04-19", "2021-09-13", "2021-12-13"],
      )

  def test_incremental_outcome_flexible_times_media_selected_times_wrong_type(
      self,
  ):
    new_time = [
        "2021-01-01",
        "2021-01-08",
        "2021-01-15",
        "2021-01-22",
        "2021-01-29",
        "2021-02-05",
        "2021-02-12",
        "2021-02-19",
        "2021-02-26",
        "2021-03-05",
    ]
    with self.assertRaisesRegex(
        ValueError,
        r"`media_selected_times` must match the time dimension coordinates"
        r" from",
    ):
      self.analyzer.incremental_outcome(
          new_data=tensors.DataTensors(
              media=backend.ones((_N_GEOS, 10, _N_MEDIA_CHANNELS)),
              reach=backend.ones((_N_GEOS, 10, _N_RF_CHANNELS)),
              frequency=backend.ones((_N_GEOS, 10, _N_RF_CHANNELS)),
              organic_media=backend.ones(
                  (_N_GEOS, 10, _N_ORGANIC_MEDIA_CHANNELS)
              ),
              organic_reach=backend.ones((_N_GEOS, 10, _N_ORGANIC_RF_CHANNELS)),
              organic_frequency=backend.ones(
                  (_N_GEOS, 10, _N_ORGANIC_RF_CHANNELS)
              ),
              non_media_treatments=backend.ones(
                  (_N_GEOS, 10, _N_NON_MEDIA_CHANNELS)
              ),
              revenue_per_kpi=backend.ones((_N_GEOS, 10)),
              time=new_time,
          ),
          media_selected_times=["2021-04-19", "2021-09-13", "2021-12-13"],
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="wrong_type_boolean",
          media_selected_times=[False] * (_N_MEDIA_TIMES - 10) + [True],
          expected_message=(
              r"`media_selected_times` must be a list of strings\."
          ),
      ),
      dict(
          testcase_name="wrong_names",
          media_selected_times=["random_time"],
          expected_message=(
              r"`media_selected_times` must match the time dimension"
              r" coordinates"
              r" from"
          ),
      ),
      dict(
          testcase_name="wrong_type_mixed",
          media_selected_times=["random_time", False, True],
          expected_message=(
              r"`media_selected_times` must be a list of strings\."
          ),
      ),
  )
  def test_incremental_outcome_media_selected_times_validation(
      self, media_selected_times, expected_message
  ):
    with self.assertRaisesRegex(ValueError, expected_message):
      self.analyzer.incremental_outcome(
          media_selected_times=media_selected_times
      )

  def test_incremental_outcome_new_revenue_per_kpi_correct_shape(self):
    n_channels = (
        _N_MEDIA_CHANNELS
        + _N_RF_CHANNELS
        + _N_NON_MEDIA_CHANNELS
        + _N_ORGANIC_MEDIA_CHANNELS
        + _N_ORGANIC_RF_CHANNELS
    )
    outcome = self.analyzer.incremental_outcome(
        new_data=tensors.DataTensors(
            revenue_per_kpi=backend.ones((_N_GEOS, _N_TIMES)),
        ),
    )
    self.assertEqual(outcome.shape, (_N_CHAINS, _N_KEEP, n_channels))

  def test_incremental_outcome_empty_media_selected_times_returns_zero(
      self,
  ):
    no_media_times = self.analyzer.incremental_outcome(
        media_selected_times=[],
        include_non_paid_channels=False,
    )
    backend_test_utils.assert_allequal(
        no_media_times, backend.zeros_like(no_media_times)
    )

  def test_incremental_outcome_no_overlap_between_media_and_selected_times(
      self,
  ):
    # If for any time period where media_selected_times is active,
    # selected_times does not overlap for this time period and the following
    # `max_lag` time periods, then the incremental outcome should be zero.
    max_lag = self.meridian.model_spec.max_lag
    media_selected_times = [self.meridian.input_data.media_time.values[0]]
    selected_times = self.meridian.input_data.time.values[
        (max_lag + 1) :
    ].tolist()
    outcome = self.analyzer.incremental_outcome(
        selected_times=selected_times,
        media_selected_times=media_selected_times,
        include_non_paid_channels=False,
    )
    backend_test_utils.assert_allequal(outcome, backend.zeros_like(outcome))

  def test_incremental_outcome_media_and_selected_times_overlap_non_zero(self):
    # Incremental outcome should be non-zero when there is at least one time
    # period of overlap between media_selected_times and selected_times. In this
    # case, media_selected_times is for week 1 and selected_times is for week
    # `max_lag+1` and the following weeks.
    max_lag = self.meridian.model_spec.max_lag
    excess_times = _N_MEDIA_TIMES - _N_TIMES
    media_selected_times = [self.meridian.input_data.media_time.values[0]]
    selected_times = self.meridian.input_data.time.values[
        (max_lag - excess_times) :
    ].tolist()
    outcome = self.analyzer.incremental_outcome(
        selected_times=selected_times,
        media_selected_times=media_selected_times,
    )
    mean_inc_outcome = backend.reduce_mean(outcome, axis=(0, 1))  # pyrefly: ignore[bad-argument-type]
    self.assertFalse(np.all(np.array(mean_inc_outcome) == 0))

  @parameterized.product(
      use_posterior=[False, True],
      aggregate_geos=[False, True],
      aggregate_times=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[
          None,
          ["2021-04-19", "2021-09-13", "2021-12-13"],
          ["2021-01-25", "2021-02-01"],
      ],
      use_kpi=[False, True],
  )
  def test_incremental_outcome_media_and_rf_returns_correct_shape(
      self,
      use_posterior: bool,
      aggregate_geos: bool,
      aggregate_times: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      use_kpi: bool,
  ):
    outcome = self.analyzer.incremental_outcome(
        use_posterior=use_posterior,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
        include_non_paid_channels=False,
    )
    expected_shape = (_N_CHAINS, _N_KEEP) if use_posterior else (1, _N_DRAWS)
    if not aggregate_geos:
      expected_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    if not aggregate_times:
      if selected_times is not None:
        if all(isinstance(time, bool) for time in selected_times):
          n_times = sum(selected_times)  # pyrefly: ignore[no-matching-overload]
        else:
          n_times = len(selected_times)
      else:
        n_times = _N_TIMES
      expected_shape += (n_times,)
    expected_shape += (_N_MEDIA_CHANNELS + _N_RF_CHANNELS,)
    self.assertEqual(outcome.shape, expected_shape)

  @parameterized.named_parameters(
      dict(
          testcase_name="no_aggregation",
          aggregate_geos=False,
          aggregate_times=False,
          expected_dims=(
              constants.CHAIN,
              constants.DRAW,
              constants.GEO,
              constants.TIME,
              constants.CHANNEL,
          ),
      ),
      dict(
          testcase_name="aggregate_times",
          aggregate_geos=False,
          aggregate_times=True,
          expected_dims=(
              constants.CHAIN,
              constants.DRAW,
              constants.GEO,
              constants.CHANNEL,
          ),
      ),
      dict(
          testcase_name="aggregate_geos",
          aggregate_geos=True,
          aggregate_times=False,
          expected_dims=(
              constants.CHAIN,
              constants.DRAW,
              constants.TIME,
              constants.CHANNEL,
          ),
      ),
      dict(
          testcase_name="aggregate_both",
          aggregate_geos=True,
          aggregate_times=True,
          expected_dims=(
              constants.CHAIN,
              constants.DRAW,
              constants.CHANNEL,
          ),
      ),
  )
  def test_incremental_outcome_xr_shapes(
      self,
      aggregate_geos: bool,
      aggregate_times: bool,
      expected_dims: tuple[str, ...],
  ):
    outcome_xr = self.analyzer.incremental_outcome_xr(
        include_non_paid_channels=False,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
    )

    self.assertIsInstance(outcome_xr, xr.DataArray)
    self.assertEqual(outcome_xr.dims, expected_dims)

    # Verify values match incremental_outcome.
    outcome_tensor = self.analyzer.incremental_outcome(
        include_non_paid_channels=False,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
    )
    np.testing.assert_allclose(outcome_xr.values, np.asarray(outcome_tensor))

  def test_incremental_outcome_xr_selected_dims(self):
    geo_values = self.input_data.geo.values.tolist()
    time_values = self.input_data.time.values.tolist()

    selected_geos = [geo_values[0], geo_values[2]]
    selected_times = [time_values[0], time_values[1]]

    outcome_xr = self.analyzer.incremental_outcome_xr(
        include_non_paid_channels=False,
        selected_geos=selected_geos,
        selected_times=selected_times,
        aggregate_geos=False,
        aggregate_times=False,
    )

    with self.subTest(name="geo"):
      self.assertEqual(list(outcome_xr.geo.values), selected_geos)
    with self.subTest(name="time"):
      self.assertEqual(list(outcome_xr.time.values), selected_times)

  def test_incremental_outcome_xr_include_non_paid_channels(self):
    outcome_xr = self.analyzer.incremental_outcome_xr(
        include_non_paid_channels=True,
        aggregate_geos=False,
        aggregate_times=False,
    )

    self.assertIsInstance(outcome_xr, xr.DataArray)
    expected_dims = (
        constants.CHAIN,
        constants.DRAW,
        constants.GEO,
        constants.TIME,
        constants.CHANNEL,
    )
    self.assertEqual(outcome_xr.dims, expected_dims)

    expected_channels = (
        self.analyzer.model_context.input_data.get_all_channels()
    )
    np.testing.assert_array_equal(outcome_xr.channel.values, expected_channels)

  def test_incremental_outcome_xr_no_aggregation(self):
    outcome_xr = self.analyzer.incremental_outcome_xr(
        include_non_paid_channels=False,
        use_posterior=False,
        aggregate_geos=False,
        aggregate_times=False,
    )

    self.assertEqual(
        outcome_xr.geo.values.tolist(),
        self.analyzer.model_context.input_data.geo.values.tolist(),
    )
    self.assertEqual(
        outcome_xr.time.values.tolist(),
        self.analyzer.model_context.input_data.time.values.tolist(),
    )

  def test_incremental_outcome_xr_selected_times_rejects_boolean_mask(self):
    time_values = self.input_data.time.values.tolist()
    selected_times = (np.arange(len(time_values)) % 2 == 0).tolist()

    with self.assertRaisesRegex(
        ValueError, r"`selected_times` must be a list of strings\."
    ):
      self.analyzer.incremental_outcome_xr(
          include_non_paid_channels=False,
          selected_times=selected_times,  # pyrefly: ignore[bad-argument-type]
          aggregate_geos=False,
          aggregate_times=False,
      )

  def test_incremental_outcome_xr_time_coord_fallback_failure(self):
    # Mock incremental_outcome to return a tensor with a different time size.
    mock_inc = self.enter_context(
        mock.patch.object(
            self.analyzer, "incremental_outcome", autospec=True, spec_set=True
        )
    )
    # Original shape is (n_chains, n_draws, n_geos, n_times, n_channels)
    # We return a shape with different n_times.
    shape = (
        _N_CHAINS,
        _N_DRAWS,
        _N_GEOS,
        _N_TIMES + 1,
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    )
    mock_inc.return_value = np.zeros(shape)

    outcome_xr = self.analyzer.incremental_outcome_xr(
        include_non_paid_channels=False,
        aggregate_geos=False,
        aggregate_times=False,
    )

    # Coordinate for time should be default (integers) because fallback failed
    # and no selected_times were provided.
    self.assertEqual(list(outcome_xr.time.values), list(range(shape[3])))

  # The purpose of this test is to prevent accidental logic change.
  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          expected_outcome=analysis_test_utils.INC_OUTCOME_MEDIA_AND_RF_USE_PRIOR,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          expected_outcome=analysis_test_utils.INC_OUTCOME_MEDIA_AND_RF_USE_POSTERIOR,
      ),
  )
  def test_incremental_outcome_media_and_rf(
      self,
      use_posterior: bool,
      expected_outcome: np.ndarray,
  ):
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data
    )
    outcome = self.analyzer.incremental_outcome(
        use_posterior=use_posterior,
        include_non_paid_channels=False,
    )
    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(expected_outcome),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_compute_incremental_outcome_aggregate_media_and_rf(self):
    mock_incremental_outcome = np.ones(
        (_N_CHAINS, _N_DRAWS, _N_MEDIA_CHANNELS + _N_RF_CHANNELS)
    )
    with mock.patch.object(
        self.analyzer,
        "incremental_outcome",
        return_value=mock_incremental_outcome,
        autospec=True,
    ):
      incremental_outcome_with_totals = np.full(
          (_N_CHAINS, _N_DRAWS, 1),
          _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
          dtype=np.float64,
      )
      outcome = self.analyzer.compute_incremental_outcome_aggregate(
          use_posterior=True,
          include_non_paid_channels=False,
      )
      backend_test_utils.assert_allclose(
          outcome,
          backend.concatenate(
              [  # pyrefly: ignore[bad-argument-type]
                  backend.to_tensor(mock_incremental_outcome),
                  backend.to_tensor(incremental_outcome_with_totals),
              ],
              -1,
          ),
      )

  # The purpose of this test is to prevent accidental logic change.
  def test_incremental_outcome_media_and_rf_new_params(self):
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data
    )
    outcome = self.analyzer.incremental_outcome(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            reach=self.meridian.rf_tensors.reach[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian.rf_tensors.frequency[..., -10:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -10:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian.input_data.time.values[-10:]),
        ),
        include_non_paid_channels=False,
    )
    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(
            analysis_test_utils.INC_OUTCOME_MEDIA_AND_RF_NEW_PARAMS
        ),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_incremental_outcome_media_and_rf_new_params_correct_shape(self):
    model.Meridian.inference_data = mock.PropertyMock(
        return_value=self.inference_data
    )
    outcome = self.analyzer.incremental_outcome(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            reach=self.meridian.rf_tensors.reach[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian.rf_tensors.frequency[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -15:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian.input_data.time.values[-15:]),
        ),
        aggregate_times=False,
        include_non_paid_channels=False,
    )
    self.assertEqual(
        outcome.shape,
        (_N_CHAINS, _N_KEEP, 15, _N_MEDIA_CHANNELS + _N_RF_CHANNELS),
    )

  @parameterized.product(
      selected_geos=[["geo_1", "geo_3"]],
      selected_times=[
          ["2021-04-19", "2021-09-13", "2021-12-13"],
      ],
      aggregate_geos=[False, True],
      aggregate_times=[False, True],
      # (media, rf, non_media_treatments, organic_media, organic_rf)
      # (3, 0, 0, 0, 0) -> 3
      # (0, 2, 0, 0, 0) -> 2
      # (3, 2, 0, 0, 0) -> 5
      # (3, 2, 4, 4, 1) -> 14
      selected_channels=[
          (_N_MEDIA_CHANNELS, 0, 0, 0, 0),
          (0, _N_RF_CHANNELS, 0, 0, 0),
          (_N_MEDIA_CHANNELS, _N_RF_CHANNELS, 0, 0, 0),
          (
              _N_MEDIA_CHANNELS,
              _N_RF_CHANNELS,
              _N_NON_MEDIA_CHANNELS,
              _N_ORGANIC_MEDIA_CHANNELS,
              _N_ORGANIC_RF_CHANNELS,
          ),
      ],
  )
  def test_filter_and_aggregate_geos_and_times_accepts_channel_shape(
      self,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      aggregate_geos: bool,
      aggregate_times: bool,
      selected_channels: tuple[int, int, int, int, int],
  ):
    (
        n_media_channels,
        n_rf_channels,
        n_non_media_channels,
        n_organic_media_channels,
        n_organic_rf_channels,
    ) = selected_channels
    tensors_list = []
    if n_media_channels > 0:
      tensors_list.append(backend.to_tensor(self.not_lagged_input_data.media))
    if n_rf_channels > 0:
      tensors_list.append(backend.to_tensor(self.not_lagged_input_data.reach))
    if n_non_media_channels > 0:
      tensors_list.append(
          backend.to_tensor(self.not_lagged_input_data.non_media_treatments)
      )
    if n_organic_media_channels > 0:
      tensors_list.append(
          backend.to_tensor(self.not_lagged_input_data.organic_media)
      )
    if n_organic_rf_channels > 0:
      tensors_list.append(
          backend.to_tensor(self.not_lagged_input_data.organic_reach)
      )
    tensor = backend.concatenate(tensors_list, axis=-1)
    modified_tensor = self.analyzer.filter_and_aggregate_geos_and_times(
        tensor,
        selected_geos=selected_geos,
        selected_times=selected_times,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        flexible_time_dim=False,
        has_media_dim=True,
    )
    expected_shape = ()
    if not aggregate_geos:
      expected_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    if not aggregate_times:
      if selected_times is not None:
        if all(isinstance(time, bool) for time in selected_times):
          n_times = sum(selected_times)  # pyrefly: ignore[no-matching-overload]
        else:
          n_times = len(selected_times)
      else:
        n_times = _N_TIMES
      expected_shape += (n_times,)
    expected_shape += (
        n_media_channels
        + n_rf_channels
        + n_non_media_channels
        + n_organic_media_channels
        + n_organic_rf_channels,
    )
    self.assertEqual(modified_tensor.shape, expected_shape)

  @parameterized.product(
      # (media, rf, non_media_treatments, organic_media, organic_rf[, all])
      # (3, 0, 0, 0, 0[, 1]) -> 3, 4
      # (0, 2, 0, 0, 0[, 1]) -> 2, 3
      # (3, 2, 0, 0, 0[, 1]) -> 5, 6
      # (3, 2, 4, 4, 1[, 1]) -> 14, 15
      num_channels=[1, 7, 8, 9, 10, 11, 12, 13],
  )
  def test_filter_and_aggregate_geos_and_times_wrong_channels_fails(
      self,
      num_channels=int,
  ):
    self.assertNotIn(
        num_channels,
        [
            _N_MEDIA_CHANNELS,
            _N_RF_CHANNELS,
            _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
            _N_MEDIA_CHANNELS
            + _N_RF_CHANNELS
            + _N_NON_MEDIA_CHANNELS
            + _N_ORGANIC_MEDIA_CHANNELS
            + _N_ORGANIC_RF_CHANNELS,
        ],
    )
    tensor = backend.concatenate(
        [  # pyrefly: ignore[bad-argument-type]
            backend.to_tensor(self.not_lagged_input_data.media),
            backend.to_tensor(self.not_lagged_input_data.reach),
            backend.to_tensor(self.not_lagged_input_data.non_media_treatments),
            backend.to_tensor(self.not_lagged_input_data.organic_media),
            backend.to_tensor(self.not_lagged_input_data.organic_reach),
        ],
        axis=-1,
    )
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The tensor must have shape [..., n_geos, n_times, n_channels] or [...,"
        " n_geos, n_times] if `flexible_time_dim=False`.",
    ):
      self.analyzer.filter_and_aggregate_geos_and_times(
          tensor[..., :num_channels],
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          expected_outcome=analysis_test_utils.INC_OUTCOME_NON_PAID_USE_PRIOR,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          expected_outcome=analysis_test_utils.INC_OUTCOME_NON_PAID_USE_POSTERIOR,
      ),
  )
  def test_incremental_outcome_organic_media(
      self,
      use_posterior: bool,
      expected_outcome: np.ndarray,
  ):
    outcome = self.analyzer.incremental_outcome(
        use_posterior=use_posterior,
    )
    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(expected_outcome),
        rtol=1e-2,
        atol=1e-2,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          expected_result=analysis_test_utils.INC_OUTCOME_NON_MEDIA_USE_PRIOR,
          non_media_baseline_values=None,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          expected_result=analysis_test_utils.INC_OUTCOME_NON_MEDIA_USE_POSTERIOR,
          non_media_baseline_values=None,
      ),
      dict(
          testcase_name="all_min",
          use_posterior=True,
          expected_result=analysis_test_utils.INC_OUTCOME_NON_MEDIA_MIN,
          non_media_baseline_values=[
              -7.229473,
              -7.1908092,
              -3.0269506,
              -6.3038673,
          ],
      ),
      dict(
          testcase_name="all_max",
          use_posterior=True,
          expected_result=analysis_test_utils.INC_OUTCOME_NON_MEDIA_MAX,
          non_media_baseline_values=[
              14.567047,
              15.695609,
              11.22775,
              14.682818,
          ],
      ),
      dict(
          testcase_name="mix",
          use_posterior=True,
          expected_result=analysis_test_utils.INC_OUTCOME_NON_MEDIA_MIX,
          non_media_baseline_values=[
              -7.229473,
              15.695609,
              11.22775,
              -6.3038673,
          ],
      ),
      dict(
          testcase_name="mix_as_floats",
          use_posterior=True,
          expected_result=analysis_test_utils.INC_OUTCOME_NON_MEDIA_MIX,
          non_media_baseline_values=[
              -7.229473,
              15.695609,
              11.22775,
              -6.3038673,
          ],
      ),
      dict(
          testcase_name="all_fixed",
          use_posterior=True,
          expected_result=analysis_test_utils.INC_OUTCOME_NON_MEDIA_FIXED,
          non_media_baseline_values=[45.2, 1.03, 0.24, 7.77],
      ),
  )
  def test_incremental_outcome_non_media(
      self,
      use_posterior: bool,
      expected_result: np.ndarray,
      non_media_baseline_values: Sequence[float] | None,
  ):
    outcome = self.analyzer.incremental_outcome(
        use_posterior=use_posterior,
        include_non_paid_channels=True,
        non_media_baseline_values=non_media_baseline_values,
    )

    backend_test_utils.assert_allclose(
        outcome,
        backend.to_tensor(expected_result),
        rtol=2e-2,
        atol=1e-2,
    )

  def test_incremental_outcome_non_media_scaling_factor0_calls_baseline(self):
    with mock.patch.object(
        tensors.DataTensorsBuilder,
        "build_counterfactual_inputs",
        wraps=tensors.DataTensorsBuilder(
            self.analyzer.model_context
        ).build_counterfactual_inputs,
    ) as mock_build:
      self.analyzer.incremental_outcome(
          use_posterior=True,
          include_non_paid_channels=True,
          scaling_factor0=0.5,
          scaling_factor1=1.0,
          non_media_baseline_values=[45.2, 1.03, 0.24, 7.77],
      )
      self.assertEqual(mock_build.call_count, 2)
      _, kwargs1 = mock_build.call_args_list[0]
      _, kwargs0 = mock_build.call_args_list[1]
      self.assertFalse(kwargs1["is_baseline"])
      self.assertTrue(kwargs0["is_baseline"])

  def test_incremental_outcome_wrong_baseline_types_shape_raises_exception(
      self,
  ):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The number of non-media channels (4) does not match the number of"
        " baseline values (3).",
    ):
      self.analyzer.incremental_outcome(
          non_media_baseline_values=[13, -4, 2.8],
          include_non_paid_channels=True,
      )

  def test_incremental_outcome_wrong_baseline_type_raises_exception(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "Invalid `non_media_baseline_values` value: 'min'. Only float"
        " numbers are supported.",
    ):
      self.analyzer.incremental_outcome(
          non_media_baseline_values=["min", "max", "max", 5.0],  # pyrefly: ignore[bad-argument-type]
          include_non_paid_channels=True,
      )

  @parameterized.product(
      use_posterior=[False, True],
      aggregate_geos=[False, True],
      aggregate_times=[False, True],
      geos_to_include=[None, ["geo_1", "geo_3"]],
      times_to_include=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
  )
  def test_expected_outcome_non_paid_returns_correct_shape(
      self,
      use_posterior: bool,
      aggregate_geos: bool,
      aggregate_times: bool,
      geos_to_include: Sequence[str] | None,
      times_to_include: Sequence[str] | None,
  ):
    outcome = self.analyzer.expected_outcome(
        use_posterior=use_posterior,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        selected_geos=geos_to_include,
        selected_times=times_to_include,
    )
    expected_shape = (_N_CHAINS, _N_KEEP) if use_posterior else (1, _N_DRAWS)
    if not aggregate_geos:
      expected_shape += (
          (len(geos_to_include),) if geos_to_include is not None else (_N_GEOS,)
      )
    if not aggregate_times:
      expected_shape += (
          (len(times_to_include),)
          if times_to_include is not None
          else (_N_TIMES,)
      )
    self.assertEqual(outcome.shape, expected_shape)

  @parameterized.product(
      aggregate_geos=[False, True],
      aggregate_times=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
      include_non_paid_channels=[False, True],
  )
  def test_all_channels_summary_returns_correct_shapes(
      self,
      aggregate_geos: bool,
      aggregate_times: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      include_non_paid_channels: bool,
  ):
    channels = (
        self.meridian.input_data.get_all_channels()
        if include_non_paid_channels
        else self.meridian.input_data.get_all_paid_channels()
    )

    media_summary = self.analyzer.summary_metrics(
        confidence_level=0.8,
        marginal_roi_by_reach=False,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        selected_geos=selected_geos,
        selected_times=selected_times,
        include_non_paid_channels=include_non_paid_channels,
    )
    expected_channel_shape = ()
    if not aggregate_geos:
      expected_channel_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    if not aggregate_times:
      expected_channel_shape += (
          (len(selected_times),) if selected_times is not None else (_N_TIMES,)
      )

    # (ch_1, ch_2, ..., All_Channels, [mean, median, ci_lo, ci_hi],
    # [prior, posterior])
    expected_channel_shape += (len(channels) + 1,)
    expected_shape = expected_channel_shape + (
        4,
        2,
    )
    self.assertEqual(media_summary.incremental_outcome.shape, expected_shape)
    self.assertEqual(media_summary.pct_of_contribution.shape, expected_shape)
    if aggregate_times:
      self.assertEqual(media_summary.effectiveness.shape, expected_shape)
    else:
      self.assertNotIn(constants.EFFECTIVENESS, media_summary.data_vars)

  def test_baseline_summary_returns_correct_values(self):
    baseline_summary = self.analyzer.baseline_summary_metrics(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL,
        aggregate_geos=True,
        aggregate_times=True,
        selected_geos=None,
        selected_times=None,
    )
    self.assertIsNotNone(baseline_summary.baseline_outcome)
    self.assertIsNotNone(baseline_summary.pct_of_contribution)
    backend_test_utils.assert_allclose(
        baseline_summary.baseline_outcome,
        analysis_test_utils.SAMPLE_BASELINE_EXPECTED_OUTCOME_NON_PAID,
        atol=1e-2,
        rtol=1e-2,
    )
    backend_test_utils.assert_allclose(
        baseline_summary.pct_of_contribution,
        analysis_test_utils.SAMPLE_BASELINE_PCT_OF_CONTRIBUTION_NON_PAID,
        atol=1e-2,
        rtol=1e-2,
    )

  def test_adstock_decay_dataframe(self):
    adstock_decay_dataframe = self.analyzer.adstock_decay(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL
    )

    self.assertEqual(
        list(adstock_decay_dataframe.columns),
        [
            constants.CHANNEL,
            constants.TIME_UNITS,
            constants.DISTRIBUTION,
            constants.CI_HI,
            constants.CI_LO,
            constants.MEAN,
            constants.IS_INT_TIME_UNIT,
        ],
    )
    self.assertSetEqual(
        set(adstock_decay_dataframe[constants.CHANNEL].unique()),
        _SAMPLE_ALL_CHANNELS,
    )

    mean_col = adstock_decay_dataframe[constants.MEAN]
    ci_lo_col = adstock_decay_dataframe[constants.CI_LO]
    ci_hi_col = adstock_decay_dataframe[constants.CI_HI]

    self.assertEmpty(
        adstock_decay_dataframe[mean_col < ci_lo_col],
        msg="Mean expected to be greater than or equal to CI_LO",
    )
    self.assertEmpty(
        adstock_decay_dataframe[mean_col > ci_hi_col],
        msg="Mean expected to be less than or equal to CI_HI",
    )

  def test_adstock_decay_effect_values(self):
    adstock_decay_dataframe = self.analyzer.adstock_decay(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL
    )

    first_channel = adstock_decay_dataframe[constants.CHANNEL].iloc[0]
    first_channel_df = adstock_decay_dataframe[
        adstock_decay_dataframe[constants.CHANNEL] == first_channel
    ]
    prior_df = first_channel_df[
        first_channel_df[constants.DISTRIBUTION] == constants.PRIOR
    ]
    posterior_df = first_channel_df[
        first_channel_df[constants.DISTRIBUTION] == constants.POSTERIOR
    ]

    mean_arr_prior = np.array(prior_df[constants.MEAN])
    ci_lo_arr_prior = np.array(prior_df[constants.CI_LO])
    ci_hi_arr_prior = np.array(prior_df[constants.CI_HI])

    mean_arr_posterior = np.array(posterior_df[constants.MEAN])
    ci_lo_arr_posterior = np.array(posterior_df[constants.CI_LO])
    ci_hi_arr_posterior = np.array(posterior_df[constants.CI_HI])

    self.assertTrue(
        (np.diff(mean_arr_prior) <= 0).all(),
        msg="Prior Means are not monotonically decreasing",
    )
    self.assertTrue(
        (np.diff(ci_lo_arr_prior) <= 0).all(),
        msg="Prior CI_LOs are not monotonically decreasing",
    )
    self.assertTrue(
        (np.diff(ci_hi_arr_prior) <= 0).all(),
        msg="Prior CI_HIs are not monotonically decreasing",
    )

    self.assertTrue(
        (np.diff(mean_arr_posterior) <= 0).all(),
        msg="Posterior Means are not monotonically decreasing",
    )
    self.assertTrue(
        (np.diff(ci_lo_arr_posterior) <= 0).all(),
        msg="Posterior CI_LOs are not monotonically decreasing",
    )
    self.assertTrue(
        (np.diff(ci_hi_arr_posterior) <= 0).all(),
        msg="Posterior CI_HIs are not monotonically decreasing",
    )

  def test_adstock_decay_math_correct(self):
    """Verifies values for Paid Media channels."""
    adstock_decay_dataframe = self.analyzer.adstock_decay(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL
    )

    # Testing "ch_0" (Paid Media)
    first_channel_df = adstock_decay_dataframe[
        adstock_decay_dataframe[constants.CHANNEL] == "ch_0"
    ]

    backend_test_utils.assert_allclose(
        list(first_channel_df[constants.CI_HI])[:5],
        analysis_test_utils.ADSTOCK_DECAY_CI_HI,
        atol=1e-3,
    )

    backend_test_utils.assert_allclose(
        list(first_channel_df[constants.CI_LO])[:5],
        analysis_test_utils.ADSTOCK_DECAY_CI_LO,
        atol=1e-3,
    )

    backend_test_utils.assert_allclose(
        list(first_channel_df[constants.MEAN])[:5],
        analysis_test_utils.ADSTOCK_DECAY_MEAN,
        atol=1e-3,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="organic_media",
          channel_name="organic_media_0",
          expected_ci_hi=analysis_test_utils.ORGANIC_ADSTOCK_DECAY_CI_HI,
          expected_ci_lo=analysis_test_utils.ORGANIC_ADSTOCK_DECAY_CI_LO,
          expected_mean=analysis_test_utils.ORGANIC_ADSTOCK_DECAY_MEAN,
      ),
      dict(
          testcase_name="organic_rf",
          channel_name="organic_rf_ch_0",
          expected_ci_hi=analysis_test_utils.ORGANIC_RF_ADSTOCK_DECAY_CI_HI,
          expected_ci_lo=analysis_test_utils.ORGANIC_RF_ADSTOCK_DECAY_CI_LO,
          expected_mean=analysis_test_utils.ORGANIC_RF_ADSTOCK_DECAY_MEAN,
      ),
  )
  def test_adstock_decay_organic_channels_math_correct(
      self, channel_name, expected_ci_hi, expected_ci_lo, expected_mean
  ):
    adstock_decay_dataframe = self.analyzer.adstock_decay(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL
    )

    channel_df = adstock_decay_dataframe[
        adstock_decay_dataframe[constants.CHANNEL] == channel_name
    ]

    channel_df = channel_df.sort_values(
        by=[constants.DISTRIBUTION, constants.TIME_UNITS],
        ascending=[False, True],
    )

    backend_test_utils.assert_allclose(
        list(channel_df[constants.CI_HI])[:5],
        expected_ci_hi,
        atol=1e-3,
    )

    backend_test_utils.assert_allclose(
        list(channel_df[constants.CI_LO])[:5],
        expected_ci_lo,
        atol=1e-3,
    )

    backend_test_utils.assert_allclose(
        list(channel_df[constants.MEAN])[:5],
        expected_mean,
        atol=1e-3,
    )

  def test_adstock_decay_time_unit_integer_indication_correct(self):
    adstock_decay_dataframe = self.analyzer.adstock_decay(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL
    )
    is_true_df = adstock_decay_dataframe[
        adstock_decay_dataframe[constants.IS_INT_TIME_UNIT]
    ]
    for i in range(len(is_true_df[constants.TIME_UNITS])):
      self.assertEqual(
          list(is_true_df[constants.TIME_UNITS])[i],
          int(list(is_true_df[constants.TIME_UNITS])[i]),
      )

  def test_adstock_decay_index_is_standard_range_index(self):
    adstock_df = self.analyzer.adstock_decay()

    self.assertNotEmpty(adstock_df)
    self.assertEqual(adstock_df.index.start, 0)
    self.assertEqual(adstock_df.index.step, 1)
    self.assertLen(adstock_df, adstock_df.index.stop)

  def test_hill_histogram_column_names(self):
    hill_histogram_table = self.analyzer._get_hill_histogram_dataframe(
        n_bins=25
    )
    self.assertEqual(
        list(hill_histogram_table.columns),
        [
            constants.CHANNEL,
            constants.CHANNEL_TYPE,
            constants.SCALED_COUNT_HISTOGRAM,
            constants.COUNT_HISTOGRAM,
            constants.START_INTERVAL_HISTOGRAM,
            constants.END_INTERVAL_HISTOGRAM,
        ],
    )

  def test_hill_calculation_dataframe_properties(self):
    hill_table = self.analyzer.hill_curves()
    hist_df = hill_table[hill_table[constants.COUNT_HISTOGRAM].notna()]

    expected_columns = [
        constants.CHANNEL,
        constants.MEDIA_UNITS,
        constants.DISTRIBUTION,
        constants.CI_HI,
        constants.CI_LO,
        constants.MEAN,
        constants.CHANNEL_TYPE,
        constants.SCALED_COUNT_HISTOGRAM,
        constants.COUNT_HISTOGRAM,
        constants.START_INTERVAL_HISTOGRAM,
        constants.END_INTERVAL_HISTOGRAM,
    ]
    self.assertListEqual(list(hill_table.columns), expected_columns)

    all_channels_present = set(hill_table[constants.CHANNEL].unique())
    self.assertSetEqual(all_channels_present, _SAMPLE_ALL_CHANNELS)

    self.assertSetEqual(
        set(
            hill_table[hill_table[constants.CHANNEL_TYPE] == constants.MEDIA][
                constants.CHANNEL
            ].unique()
        ),
        _SAMPLE_PAID_MEDIA_CHANNELS,
    )
    self.assertSetEqual(
        set(
            hill_table[hill_table[constants.CHANNEL_TYPE] == constants.RF][
                constants.CHANNEL
            ].unique()
        ),
        _SAMPLE_RF_CHANNELS,
    )
    self.assertSetEqual(
        set(
            hill_table[
                hill_table[constants.CHANNEL_TYPE] == constants.ORGANIC_MEDIA
            ][constants.CHANNEL].unique()
        ),
        _SAMPLE_ORGANIC_MEDIA_CHANNELS,
    )
    self.assertSetEqual(
        set(
            hill_table[
                hill_table[constants.CHANNEL_TYPE] == constants.ORGANIC_RF
            ][constants.CHANNEL].unique()
        ),
        _SAMPLE_ORGANIC_RF_CHANNELS,
    )
    self.assertTrue(hist_df.index.is_unique)

    # Check CI properties for valid rows (where MEAN is present)
    curve_df = hill_table[hill_table[constants.MEAN].notna()]
    ci_lo_col = curve_df[constants.CI_LO]
    ci_hi_col = curve_df[constants.CI_HI]
    mean_col = curve_df[constants.MEAN]

    self.assertEmpty(
        curve_df[mean_col < ci_lo_col],
        msg="Mean expected to be >= CI_LO",
    )
    self.assertEmpty(
        curve_df[mean_col > ci_hi_col],
        msg="Mean expected to be <= CI_HI",
    )

  def test_hill_calculation_curve_data_correct(self):
    """Verifies Paid Media values."""
    hill_table = self.analyzer.hill_curves()
    hill_table = hill_table[
        hill_table[constants.CHANNEL_TYPE] == constants.MEDIA
    ]

    backend_test_utils.assert_allclose(
        list(hill_table[constants.CI_HI])[:5],
        np.array(analysis_test_utils.HILL_CURVES_CI_HI),
        atol=1e-5,
    )
    backend_test_utils.assert_allclose(
        list(hill_table[constants.CI_LO])[:5],
        np.array(analysis_test_utils.HILL_CURVES_CI_LO),
        atol=1e-5,
    )
    backend_test_utils.assert_allclose(
        list(hill_table[constants.MEAN])[:5],
        np.array(analysis_test_utils.HILL_CURVES_MEAN),
        atol=1e-5,
    )

  def test_hill_calculation_histogram_data_correct(self):
    """Verifies Paid Media values."""
    hill_table = self.analyzer.hill_curves()
    hill_table = hill_table[
        hill_table[constants.CHANNEL_TYPE] == constants.MEDIA
    ]

    # The Histogram data is in the bottom portion of the DataFrame for
    # Altair plotting purposes.
    backend_test_utils.assert_allclose(
        list(hill_table[constants.SCALED_COUNT_HISTOGRAM])[-5:],
        np.array(analysis_test_utils.HILL_CURVES_SCALED_COUNT_HISTOGRAM),
        atol=1e-5,
    )
    # The count histogram is derived from float32 media values, so the
    # last digits vary slightly across backends and library builds.
    backend_test_utils.assert_allclose(
        list(hill_table[constants.COUNT_HISTOGRAM])[-5:],
        np.array(analysis_test_utils.HILL_CURVES_COUNT_HISTOGRAM),
        rtol=1e-5,
        atol=1e-5,
    )
    backend_test_utils.assert_allclose(
        list(hill_table[constants.START_INTERVAL_HISTOGRAM])[-5:],
        np.array(analysis_test_utils.HILL_CURVES_START_INTERVAL_HISTOGRAM),
        atol=1e-5,
    )
    backend_test_utils.assert_allclose(
        list(hill_table[constants.END_INTERVAL_HISTOGRAM])[-5:],
        np.array(analysis_test_utils.HILL_CURVES_END_INTERVAL_HISTOGRAM),
        atol=1e-5,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="organic_media_test",
          channel_name="organic_media_1",
          expected_channel_type=constants.ORGANIC_MEDIA,
      ),
      dict(
          testcase_name="organic_rf_test",
          channel_name="organic_rf_ch_0",
          expected_channel_type=constants.ORGANIC_RF,
      ),
  )
  def test_hill_curves_organic_curve_data_correct(
      self, channel_name, expected_channel_type
  ):
    hill_table = self.analyzer.hill_curves()

    df = (
        hill_table[
            (hill_table[constants.CHANNEL] == channel_name)
            & (hill_table[constants.DISTRIBUTION] == constants.POSTERIOR)
        ]
        .sort_values(constants.MEDIA_UNITS)
        .dropna(subset=[constants.MEAN])
    )

    self.assertNotEmpty(df)
    self.assertEqual(df[constants.CHANNEL_TYPE].iloc[0], expected_channel_type)
    self.assertTrue(df[constants.MEAN].is_monotonic_increasing)
    self.assertLessEqual(df[constants.MEAN].iloc[-1], 1.0)
    self.assertGreaterEqual(df[constants.MEAN].iloc[0], 0.0)
    self.assertLess(df[constants.MEDIA_UNITS].iloc[0], 0.1)
    self.assertAlmostEqual(df[constants.MEAN].iloc[0], 0.0, delta=1e-3)

  @parameterized.named_parameters(
      dict(
          testcase_name="organic_media_test",
          channel_name="organic_media_0",
          expected_channel_type=constants.ORGANIC_MEDIA,
      ),
      dict(
          testcase_name="organic_rf_test",
          channel_name="organic_rf_ch_0",
          expected_channel_type=constants.ORGANIC_RF,
      ),
  )
  def test_hill_curves_organic_histogram_data_correct(
      self, channel_name, expected_channel_type
  ):
    n_bins = 25
    hill_table = self.analyzer.hill_curves(n_bins=n_bins)

    hist_df = hill_table[hill_table[constants.CHANNEL] == channel_name].dropna(
        subset=[constants.COUNT_HISTOGRAM]
    )

    self.assertNotEmpty(hist_df)
    self.assertLen(hist_df, n_bins)
    self.assertEqual(
        hist_df[constants.CHANNEL_TYPE].iloc[0], expected_channel_type
    )
    self.assertTrue((hist_df[constants.COUNT_HISTOGRAM] >= 0).all())
    self.assertTrue((hist_df[constants.SCALED_COUNT_HISTOGRAM] <= 1.0001).all())
    np.testing.assert_allclose(
        hist_df[constants.START_INTERVAL_HISTOGRAM].iloc[1:].values,
        hist_df[constants.END_INTERVAL_HISTOGRAM].iloc[:-1].values,
        atol=1e-6,
        err_msg="Histogram bin start/end edges do not align correctly.",
    )

  def test_response_curves_use_only_paid_channels(self):
    response_curve_data = self.analyzer.response_curves(by_reach=False)
    self.assertIn(constants.CHANNEL, response_curve_data.coords)
    self.assertLen(
        response_curve_data.coords[constants.CHANNEL],
        len(self.meridian.input_data.get_all_paid_channels()),
    )

  def test_summary_metrics_with_non_media_baseline_values(self):
    # Call summary_metrics with non-default value of
    # non_media_baseline_values argument.
    with mock.patch.object(
        self.analyzer,
        "compute_incremental_outcome_aggregate",
        wraps=self.analyzer.compute_incremental_outcome_aggregate,
    ) as mock_compute_incremental_outcome_aggregate:
      self.analyzer.summary_metrics(
          include_non_paid_channels=True,
          non_media_baseline_values=[0.0, 7, 1.0, -1],
      )

    # Assert that _compute_incremental_outcome_aggregate was called the right
    # number of times with the right arguments.
    self.assertEqual(mock_compute_incremental_outcome_aggregate.call_count, 4)

    # Both calls with include_non_paid_channels=True and given
    # non_media_baseline_values
    for call in mock_compute_incremental_outcome_aggregate.call_args_list:
      _, kwargs = call
      self.assertEqual(kwargs["include_non_paid_channels"], True)
      self.assertEqual(kwargs["non_media_baseline_values"], [0.0, 7, 1.0, -1])

  def test_baseline_summary_metrics_with_non_media_baseline_values(self):
    # Call baseline_summary_metrics with non-default value of
    # non_media_baseline_values argument.
    with mock.patch.object(
        self.analyzer,
        "_calculate_baseline_expected_outcome",
        wraps=self.analyzer._calculate_baseline_expected_outcome,
    ) as mock_calculate_baseline_expected_outcome:
      self.analyzer.baseline_summary_metrics(
          non_media_baseline_values=[0.0, 3, 1.0, 4.5],
      )

    # Assert that _calculate_baseline_expected_outcome was called the right
    # number of times with the right arguments.
    self.assertEqual(mock_calculate_baseline_expected_outcome.call_count, 2)
    for call in mock_calculate_baseline_expected_outcome.call_args_list:
      _, kwargs = call
      self.assertEqual(kwargs["non_media_baseline_values"], [0.0, 3, 1.0, 4.5])

  def test_expected_vs_actual_with_non_media_baseline_values(self):
    # Call expected_vs_actual with non-default value of
    # non_media_baseline_values argument.
    with mock.patch.object(
        self.analyzer,
        "_calculate_baseline_expected_outcome",
        wraps=self.analyzer._calculate_baseline_expected_outcome,
    ) as mock_calculate_baseline_expected_outcome:
      self.analyzer.expected_vs_actual_data(
          non_media_baseline_values=[0.0, 22, 1.0, 2.2],
      )

    # Assert that _calculate_baseline_expected_outcome was called the right
    # number of times with the right arguments.
    self.assertEqual(mock_calculate_baseline_expected_outcome.call_count, 1)
    _, kwargs = mock_calculate_baseline_expected_outcome.call_args
    self.assertEqual(kwargs["non_media_baseline_values"], [0.0, 22, 1.0, 2.2])

  def test_incremental_outcome_impl_without_non_media_baseline_raises_exception(
      self,
  ):
    with self.assertRaisesRegex(
        ValueError,
        r"`non_media_treatments_baseline_normalized` must be passed to"
        r" `_incremental_outcome_impl` when `non_media_treatments` data is"
        r" present\.",
    ):
      self.analyzer._incremental_outcome_impl(
          data_tensors=tensors.DataTensors(
              non_media_treatments=self.meridian.non_media_treatments
          ),
          dist_tensors=tensors.DistributionTensors(),
      )

  def test_get_incremental_kpi_without_non_media_baseline_raises_exception(
      self,
  ):
    with self.assertRaisesRegex(
        ValueError,
        r"`non_media_treatments_baseline_normalized` must be passed to"
        r" `get_incremental_kpi` when `non_media_treatments` data is"
        r" present\.",
    ):
      self.analyzer.get_incremental_kpi(
          data_tensors=tensors.DataTensors(
              non_media_treatments=self.meridian.non_media_treatments
          ),
          dist_tensors=tensors.DistributionTensors(),
      )

  def test_calculate_raw_incremental_kpi_pass_through(self):
    mock_data_tensors = mock.create_autospec(
        analyzer.DataTensors, spec_set=True, instance=True
    )
    mock_dist_tensors = mock.create_autospec(
        analyzer.DistributionTensors, spec_set=True, instance=True
    )
    baseline = [1.0, 2.0]
    expected_result = mock.create_autospec(
        backend.Tensor, spec_set=True, instance=True
    )

    with mock.patch.object(
        self.analyzer,
        "get_incremental_kpi",
        return_value=expected_result,
        autospec=True,
    ) as mock_get_incremental_kpi:
      result = self.analyzer.get_incremental_kpi(
          data_tensors=mock_data_tensors,
          dist_tensors=mock_dist_tensors,
          non_media_treatments_baseline_normalized=baseline,
      )

      self.assertIs(result, expected_result)
      mock_get_incremental_kpi.assert_called_once_with(
          data_tensors=mock_data_tensors,
          dist_tensors=mock_dist_tensors,
          non_media_treatments_baseline_normalized=baseline,
      )

  @mock.patch.object(analyzer.np, "histogram", autospec=True, spec_set=True)
  def test_hill_curves_scaled_histogram_avoids_nan_on_zero_counts(
      self, mock_np_histogram
  ):
    n_bins = 10
    mock_counts = np.zeros(n_bins)
    mock_buckets = np.linspace(0, 1, n_bins + 1)
    mock_np_histogram.return_value = (mock_counts, mock_buckets)

    hill_curves_df = self.analyzer.hill_curves(n_bins=n_bins)
    histogram_part = hill_curves_df[
        (hill_curves_df[constants.CHANNEL_TYPE] == constants.MEDIA)
        & (hill_curves_df[constants.COUNT_HISTOGRAM].notna())
    ].copy()

    has_nan = histogram_part[constants.SCALED_COUNT_HISTOGRAM].isna().any()
    self.assertFalse(
        has_nan,
        "NaN found in scaled_count_histogram.",
    )

  def test_get_historical_spend_deprecated_warning(self):
    with self.assertWarnsRegex(
        DeprecationWarning,
        "`get_historical_spend` is deprecated. Please use"
        " `get_aggregated_spend` with `new_data=None` instead.",
    ):
      self.analyzer.get_historical_spend(
          selected_times=None, include_media=True, include_rf=True
      )

  def test_summary_metrics_optimal_frequency_deprecated_warning(self):
    with self.assertWarnsRegex(
        DeprecationWarning,
        "The `optimal_frequency` argument of `summary_metrics` is unused",
    ):
      self.analyzer.summary_metrics(optimal_frequency=[1.0])

  def test_get_historical_spend_calls_get_aggregated_spend(self):
    with mock.patch.object(
        self.analyzer,
        "get_aggregated_spend",
        autospec=True,
    ) as mock_get_aggregated_spend:
      self.analyzer.get_historical_spend(
          selected_times=None, include_media=True, include_rf=True
      )
      mock_get_aggregated_spend.assert_called_once_with(
          selected_times=None, include_media=True, include_rf=True
      )

  def test_get_aggregated_spend_correct_channel_names(self):
    actual_hist_spend = self.analyzer.get_aggregated_spend()
    expected_channel_names = self.input_data.get_all_paid_channels()

    self.assertCountEqual(
        expected_channel_names, actual_hist_spend.channel.data
    )

  def test_get_aggregated_spend_correct_values(self):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )

    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=1,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    # Avoid the pytype check complaint.
    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[3.0], [3.1], [3.2]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec(max_lag=15)
    # Patch validation to avoid errors due to mismatched inference data
    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    # All times are selected.
    actual_hist_spend = meridian_analyzer.get_aggregated_spend()
    expected_all_spend = np.array([3.3, 6.3, 9.3])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_get_aggregated_spend_without_aggregate_times_correct_values(self):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )

    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=1,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    # Avoid the pytype check complaint.
    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[3.0], [3.1], [3.2]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec(max_lag=15)
    # Patch validation to avoid errors due to mismatched inference data
    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    actual_hist_spend = meridian_analyzer.get_aggregated_spend(
        aggregate_times=False
    )
    self.assertEqual(actual_hist_spend.dims, ("time", "channel"))
    self.assertEqual(
        list(actual_hist_spend.time.values), list(data.time.values)
    )
    expected_all_spend = np.array([
        [1.0, 2.0, 3.0],
        [1.1, 2.1, 3.1],
        [1.2, 2.2, 3.2],
    ])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_get_aggregated_spend_new_data_correct_values(self):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )

    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=1,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    # Avoid the pytype check complaint.
    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[3.0], [3.1], [3.2]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec()
    # Patch validation to avoid errors due to mismatched inference data
    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    # All times are selected.
    new_media_spend = backend.to_tensor([[[1, 2], [2, 3], [3, 4]]])
    actual_hist_spend = meridian_analyzer.get_aggregated_spend(
        new_data=tensors.DataTensors(
            media_spend=new_media_spend,
        )
    )
    expected_all_spend = np.array([6, 9, 9.3])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_get_aggregated_spend_new_data_without_aggregate_times_correct_values(
      self,
  ):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )
    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=1,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[3.0], [3.1], [3.2]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec()

    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    new_media = backend.to_tensor([[[1.0, 1.0], [1.0, 1.0]]])
    new_reach = backend.to_tensor([[[1.0], [1.0]]])
    new_frequency = backend.to_tensor([[[1.0], [1.0]]])
    new_media_spend = backend.to_tensor([[[10.0, 20.0], [30.0, 40.0]]])
    new_rf_spend = backend.to_tensor([[[50.0], [60.0]]])
    new_time = ["2024-01-01", "2024-01-08"]

    new_data = analyzer.DataTensors(
        media=new_media,
        reach=new_reach,
        frequency=new_frequency,
        media_spend=new_media_spend,
        rf_spend=new_rf_spend,
        time=new_time,
    )

    actual_hist_spend = meridian_analyzer.get_aggregated_spend(
        new_data=new_data,
        aggregate_times=False,
    )
    self.assertEqual(actual_hist_spend.dims, ("time", "channel"))
    self.assertEqual(
        list(actual_hist_spend.time.values), ["2024-01-01", "2024-01-08"]
    )
    expected_all_spend = np.array([
        [10.0, 20.0, 50.0],
        [30.0, 40.0, 60.0],
    ])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_aggregate_spend_correct_values(self):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )
    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=2,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    # Avoid the pytype check complaint.
    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([
            [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]],
            [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]],
        ]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )

    model_spec = spec.ModelSpec(max_lag=15)

    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    actual_spend = meridian_analyzer._aggregate_spend(
        channel_spend=backend.to_tensor(data.media_spend.values),
        channel_names=list(data.media_channel.values),
        aggregate_times=True,
    )
    self.assertEqual(actual_spend.dims, (constants.CHANNEL,))
    backend_test_utils.assert_allclose(actual_spend.data, [6.6, 12.6])

    actual_spend_no_agg = meridian_analyzer._aggregate_spend(
        channel_spend=backend.to_tensor(data.media_spend.values),
        channel_names=list(data.media_channel.values),
        aggregate_times=False,
        time_dims=list(data.time.values),
    )
    self.assertEqual(
        actual_spend_no_agg.dims, (constants.TIME, constants.CHANNEL)
    )
    backend_test_utils.assert_allclose(
        actual_spend_no_agg.data, [[2.0, 4.0], [2.2, 4.2], [2.4, 4.4]]
    )

  def test_get_aggregated_spend_selected_times_correct_values(self):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )

    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=1,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    # Avoid the pytype check complaint.
    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[3.0], [3.1], [3.2]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec(max_lag=15)
    # Patch validation to avoid errors due to mismatched inference data
    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    # The first two times are selected.
    selected_times = ["2021-01-25", "2021-02-01"]

    actual_hist_spend = meridian_analyzer.get_aggregated_spend(
        selected_times=selected_times
    )
    expected_all_spend = np.array([2.1, 4.1, 6.1])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_get_aggregated_spend_selected_times_without_aggregate_times_correct_values(
      self,
  ):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )

    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=1,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[3.0], [3.1], [3.2]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec(max_lag=15)
    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    selected_times = ["2021-01-25", "2021-02-01"]
    actual_hist_spend = meridian_analyzer.get_aggregated_spend(
        selected_times=selected_times,
        aggregate_times=False,
    )
    self.assertEqual(actual_hist_spend.dims, ("time", "channel"))
    self.assertEqual(
        list(actual_hist_spend.time.values), ["2021-01-25", "2021-02-01"]
    )
    expected_all_spend = np.array([
        [1.0, 2.0, 3.0],
        [1.1, 2.1, 3.1],
    ])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_get_aggregated_spend_new_data_selected_times_without_aggregate_times_correct_values(
      self,
  ):
    selected_times = ["2024-01-01"]
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )
    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=1,
        n_times=3,
        n_media_times=4,
        n_media_channels=2,
        n_rf_channels=1,
        seed=0,
    )

    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[3.0], [3.1], [3.2]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec()

    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    new_media = backend.to_tensor([[[1.0, 1.0], [1.0, 1.0]]])
    new_reach = backend.to_tensor([[[1.0], [1.0]]])
    new_frequency = backend.to_tensor([[[1.0], [1.0]]])
    new_media_spend = backend.to_tensor([[[10.0, 20.0], [30.0, 40.0]]])
    new_rf_spend = backend.to_tensor([[[50.0], [60.0]]])
    new_time = ["2024-01-01", "2024-01-08"]

    new_data = analyzer.DataTensors(
        media=new_media,
        reach=new_reach,
        frequency=new_frequency,
        media_spend=new_media_spend,
        rf_spend=new_rf_spend,
        time=new_time,
    )

    actual_hist_spend = meridian_analyzer.get_aggregated_spend(
        new_data=new_data,
        selected_times=selected_times,
        aggregate_times=False,
    )
    self.assertEqual(actual_hist_spend.dims, ("time", "channel"))
    self.assertEqual(list(actual_hist_spend.time.values), ["2024-01-01"])
    expected_all_spend = np.array([
        [10.0, 20.0, 50.0],
    ])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_get_aggregated_spend_selected_geos_correct_values(self):
    self.enter_context(
        mock.patch.object(
            model.Meridian,
            "inference_data",
            new=property(lambda unused_self: self.inference_data),
        )
    )

    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=2,
        n_times=2,
        n_media_times=3,
        n_media_channels=1,
        n_rf_channels=1,
        seed=0,
    )

    # Avoid the pytype check complaint.
    assert data.media_channel is not None and data.rf_channel is not None

    data.media_spend = xr.DataArray(
        np.array([[[1.0], [1.1]], [[1.2], [1.3]]]),
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "media_channel": data.media_channel.values,
        },
    )
    data.rf_spend = xr.DataArray(
        np.array([[[2.0], [2.1]], [[2.2], [2.3]]]),
        dims=["geo", "time", "rf_channel"],
        coords={
            "geo": data.geo.values,
            "time": data.time.values,
            "rf_channel": data.rf_channel.values,
        },
    )

    model_spec = spec.ModelSpec(max_lag=15)
    # Patch validation to avoid errors due to mismatched inference data
    with mock.patch.object(model.Meridian, "_validate_injected_inference_data"):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    # Select only first geo.
    selected_geos = ["geo_0"]

    actual_hist_spend = meridian_analyzer.get_aggregated_spend(
        selected_geos=selected_geos
    )
    expected_all_spend = np.array([1.0 + 1.1, 2.0 + 2.1])
    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spend.data
    )

  def test_get_aggregated_spend_with_single_dim_spends(self):
    seed = 0
    data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_controls=_N_CONTROLS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        seed=seed,
    )
    data.media_spend = data_test_utils.random_media_spend_nd_da(
        n_geos=None,
        n_times=None,
        n_media_channels=_N_MEDIA_CHANNELS,
        seed=seed,
    )
    data.rf_spend = data_test_utils.random_rf_spend_nd_da(
        n_geos=None,
        n_times=None,
        n_rf_channels=_N_RF_CHANNELS,
        seed=seed,
    )
    model_spec = spec.ModelSpec(max_lag=15)

    # Patch validation to avoid errors due to mismatched inference data
    with mock.patch.object(
        model.Meridian, "_validate_injected_inference_data", autospec=True
    ):
      meridian = model.Meridian(input_data=data, model_spec=model_spec)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    n_sub_times = 4
    n_sub_geos = 3

    selected_geos = data.geo.values.tolist()[:n_sub_geos]
    selected_times = data.time.values[-n_sub_times:].tolist()
    actual_hist_spends = meridian_analyzer.get_aggregated_spend(
        selected_geos=selected_geos,
        selected_times=selected_times,
    )

    # The spend is interpolated based on the ratio of media execution in the
    # selected times to the media execution in the entire time period.
    # Shape (n_geos, n_times, n_media_channels + n_rf_channels)
    all_media_exe_values = data.get_all_media_and_rf()

    # Get the media execution values in the selected times.
    # Shape (n_media_channels + n_rf_channels)
    target_media_exe_values = np.sum(
        all_media_exe_values[:n_sub_geos, -n_sub_times:], axis=(0, 1)
    )
    # Get the media execution values in the entire time period.
    # Shape (n_media_channels + n_rf_channels)
    total_media_exe_values = np.sum(
        all_media_exe_values[:, -meridian.n_times :], axis=(0, 1)
    )
    # The ratio will be used to interpolate the spend.
    ratio = target_media_exe_values / total_media_exe_values
    # Shape (n_media_channels + n_rf_channels)
    expected_all_spend = data.get_total_spend() * ratio

    backend_test_utils.assert_allclose(
        expected_all_spend, actual_hist_spends.data
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="selected_times",
          selected_times=["2021-04-19", "2021-09-13", "2021-12-13"],
          aggregate_times=True,
      ),
      dict(
          testcase_name="no_aggregate_times",
          selected_times=None,
          aggregate_times=False,
      ),
  )
  def test_get_aggregated_spend_with_single_dim_spends_by_time_warns(
      self, selected_times: Sequence[str] | None, aggregate_times: bool
  ):
    assert self.input_data.media_spend is not None
    assert self.input_data.rf_spend is not None

    input_data_1d_spend = dataclasses.replace(
        self.input_data,
        media_spend=self.input_data.media_spend.sum(
            dim=[constants.GEO, constants.TIME]
        ),
        rf_spend=self.input_data.rf_spend.sum(
            dim=[constants.GEO, constants.TIME]
        ),
    )
    # Patch validation to avoid errors due to mismatched inference data.
    with mock.patch.object(
        model.Meridian,
        "_validate_injected_inference_data",
        autospec=True,
        spec_set=True,
    ):
      meridian_1d_spend = model.Meridian(
          input_data=input_data_1d_spend,
          model_spec=spec.ModelSpec(max_lag=15),
      )
    analyzer_1d_spend = analyzer.Analyzer(
        model_context=meridian_1d_spend.model_context,
        inference_data=self.inference_data,
    )

    with self.assertWarnsRegex(
        UserWarning,
        "`media_spend` does not have geo and time dimensions, so it is"
        " allocated across all geos and times assuming a constant cost per"
        " media unit, and then filtered by `selected_times` or"
        " `aggregate_times=False`.",
    ):
      actual = analyzer_1d_spend.get_aggregated_spend(
          selected_times=selected_times, aggregate_times=aggregate_times
      )

    # The allocation of the aggregated spend matches the explicitly allocated
    # spend of `InputData`.
    expected = analyzer_1d_spend.get_aggregated_spend(
        new_data=tensors.DataTensors(
            media_spend=backend.to_tensor(
                input_data_1d_spend.allocated_media_spend,
                dtype=backend.float_dtype,
            ),
            rf_spend=backend.to_tensor(
                input_data_1d_spend.allocated_rf_spend,
                dtype=backend.float_dtype,
            ),
        ),
        selected_times=selected_times,
        aggregate_times=aggregate_times,
    )
    xr.testing.assert_allclose(actual, expected, rtol=1e-5)

  def test_get_aggregated_spend_with_empty_times(self):
    actual = self.analyzer.get_aggregated_spend(selected_times=[])
    backend_test_utils.assert_allequal(
        actual.data, np.zeros((_N_MEDIA_CHANNELS + _N_RF_CHANNELS))
    )

  def test_get_aggregated_spend_with_no_channel_selected(self):
    selected_times = self.input_data.time.values.tolist()

    with self.assertRaisesRegex(
        ValueError, "At least one of include_media or include_rf must be True."
    ):
      self.analyzer.get_aggregated_spend(
          selected_times, include_media=False, include_rf=False
      )

  def test_optimal_frequency_data_correct(self):
    """Verifies that optimal_freq returns correct data."""
    actual = self.analyzer.optimal_freq(
        freq_grid=[1.0, 2.0, 3.0],
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL,
        use_posterior=True,
    )

    expected = xr.Dataset(
        coords={
            constants.FREQUENCY: [1.0, 2.0, 3.0],
            constants.RF_CHANNEL: ["rf_ch_0", "rf_ch_1"],
            constants.METRIC: [
                constants.MEAN,
                constants.MEDIAN,
                constants.CI_LO,
                constants.CI_HI,
            ],
        },
        data_vars={
            constants.ROI: (
                [constants.FREQUENCY, constants.RF_CHANNEL, constants.METRIC],
                [
                    [
                        [7.69926214, 7.50245428, 0.49687046, 15.15186405],
                        [1.99646878, 1.99435663, 0.19040687, 3.80365252],
                    ],
                    [
                        [4.13095951, 4.02684259, 0.3445192, 8.04976273],
                        [1.18052232, 1.17896688, 0.16128272, 2.19977045],
                    ],
                    [
                        [2.8567369, 2.78506947, 0.25651497, 5.54798174],
                        [0.84993601, 0.84853214, 0.13989758, 1.5599376],
                    ],
                ],
            ),
            constants.OPTIMAL_FREQUENCY: (
                [constants.RF_CHANNEL],
                [1.0, 1.0],
            ),
            constants.OPTIMIZED_INCREMENTAL_OUTCOME: (
                [constants.RF_CHANNEL, constants.METRIC],
                [
                    [4224.161, 4116.1836, 272.60547, 8312.994],
                    [1132.9724, 1131.774, 108.05367, 2158.5283],
                ],
            ),
            constants.OPTIMIZED_ROI: (
                [constants.RF_CHANNEL, constants.METRIC],
                [
                    [7.699262, 7.5024543, 0.49687046, 15.151864],
                    [1.9964688, 1.9943566, 0.19040687, 3.8036525],
                ],
            ),
            constants.OPTIMIZED_EFFECTIVENESS: (
                [constants.RF_CHANNEL, constants.METRIC],
                [
                    [0.00098064, 0.00095557, 0.00006329, 0.00192987],
                    [0.00025402, 0.00025375, 0.00002423, 0.00048396],
                ],
            ),
            constants.OPTIMIZED_MROI_BY_REACH: (
                [constants.RF_CHANNEL, constants.METRIC],
                [
                    [7.699267, 7.5023375, 0.4968721, 15.151757],
                    [1.9964688, 1.9943541, 0.19040592, 3.8035636],
                ],
            ),
            constants.OPTIMIZED_MROI_BY_FREQUENCY: (
                [constants.RF_CHANNEL, constants.METRIC],
                [
                    [0.8291027, 0.812788, 0.3070481, 1.372371],
                    [0.55447656, 0.5531291, 0.15496944, 0.9586987],
                ],
            ),
            constants.OPTIMIZED_CPIK: (
                [constants.RF_CHANNEL, constants.METRIC],
                [
                    [3.258358, 3.2548585, 0.20723523, 6.319555],
                    [8.598265, 8.436527, 0.8255227, 16.491003],
                ],
            ),
        },
        attrs={
            constants.CONFIDENCE_LEVEL: constants.DEFAULT_CONFIDENCE_LEVEL,
            "use_posterior": True,
        },
    )

    xr.testing.assert_allclose(actual, expected, atol=0.1)

  def test_optimal_frequency_kpi_returns_correct_structure(self):
    """Verifies that use_kpi=True for optimal_freq returns correct structure."""
    result = self.analyzer.optimal_freq(
        freq_grid=[1.0, 2.0, 3.0],
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL,
        use_posterior=True,
        use_kpi=True,
    )

    self.assertIsInstance(result, xr.Dataset)
    self.assertEqual(
        list(result.data_vars.keys()),
        [
            constants.ROI,
            constants.OPTIMAL_FREQUENCY,
            constants.OPTIMIZED_INCREMENTAL_OUTCOME,
            constants.OPTIMIZED_ROI,
            constants.OPTIMIZED_EFFECTIVENESS,
            constants.OPTIMIZED_MROI_BY_REACH,
            constants.OPTIMIZED_MROI_BY_FREQUENCY,
            constants.OPTIMIZED_CPIK,
        ],
    )
    self.assertFalse(result.attrs[constants.IS_REVENUE_KPI])

  def _single_distribution_analyzer(
      self, use_posterior: bool
  ) -> analyzer.Analyzer:
    """Returns an `Analyzer` with only the prior or only the posterior."""
    inference_data = (
        az.InferenceData(posterior=self.inference_data[constants.POSTERIOR])
        if use_posterior
        else az.InferenceData(prior=self.inference_data[constants.PRIOR])
    )
    return analyzer.Analyzer(
        model_context=self.meridian.model_context,
        inference_data=inference_data,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="posterior_paid",
          use_posterior=True,
          include_non_paid_channels=False,
      ),
      dict(
          testcase_name="prior_paid",
          use_posterior=False,
          include_non_paid_channels=False,
      ),
      dict(
          testcase_name="posterior_non_paid",
          use_posterior=True,
          include_non_paid_channels=True,
      ),
      dict(
          testcase_name="prior_non_paid",
          use_posterior=False,
          include_non_paid_channels=True,
      ),
  )
  def test_summary_metrics_single_distribution(
      self, use_posterior: bool, include_non_paid_channels: bool
  ):
    dist_type = constants.POSTERIOR if use_posterior else constants.PRIOR
    expected = self.analyzer.summary_metrics(
        include_non_paid_channels=include_non_paid_channels
    ).sel({constants.DISTRIBUTION: [dist_type]})

    # Only the selected distribution is sampled, so this would raise if the
    # other distribution were computed.
    actual = self._single_distribution_analyzer(use_posterior).summary_metrics(
        include_non_paid_channels=include_non_paid_channels,
        include_prior=not use_posterior,
        include_posterior=use_posterior,
    )

    self.assertEqual(list(actual[constants.DISTRIBUTION].values), [dist_type])
    xr.testing.assert_allclose(actual, expected)

  def test_summary_metrics_no_distribution_raises_exception(self):
    with self.assertRaisesRegex(
        ValueError,
        "At least one of `include_prior` or `include_posterior` must be True.",
    ):
      self.analyzer.summary_metrics(
          include_prior=False, include_posterior=False
      )

  @parameterized.named_parameters(
      dict(testcase_name="posterior_only", use_posterior=True),
      dict(testcase_name="prior_only", use_posterior=False),
  )
  def test_optimal_freq_requires_only_selected_distribution(
      self, use_posterior: bool
  ):
    freq_grid = [1.0, 2.0, 3.0]
    expected = self.analyzer.optimal_freq(
        freq_grid=freq_grid, use_posterior=use_posterior
    )

    actual = self._single_distribution_analyzer(use_posterior).optimal_freq(
        freq_grid=freq_grid, use_posterior=use_posterior
    )

    xr.testing.assert_allclose(actual, expected)

  def test_optimal_freq_new_times_data_correct(self):
    max_lag = 15
    n_new_times = 15
    total_times = max_lag + n_new_times
    actual = self.analyzer.optimal_freq(
        new_data=tensors.DataTensors(
            rf_impressions=self.meridian.rf_tensors.reach[..., -total_times:, :]  # pyrefly: ignore[unsupported-operation]
            * self.meridian.rf_tensors.frequency[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            rf_spend=self.meridian.rf_tensors.rf_spend[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -total_times:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian.input_data.time.values[-total_times:]),
        ),
        freq_grid=[1.0, 2.0, 3.0],
        selected_times=list(
            self.meridian.input_data.time.values[-n_new_times:]
        ),
    )
    expected = self.analyzer.optimal_freq(
        selected_times=list(self.input_data.time.values)[-n_new_times:],
        freq_grid=[1.0, 2.0, 3.0],
    )
    xr.testing.assert_allclose(actual, expected)

  @parameterized.product(
      use_posterior=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
  )
  def test_negative_baseline_probability_returns_correct_shape(
      self,
      use_posterior: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
  ):
    prob = self.analyzer.negative_baseline_probability(
        use_posterior=use_posterior,
        selected_geos=selected_geos,
        selected_times=selected_times,
    )

    self.assertEqual(prob.shape, ())

  @parameterized.named_parameters(
      dict(
          testcase_name="prior",
          use_posterior=False,
          selected_geos=None,
          selected_times=None,
          expected_value=0.1,
      ),
      dict(
          testcase_name="prior_selected_times",
          use_posterior=False,
          selected_geos=None,
          selected_times=("2021-04-19", "2021-09-13", "2021-12-13"),
          expected_value=0.3,
      ),
      dict(
          testcase_name="prior_selected_geos",
          use_posterior=False,
          selected_geos=("geo_1", "geo_3"),
          selected_times=None,
          expected_value=0.6,
      ),
      dict(
          testcase_name="prior_selected_geos_times",
          use_posterior=False,
          selected_geos=("geo_1", "geo_3"),
          selected_times=("2021-04-19", "2021-09-13", "2021-12-13"),
          expected_value=0.7,
      ),
      dict(
          testcase_name="posterior",
          use_posterior=True,
          selected_geos=None,
          selected_times=None,
          expected_value=0.5,
      ),
      dict(
          testcase_name="posterior_selected_times",
          use_posterior=True,
          selected_geos=None,
          selected_times=("2021-04-19", "2021-09-13", "2021-12-13"),
          expected_value=0.0,
      ),
      dict(
          testcase_name="posterior_selected_geos",
          use_posterior=True,
          selected_geos=("geo_1", "geo_3"),
          selected_times=None,
          expected_value=0.5,
      ),
      dict(
          testcase_name="posterior_selected_geos_times",
          use_posterior=True,
          selected_geos=("geo_1", "geo_3"),
          selected_times=("2021-04-19", "2021-09-13", "2021-12-13"),
          expected_value=0.5,
      ),
  )
  def test_negative_baseline_probability_returns_correct_values(
      self,
      use_posterior,
      selected_geos,
      selected_times,
      expected_value,
  ):
    """Exact output tests for `Analyzer.negative_baseline_probability`."""
    prob = self.analyzer.negative_baseline_probability(
        use_posterior=use_posterior,
        selected_geos=selected_geos,
        selected_times=selected_times,
    )
    backend_test_utils.assert_allclose(
        prob,
        expected_value,
        atol=1e-5,
        rtol=1e-5,
    )

  @parameterized.product(
      use_posterior=[False, True],
      aggregate_geos=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
      by_reach=[False, True],
      use_kpi=[False, True],
  )
  def test_marginal_roi_returns_correct_shape(
      self,
      use_posterior: bool,
      aggregate_geos: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      by_reach: bool,
      use_kpi: bool,
  ):
    mroi = self.analyzer.marginal_roi(
        use_posterior=use_posterior,
        aggregate_geos=aggregate_geos,
        selected_geos=selected_geos,
        selected_times=selected_times,
        by_reach=by_reach,
        use_kpi=use_kpi,
    )
    expected_shape = (_N_CHAINS, _N_KEEP) if use_posterior else (1, _N_DRAWS)
    if not aggregate_geos:
      expected_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    expected_shape += (_N_MEDIA_CHANNELS + _N_RF_CHANNELS,)
    self.assertEqual(mroi.shape, expected_shape)

  @parameterized.named_parameters(
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          by_reach=False,
          expected_mroi=analysis_test_utils.MROI_MEDIA_AND_RF_USE_PRIOR,
      ),
      dict(
          testcase_name="use_prior_by_reach",
          use_posterior=False,
          by_reach=True,
          expected_mroi=analysis_test_utils.MROI_MEDIA_AND_RF_USE_PRIOR_BY_REACH,
      ),
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          by_reach=False,
          expected_mroi=analysis_test_utils.MROI_MEDIA_AND_RF_USE_POSTERIOR,
      ),
      dict(
          testcase_name="use_posterior_by_reach",
          use_posterior=True,
          by_reach=True,
          expected_mroi=analysis_test_utils.MROI_MEDIA_AND_RF_USE_POSTERIOR_BY_REACH,
      ),
  )
  def test_marginal_roi_values(
      self,
      use_posterior: bool,
      by_reach: bool,
      expected_mroi: tuple[float, ...],
  ):
    mroi = self.analyzer.marginal_roi(
        by_reach=by_reach,
        use_posterior=use_posterior,
    )

    backend_test_utils.assert_allclose(
        mroi,
        backend.to_tensor(expected_mroi),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_marginal_roi_new_times_data_correct(self):
    max_lag = 15
    n_new_times = 15
    total_times = max_lag + n_new_times
    actual = self.analyzer.marginal_roi(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            media_spend=self.meridian.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -total_times:, :
            ],
            reach=self.meridian.rf_tensors.reach[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian.rf_tensors.frequency[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            rf_spend=self.meridian.rf_tensors.rf_spend[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -total_times:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian.input_data.time.values[-total_times:]),
        ),
        selected_times=list(
            self.meridian.input_data.time.values[-n_new_times:]
        ),
    )
    expected = self.analyzer.marginal_roi(
        selected_times=list(self.input_data.time.values)[-n_new_times:]
    )
    backend_test_utils.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)

  @parameterized.product(
      use_posterior=[False, True],
      aggregate_geos=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
      use_kpi=[False, True],
  )
  def test_roi_returns_correct_shape(
      self,
      use_posterior: bool,
      aggregate_geos: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      use_kpi: bool,
  ):
    roi = self.analyzer.roi(
        use_posterior=use_posterior,
        aggregate_geos=aggregate_geos,
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
    )
    expected_shape = (_N_CHAINS, _N_KEEP) if use_posterior else (1, _N_DRAWS)
    if not aggregate_geos:
      expected_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    expected_shape += (_N_MEDIA_CHANNELS + _N_RF_CHANNELS,)
    self.assertEqual(roi.shape, expected_shape)

  def test_roi_default_returns_correct_value(self):
    roi = self.analyzer.roi()
    total_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.total_spend
    )
    expected_roi = (
        self.analyzer.incremental_outcome(include_non_paid_channels=False)
        / total_spend
    )
    backend_test_utils.assert_allclose(expected_roi, roi)

  def test_roi_new_params_correct(self):
    max_lag = 15
    n_new_times = 15
    total_times = max_lag + n_new_times
    actual = self.analyzer.roi(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            media_spend=self.meridian.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -total_times:, :
            ],
            reach=self.meridian.rf_tensors.reach[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian.rf_tensors.frequency[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            rf_spend=self.meridian.rf_tensors.rf_spend[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -total_times:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian.input_data.time.values[-total_times:]),
        ),
        selected_times=list(
            self.meridian.input_data.time.values[-n_new_times:]
        ),
    )
    expected = self.analyzer.roi(
        selected_times=list(self.input_data.time.values)[-n_new_times:]
    )
    backend_test_utils.assert_allclose(actual, expected)

  def test_roi_spend_1d_returns_correct_value(self):
    total_media_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.media_tensors.media_spend  # pyrefly: ignore[bad-argument-type]
    )
    total_rf_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.rf_tensors.rf_spend  # pyrefly: ignore[bad-argument-type]
    )

    # Spend provided with dimensions `(n_channels,)` is allocated across geos
    # and times and then aggregated back, which is lossy in `float32`.
    backend_test_utils.assert_allclose(
        self.analyzer.roi(
            new_data=tensors.DataTensors(
                media_spend=total_media_spend,
                rf_spend=total_rf_spend,
            )
        ),
        self.analyzer.incremental_outcome(include_non_paid_channels=False)
        / backend.concatenate([total_media_spend, total_rf_spend], axis=-1),  # pyrefly: ignore[bad-argument-type]
        rtol=1e-5,
    )

  def test_roi_zero_media_returns_zero(self):
    new_data = tensors.DataTensors(
        media=backend.zeros_like(self.meridian.media_tensors.media),  # pyrefly: ignore[bad-argument-type]
        reach=backend.zeros_like(self.meridian.rf_tensors.reach),  # pyrefly: ignore[bad-argument-type]
    )

    backend_test_utils.assert_allclose(
        self.analyzer.roi(new_data=new_data),
        backend.zeros((
            _N_CHAINS,
            _N_KEEP,
            self.meridian.n_media_channels + self.meridian.n_rf_channels,
        )),
        atol=2e-6,
    )

  def test_roi_zero_media_spend_returns_inf(self):
    new_media_spend = backend.zeros_like(
        self.meridian.media_tensors.media_spend, dtype=backend.float_dtype  # pyrefly: ignore[bad-argument-type]
    )
    new_rf_spend = backend.zeros_like(
        self.meridian.rf_tensors.rf_spend, dtype=backend.float_dtype  # pyrefly: ignore[bad-argument-type]
    )

    roi = self.analyzer.roi(
        new_data=tensors.DataTensors(
            media_spend=new_media_spend,
            rf_spend=new_rf_spend,
        )
    )

    np.testing.assert_array_equal(np.isinf(roi), np.full(roi.shape, True))  # pyrefly: ignore[no-matching-overload]

  @parameterized.product(
      use_posterior=[False, True],
      aggregate_geos=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
  )
  def test_cpik_returns_correct_shape(
      self,
      use_posterior: bool,
      aggregate_geos: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
  ):
    cpik = self.analyzer.cpik(
        use_posterior=use_posterior,
        aggregate_geos=aggregate_geos,
        selected_geos=selected_geos,
        selected_times=selected_times,
    )
    expected_shape = (_N_CHAINS, _N_KEEP) if use_posterior else (1, _N_DRAWS)
    if not aggregate_geos:
      expected_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    expected_shape += (_N_MEDIA_CHANNELS + _N_RF_CHANNELS,)
    self.assertEqual(cpik.shape, expected_shape)

  def test_cpik_default_returns_correct_value(self):
    cpik = self.analyzer.cpik()
    total_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.total_spend
    )
    expected_cpik = total_spend / self.analyzer.incremental_outcome(
        use_kpi=True, include_non_paid_channels=False
    )
    backend_test_utils.assert_allclose(expected_cpik, cpik)

  def test_cpik_new_times_data_correct(self):
    max_lag = 15
    n_new_times = 15
    total_times = max_lag + n_new_times
    actual = self.analyzer.cpik(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            media_spend=self.meridian.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
                ..., -total_times:, :
            ],
            reach=self.meridian.rf_tensors.reach[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian.rf_tensors.frequency[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            rf_spend=self.meridian.rf_tensors.rf_spend[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -total_times:],  # pyrefly: ignore[unsupported-operation]
            time=list(self.meridian.input_data.time.values[-total_times:]),
        ),
        selected_times=list(
            self.meridian.input_data.time.values[-n_new_times:]
        ),
    )
    expected = self.analyzer.cpik(
        selected_times=list(self.input_data.time.values)[-n_new_times:]
    )
    backend_test_utils.assert_allclose(actual, expected)

  @parameterized.named_parameters(
      dict(testcase_name="revenue", use_kpi=False),
      dict(testcase_name="kpi", use_kpi=True),
  )
  def test_summary_metrics_mcpik_is_per_draw_marginal_spend_per_kpi(
      self, use_kpi: bool
  ):
    delta = 0.01
    media_summary = self.analyzer.summary_metrics(
        use_kpi=use_kpi,
        marginal_roi_by_reach=False,
        marginal_roi_incremental_increase=delta,
        include_prior=False,
    )
    paid_channels = list(self.input_data.get_all_paid_channels())

    # mCPIK is computed per draw as the spend increase divided by the marginal
    # incremental KPI, under the same perturbation as mROI.
    marginal_kpi = self.analyzer.incremental_outcome(
        use_kpi=True,
        include_non_paid_channels=False,
        by_reach=False,
        scaling_factor0=1,
        scaling_factor1=1 + delta,
    )
    total_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.total_spend
    )
    mcpik_draws = np.array(total_spend) * delta / np.array(marginal_kpi)
    expected = analyzer.get_central_tendency_and_ci(
        mcpik_draws, include_median=True
    )

    actual = media_summary.mcpik.sel(
        channel=paid_channels, distribution=constants.POSTERIOR
    )
    backend_test_utils.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

  def test_summary_metrics_mcpik_mean_is_not_inverted_mroi_mean(self):
    media_summary = self.analyzer.summary_metrics(
        use_kpi=True, include_prior=False
    )
    paid_channels = list(self.input_data.get_all_paid_channels())

    mcpik_mean = media_summary.mcpik.sel(
        channel=paid_channels, metric=constants.MEAN
    )
    inverted_mroi_mean = 1 / media_summary.mroi.sel(
        channel=paid_channels, metric=constants.MEAN
    )
    # The mean of a per-draw reciprocal differs from the reciprocal of the
    # mean, which is why `mcpik` is reported rather than derived from `mroi`.
    self.assertFalse(np.allclose(mcpik_mean.values, inverted_mroi_mean.values))

  def test_summary_metrics_mcpik_is_nan_for_all_channels(self):
    media_summary = self.analyzer.summary_metrics(include_prior=False)

    self.assertTrue(
        np.all(
            np.isnan(media_summary.mcpik.sel(channel=constants.ALL_CHANNELS))
        )
    )

  def test_summary_metrics_mcpik_revenue_kpi_reuses_mroi_counterfactual(
      self,
  ):
    input_data = data_test_utils.sample_input_data_revenue(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_controls=_N_CONTROLS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        seed=0,
    )
    mmm = model.Meridian(input_data=input_data)
    analyzer_rev = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=self.inference_data
    )
    delta = 0.01

    with mock.patch.object(
        analyzer_rev,
        "compute_incremental_outcome_aggregate",
        autospec=True,
        wraps=analyzer_rev.compute_incremental_outcome_aggregate,
    ) as mock_incremental_outcome:
      media_summary = analyzer_rev.summary_metrics(
          marginal_roi_by_reach=False,
          marginal_roi_incremental_increase=delta,
          include_prior=False,
      )

    # When `kpi_type=REVENUE`, KPI equals revenue, so the mROI counterfactual
    # is reused for mCPIK instead of being recomputed with `use_kpi=True`.
    marginal_calls = [
        call
        for call in mock_incremental_outcome.call_args_list
        if call.kwargs.get("scaling_factor1") == 1 + delta
    ]
    self.assertLen(marginal_calls, 1)
    self.assertFalse(marginal_calls[0].kwargs["use_kpi"])

    paid_channels = list(input_data.get_all_paid_channels())
    marginal_revenue = analyzer_rev.incremental_outcome(
        include_non_paid_channels=False,
        by_reach=False,
        scaling_factor0=1,
        scaling_factor1=1 + delta,
    )
    total_spend = analyzer_rev.filter_and_aggregate_geos_and_times(
        mmm.total_spend
    )
    mcpik_draws = np.array(total_spend) * delta / np.array(marginal_revenue)
    expected = analyzer.get_central_tendency_and_ci(
        mcpik_draws, include_median=True
    )
    actual = media_summary.mcpik.sel(
        channel=paid_channels, distribution=constants.POSTERIOR
    )
    backend_test_utils.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

  def test_media_summary_warns_if_time_not_aggregated(self):
    with self.assertWarnsRegex(
        UserWarning,
        "ROI, mROI, Effectiveness, CPIK, and mCPIK are not reported because"
        " they do not have a clear interpretation by time period.",
    ):
      media_summary = self.analyzer.summary_metrics(
          aggregate_times=False,
      )

    self.assertNotIn(constants.ROI, media_summary.data_vars)
    self.assertNotIn(constants.EFFECTIVENESS, media_summary.data_vars)
    self.assertNotIn(constants.MROI, media_summary.data_vars)
    self.assertNotIn(constants.CPIK, media_summary.data_vars)
    self.assertNotIn(constants.MCPIK, media_summary.data_vars)

    self.assertIn(constants.INCREMENTAL_OUTCOME, media_summary.data_vars)
    self.assertIn(constants.SPEND, media_summary.data_vars)

  def test_media_summary_returns_correct_values(self):
    media_summary = self.analyzer.summary_metrics(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL,
        marginal_roi_by_reach=False,
        aggregate_geos=True,
        aggregate_times=True,
        selected_geos=None,
        selected_times=None,
    )
    self.assertEqual(
        list(media_summary.data_vars.keys()),
        [
            constants.IMPRESSIONS,
            constants.PCT_OF_IMPRESSIONS,
            constants.SPEND,
            constants.PCT_OF_SPEND,
            constants.CPM,
            constants.INCREMENTAL_OUTCOME,
            constants.PCT_OF_CONTRIBUTION,
            constants.ROI,
            constants.EFFECTIVENESS,
            constants.MROI,
            constants.CPIK,
            constants.MCPIK,
        ],
    )
    self.assertFalse(media_summary.attrs[constants.USE_KPI])
    backend_test_utils.assert_allclose(
        media_summary.impressions, analysis_test_utils.SAMPLE_IMPRESSIONS
    )
    backend_test_utils.assert_allclose(
        media_summary.pct_of_impressions,
        analysis_test_utils.SAMPLE_PCT_OF_IMPRESSIONS,
    )
    backend_test_utils.assert_allclose(
        media_summary.spend,
        analysis_test_utils.SAMPLE_SPEND,
        atol=1e-4,
        rtol=1e-4,
    )
    backend_test_utils.assert_allclose(
        media_summary.pct_of_spend,
        analysis_test_utils.SAMPLE_PCT_OF_SPEND,
        atol=1e-4,
        rtol=1e-4,
    )
    backend_test_utils.assert_allclose(
        media_summary.cpm,
        analysis_test_utils.SAMPLE_CPM,
    )
    backend_test_utils.assert_allclose(
        media_summary.incremental_outcome,
        analysis_test_utils.SAMPLE_INCREMENTAL_OUTCOME,
        atol=1e-3,
        rtol=1e-3,
    )
    backend_test_utils.assert_allclose(
        media_summary.pct_of_contribution,
        analysis_test_utils.SAMPLE_PCT_OF_CONTRIBUTION,
        atol=1e-3,
        rtol=1e-3,
    )
    backend_test_utils.assert_allclose(
        media_summary.roi, analysis_test_utils.SAMPLE_ROI, atol=1e-3, rtol=1e-3
    )
    backend_test_utils.assert_allclose(
        media_summary.effectiveness,
        analysis_test_utils.SAMPLE_EFFECTIVENESS,
        atol=1e-4,
        rtol=1e-4,
    )
    backend_test_utils.assert_allclose(
        media_summary.mroi,
        analysis_test_utils.SAMPLE_MROI,
        atol=1e-3,
        rtol=1e-3,
    )
    backend_test_utils.assert_allclose(
        media_summary.cpik,
        analysis_test_utils.SAMPLE_CPIK,
        atol=1e-3,
        rtol=1e-3,
    )

  def test_media_summary_input_data_spend_1d_returns_correct_values(self):
    """Verifies support for `InputData` spend with dimensions `(n_channels,)`."""
    # Avoid the pytype check complaint.
    assert self.input_data.media_spend is not None
    assert self.input_data.rf_spend is not None

    input_data_1d_spend = dataclasses.replace(
        self.input_data,
        media_spend=self.input_data.media_spend.sum(
            dim=[constants.GEO, constants.TIME]
        ),
        rf_spend=self.input_data.rf_spend.sum(
            dim=[constants.GEO, constants.TIME]
        ),
    )
    # Patch validation to avoid errors due to mismatched inference data.
    with mock.patch.object(
        model.Meridian,
        "_validate_injected_inference_data",
        autospec=True,
        spec_set=True,
    ):
      meridian_1d_spend = model.Meridian(
          input_data=input_data_1d_spend,
          model_spec=spec.ModelSpec(max_lag=15),
      )
    analyzer_1d_spend = analyzer.Analyzer(
        model_context=meridian_1d_spend.model_context,
        inference_data=self.inference_data,
    )

    media_summary = analyzer_1d_spend.summary_metrics(
        marginal_roi_by_reach=False,
    )

    # Aggregated spend is allocated across geos and times without changing the
    # channel totals, so the metrics match the ones from the geo- and
    # time-level spend of `self.input_data`.
    backend_test_utils.assert_allclose(
        media_summary.spend,
        analysis_test_utils.SAMPLE_SPEND,
        atol=1e-4,
        rtol=1e-4,
    )
    backend_test_utils.assert_allclose(
        media_summary.roi, analysis_test_utils.SAMPLE_ROI, atol=1e-3, rtol=1e-3
    )
    backend_test_utils.assert_allclose(
        media_summary.mroi,
        analysis_test_utils.SAMPLE_MROI,
        atol=1e-3,
        rtol=1e-3,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="selected_times",
          selected_geos=None,
          selected_times=["2021-04-19", "2021-09-13", "2021-12-13"],
          aggregate_geos=True,
          expected_subset="`selected_times` or `aggregate_times=False`",
      ),
      dict(
          testcase_name="selected_geos",
          selected_geos=["geo_1", "geo_3"],
          selected_times=None,
          aggregate_geos=True,
          expected_subset="`selected_geos` or `aggregate_geos=False`",
      ),
      dict(
          testcase_name="no_aggregate_geos",
          selected_geos=None,
          selected_times=None,
          aggregate_geos=False,
          expected_subset="`selected_geos` or `aggregate_geos=False`",
      ),
  )
  def test_roi_input_data_spend_1d_with_subset_warns_and_allocates(
      self,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      aggregate_geos: bool,
      expected_subset: str,
  ):
    assert self.input_data.media_spend is not None
    assert self.input_data.rf_spend is not None

    input_data_1d_spend = dataclasses.replace(
        self.input_data,
        media_spend=self.input_data.media_spend.sum(
            dim=[constants.GEO, constants.TIME]
        ),
        rf_spend=self.input_data.rf_spend.sum(
            dim=[constants.GEO, constants.TIME]
        ),
    )
    # Patch validation to avoid errors due to mismatched inference data.
    with mock.patch.object(
        model.Meridian,
        "_validate_injected_inference_data",
        autospec=True,
        spec_set=True,
    ):
      meridian_1d_spend = model.Meridian(
          input_data=input_data_1d_spend,
          model_spec=spec.ModelSpec(max_lag=15),
      )
    analyzer_1d_spend = analyzer.Analyzer(
        model_context=meridian_1d_spend.model_context,
        inference_data=self.inference_data,
    )
    dim_kwargs = dict(
        selected_geos=selected_geos,
        selected_times=selected_times,
        aggregate_geos=aggregate_geos,
    )

    with self.assertWarnsRegex(
        UserWarning,
        "does not have geo and time dimensions, so it is allocated across all"
        " geos and times assuming a constant cost per media unit, and then"
        f" filtered by {expected_subset}",
    ):
      actual = analyzer_1d_spend.roi(**dim_kwargs)

    # Aggregated spend is allocated assuming a constant cost per media unit, so
    # the ROI matches the one computed with the explicitly allocated spend. No
    # warning is expected, since the spend in `new_data` has geo and time
    # dimensions.
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter("always")
      expected = analyzer_1d_spend.roi(
          new_data=tensors.DataTensors(
              media_spend=backend.to_tensor(
                  input_data_1d_spend.allocated_media_spend,
                  dtype=backend.float_dtype,
              ),
              rf_spend=backend.to_tensor(
                  input_data_1d_spend.allocated_rf_spend,
                  dtype=backend.float_dtype,
              ),
          ),
          **dim_kwargs,
      )
    self.assertFalse(
        any(
            "does not have geo and time dimensions" in str(warning.message)
            for warning in caught_warnings
        )
    )
    backend_test_utils.assert_allclose(actual, expected, rtol=1e-5)

  def test_roi_new_data_spend_1d_with_selected_times_warns(self):
    total_media_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.media_tensors.media_spend  # pyrefly: ignore[bad-argument-type]
    )
    total_rf_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.rf_tensors.rf_spend  # pyrefly: ignore[bad-argument-type]
    )

    with self.assertWarnsRegex(
        UserWarning,
        "`media_spend` does not have geo and time dimensions.*filtered by"
        " `selected_times`",
    ):
      self.analyzer.roi(
          new_data=tensors.DataTensors(
              media_spend=total_media_spend,
              rf_spend=total_rf_spend,
          ),
          selected_times=["2021-04-19", "2021-09-13", "2021-12-13"],
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="selected_times",
          dim_kwargs=dict(
              selected_times=["2021-04-19", "2021-09-13", "2021-12-13"]
          ),
          expected_subset="`selected_times` or `aggregate_times=False`",
      ),
      dict(
          testcase_name="no_aggregate_times",
          dim_kwargs=dict(aggregate_times=False),
          expected_subset="`selected_times` or `aggregate_times=False`",
      ),
      dict(
          testcase_name="selected_geos",
          dim_kwargs=dict(selected_geos=["geo_1", "geo_3"]),
          expected_subset="`selected_geos` or `aggregate_geos=False`",
      ),
      dict(
          testcase_name="no_aggregate_geos",
          dim_kwargs=dict(aggregate_geos=False),
          expected_subset="`selected_geos` or `aggregate_geos=False`",
      ),
  )
  def test_summary_metrics_new_data_spend_1d_with_subset_warns(
      self, dim_kwargs: dict[str, Any], expected_subset: str
  ):
    total_media_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.media_tensors.media_spend  # pyrefly: ignore[bad-argument-type]
    )
    total_rf_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.rf_tensors.rf_spend  # pyrefly: ignore[bad-argument-type]
    )

    with self.assertWarnsRegex(
        UserWarning,
        "`media_spend` does not have geo and time dimensions, so it is"
        " allocated across all geos and times assuming a constant cost per"
        f" media unit, and then filtered by {expected_subset}.",
    ):
      self.analyzer.summary_metrics(
          new_data=tensors.DataTensors(
              media_spend=total_media_spend,
              rf_spend=total_rf_spend,
          ),
          **dim_kwargs,
      )

  def test_summary_metrics_new_data_spend_1d_non_paid_does_not_warn(self):
    total_media_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.media_tensors.media_spend  # pyrefly: ignore[bad-argument-type]
    )
    total_rf_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.rf_tensors.rf_spend  # pyrefly: ignore[bad-argument-type]
    )

    # Spend is not used when `include_non_paid_channels=True`.
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter("always")
      self.analyzer.summary_metrics(
          new_data=tensors.DataTensors(
              media_spend=total_media_spend,
              rf_spend=total_rf_spend,
          ),
          selected_times=["2021-04-19", "2021-09-13", "2021-12-13"],
          include_non_paid_channels=True,
      )
    self.assertFalse(
        any(
            "does not have geo and time dimensions" in str(warning.message)
            for warning in caught_warnings
        )
    )

  def test_media_summary_new_data_spend_1d_returns_correct_values(self):
    """Verifies support for `new_data` spend with dimensions `(n_channels,)`."""
    total_media_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.media_tensors.media_spend  # pyrefly: ignore[bad-argument-type]
    )
    total_rf_spend = self.analyzer.filter_and_aggregate_geos_and_times(
        self.meridian.rf_tensors.rf_spend  # pyrefly: ignore[bad-argument-type]
    )

    media_summary = self.analyzer.summary_metrics(
        new_data=tensors.DataTensors(
            media_spend=total_media_spend,
            rf_spend=total_rf_spend,
        ),
        marginal_roi_by_reach=False,
    )

    # Aggregated spend is allocated across geos and times without changing the
    # channel totals, so the metrics match the ones from the geo- and
    # time-level spend of `self.input_data`.
    backend_test_utils.assert_allclose(
        media_summary.spend,
        analysis_test_utils.SAMPLE_SPEND,
        atol=1e-4,
        rtol=1e-4,
    )
    backend_test_utils.assert_allclose(
        media_summary.roi, analysis_test_utils.SAMPLE_ROI, atol=1e-3, rtol=1e-3
    )
    backend_test_utils.assert_allclose(
        media_summary.mroi,
        analysis_test_utils.SAMPLE_MROI,
        atol=1e-3,
        rtol=1e-3,
    )

  def test_summary_metrics_kpi_values(self):
    """Verifies that use_kpi=True produces different (and correct) metric values."""
    media_summary = self.analyzer.summary_metrics(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL,
        marginal_roi_by_reach=False,
        aggregate_geos=True,
        aggregate_times=True,
        selected_geos=None,
        selected_times=None,
        use_kpi=True,
    )
    self.assertEqual(
        list(media_summary.data_vars.keys()),
        [
            constants.IMPRESSIONS,
            constants.PCT_OF_IMPRESSIONS,
            constants.SPEND,
            constants.PCT_OF_SPEND,
            constants.CPM,
            constants.INCREMENTAL_OUTCOME,
            constants.PCT_OF_CONTRIBUTION,
            constants.ROI,
            constants.EFFECTIVENESS,
            constants.MROI,
            constants.CPIK,
            constants.MCPIK,
        ],
    )
    self.assertTrue(media_summary.attrs[constants.USE_KPI])

    backend_test_utils.assert_allclose(
        media_summary.incremental_outcome,
        analysis_test_utils.SAMPLE_INC_OUTCOME_KPI,
        atol=1e-2,
        rtol=1e-2,
    )
    backend_test_utils.assert_allclose(
        media_summary.roi,
        analysis_test_utils.SAMPLE_ROI_KPI,
        atol=1e-3,
        rtol=1e-3,
    )
    backend_test_utils.assert_allclose(
        media_summary.effectiveness,
        analysis_test_utils.SAMPLE_EFFECTIVENESS_KPI,
        atol=1e-3,
        rtol=1e-3,
    )
    backend_test_utils.assert_allclose(
        media_summary.mroi,
        analysis_test_utils.SAMPLE_MROI_KPI,
        atol=1e-3,
        rtol=1e-3,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="use_kpi_default_false",
          use_kpi=False,
          include_non_paid_channels=False,
          aggregate_times=True,
          expected_use_kpi=False,
      ),
      dict(
          testcase_name="use_kpi_true",
          use_kpi=True,
          include_non_paid_channels=False,
          aggregate_times=True,
          expected_use_kpi=True,
      ),
      dict(
          testcase_name="non_paid_channels_aggregate_times_true",
          use_kpi=True,
          include_non_paid_channels=True,
          aggregate_times=True,
          expected_use_kpi=True,
      ),
      dict(
          testcase_name="non_paid_channels_aggregate_times_false",
          use_kpi=False,
          include_non_paid_channels=True,
          aggregate_times=False,
          expected_use_kpi=False,
      ),
      dict(
          testcase_name="paid_channels_aggregate_times_false",
          use_kpi=True,
          include_non_paid_channels=False,
          aggregate_times=False,
          expected_use_kpi=True,
      ),
  )
  def test_summary_metrics_sets_use_kpi_attribute(
      self,
      use_kpi: bool,
      include_non_paid_channels: bool,
      aggregate_times: bool,
      expected_use_kpi: bool,
  ):
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", category=UserWarning)
      media_summary = self.analyzer.summary_metrics(
          use_kpi=use_kpi,
          include_non_paid_channels=include_non_paid_channels,
          aggregate_times=aggregate_times,
      )
    self.assertEqual(
        media_summary.attrs.get(constants.USE_KPI), expected_use_kpi
    )

  def test_media_summary_with_new_data_returns_correct_values(self):
    data1 = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=_N_GEOS,
        n_times=_N_TIMES,
        n_media_times=_N_MEDIA_TIMES,
        n_controls=_N_CONTROLS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        seed=1,
    )
    new_data = tensors.DataTensors(
        media=backend.to_tensor(data1.media, dtype=backend.float_dtype),
        reach=backend.to_tensor(data1.reach, dtype=backend.float_dtype),
        media_spend=backend.to_tensor(
            data1.media_spend, dtype=backend.float_dtype
        ),
        organic_media=backend.to_tensor(
            data1.organic_media, dtype=backend.float_dtype
        ),
        organic_reach=backend.to_tensor(
            data1.organic_reach, dtype=backend.float_dtype
        ),
    )
    media_summary = self.analyzer.summary_metrics(
        new_data=new_data,
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL,
        marginal_roi_by_reach=False,
        aggregate_geos=True,
        aggregate_times=True,
        selected_geos=None,
        selected_times=None,
    )
    self.assertEqual(
        list(media_summary.data_vars.keys()),
        [
            constants.IMPRESSIONS,
            constants.PCT_OF_IMPRESSIONS,
            constants.SPEND,
            constants.PCT_OF_SPEND,
            constants.CPM,
            constants.INCREMENTAL_OUTCOME,
            constants.PCT_OF_CONTRIBUTION,
            constants.ROI,
            constants.EFFECTIVENESS,
            constants.MROI,
            constants.CPIK,
            constants.MCPIK,
        ],
    )

    self.assertFalse(
        np.allclose(
            np.array(media_summary.impressions),
            analysis_test_utils.SAMPLE_IMPRESSIONS,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.impressions,
        analysis_test_utils.SAMPLE_IMPRESSIONS_NEW_DATA,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.pct_of_impressions),
            analysis_test_utils.SAMPLE_PCT_OF_IMPRESSIONS,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.pct_of_impressions,
        analysis_test_utils.SAMPLE_PCT_OF_IMPRESSIONS_NEW_DATA,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.spend), analysis_test_utils.SAMPLE_SPEND
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.spend,
        analysis_test_utils.SAMPLE_SPEND_NEW_DATA,
        atol=1e-4,
        rtol=1e-4,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.pct_of_spend),
            analysis_test_utils.SAMPLE_PCT_OF_SPEND,
            atol=1e-4,
            rtol=1e-4,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.pct_of_spend,
        analysis_test_utils.SAMPLE_PCT_OF_SPEND_NEW_DATA,
        atol=1e-4,
        rtol=1e-4,
    )
    self.assertFalse(
        np.allclose(np.array(media_summary.cpm), analysis_test_utils.SAMPLE_CPM)
    )
    backend_test_utils.assert_allclose(
        media_summary.cpm,
        analysis_test_utils.SAMPLE_CPM_NEW_DATA,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.incremental_outcome),
            analysis_test_utils.SAMPLE_INCREMENTAL_OUTCOME,
            atol=1e-3,
            rtol=1e-3,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.incremental_outcome,
        analysis_test_utils.SAMPLE_INCREMENTAL_OUTCOME_NEW_DATA,
        atol=1e-3,
        rtol=1e-3,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.pct_of_contribution),
            analysis_test_utils.SAMPLE_PCT_OF_CONTRIBUTION,
            atol=1e-3,
            rtol=1e-3,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.pct_of_contribution,
        analysis_test_utils.SAMPLE_PCT_OF_CONTRIBUTION_NEW_DATA,
        atol=1e-3,
        rtol=1e-3,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.roi),
            analysis_test_utils.SAMPLE_ROI,
            atol=1e-3,
            rtol=1e-3,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.roi,
        analysis_test_utils.SAMPLE_ROI_NEW_DATA,
        atol=1e-3,
        rtol=1e-3,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.effectiveness),
            analysis_test_utils.SAMPLE_EFFECTIVENESS,
            atol=1e-4,
            rtol=1e-4,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.effectiveness,
        analysis_test_utils.SAMPLE_EFFECTIVENESS_NEW_DATA,
        atol=1e-4,
        rtol=1e-4,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.mroi),
            analysis_test_utils.SAMPLE_MROI,
            atol=1e-3,
            rtol=1e-3,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.mroi,
        analysis_test_utils.SAMPLE_MROI_NEW_DATA,
        atol=1e-3,
        rtol=1e-3,
    )
    self.assertFalse(
        np.allclose(
            np.array(media_summary.cpik),
            analysis_test_utils.SAMPLE_CPIK,
            atol=1e-3,
            rtol=1e-3,
        )
    )
    backend_test_utils.assert_allclose(
        media_summary.cpik,
        analysis_test_utils.SAMPLE_CPIK_NEW_DATA,
        atol=1e-3,
        rtol=1e-3,
    )

  @parameterized.product(
      aggregate_geos=[False, True],
      aggregate_times=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
      use_kpi=[False, True],
  )
  def test_media_summary_returns_correct_shapes(
      self,
      aggregate_geos: bool,
      aggregate_times: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      use_kpi: bool,
  ):
    analyzer_ = self.analyzer

    num_paid_channels = _N_MEDIA_CHANNELS + _N_RF_CHANNELS

    media_summary = analyzer_.summary_metrics(
        confidence_level=0.8,
        marginal_roi_by_reach=False,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
    )

    base_shape = ()
    if not aggregate_geos:
      base_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    if not aggregate_times:
      base_shape += (
          (len(selected_times),)
          if selected_times is not None
          else (media_summary.sizes[constants.TIME],)
      )

    expected_channel_shape = base_shape + (num_paid_channels + 1,)
    expected_metric_shape = expected_channel_shape + (4, 2)

    self.assertEqual(media_summary.impressions.shape, expected_channel_shape)
    self.assertEqual(
        media_summary.pct_of_impressions.shape, expected_channel_shape
    )
    self.assertEqual(media_summary.spend.shape, expected_channel_shape)
    self.assertEqual(media_summary.pct_of_spend.shape, expected_channel_shape)
    self.assertEqual(media_summary.cpm.shape, expected_channel_shape)

    self.assertEqual(
        media_summary.incremental_outcome.shape, expected_metric_shape
    )
    self.assertEqual(
        media_summary.pct_of_contribution.shape, expected_metric_shape
    )

    if aggregate_times:
      self.assertEqual(media_summary.roi.shape, expected_metric_shape)
      self.assertEqual(media_summary.mroi.shape, expected_metric_shape)
      self.assertEqual(media_summary.cpik.shape, expected_metric_shape)
      self.assertEqual(media_summary.mcpik.shape, expected_metric_shape)
      self.assertEqual(media_summary.effectiveness.shape, expected_metric_shape)
    else:
      self.assertNotIn(constants.ROI, media_summary.data_vars)
      self.assertNotIn(constants.EFFECTIVENESS, media_summary.data_vars)
      self.assertNotIn(constants.MROI, media_summary.data_vars)
      self.assertNotIn(constants.CPIK, media_summary.data_vars)
      self.assertNotIn(constants.MCPIK, media_summary.data_vars)

  def test_summary_metrics_new_times_data_returns_correct_variables(self):
    summary_metrics = self.analyzer.summary_metrics(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            media_spend=self.meridian.media_tensors.media_spend[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            reach=self.meridian.rf_tensors.reach[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian.rf_tensors.frequency[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            rf_spend=self.meridian.rf_tensors.rf_spend[..., -15:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -15:],  # pyrefly: ignore[unsupported-operation]
            organic_media=self.meridian.organic_media_tensors.organic_media[  # pyrefly: ignore[unsupported-operation]
                ..., -15:, :
            ],
            organic_reach=self.meridian.organic_rf_tensors.organic_reach[  # pyrefly: ignore[unsupported-operation]
                ..., -15:, :
            ],
            organic_frequency=self.meridian.organic_rf_tensors.organic_frequency[  # pyrefly: ignore[unsupported-operation]
                ..., -15:, :
            ],
            time=list(self.meridian.input_data.time.values[-15:]),
        )
    )
    self.assertEqual(
        list(summary_metrics.data_vars.keys()),
        [
            constants.IMPRESSIONS,
            constants.PCT_OF_IMPRESSIONS,
            constants.SPEND,
            constants.PCT_OF_SPEND,
            constants.CPM,
            constants.INCREMENTAL_OUTCOME,
            constants.ROI,
            constants.EFFECTIVENESS,
            constants.MROI,
            constants.CPIK,
            constants.MCPIK,
        ],
    )

  def test_summary_metrics_new_times_data_aggregate_times_false(self):
    summary_metrics = self.analyzer.summary_metrics(
        new_data=tensors.DataTensors(
            media=self.meridian.media_tensors.media[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            media_spend=self.meridian.media_tensors.media_spend[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            reach=self.meridian.rf_tensors.reach[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            frequency=self.meridian.rf_tensors.frequency[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            rf_spend=self.meridian.rf_tensors.rf_spend[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
            revenue_per_kpi=self.meridian.revenue_per_kpi[..., -5:],  # pyrefly: ignore[unsupported-operation]
            organic_media=self.meridian.organic_media_tensors.organic_media[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            organic_reach=self.meridian.organic_rf_tensors.organic_reach[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            organic_frequency=self.meridian.organic_rf_tensors.organic_frequency[  # pyrefly: ignore[unsupported-operation]
                ..., -5:, :
            ],
            time=list(self.meridian.input_data.time.values[-5:]),
        ),
        selected_times=list(self.meridian.input_data.time.values[-5:][2:4]),
        aggregate_times=False,
    )
    actual_times = [
        t.decode("utf-8") if isinstance(t, bytes) else str(t)
        for t in summary_metrics.time.values
    ]
    expected_times = [
        t.decode("utf-8") if isinstance(t, bytes) else str(t)
        for t in self.meridian.input_data.time.values[-5:][2:4]
    ]
    self.assertEqual(actual_times, expected_times)
    self.assertEqual(
        list(summary_metrics.data_vars.keys()),
        [
            "impressions",
            "pct_of_impressions",
            "spend",
            "pct_of_spend",
            "cpm",
            "incremental_outcome",
        ],
    )

  def test_summary_metrics_custom_times_preserved(self):
    custom_dates = [
        "2025-01-01",
        "2025-01-08",
        "2025-01-15",
        "2025-01-22",
        "2025-01-29",
    ]
    custom_time_tensor = backend.to_tensor(custom_dates)
    new_data = tensors.DataTensors(
        media=self.meridian.media_tensors.media[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        media_spend=self.meridian.media_tensors.media_spend[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        reach=self.meridian.rf_tensors.reach[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        frequency=self.meridian.rf_tensors.frequency[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        rf_spend=self.meridian.rf_tensors.rf_spend[..., -5:, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=self.meridian.revenue_per_kpi[..., -5:],  # pyrefly: ignore[unsupported-operation]
        time=custom_time_tensor,
    )
    summary_metrics = self.analyzer.summary_metrics(
        new_data=new_data,
        aggregate_times=False,
        include_non_paid_channels=False,
    )
    actual_times = [
        t.decode("utf-8") if isinstance(t, bytes) else str(t)
        for t in summary_metrics.time.values
    ]
    self.assertEqual(actual_times, custom_dates)

  @parameterized.product(
      aggregate_geos=[False, True],
      aggregate_times=[False, True],
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
      use_kpi=[False, True],
  )
  def test_baseline_summary_returns_correct_shapes(
      self,
      aggregate_geos: bool,
      aggregate_times: bool,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
      use_kpi: bool,
  ):
    analyzer_ = self.analyzer

    media_summary = analyzer_.baseline_summary_metrics(
        confidence_level=0.8,
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
    )
    expected_geo_and_time_shape = ()
    if not aggregate_geos:
      expected_geo_and_time_shape += (
          (len(selected_geos),) if selected_geos is not None else (_N_GEOS,)
      )
    if not aggregate_times:
      expected_geo_and_time_shape += (
          (len(selected_times),) if selected_times is not None else (_N_TIMES,)
      )

    # ([mean, median, ci_lo, ci_hi], [prior, posterior])
    expected_shape = expected_geo_and_time_shape + (
        4,
        2,
    )
    self.assertEqual(media_summary.baseline_outcome.shape, expected_shape)
    self.assertEqual(media_summary.pct_of_contribution.shape, expected_shape)

  def test_rhat_media_and_rf_correct(self):
    rhat = self.analyzer.get_rhat()
    expected_params = (
        set(constants.COMMON_PARAMETER_NAMES)
        | set(constants.MEDIA_PARAMETER_NAMES)
        | set(constants.RF_PARAMETER_NAMES)
        | set(constants.ORGANIC_MEDIA_PARAMETER_NAMES)
        | set(constants.ORGANIC_RF_PARAMETER_NAMES)
        | set(constants.NON_MEDIA_PARAMETER_NAMES)
    )

    self.assertSetEqual(set(rhat.keys()), expected_params)

  def test_rhat_summary_media_and_rf_correct(self):
    rhat_summary = self.analyzer.rhat_summary()
    all_params = (
        set(constants.COMMON_PARAMETER_NAMES)
        | set(constants.MEDIA_PARAMETER_NAMES)
        | set(constants.RF_PARAMETER_NAMES)
        | set(constants.ORGANIC_MEDIA_PARAMETER_NAMES)
        | set(constants.ORGANIC_RF_PARAMETER_NAMES)
        | set(constants.NON_MEDIA_PARAMETER_NAMES)
    )
    excluded_params = {
        constants.SLOPE_M,
        constants.SLOPE_OM,
    }
    expected_params = all_params - excluded_params

    self.assertEqual(rhat_summary.shape, (len(expected_params), 7))
    self.assertSetEqual(set(rhat_summary.param), expected_params)

  def test_predictive_accuracy_without_holdout_id_columns_correct(self):
    predictive_accuracy_dataset = self.analyzer.predictive_accuracy()

    self.assertListEqual(
        list(predictive_accuracy_dataset[constants.METRIC].values),
        [constants.R_SQUARED, constants.MAPE, constants.WMAPE],
    )
    self.assertListEqual(
        list(predictive_accuracy_dataset[constants.GEO_GRANULARITY].values),
        [constants.GEO, constants.NATIONAL],
    )
    df = (
        predictive_accuracy_dataset[constants.VALUE]
        .to_dataframe()
        .reset_index()
    )
    self.assertListEqual(
        list(df.columns),
        [constants.METRIC, constants.GEO_GRANULARITY, constants.VALUE],
    )

  def test_predictive_accuracy_kpi_returns_correct_structure(self):
    """Verifies predictive accuracy structure when use_kpi=True."""
    dataset = self.analyzer.predictive_accuracy(use_kpi=True)

    self.assertListEqual(
        list(dataset[constants.METRIC].values),
        [constants.R_SQUARED, constants.MAPE, constants.WMAPE],
    )
    self.assertFalse(np.isnan(dataset[constants.VALUE]).all())

  @mock.patch.object(
      context.ModelContext,
      "is_national",
      new=property(lambda unused_self: True),
  )
  def test_predictive_accuracy_national(self):
    predictive_accuracy_dataset = self.analyzer.predictive_accuracy()
    self.assertListEqual(
        list(predictive_accuracy_dataset[constants.GEO_GRANULARITY].values),
        [constants.NATIONAL],
    )

  @parameterized.product(
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
  )
  def test_predictive_accuracy_without_holdout_id_parameterized(
      self,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
  ):
    predictive_accuracy_dims_kwargs = {
        "selected_geos": selected_geos,
        "selected_times": selected_times,
    }
    predictive_accuracy_dataset = self.analyzer.predictive_accuracy(
        **predictive_accuracy_dims_kwargs,
    )
    df = (
        predictive_accuracy_dataset[constants.VALUE]
        .to_dataframe()
        .reset_index()
    )

    actual_values = list(df[constants.VALUE])
    if not selected_geos and not selected_times:
      backend_test_utils.assert_allclose(
          actual_values,
          analysis_test_utils.PREDICTIVE_ACCURACY_NO_HOLDOUT_ID_NO_GEOS_OR_TIMES,
          atol=1e-3,
      )
    elif selected_geos and not selected_times:
      backend_test_utils.assert_allclose(
          actual_values,
          analysis_test_utils.PREDICTIVE_ACCURACY_NO_HOLDOUT_ID_GEOS_NO_TIMES,
          atol=1e-3,
      )
    elif not selected_geos and selected_times:
      backend_test_utils.assert_allclose(
          actual_values,
          analysis_test_utils.PREDICTIVE_ACCURACY_NO_HOLDOUT_ID_TIMES_NO_GEOS,
          atol=1e-3,
      )
    else:
      backend_test_utils.assert_allclose(
          actual_values,
          analysis_test_utils.PREDICTIVE_ACCURACY_NO_HOLDOUT_ID_TIMES_AND_GEOS,
          atol=1e-3,
      )

  def test_predictive_accuracy_with_holdout_id_table_properties_correct(self):
    n_geos = self.meridian.n_geos
    n_times = self.meridian.n_times
    holdout_id = np.full([n_geos, n_times], False)
    for i in range(n_geos):
      holdout_id[i, np.random.choice(n_times, int(np.round(0.2 * n_times)))] = (
          True
      )
    model_spec = spec.ModelSpec(holdout_id=holdout_id)
    meridian = model.Meridian(model_spec=model_spec, input_data=self.input_data)
    analyzer_holdout_id = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )
    predictive_accuracy_dataset = analyzer_holdout_id.predictive_accuracy()
    df = (
        predictive_accuracy_dataset[constants.VALUE]
        .to_dataframe()
        .reset_index()
    )
    self.assertListEqual(
        list(df.columns),
        [
            constants.METRIC,
            constants.GEO_GRANULARITY,
            constants.EVALUATION_SET_VAR,
            constants.VALUE,
        ],
    )

  def _predictive_accuracy(self, model_spec: spec.ModelSpec) -> xr.Dataset:
    """Returns the predictive accuracy table for a model built from `spec`."""
    meridian = model.Meridian(model_spec=model_spec, input_data=self.input_data)
    return analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    ).predictive_accuracy()

  def test_predictive_accuracy_with_declarative_holdout_splits_evaluation_sets(
      self,
  ):
    """A declarative holdout must split the table, not collapse to All Data."""
    dates = self.input_data.time_coordinates.all_dates
    dataset = self._predictive_accuracy(
        spec.ModelSpec(
            max_lag=15,
            holdout=spec.HoldoutSpec(
                spec=[spec.DateRange(dates[10], dates[20])]
            ),
        )
    )
    self.assertCountEqual(
        list(dataset.coords[constants.EVALUATION_SET_VAR].values),
        list(constants.EVALUATION_SET),
    )

  def test_predictive_accuracy_declarative_holdout_matches_legacy_array(self):
    """The two ways of expressing one holdout must give the same numbers."""
    dates = self.input_data.time_coordinates.all_dates
    legacy = np.full([self.meridian.n_geos, self.meridian.n_times], False)
    # `[start, end]`: both index 10 and index 20 are included.
    legacy[:, 10:21] = True

    backend_test_utils.assert_allclose(
        self._predictive_accuracy(
            spec.ModelSpec(
                max_lag=15,
                holdout=spec.HoldoutSpec(
                    spec=[spec.DateRange(dates[10], dates[20])]
                ),
            )
        )[constants.VALUE].values,
        self._predictive_accuracy(
            spec.ModelSpec(max_lag=15, holdout_id=legacy)
        )[constants.VALUE].values,
    )

  @parameterized.product(
      selected_geos=[None, ["geo_1", "geo_3"]],
      selected_times=[None, ["2021-04-19", "2021-09-13", "2021-12-13"]],
  )
  def test_predictive_accuracy_with_holdout_id_correct(
      self,
      selected_geos: Sequence[str] | None,
      selected_times: Sequence[str] | None,
  ):
    n_geos = len(self.input_data.geo)
    n_times = len(self.input_data.time)

    np.random.seed(0)

    holdout_id = np.full([n_geos, n_times], False)
    for i in range(n_geos):
      holdout_id[i, np.random.choice(n_times, int(np.round(0.2 * n_times)))] = (
          True
      )
    model_spec = spec.ModelSpec(holdout_id=holdout_id)  # Set holdout_id
    meridian = model.Meridian(model_spec=model_spec, input_data=self.input_data)
    analyzer_holdout_id = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    predictive_accuracy_dims_kwargs = {
        "selected_geos": selected_geos,
        "selected_times": selected_times,
    }

    predictive_accuracy_dataset = analyzer_holdout_id.predictive_accuracy(
        **predictive_accuracy_dims_kwargs,
    )
    df = (
        predictive_accuracy_dataset[constants.VALUE]
        .to_dataframe()
        .reset_index()
    )

    actual_values = list(df[constants.VALUE])

    if not selected_geos and not selected_times:
      expected_values = (
          analysis_test_utils.PREDICTIVE_ACCURACY_HOLDOUT_ID_NO_GEOS_OR_TIMES
      )
    elif selected_geos and not selected_times:
      expected_values = (
          analysis_test_utils.PREDICTIVE_ACCURACY_HOLDOUT_ID_GEOS_NO_TIMES
      )
    elif not selected_geos and selected_times:
      expected_values = (
          analysis_test_utils.PREDICTIVE_ACCURACY_HOLDOUT_ID_TIMES_NO_GEOS
      )
    else:
      expected_values = (
          analysis_test_utils.PREDICTIVE_ACCURACY_HOLDOUT_ID_TIMES_AND_GEO
      )

    backend_test_utils.assert_allclose(
        actual_values,
        expected_values,
        atol=2e-3,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="default",
          aggregate_geos=False,
          aggregate_times=False,
          holdout_id=None,
          split_by_holdout_id=False,
          expected_shape=(
              _N_GEOS,
              _N_TIMES,
              3,  # [mean, ci_lo, ci_hi]
              1,  # [all]
          ),
          expected_actual_shape=(_N_GEOS, _N_TIMES),
      ),
      dict(
          testcase_name="split_by_holdout_id_true_wo_holdout_id",
          aggregate_geos=False,
          aggregate_times=False,
          holdout_id=None,
          split_by_holdout_id=True,
          expected_shape=(
              _N_GEOS,
              _N_TIMES,
              3,  # [mean, ci_lo, ci_hi]
              1,  # [all]
          ),
          expected_actual_shape=(_N_GEOS, _N_TIMES),
      ),
      dict(
          testcase_name="split_by_holdout_id_true_w_holdout_id",
          aggregate_geos=False,
          aggregate_times=False,
          holdout_id=np.random.choice([True, False], size=(_N_GEOS, _N_TIMES)),
          split_by_holdout_id=True,
          expected_shape=(
              _N_GEOS,
              _N_TIMES,
              3,  # [mean, ci_lo, ci_hi]
              3,  # [train, test, all]
          ),
          expected_actual_shape=(_N_GEOS, _N_TIMES),
      ),
      dict(
          testcase_name="split_by_holdout_id_false_w_holdout_id",
          aggregate_geos=False,
          aggregate_times=False,
          holdout_id=np.random.choice([True, False], size=(_N_GEOS, _N_TIMES)),
          split_by_holdout_id=False,
          expected_shape=(
              _N_GEOS,
              _N_TIMES,
              3,  # [mean, ci_lo, ci_hi]
              1,  # [all]
          ),
          expected_actual_shape=(_N_GEOS, _N_TIMES),
      ),
      dict(
          testcase_name="aggregate_geos_wo_split",
          aggregate_geos=True,
          aggregate_times=False,
          holdout_id=None,
          split_by_holdout_id=False,
          expected_shape=(
              _N_TIMES,
              3,  # [mean, ci_lo, ci_hi]
              1,  # [all]
          ),
          expected_actual_shape=(_N_TIMES,),
      ),
      dict(
          testcase_name="aggregate_geos_w_split",
          aggregate_geos=True,
          aggregate_times=False,
          holdout_id=np.random.choice([True, False], size=(_N_GEOS, _N_TIMES)),
          split_by_holdout_id=True,
          expected_shape=(
              _N_TIMES,
              3,  # [mean, ci_lo, ci_hi]
              3,  # [train, test, all]
          ),
          expected_actual_shape=(_N_TIMES,),
      ),
      dict(
          testcase_name="aggregate_times_wo_split",
          aggregate_geos=False,
          aggregate_times=True,
          holdout_id=None,
          split_by_holdout_id=False,
          expected_shape=(
              _N_GEOS,
              3,  # [mean, ci_lo, ci_hi]
              1,  # [all]
          ),
          expected_actual_shape=(_N_GEOS,),
      ),
      dict(
          testcase_name="aggregate_times_w_split",
          aggregate_geos=False,
          aggregate_times=True,
          holdout_id=np.random.choice([True, False], size=(_N_GEOS, _N_TIMES)),
          split_by_holdout_id=True,
          expected_shape=(
              _N_GEOS,
              3,  # [mean, ci_lo, ci_hi]
              3,  # [train, test, all]
          ),
          expected_actual_shape=(_N_GEOS,),
      ),
      dict(
          testcase_name="aggregate_geos_and_times_wo_split",
          aggregate_geos=True,
          aggregate_times=True,
          holdout_id=None,
          split_by_holdout_id=False,
          expected_shape=(
              3,  # [mean, ci_lo, ci_hi]
              1,  # [all]
          ),
          expected_actual_shape=(),
      ),
      dict(
          testcase_name="aggregate_geos_and_times_w_split",
          aggregate_geos=True,
          aggregate_times=True,
          holdout_id=np.random.choice([True, False], size=(_N_GEOS, _N_TIMES)),
          split_by_holdout_id=True,
          expected_shape=(
              3,  # [mean, ci_lo, ci_hi]
              3,  # [train, test, all]
          ),
          expected_actual_shape=(),
      ),
  )
  def test_expected_vs_actual_correct_data(
      self,
      aggregate_geos: bool,
      aggregate_times: bool,
      holdout_id: np.ndarray | None,
      split_by_holdout_id: bool,
      expected_shape: tuple[int, ...],
      expected_actual_shape: tuple[int, ...],
  ):
    model_spec = spec.ModelSpec(holdout_id=holdout_id)
    meridian = model.Meridian(model_spec=model_spec, input_data=self.input_data)
    meridian_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )

    ds = meridian_analyzer.expected_vs_actual_data(
        aggregate_geos=aggregate_geos,
        aggregate_times=aggregate_times,
        split_by_holdout_id=split_by_holdout_id,
    )

    expected_actual_values = (
        meridian.kpi
        if self.input_data.revenue_per_kpi is None
        else meridian.kpi * self.input_data.revenue_per_kpi
    )  # shape (n_geos, n_times)

    axis_to_sum = tuple(
        ([0] if aggregate_geos else []) + ([1] if aggregate_times else [])
    )
    expected_actual_values = np.sum(expected_actual_values, axis=axis_to_sum)

    if aggregate_geos:
      self.assertNotIn(constants.GEO, ds.coords)
    else:
      self.assertListEqual(
          list(ds.geo.values), list(self.input_data.geo.values)
      )

    if aggregate_times:
      self.assertNotIn(constants.TIME, ds.coords)
    else:
      self.assertListEqual(
          list(ds.time.values), list(self.input_data.time.values)
      )

    self.assertListEqual(
        list(ds.metric.values),
        [constants.MEAN, constants.CI_LO, constants.CI_HI],
    )

    expected_evaluation_sets = (
        list(constants.EVALUATION_SET)
        if split_by_holdout_id and holdout_id is not None
        else [constants.ALL_DATA]
    )
    self.assertListEqual(
        list(ds.coords[constants.EVALUATION_SET_VAR].values),
        expected_evaluation_sets,
    )
    self.assertNotIn(constants.EVALUATION_SET_VAR, ds.actual.dims)

    self.assertEqual(ds.expected.shape, expected_shape)
    self.assertEqual(ds.baseline.shape, expected_shape)
    self.assertEqual(ds.actual.shape, expected_actual_shape)
    self.assertEqual(ds.confidence_level, constants.DEFAULT_CONFIDENCE_LEVEL)

    np.testing.assert_array_less(
        ds.expected.sel(metric=constants.MEAN),
        ds.expected.sel(metric=constants.CI_HI),
    )
    np.testing.assert_array_less(
        ds.expected.sel(metric=constants.CI_LO),
        ds.expected.sel(metric=constants.MEAN),
    )
    np.testing.assert_array_less(
        ds.baseline.sel(metric=constants.MEAN),
        ds.baseline.sel(metric=constants.CI_HI),
    )
    np.testing.assert_array_less(
        ds.baseline.sel(metric=constants.CI_LO),
        ds.baseline.sel(metric=constants.MEAN),
    )
    backend_test_utils.assert_allclose(
        ds.actual.values,
        expected_actual_values,
        atol=1e-5,
    )

  def test_expected_vs_actual_warns_if_split_by_holdout_id_without_holdout_id(
      self,
  ):
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      warnings.filterwarnings("ignore", category=DeprecationWarning)
      self.analyzer.expected_vs_actual_data(split_by_holdout_id=True)

      self.assertLen(w, 1)
      self.assertTrue(issubclass(w[0].category, UserWarning))
      self.assertIn(
          "`split_by_holdout_id` is True but the model has no holdout"
          " configured. Data will not be split.",
          str(w[0].message),
      )

  def test_expected_vs_actual_split_by_declarative_holdout_does_not_warn(self):
    """A declarative holdout counts as a holdout for the split-by gate."""
    dates = self.input_data.time_coordinates.all_dates
    meridian = model.Meridian(
        model_spec=spec.ModelSpec(
            max_lag=15,
            holdout=spec.HoldoutSpec(
                spec=[spec.DateRange(dates[10], dates[20])]
            ),
        ),
        input_data=self.input_data,
    )
    declarative_analyzer = analyzer.Analyzer(
        model_context=meridian.model_context,
        inference_data=meridian.inference_data,
    )
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      warnings.filterwarnings("ignore", category=DeprecationWarning)
      ds = declarative_analyzer.expected_vs_actual_data(
          split_by_holdout_id=True
      )

    self.assertEmpty(w)
    self.assertIn(constants.EVALUATION_SET_VAR, ds.coords)

  def test_response_curves_check_both_channel_types_returns_correct_spend(self):
    response_curve_data = self.analyzer.response_curves(by_reach=False)
    response_data_spend = response_curve_data.spend.values

    media_summary_spend = self.analyzer.summary_metrics(
        confidence_level=constants.DEFAULT_CONFIDENCE_LEVEL,
        marginal_roi_by_reach=False,
    ).spend[:-1]
    backend_test_utils.assert_allequal(
        media_summary_spend * 2,
        response_data_spend[-1],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="wrong_type",
          selected_times=["random_time", False, True],
          expected_message=r"`selected_times` must be a list of strings\.",
      ),
      dict(
          testcase_name="wrong_time_dim_names",
          selected_times=["random_time"],
          expected_message=(
              r"`selected_times` must match the time dimension coordinates from"
          ),
      ),
      dict(
          testcase_name="no_new_data_wrong_time",
          selected_times=["2022-01-01"],
          expected_message=(
              r"`selected_times` must match the time dimension coordinates from"
          ),
      ),
  )
  def test_response_curves_selected_times_errors(
      self, selected_times, expected_message
  ):
    with self.assertRaisesRegex(ValueError, expected_message):
      self.analyzer.response_curves(selected_times=selected_times)

  def test_response_curves_new_data_selected_times_wrong_time(self):
    n_new_times = 15
    new_data = tensors.DataTensors(
        media=self.meridian.media_tensors.media[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        reach=self.meridian.rf_tensors.reach[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        frequency=self.meridian.rf_tensors.frequency[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=self.meridian.revenue_per_kpi[..., -n_new_times:],  # pyrefly: ignore[unsupported-operation]
        media_spend=self.meridian.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        rf_spend=self.meridian.rf_tensors.rf_spend[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        organic_media=self.meridian.organic_media_tensors.organic_media[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        organic_reach=self.meridian.organic_rf_tensors.organic_reach[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        organic_frequency=self.meridian.organic_rf_tensors.organic_frequency[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        non_media_treatments=self.meridian.non_media_treatments[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        time=self.meridian.input_data.time.values[-n_new_times:],  # pyrefly: ignore[bad-argument-type]
    )
    with self.assertRaisesRegex(
        ValueError,
        r"`selected_times` must match the time dimension coordinates from",
    ):
      self.analyzer.response_curves(
          new_data=new_data, selected_times=["2022-01-01"]
      )

  @parameterized.named_parameters(
      dict(testcase_name="historical_frequency", use_optimal_frequency=False),
      dict(testcase_name="optimal_frequency", use_optimal_frequency=True),
  )
  def test_response_curves_new_times(self, use_optimal_frequency):
    n_new_times = 15
    new_data = tensors.DataTensors(
        media=self.meridian.media_tensors.media[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        reach=self.meridian.rf_tensors.reach[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        frequency=self.meridian.rf_tensors.frequency[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=self.meridian.revenue_per_kpi[..., -n_new_times:],  # pyrefly: ignore[unsupported-operation]
        media_spend=self.meridian.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        rf_spend=self.meridian.rf_tensors.rf_spend[..., -n_new_times:, :],  # pyrefly: ignore[unsupported-operation]
        organic_media=self.meridian.organic_media_tensors.organic_media[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        organic_reach=self.meridian.organic_rf_tensors.organic_reach[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        organic_frequency=self.meridian.organic_rf_tensors.organic_frequency[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        non_media_treatments=self.meridian.non_media_treatments[  # pyrefly: ignore[unsupported-operation]
            ..., -n_new_times:, :
        ],
        time=self.meridian.input_data.time.values[-n_new_times:],  # pyrefly: ignore[bad-argument-type]
    )
    response_curve_data = self.analyzer.response_curves(
        new_data=new_data,
        use_optimal_frequency=use_optimal_frequency,
    )

    # Check coords and shapes.
    self.assertEqual(
        list(response_curve_data.coords.keys()),
        [constants.CHANNEL, constants.METRIC, constants.SPEND_MULTIPLIER],
    )
    self.assertNotIn(constants.TIME, response_curve_data.coords)
    self.assertEqual(
        list(response_curve_data.data_vars.keys()),
        [constants.SPEND, constants.INCREMENTAL_OUTCOME],
    )
    self.assertEqual(
        response_curve_data.sizes[constants.CHANNEL],
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    )
    self.assertEqual(response_curve_data.sizes[constants.METRIC], 3)
    self.assertEqual(response_curve_data.sizes[constants.SPEND_MULTIPLIER], 11)

    # Spend for multiplier 1.0 should match the aggregated spend from new_data.
    expected_spend = self.analyzer.get_aggregated_spend(new_data=new_data)
    backend_test_utils.assert_allclose(
        response_curve_data[constants.SPEND].sel(spend_multiplier=1.0),
        expected_spend.data,
        rtol=1e-3,
        atol=1e-3,
    )

    # Incremental outcome for multiplier 1.0 should match the result of
    # incremental_outcome called directly with the new_data.
    if use_optimal_frequency:
      opt_freq_data = tensors.DataTensors(
          media=new_data.media,
          rf_impressions=new_data.reach * new_data.frequency,  # pyrefly: ignore[unsupported-operation]
          media_spend=new_data.media_spend,
          rf_spend=new_data.rf_spend,
          revenue_per_kpi=new_data.revenue_per_kpi,
          organic_media=new_data.organic_media,
          organic_reach=new_data.organic_reach,
          organic_frequency=new_data.organic_frequency,
          non_media_treatments=new_data.non_media_treatments,
          time=new_data.time,
      )
      optimal_frequency = self.analyzer.optimal_freq(
          new_data=opt_freq_data,
      ).optimal_frequency
      frequency = backend.ones_like(new_data.frequency) * backend.to_tensor(  # pyrefly: ignore[bad-argument-type]
          optimal_frequency, dtype=backend.float_dtype
      )
      reach = backend.divide_no_nan(
          new_data.reach * new_data.frequency, frequency  # pyrefly: ignore[unsupported-operation]
      )
      inc_outcome_new_data = tensors.DataTensors(
          media=new_data.media,
          reach=reach,
          frequency=frequency,
          media_spend=new_data.media_spend,
          rf_spend=new_data.rf_spend,
          revenue_per_kpi=new_data.revenue_per_kpi,
          organic_media=new_data.organic_media,
          organic_reach=new_data.organic_reach,
          organic_frequency=new_data.organic_frequency,
          non_media_treatments=new_data.non_media_treatments,
          time=new_data.time,
      )
    else:
      inc_outcome_new_data = new_data
    expected_inc_outcome = self.analyzer.incremental_outcome(
        new_data=inc_outcome_new_data,
        include_non_paid_channels=False,
        aggregate_geos=True,
        aggregate_times=True,
    )
    inc_outcome_multiplier_1 = response_curve_data[
        constants.INCREMENTAL_OUTCOME
    ].sel(spend_multiplier=1.0, metric="mean")
    backend_test_utils.assert_allclose(
        np.mean(expected_inc_outcome, axis=(0, 1)),
        inc_outcome_multiplier_1.values,
        rtol=1e-3,
        atol=1e-3,
    )

  def test_response_curves_new_times_data_correct(self):
    max_lag = self.meridian.model_spec.max_lag
    n_new_times = 15
    total_times = max_lag + n_new_times
    selected_times_str = self.meridian.input_data.time.values[
        -n_new_times:
    ].tolist()
    new_data_times = self.meridian.input_data.time.values[
        -total_times:
    ].tolist()

    new_data = tensors.DataTensors(
        media=self.meridian.media_tensors.media[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        media_spend=self.meridian.media_tensors.media_spend[  # pyrefly: ignore[unsupported-operation]
            ..., -total_times:, :
        ],
        reach=self.meridian.rf_tensors.reach[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        frequency=self.meridian.rf_tensors.frequency[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        rf_spend=self.meridian.rf_tensors.rf_spend[..., -total_times:, :],  # pyrefly: ignore[unsupported-operation]
        revenue_per_kpi=self.meridian.revenue_per_kpi[..., -total_times:],  # pyrefly: ignore[unsupported-operation]
        organic_media=self.meridian.organic_media_tensors.organic_media[  # pyrefly: ignore[unsupported-operation]
            ..., -total_times:, :
        ],
        organic_reach=self.meridian.organic_rf_tensors.organic_reach[  # pyrefly: ignore[unsupported-operation]
            ..., -total_times:, :
        ],
        organic_frequency=self.meridian.organic_rf_tensors.organic_frequency[  # pyrefly: ignore[unsupported-operation]
            ..., -total_times:, :
        ],
        non_media_treatments=self.meridian.non_media_treatments[  # pyrefly: ignore[unsupported-operation]
            ..., -total_times:, :
        ],
        time=new_data_times,
    )
    actual = self.analyzer.response_curves(
        new_data=new_data,
        selected_times=selected_times_str,
    )
    expected = self.analyzer.response_curves(selected_times=selected_times_str)
    xr.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)

  @parameterized.named_parameters(
      dict(testcase_name="historical_frequency", use_optimal_frequency=False),
      dict(testcase_name="optimal_frequency", use_optimal_frequency=True),
  )
  def test_response_curves_new_data_same_times(self, use_optimal_frequency):
    # Modify only the media tensor, keep other tensors the same.
    new_media = self.meridian.media_tensors.media * 2  # pyrefly: ignore[unsupported-operation]
    new_data = tensors.DataTensors(
        media=new_media,  # pyrefly: ignore[bad-argument-type]
    )
    response_curve_data = self.analyzer.response_curves(
        new_data=new_data,
        use_optimal_frequency=use_optimal_frequency,
    )
    original_response_curve_data = self.analyzer.response_curves(
        use_optimal_frequency=use_optimal_frequency,
    )

    # Spend should be the same as original.
    backend_test_utils.assert_allclose(
        response_curve_data[constants.SPEND].values,
        original_response_curve_data[constants.SPEND].values,
    )

    # Incremental outcome for multiplier 1.0 should match the result of
    # incremental_outcome called directly with the new_data.
    if use_optimal_frequency:
      opt_freq_data = tensors.DataTensors(
          media=new_data.media,
          rf_impressions=self.meridian.rf_tensors.reach  # pyrefly: ignore[unsupported-operation]
          * self.meridian.rf_tensors.frequency,
          media_spend=self.meridian.media_tensors.media_spend,
          rf_spend=self.meridian.rf_tensors.rf_spend,
          revenue_per_kpi=self.meridian.revenue_per_kpi,
          organic_media=self.meridian.organic_media_tensors.organic_media,
          organic_reach=self.meridian.organic_rf_tensors.organic_reach,
          organic_frequency=self.meridian.organic_rf_tensors.organic_frequency,
          non_media_treatments=self.meridian.non_media_treatments,
      )
      optimal_frequency = self.analyzer.optimal_freq(
          new_data=opt_freq_data,
      ).optimal_frequency
      frequency = backend.ones_like(
          self.meridian.rf_tensors.frequency  # pyrefly: ignore[bad-argument-type]
      ) * backend.to_tensor(optimal_frequency, dtype=backend.float_dtype)
      reach = backend.divide_no_nan(
          self.meridian.rf_tensors.reach * self.meridian.rf_tensors.frequency,  # pyrefly: ignore[unsupported-operation]
          frequency,
      )
      inc_outcome_new_data = tensors.DataTensors(
          media=new_data.media,
          reach=reach,
          frequency=frequency,
      )
    else:
      inc_outcome_new_data = new_data
    expected_inc_outcome = self.analyzer.incremental_outcome(
        new_data=inc_outcome_new_data,
        include_non_paid_channels=False,
        aggregate_geos=True,
        aggregate_times=True,
    )
    inc_outcome_multiplier_1 = response_curve_data[
        constants.INCREMENTAL_OUTCOME
    ].sel(spend_multiplier=1.0, metric="mean")
    backend_test_utils.assert_allclose(
        np.mean(expected_inc_outcome, axis=(0, 1)),
        inc_outcome_multiplier_1.values,
        rtol=1e-3,
        atol=1e-3,
    )

    # Check coords and shapes.
    self.assertEqual(
        list(response_curve_data.coords.keys()),
        [constants.CHANNEL, constants.METRIC, constants.SPEND_MULTIPLIER],
    )
    self.assertEqual(
        list(response_curve_data.data_vars.keys()),
        [constants.SPEND, constants.INCREMENTAL_OUTCOME],
    )
    self.assertEqual(
        response_curve_data.sizes[constants.CHANNEL],
        _N_MEDIA_CHANNELS + _N_RF_CHANNELS,
    )
    self.assertEqual(response_curve_data.sizes[constants.METRIC], 3)
    self.assertEqual(response_curve_data.sizes[constants.SPEND_MULTIPLIER], 11)

  def test_yield_batched_distribution_tensors_invalid_batch_size_raises_error(
      self,
  ):
    with self.assertRaisesRegex(
        ValueError, "batch_size must be a positive integer. Got 0."
    ):
      list(
          self.analyzer.yield_batched_distribution_tensors(
              ["alpha_m"], batch_size=0
          )
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="use_posterior",
          use_posterior=True,
          batch_size=4,
          expected_shapes=[(2, 4, 3), (2, 4, 3), (2, 2, 3)],
      ),
      dict(
          testcase_name="use_prior",
          use_posterior=False,
          batch_size=5,
          expected_shapes=[(1, 5, 3), (1, 5, 3)],
      ),
  )
  def test_yield_batched_distribution_tensors(
      self, use_posterior, batch_size, expected_shapes
  ):
    batches = list(
        self.analyzer.yield_batched_distribution_tensors(
            ["alpha_m"], use_posterior=use_posterior, batch_size=batch_size
        )
    )
    self.assertLen(batches, len(expected_shapes))
    shapes = [batch.alpha_m.shape for batch in batches]  # pyrefly: ignore[missing-attribute]
    self.assertEqual(shapes, expected_shapes)


def _prior_draws_as_posterior(mmm: model.Meridian) -> model.Meridian:
  """Gives `mmm` two chains of prior draws as its posterior draws.

  The draws of a parameter are NaN or constant for the same values in prior and
  in posterior sampling, so R-hat is NaN for the same values as after MCMC
  sampling.

  Args:
    mmm: A model without prior or posterior draws.

  Returns:
    The same model, with prior and posterior draws.
  """
  chains = []
  for seed in (0, 1):
    mmm.sample_prior(n_draws=10, seed=seed)
    chains.append(mmm.inference_data[constants.PRIOR].copy())
  posterior = xr.concat(chains, dim=constants.CHAIN).assign_coords(
      {constants.CHAIN: [0, 1]}
  )
  mmm.inference_data.add_groups(posterior=posterior)
  return mmm


class RhatSummaryNanRhatTest(backend_test_utils.MeridianTestCase):
  """Tests `Analyzer.rhat_summary` when some R-hat values are NaN."""

  _N_GEOS = 3

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.input_data = data_test_utils.sample_input_data_revenue(
        n_geos=cls._N_GEOS,
        n_times=12,
        n_media_times=14,
        n_controls=1,
        n_media_channels=3,
        n_rf_channels=2,
        seed=0,
    )
    mmm = model.Meridian(input_data=cls.input_data, model_spec=spec.ModelSpec())
    # The tests that use this analyzer replace its R-hat values, so it needs no
    # draws.
    cls.analyzer_obj = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=az.InferenceData()
    )

  def _summary_row(self, param: str, rhat: Any) -> Any:
    """Returns the summary row of `param` when its R-hat values are `rhat`."""
    with mock.patch.object(
        analyzer.Analyzer,
        "get_rhat",
        autospec=True,
        return_value={
            param: backend.to_tensor(rhat, dtype=backend.float_dtype)
        },
    ):
      summary = self.analyzer_obj.rhat_summary()
    self.assertEqual(summary[constants.PARAM].tolist(), [param])
    return summary.iloc[0]

  @parameterized.named_parameters(
      dict(
          testcase_name="vector",
          param=constants.TAU_G,
          rhat=[np.nan, 1.5, 1.0],
          n_params=2,
          avg_r_hat=1.25,
          max_r_hat=1.5,
          percent_bad_r_hat=0.5,
          row_idx=[1],
          col_idx=[],
      ),
      dict(
          testcase_name="matrix",
          param=constants.BETA_GM,
          rhat=[[np.nan, 1.3, 1.0], [1.0, np.nan, 1.0], [1.7, 1.0, 1.0]],
          n_params=7,
          avg_r_hat=8.0 / 7,
          max_r_hat=1.7,
          percent_bad_r_hat=2 / 7,
          row_idx=[0, 2],
          col_idx=[1, 0],
      ),
      dict(
          testcase_name="scalar",
          param=constants.SIGMA,
          rhat=1.3,
          n_params=1,
          avg_r_hat=1.3,
          max_r_hat=1.3,
          percent_bad_r_hat=1.0,
          row_idx=[],
          col_idx=[],
      ),
      dict(
          testcase_name="without_nan",
          param=constants.ALPHA_M,
          rhat=[1.0, 1.3, 1.0],
          n_params=3,
          avg_r_hat=1.1,
          max_r_hat=1.3,
          percent_bad_r_hat=1 / 3,
          row_idx=[1],
          col_idx=[],
      ),
  )
  def test_rhat_summary_leaves_out_nan_r_hat_values(
      self,
      param: str,
      rhat: Any,
      n_params: int,
      avg_r_hat: float,
      max_r_hat: float,
      percent_bad_r_hat: float,
      row_idx: Sequence[int],
      col_idx: Sequence[int],
  ):
    row = self._summary_row(param, rhat)

    self.assertEqual(row[constants.N_PARAMS], n_params)
    self.assertAlmostEqual(row[constants.AVG_R_HAT], avg_r_hat, places=5)
    self.assertAlmostEqual(row[constants.MAX_R_HAT], max_r_hat, places=5)
    self.assertAlmostEqual(
        row[constants.PERCENT_BAD_R_HAT], percent_bad_r_hat, places=5
    )
    self.assertSequenceEqual(list(row[constants.ROW_IDX_BAD_R_HAT]), row_idx)
    self.assertSequenceEqual(list(row[constants.COL_IDX_BAD_R_HAT]), col_idx)

  @parameterized.named_parameters(
      ("vector", constants.ALPHA_M, [np.nan, np.nan, np.nan]),
      ("scalar", constants.SIGMA, np.nan),
  )
  def test_rhat_summary_with_only_nan_r_hat_values(self, param: str, rhat: Any):
    with warnings.catch_warnings():
      # NumPy warns about the mean and the maximum of only NaN values.
      warnings.simplefilter("error", RuntimeWarning)
      row = self._summary_row(param, rhat)

    self.assertEqual(row[constants.N_PARAMS], 0)
    self.assertTrue(np.isnan(row[constants.AVG_R_HAT]))
    self.assertTrue(np.isnan(row[constants.MAX_R_HAT]))
    self.assertTrue(np.isnan(row[constants.PERCENT_BAD_R_HAT]))
    self.assertEmpty(row[constants.ROW_IDX_BAD_R_HAT])
    self.assertEmpty(row[constants.COL_IDX_BAD_R_HAT])

  def test_rhat_summary_leaves_out_channels_without_hill_saturation(self):
    assert self.input_data.media_channel is not None
    channel = str(self.input_data.media_channel.values[0])
    mmm = _prior_draws_as_posterior(
        model.Meridian(
            input_data=self.input_data,
            model_spec=spec.ModelSpec(saturation_spec={channel: "none"}),
        )
    )
    analyzer_obj = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )
    rhat = dict(analyzer_obj.get_rhat())
    np.testing.assert_array_equal(
        np.isnan(np.asarray(rhat[constants.EC_M])), [True, False, False]
    )
    rhat[constants.EC_M] = backend.to_tensor(
        [np.nan, 1.5, 1.0], dtype=backend.float_dtype
    )

    with mock.patch.object(
        analyzer.Analyzer, "get_rhat", autospec=True, return_value=rhat
    ):
      summary = analyzer_obj.rhat_summary().set_index(constants.PARAM)

    row = summary.loc[constants.EC_M]
    self.assertEqual(row[constants.N_PARAMS], 2)
    self.assertAlmostEqual(row[constants.PERCENT_BAD_R_HAT], 0.5)

  @parameterized.named_parameters(
      ("first_geo", 0, [1, 2]), ("second_geo", 1, [0, 2])
  )
  def test_rhat_summary_leaves_out_the_baseline_geo_of_tau_g(
      self, baseline_geo: int, other_geos: Sequence[int]
  ):
    mmm = _prior_draws_as_posterior(
        model.Meridian(
            input_data=self.input_data,
            model_spec=spec.ModelSpec(baseline_geo=baseline_geo),
        )
    )
    analyzer_obj = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )
    # `tau_g` is 0 for the baseline geo in every draw, so its R-hat is NaN.
    self.assertEqual(
        np.flatnonzero(
            np.isnan(np.asarray(analyzer_obj.get_rhat()[constants.TAU_G]))
        ).tolist(),
        [baseline_geo],
    )

    # Every R-hat value that isn't NaN is greater than a threshold of 0.
    summary = analyzer_obj.rhat_summary(bad_rhat_threshold=0.0).set_index(
        constants.PARAM
    )

    row = summary.loc[constants.TAU_G]
    self.assertEqual(row[constants.N_PARAMS], self._N_GEOS - 1)
    self.assertAlmostEqual(row[constants.PERCENT_BAD_R_HAT], 1.0)
    self.assertSequenceEqual(
        list(row[constants.ROW_IDX_BAD_R_HAT]), other_geos
    )

  def test_rhat_summary_leaves_out_channels_with_another_prior_type(self):
    assert self.input_data.media_channel is not None
    assert self.input_data.rf_channel is not None
    media_channels = self.input_data.media_channel.values.tolist()
    rf_channels = self.input_data.rf_channel.values.tolist()
    dates = self.input_data.time.values.tolist()
    # The first two media channels and the first RF channel have a changepoint
    # and an mROI prior. The other channels keep the default ROI prior.
    mmm = _prior_draws_as_posterior(
        model.Meridian(
            input_data=self.input_data,
            model_spec=spec.ModelSpec(
                # Each channel gets its own date, since the model warns about
                # changepoints that two channels share.
                changepoints={
                    media_channels[0]: [dates[4]],
                    media_channels[1]: [dates[6]],
                    rf_channels[0]: [dates[8]],
                },
                knots=1,
                changepoint_media_prior_type=constants.TREATMENT_PRIOR_TYPE_MROI,
                changepoint_rf_prior_type=constants.TREATMENT_PRIOR_TYPE_MROI,
            ),
        )
    )
    analyzer_obj = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )
    # The channels whose prior type doesn't use a parameter have only NaN draws
    # of it, so their R-hat is NaN.
    np.testing.assert_array_equal(
        np.isnan(np.asarray(analyzer_obj.get_rhat()[constants.ROI_M])),
        [True, True, False],
    )

    # Every R-hat value that isn't NaN is greater than a threshold of 0.
    summary = analyzer_obj.rhat_summary(bad_rhat_threshold=0.0).set_index(
        constants.PARAM
    )

    for param, channels in (
        (constants.ROI_M, [2]),
        (constants.MROI_M, [0, 1]),
        (constants.ROI_RF, [1]),
        (constants.MROI_RF, [0]),
    ):
      with self.subTest(param):
        row = summary.loc[param]
        self.assertEqual(row[constants.N_PARAMS], len(channels))
        self.assertAlmostEqual(row[constants.PERCENT_BAD_R_HAT], 1.0)
        self.assertSequenceEqual(
            list(row[constants.ROW_IDX_BAD_R_HAT]), channels
        )


class AnalyzerNotFittedTest(absltest.TestCase):

  def test_rhat_summary_media_and_rf_pre_fitting_raises_exception(self):
    not_fitted_mmm = mock.create_autospec(
        model.Meridian, instance=True, spec_set=True
    )
    type(not_fitted_mmm).inference_data = mock.PropertyMock(
        return_value=az.InferenceData()
    )
    not_fitted_analyzer = analyzer.Analyzer(
        model_context=not_fitted_mmm.model_context,
        inference_data=not_fitted_mmm.inference_data,
    )
    with self.assertRaisesWithLiteralMatch(
        errors.NotFittedModelError,
        "sample_posterior() must be called prior to calling this method.",
    ):
      not_fitted_analyzer.rhat_summary()


class GatherByChannelTest(backend_test_utils.MeridianTestCase):

  def test_each_channel_uses_its_own_time_periods(self):
    # Shape `(n_draws, n_geos, n_times, n_channels)`.
    coefficients = np.arange(2 * 3 * 4 * 3, dtype=float).reshape(2, 3, 4, 3)
    time_indices = np.array([[0, 3, 1], [2, 3, 0]])
    expected = np.take_along_axis(
        coefficients,
        np.broadcast_to(time_indices, (2, 3, 2, 3)),
        axis=-2,
    )
    backend_test_utils.assert_allclose(
        analyzer._gather_by_channel(
            backend.to_tensor(coefficients), time_indices
        ),
        expected,
    )


class AnalyzerChangepointsTest(backend_test_utils.MeridianTestCase):
  """Tests the `Analyzer` on a model with changepoints."""

  # pylint: disable=protected-access

  _N_TIMES = 10
  _N_MEDIA_TIMES = 12
  # The first time period of each interval: media channel 0 has a changepoint
  # at time period 5, and RF channel 0 at 3 and 7.
  _MEDIA_STARTS = (0, 5)
  _RF_STARTS = (0, 3, 7)
  # Built by `_analyzer_with_empty_first_intervals` when a test needs it.
  _empty_first_intervals_analyzer: analyzer.Analyzer | None = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=2,
        n_times=cls._N_TIMES,
        n_media_times=cls._N_MEDIA_TIMES,
        n_media_channels=2,
        n_rf_channels=1,
        n_organic_media_channels=1,
        seed=0,
    )
    cls.mmm = cls._sampled_model(cls.data)

  @classmethod
  def _sampled_model(
      cls, data: Any, media_changepoints: bool = True
  ) -> model.Meridian:
    """Returns a model with changepoints and prior draws.

    Args:
      data: The input data.
      media_changepoints: Whether media channel 0 has changepoints. RF channel 0
        always has them.
    """
    assert data.media_channel is not None and data.rf_channel is not None
    dates = data.time_coordinates.all_dates
    changepoints = {}
    if media_changepoints:
      changepoints[str(data.media_channel.values[0])] = [
          dates[cls._MEDIA_STARTS[1]]
      ]
    changepoints[str(data.rf_channel.values[0])] = [
        dates[start] for start in cls._RF_STARTS[1:]
    ]
    mmm = model.Meridian(
        input_data=data,
        model_spec=spec.ModelSpec(changepoints=changepoints),
    )
    mmm.sample_prior(n_draws=4, seed=1)
    return mmm

  def setUp(self):
    super().setUp()
    self.analyzer = analyzer.Analyzer(
        model_context=self.mmm.model_context,
        inference_data=self.mmm.inference_data,
    )
    assert self.data.media_channel is not None
    assert self.data.rf_channel is not None
    self.media_channel = str(self.data.media_channel.values[0])
    self.rf_channel = str(self.data.rf_channel.values[0])
    self.times = [str(t) for t in self.data.time.values]

  def _prior(self) -> Any:
    """The prior draws of the model."""
    return self.mmm.inference_data.prior  # pyrefly: ignore[missing-attribute]

  def _expected_coefficients(
      self, beta: str, zeta: str, varphi: str, starts: Sequence[int]
  ) -> np.ndarray:
    """The coefficients by time period, with channel 0's time effect."""
    prior = self._prior()
    interval = (
        np.searchsorted(starts, np.arange(self._N_TIMES), side="right") - 1
    )
    # The time effect of each draw and time period, shape `(1, n_draws,
    # n_times)`.
    time_effect = (
        np.asarray(prior[zeta])[..., 0, np.newaxis]
        * np.asarray(prior[varphi])[..., 0, :][..., interval]
    )
    coefficients = np.repeat(
        np.asarray(prior[beta])[..., np.newaxis, :], self._N_TIMES, axis=-2
    )
    # The channels with changepoints have log-normal effects by default.
    coefficients[..., 0] *= np.exp(time_effect)[..., np.newaxis, :]
    return coefficients

  def test_coefficients_follow_changepoints(self):
    (dist_tensors,) = self.analyzer.yield_batched_distribution_tensors(
        [constants.BETA_GM, constants.BETA_GRF],
        use_posterior=False,
    )
    backend_test_utils.assert_allclose(
        dist_tensors.beta_gm,
        self._expected_coefficients(
            constants.BETA_GM,
            constants.ZETA_M,
            constants.VARPHI_M,
            self._MEDIA_STARTS,
        ),
        rtol=1e-5,
    )
    backend_test_utils.assert_allclose(
        dist_tensors.beta_grf,
        self._expected_coefficients(
            constants.BETA_GRF,
            constants.ZETA_RF,
            constants.VARPHI_RF,
            self._RF_STARTS,
        ),
        rtol=1e-5,
    )

  def _expected_incremental_outcome(
      self,
      time_indices: np.ndarray,
      rf_time_indices: np.ndarray | None = None,
  ) -> np.ndarray:
    """The incremental outcome by time period, using the given coefficients.

    Args:
      time_indices: For each time period, the time period whose coefficient it
        uses.
      rf_time_indices: The same for the RF channels. Default: `time_indices`.

    Returns:
      The incremental outcome of the paid channels, by draw, geo and time
      period, on the KPI scale before the inverse transform.
    """
    rf_indices = time_indices if rf_time_indices is None else rf_time_indices
    prior = self._prior()
    model_context = self.mmm.model_context
    media_scaled = model_context.media_tensors.media_scaled
    reach_scaled = model_context.rf_tensors.reach_scaled
    frequency = model_context.rf_tensors.frequency
    assert media_scaled is not None
    assert reach_scaled is not None and frequency is not None
    model_equations = self.analyzer._model_equations
    media_transformed = model_equations.adstock_hill_media(
        media=media_scaled,
        alpha=backend.to_tensor(prior.alpha_m.values),
        ec=backend.to_tensor(prior.ec_m.values),
        slope=backend.to_tensor(prior.slope_m.values),
        decay_functions=model_context.adstock_decay_spec.media,
        saturation_spec=model_context.saturation_spec.media,
    )
    rf_transformed = model_equations.adstock_hill_rf(
        reach=reach_scaled,
        frequency=frequency,
        alpha=backend.to_tensor(prior.alpha_rf.values),
        ec=backend.to_tensor(prior.ec_rf.values),
        slope=backend.to_tensor(prior.slope_rf.values),
        decay_functions=model_context.adstock_decay_spec.rf,
        saturation_spec=model_context.saturation_spec.rf,
    )
    return np.concatenate(
        [
            np.asarray(media_transformed)
            * self._expected_coefficients(
                constants.BETA_GM,
                constants.ZETA_M,
                constants.VARPHI_M,
                self._MEDIA_STARTS,
            )[..., time_indices, :],
            np.asarray(rf_transformed)
            * self._expected_coefficients(
                constants.BETA_GRF,
                constants.ZETA_RF,
                constants.VARPHI_RF,
                self._RF_STARTS,
            )[..., rf_indices, :],
        ],
        axis=-1,
    )

  def _incremental_outcome_by_time(self) -> backend.Tensor:
    """The incremental outcome of the paid channels, by geo and time period."""
    return self.analyzer.incremental_outcome(
        use_posterior=False,
        aggregate_geos=False,
        aggregate_times=False,
        inverse_transform_outcome=False,
        use_kpi=True,
        include_non_paid_channels=False,
    )

  def test_incremental_outcome_uses_each_time_periods_coefficient(self):
    backend_test_utils.assert_allclose(
        self._incremental_outcome_by_time(),
        self._expected_incremental_outcome(np.arange(self._N_TIMES)),
        rtol=1e-4,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      ("latest", "latest"), ("history", "history"), ("interval", "interval")
  )
  def test_changepoint_effect_decides_the_coefficients(self, name: str):
    last = self._N_TIMES - 1
    effect, time_indices = {
        "latest": (changepoint_effects.Latest(), np.full(self._N_TIMES, last)),
        "history": (changepoint_effects.History(), np.arange(self._N_TIMES)),
        "interval": (
            changepoint_effects.Interval(date=self.times[2]),
            np.full(self._N_TIMES, 2),
        ),
    }[name]
    with self.analyzer._use_changepoint_effect(effect):
      incremental_outcome = self._incremental_outcome_by_time()
    backend_test_utils.assert_allclose(
        incremental_outcome,
        self._expected_incremental_outcome(time_indices),
        rtol=1e-4,
        atol=1e-6,
    )
    self.assertIsNone(self.analyzer._changepoint_effect)

  def test_changepoint_effect_is_restored_after_an_error(self):
    with self.assertRaisesRegex(ValueError, "Error inside the block."):
      with self.analyzer._use_changepoint_effect(changepoint_effects.Latest()):
        raise ValueError("Error inside the block.")
    self.assertIsNone(self.analyzer._changepoint_effect)

  def test_nested_changepoint_effect_is_restored(self):
    with self.analyzer._use_changepoint_effect(changepoint_effects.Latest()):
      with self.analyzer._use_changepoint_effect(changepoint_effects.History()):
        self.assertEqual(
            self.analyzer._changepoint_effect, changepoint_effects.History()
        )
      self.assertEqual(
          self.analyzer._changepoint_effect, changepoint_effects.Latest()
      )
    self.assertIsNone(self.analyzer._changepoint_effect)

  def test_latest_effect_works_for_time_periods_after_the_training_data(self):
    future = ["2100-01-04", "2100-01-11"]
    with self.analyzer._use_changepoint_effect(changepoint_effects.Latest()):
      np.testing.assert_array_equal(
          self.analyzer._changepoint_time_indices(future),
          [self._N_TIMES - 1] * 2,
      )

  def test_history_effect_of_other_time_periods_raises(self):
    with self.analyzer._use_changepoint_effect(changepoint_effects.History()):
      with self.assertRaisesRegex(
          ValueError,
          r"`changepoint_effects.History\(\)` uses each time period's own"
          " effect",
      ):
        self.analyzer._changepoint_time_indices(["2100-01-04"])

  def test_history_effect_of_the_model_time_periods_needs_no_indices(self):
    with self.analyzer._use_changepoint_effect(changepoint_effects.History()):
      self.assertIsNone(self.analyzer._changepoint_time_indices(self.times))
      self.assertIsNone(self.analyzer._changepoint_time_indices(None))

  def test_model_time_periods_need_no_indices_without_an_effect(self):
    self.assertIsNone(self.analyzer._changepoint_time_indices(None))

  @parameterized.named_parameters(
      # The media channel isn't in the mapping, so it uses its latest interval.
      ("rf_channel", False, _N_TIMES - 1),
      ("both_channels", True, 2),
  )
  def test_mapping_gives_each_channel_its_own_interval(
      self, with_media_channel: bool, media_time_index: int
  ):
    effect = {self.rf_channel: changepoint_effects.Interval(date=self.times[4])}
    if with_media_channel:
      effect[self.media_channel] = changepoint_effects.Interval(
          date=self.times[2]
      )
    with self.analyzer._use_changepoint_effect(effect):
      incremental_outcome = self._incremental_outcome_by_time()
    backend_test_utils.assert_allclose(
        incremental_outcome,
        self._expected_incremental_outcome(
            np.full(self._N_TIMES, media_time_index),
            rf_time_indices=np.full(self._N_TIMES, 4),
        ),
        rtol=1e-4,
        atol=1e-6,
    )

  def test_mapping_to_the_latest_intervals_matches_latest(self):
    # Time periods 6 and 8 are in the last interval of each channel.
    effect = {
        self.media_channel: changepoint_effects.Interval(date=self.times[6]),
        self.rf_channel: changepoint_effects.Interval(date=self.times[8]),
    }
    with self.analyzer._use_changepoint_effect(effect):
      mapping_outcome = self._incremental_outcome_by_time()
    with self.analyzer._use_changepoint_effect(changepoint_effects.Latest()):
      latest_outcome = self._incremental_outcome_by_time()
    backend_test_utils.assert_allclose(
        mapping_outcome, latest_outcome, rtol=1e-6
    )

  def test_mapping_gives_time_indices_by_channel(self):
    effect = {
        self.media_channel: changepoint_effects.Interval(date=self.times[2]),
        self.rf_channel: changepoint_effects.Interval(date=self.times[4]),
    }
    # Media channel 1 has no changepoints, so it uses the last time period.
    with self.analyzer._use_changepoint_effect(effect):
      time_indices = self.analyzer._changepoint_time_indices(
          ["2100-01-04", "2100-01-11"]
      )
    assert isinstance(time_indices, dict)
    self.assertCountEqual(time_indices, [constants.BETA_GM, constants.BETA_GRF])
    np.testing.assert_array_equal(
        time_indices[constants.BETA_GM], [[2, self._N_TIMES - 1]] * 2
    )
    np.testing.assert_array_equal(time_indices[constants.BETA_GRF], [[4]] * 2)

  def test_mapping_with_channels_without_changepoints_raises(self):
    assert self.data.media_channel is not None
    other_channel = str(self.data.media_channel.values[1])
    effect = {other_channel: changepoint_effects.Interval(date=self.times[2])}
    with self.analyzer._use_changepoint_effect(effect):
      with self.assertRaisesWithLiteralMatch(
          ValueError,
          "The `changepoint_effect` mapping has channels without changepoints:"
          f" [{other_channel!r}]. Its keys must be channels with changepoints:"
          f" [{self.media_channel!r}, {self.rf_channel!r}].",
      ):
        self.analyzer._changepoint_time_indices(None)

  def test_changepoint_channels_without_media_changepoints(self):
    model_context = context.ModelContext(
        input_data=self.data,
        model_spec=spec.ModelSpec(
            changepoints={self.rf_channel: [self.times[3]]}
        ),
    )
    self.assertEqual(
        analyzer.Analyzer(
            model_context=model_context, inference_data=az.InferenceData()
        )._changepoint_channels,
        [self.rf_channel],
    )

  def test_changepoint_effects_is_exported_on_analysis(self):
    self.assertIs(meridian_analysis.changepoint_effects, changepoint_effects)

  def test_expected_outcome_uses_each_time_periods_coefficient(self):
    prior = self._prior()
    controls_scaled = self.mmm.model_context.controls_scaled
    assert controls_scaled is not None
    baseline = (
        np.asarray(prior.tau_g)[..., np.newaxis]
        + np.asarray(prior.mu_t)[..., np.newaxis, :]
        + np.einsum(
            "gtc,...gc->...gt",
            np.asarray(controls_scaled),
            np.asarray(prior.gamma_gc),
        )
    )
    incremental_outcome = self.analyzer.incremental_outcome(
        use_posterior=False,
        aggregate_geos=False,
        aggregate_times=False,
        inverse_transform_outcome=False,
        use_kpi=True,
    )
    expected_outcome = self.analyzer.expected_outcome(
        use_posterior=False,
        aggregate_geos=False,
        aggregate_times=False,
        inverse_transform_outcome=False,
        use_kpi=True,
    )
    backend_test_utils.assert_allclose(
        expected_outcome,
        baseline + np.sum(np.asarray(incremental_outcome), axis=-1),
        rtol=1e-4,
        atol=1e-5,
    )

  def test_roi_by_changepoint_interval_matches_roi(self):
    result = self.analyzer._roi_by_changepoint_interval(use_posterior=False)
    self.assertEqual(
        list(result.channel.values), [self.media_channel, self.rf_channel]
    )
    # The RF channel comes after the 2 media channels.
    for channel, column, starts in (
        (self.media_channel, 0, self._MEDIA_STARTS),
        (self.rf_channel, 2, self._RF_STARTS),
    ):
      bounds = [*starts, self._N_TIMES]
      for interval in range(len(starts)):
        with self.subTest(channel=channel, interval=interval):
          selected_times = self.times[bounds[interval] : bounds[interval + 1]]
          roi = self.analyzer.roi(
              use_posterior=False, selected_times=selected_times
          )
          selection = dict(channel=channel, changepoint_interval=interval)
          backend_test_utils.assert_allclose(
              result.roi.sel(selection).values,
              analyzer.get_central_tendency_and_ci(
                  np.asarray(roi)[..., column]
              ),
              rtol=1e-5,
          )
          self.assertEqual(
              result.start_date.sel(selection).item(), selected_times[0]
          )
          self.assertEqual(
              result.end_date.sel(selection).item(), selected_times[-1]
          )
    # The media channel has fewer intervals than the RF channel.
    selection = dict(channel=self.media_channel, changepoint_interval=2)
    self.assertTrue(np.all(np.isnan(result.roi.sel(selection).values)))
    self.assertEqual(result.start_date.sel(selection).item(), "")
    self.assertEqual(result.end_date.sel(selection).item(), "")

  @classmethod
  def _analyzer_with_empty_first_intervals(cls) -> analyzer.Analyzer:
    """Returns an analyzer whose model has empty first intervals.

    Media channel 0 has no spend in its first interval, and RF channel 0 has no
    reach until the end of its first interval, but has spend. The model is
    built once and shared by the tests.
    """
    if cls._empty_first_intervals_analyzer is None:
      data = cls.data.copy(deep=True)
      assert data.media_spend is not None and data.reach is not None
      # No spend in the first interval of media channel 0, in the model's time
      # periods.
      data.media_spend.values[
          :, -cls._N_TIMES : cls._MEDIA_STARTS[1] - cls._N_TIMES, 0
      ] = 0.0
      # No reach for RF channel 0 until the end of its first interval,
      # including the time periods before the model's time periods.
      data.reach.values[:, : cls._RF_STARTS[1] - cls._N_TIMES, 0] = 0.0
      mmm = cls._sampled_model(data)
      cls._empty_first_intervals_analyzer = analyzer.Analyzer(
          model_context=mmm.model_context, inference_data=mmm.inference_data
      )
    return cls._empty_first_intervals_analyzer

  def test_roi_of_interval_without_spend_matches_roi(self):
    empty_analyzer = self._analyzer_with_empty_first_intervals()
    result = empty_analyzer._roi_by_changepoint_interval(use_posterior=False)
    media_roi = result.roi.sel(channel=self.media_channel).values
    # The interval has media but no spend, so every draw is inf, as in `roi`.
    # The credible interval of inf draws is NaN.
    roi = empty_analyzer.roi(
        use_posterior=False,
        selected_times=self.times[: self._MEDIA_STARTS[1]],
    )
    np.testing.assert_array_equal(media_roi[0], [np.inf, np.nan, np.nan])
    np.testing.assert_array_equal(
        media_roi[0],
        analyzer.get_central_tendency_and_ci(np.asarray(roi)[..., 0]),
    )
    self.assertTrue(np.all(np.isfinite(media_roi[1])))
    # The padded interval is NaN.
    self.assertTrue(np.all(np.isnan(media_roi[2])))

  def test_roi_by_changepoint_interval_with_changepoints_only_on_rf(self):
    mmm = self._sampled_model(self.data, media_changepoints=False)
    rf_analyzer = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )
    result = rf_analyzer._roi_by_changepoint_interval(use_posterior=False)
    self.assertEqual(list(result.channel.values), [self.rf_channel])
    bounds = [*self._RF_STARTS, self._N_TIMES]
    for interval in range(len(self._RF_STARTS)):
      with self.subTest(interval=interval):
        roi = rf_analyzer.roi(
            use_posterior=False,
            selected_times=self.times[bounds[interval] : bounds[interval + 1]],
        )
        # The RF channel comes after the 2 media channels.
        backend_test_utils.assert_allclose(
            result.roi.sel(changepoint_interval=interval).values[0],
            analyzer.get_central_tendency_and_ci(np.asarray(roi)[..., 2]),
            rtol=1e-5,
        )

  def test_roi_by_changepoint_interval_skips_non_paid_channels(self):
    with mock.patch.object(
        self.analyzer,
        "incremental_outcome",
        wraps=self.analyzer.incremental_outcome,
    ) as incremental_outcome:
      self.analyzer._roi_by_changepoint_interval(use_posterior=False)
    # The organic media channel's incremental outcome isn't needed.
    incremental_outcome.assert_called_once()
    self.assertFalse(
        incremental_outcome.call_args.kwargs["include_non_paid_channels"]
    )

  def test_roi_by_changepoint_interval_without_changepoints_raises(self):
    model_context = context.ModelContext(
        input_data=self.data, model_spec=spec.ModelSpec()
    )
    with self.assertRaisesRegex(
        ValueError, re.escape("No channel has changepoints.")
    ):
      analyzer.Analyzer(
          model_context=model_context, inference_data=az.InferenceData()
      )._roi_by_changepoint_interval(use_posterior=False)

  def _median_and_ci(self, cpik: backend.Tensor, column: int) -> np.ndarray:
    """The median and credible interval of one column of `cpik`."""
    return analyzer.get_central_tendency_and_ci(
        np.asarray(cpik)[..., column], include_median=True
    )[1:]

  def test_cpik_by_changepoint_interval_matches_cpik(self):
    result = self.analyzer._cpik_by_changepoint_interval(use_posterior=False)
    self.assertEqual(
        list(result.channel.values), [self.media_channel, self.rf_channel]
    )
    self.assertEqual(
        list(result.metric.values),
        [constants.MEDIAN, constants.CI_LO, constants.CI_HI],
    )
    # The RF channel comes after the 2 media channels.
    for channel, column, starts in (
        (self.media_channel, 0, self._MEDIA_STARTS),
        (self.rf_channel, 2, self._RF_STARTS),
    ):
      bounds = [*starts, self._N_TIMES]
      for interval in range(len(starts)):
        with self.subTest(channel=channel, interval=interval):
          selected_times = self.times[bounds[interval] : bounds[interval + 1]]
          cpik = self.analyzer.cpik(
              use_posterior=False, selected_times=selected_times
          )
          selection = dict(channel=channel, changepoint_interval=interval)
          backend_test_utils.assert_allclose(
              result.cpik.sel(selection).values,
              self._median_and_ci(cpik, column),
              rtol=1e-5,
          )
          self.assertEqual(
              result.start_date.sel(selection).item(), selected_times[0]
          )
          self.assertEqual(
              result.end_date.sel(selection).item(), selected_times[-1]
          )
    # The media channel has fewer intervals than the RF channel.
    selection = dict(channel=self.media_channel, changepoint_interval=2)
    self.assertTrue(np.all(np.isnan(result.cpik.sel(selection).values)))
    self.assertEqual(result.start_date.sel(selection).item(), "")
    self.assertEqual(result.end_date.sel(selection).item(), "")

  def test_cpik_of_empty_intervals(self):
    empty_analyzer = self._analyzer_with_empty_first_intervals()
    result = empty_analyzer._cpik_by_changepoint_interval(use_posterior=False)
    # The interval has media but no spend, so its CPIK is zero, as in `cpik`.
    cpik = empty_analyzer.cpik(
        use_posterior=False,
        selected_times=self.times[: self._MEDIA_STARTS[1]],
    )
    media_cpik = result.cpik.sel(channel=self.media_channel).values
    np.testing.assert_array_equal(media_cpik[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(media_cpik[0], self._median_and_ci(cpik, 0))
    self.assertTrue(np.all(np.isfinite(media_cpik[1])))
    # The padded interval is NaN.
    self.assertTrue(np.all(np.isnan(media_cpik[2])))
    # An interval with spend but no incremental KPI has infinite CPIK in every
    # draw, as in `cpik`. The credible interval of infinite draws is NaN.
    cpik = empty_analyzer.cpik(
        use_posterior=False,
        selected_times=self.times[: self._RF_STARTS[1]],
    )
    rf_cpik = result.cpik.sel(channel=self.rf_channel).values
    np.testing.assert_array_equal(rf_cpik[0], [np.inf, np.nan, np.nan])
    backend_test_utils.assert_allclose(rf_cpik[0], self._median_and_ci(cpik, 2))
    self.assertTrue(np.all(np.isfinite(rf_cpik[1:])))

  def test_cpik_by_changepoint_interval_without_changepoints_raises(self):
    model_context = context.ModelContext(
        input_data=self.data, model_spec=spec.ModelSpec()
    )
    with self.assertRaisesRegex(
        ValueError, re.escape("No channel has changepoints.")
    ):
      analyzer.Analyzer(
          model_context=model_context, inference_data=az.InferenceData()
      )._cpik_by_changepoint_interval(use_posterior=False)

  def _paid_data_tensors(self, n_times: int | None = None) -> Any:
    """The scaled paid media data, of the last `n_times` media time periods."""
    model_context = self.mmm.model_context
    media_scaled = model_context.media_tensors.media_scaled
    reach_scaled = model_context.rf_tensors.reach_scaled
    frequency = model_context.rf_tensors.frequency
    assert media_scaled is not None and reach_scaled is not None
    assert frequency is not None
    times = slice(-n_times if n_times else None, None)
    return tensors.DataTensors(
        media=media_scaled[..., times, :],
        reach=reach_scaled[..., times, :],
        frequency=frequency[..., times, :],
    )

  def _paid_dist_tensors(self) -> Any:
    """The prior draws of the paid channels, from the public method."""
    (dist_tensors,) = self.analyzer.yield_batched_distribution_tensors(
        self.analyzer._get_causal_param_names(include_non_paid_channels=False),
        use_posterior=False,
    )
    return dist_tensors

  def test_coefficients_without_time_periods_raise(self):
    dist_tensors = self._paid_dist_tensors()
    # The coefficients of the first time period only.
    dist_tensors = dataclasses.replace(
        dist_tensors,
        beta_gm=dist_tensors.beta_gm[..., 0, :],  # pyrefly: ignore[unsupported-operation]
    )
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The coefficients of channels with changepoints must have a value for"
        " each time period, as from `yield_batched_distribution_tensors`.",
    ):
      self.analyzer.get_incremental_kpi(self._paid_data_tensors(), dist_tensors)

  def test_coefficients_of_other_time_periods_raise(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The coefficients of channels with changepoints have 10 time periods,"
        " but the data has 8.",
    ):
      self.analyzer.get_incremental_kpi(
          self._paid_data_tensors(n_times=8), self._paid_dist_tensors()
      )

  def test_new_data_matches_time_periods_by_date(self):
    n_times = 8
    media_tensors = self.mmm.media_tensors
    rf_tensors = self.mmm.rf_tensors
    assert media_tensors.media is not None and rf_tensors.reach is not None
    assert rf_tensors.frequency is not None
    assert self.mmm.revenue_per_kpi is not None
    organic_media = self.mmm.organic_media_tensors.organic_media
    assert organic_media is not None
    incremental_outcome = self.analyzer.incremental_outcome(
        use_posterior=False,
        new_data=tensors.DataTensors(
            media=media_tensors.media[..., -n_times:, :],
            reach=rf_tensors.reach[..., -n_times:, :],
            frequency=rf_tensors.frequency[..., -n_times:, :],
            organic_media=organic_media[..., -n_times:, :],
            revenue_per_kpi=self.mmm.revenue_per_kpi[..., -n_times:],
            time=self.times[-n_times:],
        ),
        aggregate_geos=False,
        aggregate_times=False,
        inverse_transform_outcome=False,
        use_kpi=True,
        include_non_paid_channels=False,
    )
    # The coefficients of the model's last time periods, which have the dates
    # of `new_data`.
    dist_tensors = self._paid_dist_tensors()
    dist_tensors = dataclasses.replace(
        dist_tensors,
        beta_gm=dist_tensors.beta_gm[..., -n_times:, :],  # pyrefly: ignore[unsupported-operation]
        beta_grf=dist_tensors.beta_grf[..., -n_times:, :],  # pyrefly: ignore[unsupported-operation]
    )
    expected = self.analyzer.get_incremental_kpi(
        self._paid_data_tensors(n_times=n_times), dist_tensors
    )
    backend_test_utils.assert_allclose(
        incremental_outcome, expected, rtol=1e-5, atol=1e-6
    )

  def test_new_data_with_other_time_periods_raises(self):
    for n_weeks_later, other_times in (
        (1, "{9}"),
        (6, "{4}, {5}, {6}, {7}, {8} and 1 more"),
    ):
      # The model's time periods, some weeks later.
      times = [
          str(t)
          for t in (
              np.array(self.times, dtype="datetime64[D]") + 7 * n_weeks_later
          )
      ]
      new_data = tensors.DataTensors(
          media=self.mmm.media_tensors.media, time=times
      )
      for method in (
          self.analyzer.incremental_outcome,
          self.analyzer.expected_outcome,
      ):
        with self.subTest(n_weeks_later=n_weeks_later, method=method.__name__):
          with self.assertRaisesWithLiteralMatch(
              ValueError,
              "Channels with changepoints have a separate effect in each time"
              f" period of the training data ({self.times[0]} to"
              f" {self.times[-1]}), so `new_data` can only have those time"
              " periods. These time periods of `new_data` aren't in the"
              f" training data: {other_times.format(*times)}.",
          ):
            method(use_posterior=False, new_data=new_data)


class _AnalyzerWithUnrelatedOverride(analyzer.Analyzer):
  """Doubles the expected outcome, which incremental outcome doesn't use."""

  def expected_outcome(self, *args, **kwargs) -> backend.Tensor:
    return 2 * super().expected_outcome(*args, **kwargs)


class OverridesIncrementalOutcomeTest(parameterized.TestCase):

  def test_incremental_outcome_members_are_defined_by_analyzer(self):
    # `overrides_incremental_outcome` matches members by name, so it would
    # silently miss overrides of a member that is renamed in `Analyzer`.
    self.assertContainsSubset(
        analyzer._INCREMENTAL_OUTCOME_MEMBERS, vars(analyzer.Analyzer)
    )

  @parameterized.named_parameters(
      dict(testcase_name=member, member=member)
      for member in (
          "incremental_outcome",
          "_incremental_outcome_impl",
          "get_incremental_kpi",
          "_get_transformed_media_and_beta",
          "_model_equations",
          "inverse_outcome",
          "filter_and_aggregate_by_indices",
      )
  )
  def test_overrides_incremental_outcome_true(self, member: str):
    analyzer_class = type(
        "AnalyzerSubclass", (analyzer.Analyzer,), {member: lambda self: None}
    )
    self.assertTrue(analyzer.overrides_incremental_outcome(analyzer_class))

  def test_overrides_incremental_outcome_true_for_inherited_override(self):
    analyzer_class = type(
        "AnalyzerSubclass",
        (analyzer.Analyzer,),
        {"incremental_outcome": lambda self: None},
    )
    analyzer_subclass = type("AnalyzerSubSubclass", (analyzer_class,), {})
    self.assertTrue(analyzer.overrides_incremental_outcome(analyzer_subclass))

  @parameterized.named_parameters(
      dict(testcase_name="analyzer", analyzer_class=analyzer.Analyzer),
      dict(
          testcase_name="unrelated_override",
          analyzer_class=_AnalyzerWithUnrelatedOverride,
      ),
  )
  def test_overrides_incremental_outcome_false(
      self, analyzer_class: type[analyzer.Analyzer]
  ):
    self.assertFalse(analyzer.overrides_incremental_outcome(analyzer_class))

  def test_overrides_incremental_outcome_false_for_autospec_mock(self):
    mock_analyzer = mock.create_autospec(analyzer.Analyzer, instance=True)
    self.assertFalse(
        analyzer.overrides_incremental_outcome(type(mock_analyzer))
    )


def helper_sample_joint_dist_unpinned_as_posterior(self, n_draws, seed=None):
  """A helper function to sample joint distribution unpinned as posterior.

  Calling the `sample` method on the `tfp.JointDistributionCoroutineAutobatched`
  object is much faster than running MCMC posterior sampling. The `sample`
  method draws from the prior, but we use these draws to verify that the
  calculation of the coefficient means (`beta_m`, `beta_rf`, `beta_om`,
  `beta_orf`, `gamma_n`) is correct when non-coefficient prior types are used.
  `Analyzer.incremental_outcome` uses the coefficient values (`beta_gm`,
  `beta_grf`, `beta_gom`, `beta_gorf`, gamma_gn), so if the results derived from
  this method match the sampled parameters (`roi_m`, `mroi_m`, `contribution_m`,
  etc.) for every draw, then this confirms that the corresponding coefficient
  mean calculation is implemented correctly.

  Args:
    self: The Meridian object to sample from.
    n_draws: The number of draws to sample.
    seed: Optional seed for sampling.
  """
  posterior_sampler = self.posterior_sampler_callable
  prior_draws = (
      posterior_sampler._get_joint_dist_unpinned()
      .sample([1, n_draws], seed=seed)
      ._asdict()
  )
  prior_draws = {
      k: v
      for k, v in prior_draws.items()
      if k not in constants.UNSAVED_PARAMETERS
  }
  # Create Arviz InferenceData for posterior draws.
  posterior_coords = self.create_inference_data_coords(1, n_draws)
  posterior_dims = self.create_inference_data_dims()
  infdata_posterior = az.convert_to_inference_data(
      prior_draws, coords=posterior_coords, dims=posterior_dims
  )

  self.inference_data.extend(infdata_posterior, join="right")


def check_treatment_parameters(mmm, use_posterior, rtol=1e-3, atol=1e-3):
  infdata = (
      mmm.inference_data.posterior
      if use_posterior
      else mmm.inference_data.prior
  )
  # Calculate total_outcome from input_data instead of using mmm.total_outcome.
  assert mmm.input_data.revenue_per_kpi is not None
  total_outcome = np.sum(
      mmm.input_data.kpi.values * mmm.input_data.revenue_per_kpi.values
  )
  mmm_analyzer = analyzer.Analyzer(
      model_context=mmm.model_context, inference_data=mmm.inference_data
  )
  n_m, n_rf, n_om, n_orf = (
      mmm.n_media_channels,
      mmm.n_rf_channels,
      mmm.n_organic_media_channels,
      mmm.n_organic_rf_channels,
  )
  incremental_outcome = mmm_analyzer.incremental_outcome(
      include_non_paid_channels=True, use_posterior=use_posterior
  )
  ii_m = incremental_outcome[:, :, :n_m]
  ii_rf = incremental_outcome[:, :, n_m : (n_m + n_rf)]
  ii_om = incremental_outcome[:, :, (n_m + n_rf) : (n_m + n_rf + n_om)]
  ii_orf = incremental_outcome[
      :, :, (n_m + n_rf + n_om) : (n_m + n_rf + n_om + n_orf)
  ]
  ii_n = incremental_outcome[:, :, (n_m + n_rf + n_om + n_orf) :]
  calculated_om = ii_om / total_outcome
  calculated_orf = ii_orf / total_outcome
  calculated_n = ii_n / total_outcome
  param_om = infdata.contribution_om
  param_orf = infdata.contribution_orf
  param_n = infdata.contribution_n

  media_prior_type = mmm.model_spec.media_prior_type
  assert media_prior_type in [
      constants.TREATMENT_PRIOR_TYPE_ROI,
      constants.TREATMENT_PRIOR_TYPE_MROI,
      constants.TREATMENT_PRIOR_TYPE_CONTRIBUTION,
  ]
  if media_prior_type == "roi":
    param_m = infdata.roi_m
    if mmm.model_spec.roi_calibration_period is None:
      roi = mmm_analyzer.roi(use_posterior=use_posterior)
      calculated_m = roi[:, :, :n_m]
    else:
      calculated_m = np.zeros_like(param_m)
      for i in range(n_m):
        times = mmm.model_spec.roi_calibration_period[:, i]
        media_selected_times = mmm.input_data.media_time.values[times].tolist()
        ii = mmm_analyzer.incremental_outcome(
            media_selected_times=media_selected_times,
            use_posterior=use_posterior,
        )
        spend = np.einsum(
            "gtm,t->m",
            mmm.input_data.media_spend,
            times[-mmm.n_times :],
        )
        calculated_m[:, :, i] = ii[:, :, i] / spend[i]
      calculated_m = backend.to_tensor(calculated_m)
  elif media_prior_type == "mroi":
    mroi = mmm_analyzer.marginal_roi(use_posterior=use_posterior)
    calculated_m = mroi[:, :, :n_m]
    param_m = infdata.mroi_m
  else:  # media_prior_type == "contribution"
    calculated_m = ii_m / total_outcome
    param_m = infdata.contribution_m

  rf_prior_type = mmm.model_spec.rf_prior_type
  assert rf_prior_type in [
      constants.TREATMENT_PRIOR_TYPE_ROI,
      constants.TREATMENT_PRIOR_TYPE_MROI,
      constants.TREATMENT_PRIOR_TYPE_CONTRIBUTION,
  ]
  if rf_prior_type == "roi":
    param_rf = infdata.roi_rf
    if mmm.model_spec.rf_roi_calibration_period is None:
      roi = mmm_analyzer.roi(use_posterior=use_posterior)
      calculated_rf = roi[:, :, n_m:]
    else:
      calculated_rf = np.zeros_like(param_rf)
      for i in range(n_rf):
        times = mmm.model_spec.rf_roi_calibration_period[:, i]
        media_selected_times = mmm.input_data.media_time.values[times].tolist()
        ii = mmm_analyzer.incremental_outcome(
            media_selected_times=media_selected_times,
            use_posterior=use_posterior,
        )
        spend = np.einsum(
            "gtm,t->m",
            mmm.input_data.rf_spend,
            times[-mmm.n_times :],
        )
        calculated_rf[:, :, i] = ii[:, :, n_m + i] / spend[i]
      calculated_rf = backend.to_tensor(calculated_rf)
  elif rf_prior_type == "mroi":
    mroi = mmm_analyzer.marginal_roi(use_posterior=use_posterior)
    calculated_rf = mroi[:, :, n_m : (n_m + n_rf)]
    param_rf = infdata.mroi_rf
  else:  # rf_prior_type == "contribution"
    calculated_rf = ii_rf / total_outcome
    param_rf = infdata.contribution_rf
  backend_test_utils.assert_allclose(
      calculated_m, param_m, rtol=rtol, atol=atol
  )
  backend_test_utils.assert_allclose(
      calculated_rf, param_rf, rtol=rtol, atol=atol
  )
  backend_test_utils.assert_allclose(
      calculated_om, param_om, rtol=rtol, atol=atol
  )
  backend_test_utils.assert_allclose(
      calculated_orf, param_orf, rtol=rtol, atol=atol
  )
  backend_test_utils.assert_allclose(
      calculated_n, param_n, rtol=rtol, atol=atol
  )


class AnalyzerDataShapeTest(backend_test_utils.MeridianTestCase):
  """Tests for Analyzer behavior with specific data shapes, independent of global setups."""

  def test_hill_curves_scaling_and_alignment_with_disparate_magnitudes(
      self,
  ):
    n_geos = 3
    n_times = 10
    n_media_times = 12
    n_draws = 5

    channel_names = ["Z-Search", "A-Social"]

    base_dataset = data_test_utils.random_dataset(
        n_geos=n_geos,
        n_times=n_times,
        n_media_times=n_media_times,
        n_controls=1,
        n_media_channels=2,
        explicit_media_channel_names=channel_names,
        constant_population_value=1.0,  # Key condition: Population=1
        revenue_per_kpi_value=1.0,
        seed=123,
    )

    rng = np.random.default_rng(seed=0)

    # Channel 1 ("Z-Search"): low impression values (e.g., 80k - 120k)
    search_impressions = (
        80_000 + rng.random(size=(n_geos, n_media_times)) * 40_000
    )

    # Channel 2 ("A-Social"): high impression values (e.g., 7M - 8M)
    social_impressions = (
        7_000_000 + rng.random(size=(n_geos, n_media_times)) * 1_000_000
    )

    actual_max_low = search_impressions.max()
    actual_max_high = social_impressions.max()

    media_values = np.stack([search_impressions, social_impressions], axis=-1)

    media_da = xr.DataArray(
        media_values,
        dims=["geo", "media_time", "media_channel"],
        coords={
            "geo": base_dataset.geo.values,
            "media_time": base_dataset.media_time.values,
            "media_channel": channel_names,
        },
        name="media",
    )

    search_spend = 80 + rng.random(size=(n_geos, n_times)) * 40
    social_spend = 7000 + rng.random(size=(n_geos, n_times)) * 1000
    spend_values = np.stack([search_spend, social_spend], axis=-1)

    media_spend_da = xr.DataArray(
        spend_values,
        dims=["geo", "time", "media_channel"],
        coords={
            "geo": base_dataset.geo.values,
            "time": base_dataset.time.values,
            "media_channel": channel_names,
        },
        name="media_spend",
    )
    base_input_data = data_test_utils.sample_input_data_from_dataset(
        base_dataset, kpi_type=constants.NON_REVENUE
    )
    input_data_obj = dataclasses.replace(
        base_input_data,
        media=media_da,
        media_spend=media_spend_da,
    )

    model_spec = spec.ModelSpec(max_lag=4)
    mmm = model.Meridian(input_data=input_data_obj, model_spec=model_spec)

    model.Meridian.sample_joint_dist_unpinned_as_posterior = (
        helper_sample_joint_dist_unpinned_as_posterior
    )
    mmm.sample_prior(n_draws, seed=self.get_next_rng_seed_or_key())
    mmm.sample_joint_dist_unpinned_as_posterior(  # pyrefly: ignore[missing-attribute]
        n_draws, seed=self.get_next_rng_seed_or_key()
    )

    mmm_analyzer = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )
    hill_df = mmm_analyzer.hill_curves()

    max_units_low = hill_df[
        (hill_df[constants.CHANNEL] == "Z-Search")
        & (hill_df[constants.MEAN].notna())
    ][constants.MEDIA_UNITS].max()

    max_units_high = hill_df[
        (hill_df[constants.CHANNEL] == "A-Social")
        & (hill_df[constants.MEAN].notna())
    ][constants.MEDIA_UNITS].max()

    np.testing.assert_allclose(
        max_units_low,
        actual_max_low,
        rtol=1e-5,
        err_msg=(
            "X-axis range for low-scale channel does not match input data max."
        ),
    )
    np.testing.assert_allclose(
        max_units_high,
        actual_max_high,
        rtol=1e-5,
        err_msg=(
            "X-axis range for high-scale channel does not match input data max."
        ),
    )

  def test_hill_curves_channel_alignment_correct_with_non_alphabetical_order(
      self,
  ):
    n_geos = 2
    n_times = 10
    n_media_times = 12
    n_draws = 50

    # Input Order (Tensor Order): ['Channel_B', 'Channel_A']
    channel_names = ["Channel_B", "Channel_A"]

    # Scales corresponding to Input Order:
    # Channel_B (Index 0): Mean 100 (Low)
    # Channel_A (Index 1): Mean 10000 (High)
    scale_b = (100, 10)
    scale_a = (10000, 1000)
    media_scales = [scale_b, scale_a]

    dataset = data_test_utils.random_dataset(
        n_geos=n_geos,
        n_times=n_times,
        n_media_times=n_media_times,
        n_controls=1,
        n_media_channels=2,
        explicit_media_channel_names=channel_names,
        constant_population_value=1.0,  # Key condition: Population=1
        media_value_scales=media_scales,  # pyrefly: ignore[bad-argument-type]
        revenue_per_kpi_value=1.0,
        seed=1,
    )
    input_data_obj = data_test_utils.sample_input_data_from_dataset(
        dataset, kpi_type=constants.NON_REVENUE
    )

    assert input_data_obj.media is not None, "media should not be None"
    actual_max_a = (
        input_data_obj.media.sel(media_channel="Channel_A").max().item()
    )
    actual_max_b = (
        input_data_obj.media.sel(media_channel="Channel_B").max().item()
    )

    model_spec = spec.ModelSpec(max_lag=2)
    mmm = model.Meridian(input_data=input_data_obj, model_spec=model_spec)

    model.Meridian.sample_joint_dist_unpinned_as_posterior = (
        helper_sample_joint_dist_unpinned_as_posterior
    )
    mmm.sample_prior(n_draws, seed=self.get_next_rng_seed_or_key())
    mmm.sample_joint_dist_unpinned_as_posterior(  # pyrefly: ignore[missing-attribute]
        n_draws, seed=self.get_next_rng_seed_or_key()
    )

    mmm_analyzer = analyzer.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data
    )
    hill_df = mmm_analyzer.hill_curves()

    output_channels = (
        hill_df[hill_df[constants.MEAN].notna()][constants.CHANNEL]
        .unique()
        .tolist()
    )

    max_units_a = hill_df[
        (hill_df[constants.CHANNEL] == "Channel_A")
        & (hill_df[constants.MEAN].notna())
    ][constants.MEDIA_UNITS].max()

    max_units_b = hill_df[
        (hill_df[constants.CHANNEL] == "Channel_B")
        & (hill_df[constants.MEAN].notna())
    ][constants.MEDIA_UNITS].max()

    self.assertListEqual(
        output_channels,
        channel_names,
        msg=(
            "Channel order in the output DataFrame does not match the input"
            " tensor order."
        ),
    )

    np.testing.assert_allclose(max_units_a, actual_max_a, rtol=1e-5)
    np.testing.assert_allclose(max_units_b, actual_max_b, rtol=1e-5)


class AnalyzerCustomPriorTest(backend_test_utils.MeridianTestCase):

  @parameterized.product(
      n_channels_per_treatment=[1, 2],
      media_prior_type=["roi", "mroi", "contribution"],
      rf_prior_type=["roi", "mroi", "contribution"],
      roi_calibration_times=[None, [5, 6, 7]],
      rf_roi_calibration_times=[None, [5, 6, 7]],
  )
  def test_treatment_parameter_accuracy(
      self,
      n_channels_per_treatment,
      media_prior_type,
      rf_prior_type,
      roi_calibration_times,
      rf_roi_calibration_times,
  ):
    input_data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=3,
        n_times=10,
        n_media_times=15,
        n_controls=1,
        n_media_channels=n_channels_per_treatment,
        n_rf_channels=n_channels_per_treatment,
        n_organic_media_channels=n_channels_per_treatment,
        n_organic_rf_channels=n_channels_per_treatment,
        n_non_media_channels=n_channels_per_treatment,
        seed=1,
        nonzero_shift=1.0,
    )

    # Scale each channel's spend to be between 4-6% of total revenue. (Otherwise
    # spend values can be so small that they cause numerical inaccuracies with
    # ROI priors.)
    total_outcome = np.sum(
        input_data.kpi.values * input_data.revenue_per_kpi.values  # pyrefly: ignore[missing-attribute]
    )

    total_spend_m = np.sum(input_data.media_spend.values, (0, 1))  # pyrefly: ignore[missing-attribute]
    total_spend_rf = np.sum(input_data.rf_spend.values, (0, 1))  # pyrefly: ignore[missing-attribute]
    n_m = len(input_data.media_channel)  # pyrefly: ignore[bad-argument-type]
    n_rf = len(input_data.rf_channel)  # pyrefly: ignore[bad-argument-type]
    media_pcts = np.linspace(0.04, 0.06, n_m)
    input_data.media_spend *= media_pcts * total_outcome / total_spend_m
    rf_pcts = np.linspace(0.04, 0.06, n_rf)
    input_data.rf_spend *= rf_pcts * total_outcome / total_spend_rf

    # Set `roi_calibration_period` and assert error if media_prior_type !=
    # "roi".
    if roi_calibration_times is None:
      roi_calibration_period = None
    else:
      n_media_times = len(input_data.media_time)
      n_media_channels = len(input_data.media_channel)  # pyrefly: ignore[bad-argument-type]
      roi_calibration_period = np.full([n_media_times, n_media_channels], False)
      for time in roi_calibration_times:
        roi_calibration_period[time, :] = True
      if media_prior_type != "roi":
        with self.assertRaisesRegex(ValueError, "The `roi_calibration_period`"):
          spec.ModelSpec(
              media_prior_type=media_prior_type,
              roi_calibration_period=roi_calibration_period,
          )
        return
    # Set `rf_roi_calibration_period` and assert error if rf_prior_type !=
    # "roi".
    if rf_roi_calibration_times is None:
      rf_roi_calibration_period = None
    else:
      n_media_times = len(input_data.media_time)
      n_rf_channels = len(input_data.rf_channel)  # pyrefly: ignore[bad-argument-type]
      rf_roi_calibration_period = np.full([n_media_times, n_rf_channels], False)
      for time in rf_roi_calibration_times:
        rf_roi_calibration_period[time, :] = True
      if rf_prior_type != "roi":
        with self.assertRaisesRegex(
            ValueError, "The `rf_roi_calibration_period`"
        ):
          spec.ModelSpec(
              rf_prior_type=rf_prior_type,
              rf_roi_calibration_period=rf_roi_calibration_period,
          )
        return

    model_spec = spec.ModelSpec(
        media_prior_type=media_prior_type,
        rf_prior_type=rf_prior_type,
        roi_calibration_period=roi_calibration_period,
        rf_roi_calibration_period=rf_roi_calibration_period,
    )

    model.Meridian.sample_joint_dist_unpinned_as_posterior = (
        helper_sample_joint_dist_unpinned_as_posterior
    )

    mmm = model.Meridian(input_data=input_data, model_spec=model_spec)
    mmm.sample_prior(5, seed=self.get_next_rng_seed_or_key())
    mmm.sample_joint_dist_unpinned_as_posterior(  # pyrefly: ignore[missing-attribute]
        5, seed=self.get_next_rng_seed_or_key()
    )
    check_treatment_parameters(mmm, use_posterior=False)
    check_treatment_parameters(mmm, use_posterior=True)

  @parameterized.product(
      allows_negative_aggregate_baseline=[True, False],
      non_media_baseline_value=["min", "max"],
  )
  def test_contribution_n_accuracy_population_scaled_non_media(
      self,
      allows_negative_aggregate_baseline,
      non_media_baseline_value,
  ):
    """Checks `contribution_n` for population-scaled non-media channels.

    The non-media baseline values are already population-scaled, so the prior
    and posterior samplers must not divide them by population again when they
    derive `gamma_n` from `contribution_n`. The populations in the test data are
    far from one and the baseline values are nonzero, so dividing by population
    twice would make `contribution_n` disagree with `Analyzer`.
    """
    input_data = data_test_utils.sample_input_data_non_revenue_revenue_per_kpi(
        n_geos=3,
        n_times=10,
        n_media_times=15,
        n_controls=1,
        n_media_channels=1,
        n_rf_channels=1,
        n_organic_media_channels=1,
        n_organic_rf_channels=1,
        n_non_media_channels=2,
        seed=1,
        nonzero_shift=1.0,
    )

    non_media_treatments = input_data.non_media_treatments
    assert non_media_treatments is not None
    non_media_channels = [
        str(channel)
        for channel in non_media_treatments[constants.NON_MEDIA_CHANNEL].values
    ]
    # Contribution priors for the paid channels keep their checks independent
    # of spend.
    model_spec = spec.ModelSpec(
        media_prior_type=constants.TREATMENT_PRIOR_TYPE_CONTRIBUTION,
        rf_prior_type=constants.TREATMENT_PRIOR_TYPE_CONTRIBUTION,
        allows_negative_aggregate_baseline=allows_negative_aggregate_baseline,
        population_scaled_non_media_channels=non_media_channels,
        non_media_baseline_values={
            channel: non_media_baseline_value for channel in non_media_channels
        },
    )

    model.Meridian.sample_joint_dist_unpinned_as_posterior = (
        helper_sample_joint_dist_unpinned_as_posterior
    )

    mmm = model.Meridian(input_data=input_data, model_spec=model_spec)
    mmm.sample_prior(5, seed=self.get_next_rng_seed_or_key())
    mmm.sample_joint_dist_unpinned_as_posterior(  # pyrefly: ignore[missing-attribute]
        5, seed=self.get_next_rng_seed_or_key()
    )
    check_treatment_parameters(mmm, use_posterior=False)
    check_treatment_parameters(mmm, use_posterior=True)


if __name__ == "__main__":
  absltest.main()
