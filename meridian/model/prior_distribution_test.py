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

from collections.abc import Callable, Iterable, MutableMapping
import copy
import dataclasses
from typing import Any
import warnings
from absl.testing import absltest
from absl.testing import parameterized
from meridian import backend
from meridian import constants as c
from meridian.backend import test_utils
from meridian.model import prior_distribution
import numpy as np

_N_GEOS = 10
_N_GEOS_NATIONAL = 1
_N_MEDIA_CHANNELS = 6
_N_RF_CHANNELS = 4
_N_ORGANIC_MEDIA_CHANNELS = 4
_N_ORGANIC_RF_CHANNELS = 1
_N_NON_MEDIA_CHANNELS = 2
_N_CONTROLS = 3
_N_KNOTS = 5


_INDEPENDENT_TEST_CASES = dict(
    name=[
        'shifted_uniform',
        'ragged_shifted_uniform',
        'differing',
        'ragged_differing',
    ],
    distributions=[
        (
            lambda: backend.tfd.Uniform(
                backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
            ),
            lambda: backend.tfd.Uniform(
                backend.np_float_dtype(1.0), backend.np_float_dtype(2.0)
            ),
            lambda: backend.tfd.Uniform(
                backend.np_float_dtype(2.0), backend.np_float_dtype(3.0)
            ),
        ),
        (
            lambda: backend.tfd.Uniform(
                np.array([0.0, 1.0], dtype=backend.np_float_dtype),
                np.array([1.0, 2.0], dtype=backend.np_float_dtype),
            ),
            lambda: backend.tfd.Uniform(
                backend.np_float_dtype(2.0), backend.np_float_dtype(3.0)
            ),
        ),
        (
            lambda: backend.tfd.HalfNormal(backend.np_float_dtype(1)),
            lambda: backend.tfd.Gamma(
                backend.np_float_dtype(2), backend.np_float_dtype(2)
            ),
            lambda: backend.tfd.TruncatedNormal(
                backend.np_float_dtype(0),
                backend.np_float_dtype(1),
                backend.np_float_dtype(1),
                backend.np_float_dtype(2),
            ),
        ),
        (
            lambda: backend.tfd.HalfNormal(backend.np_float_dtype(1)),
            lambda: backend.tfd.TruncatedNormal(
                np.array([0, 0], dtype=backend.np_float_dtype),
                np.array([1, 1], dtype=backend.np_float_dtype),
                np.array([1, 2], dtype=backend.np_float_dtype),
                np.array([2, 3], dtype=backend.np_float_dtype),
            ),
        ),
    ],
    expected_distribution_batch_shapes=[[1, 1, 1], [2, 1], [1, 1, 1], [1, 2]],
    expected_quantile_0=[
        (0.0, 1.0, 2.0),
        (0.0, 1.0, 2.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 2.0),
    ],
    expected_quantile_1=[
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0),
        (np.inf, np.inf, 2.0),
        (np.inf, 2.0, 3.0),
    ],
    expected_log_prob=[
        (
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
            (0.0, 0.0, 0.0),
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
        ),
        (
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
            (0.0, 0.0, 0.0),
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
        ),
        (
            (-np.inf, np.nan, -np.inf),
            (-np.inf, -0.306852818, -0.048140287),
            (-0.350791335, -1.208240509, -np.inf),
            (-1.350791335, -2.697414875, -np.inf),
            (-50.225791931, -16.31111908, -np.inf),
        ),
        (
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
            (-0.350791335, -0.048140287, -0.199585199),
            (-1.350791335, -np.inf, -np.inf),
            (-50.225791931, -np.inf, -np.inf),
        ),
    ],
    expected_log_cdf=[
        (
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
            (-np.log(2.0), -np.log(2.0), -np.log(2.0)),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        (
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
            (-np.log(2.0), -np.log(2.0), -np.log(2.0)),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        (
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -1.330893278, -0.391821384),
            (-0.959916353, -0.222079486, 0.0),
            (-0.143425226, -0.0412676, 0.0),
            (0.0, 0.0, 0.0),
        ),
        (
            (-np.inf, -np.inf, -np.inf),
            (-np.inf, -np.inf, -np.inf),
            (-0.959916353, -0.391821623, -0.257591963),
            (-0.143425226, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
    ],
    expected_mean=[
        (0.5, 1.5, 2.5),
        (0.5, 1.5, 2.5),
        (np.sqrt(2 / np.pi), 1.0, 1.383169293),
        (np.sqrt(2 / np.pi), 1.383169293, 2.315821171),
    ],
    expected_variance=[
        (1 / 12, 1 / 12, 1 / 12),
        (1 / 12, 1 / 12, 1 / 12),
        (1 - 2 / np.pi, 1 / 2, 0.072742462),
        (1 - 2 / np.pi, 0.072742462, 0.061521053),
    ],
)


class PriorDistributionTest(test_utils.MeridianTestCase):

  def setUp(self):
    super().setUp()

    self.sample_distributions = {
        c.KNOT_VALUES: backend.tfd.Normal(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(5.0),
            name=c.KNOT_VALUES,
        ),
        c.TAU_G_EXCL_BASELINE: backend.tfd.Normal(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(5.0),
            name=c.TAU_G_EXCL_BASELINE,
        ),
        c.BETA_M: backend.tfd.HalfNormal(
            backend.np_float_dtype(5.0), name=c.BETA_M
        ),
        c.BETA_RF: backend.tfd.HalfNormal(
            backend.np_float_dtype(5.0), name=c.BETA_RF
        ),
        c.BETA_OM: backend.tfd.HalfNormal(
            backend.np_float_dtype(5.0), name=c.BETA_OM
        ),
        c.BETA_ORF: backend.tfd.HalfNormal(
            backend.np_float_dtype(5.0), name=c.BETA_ORF
        ),
        c.ETA_M: backend.tfd.HalfNormal(
            backend.np_float_dtype(1.0), name=c.ETA_M
        ),
        c.ETA_RF: backend.tfd.HalfNormal(
            backend.np_float_dtype(1.0), name=c.ETA_RF
        ),
        c.ETA_OM: backend.tfd.HalfNormal(
            backend.np_float_dtype(1.0), name=c.ETA_OM
        ),
        c.ETA_ORF: backend.tfd.HalfNormal(
            backend.np_float_dtype(1.0), name=c.ETA_ORF
        ),
        c.GAMMA_C: backend.tfd.Normal(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(5.0),
            name=c.GAMMA_C,
        ),
        c.GAMMA_N: backend.tfd.Normal(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(5.0),
            name=c.GAMMA_N,
        ),
        c.XI_C: backend.tfd.HalfNormal(
            backend.np_float_dtype(5.0), name=c.XI_C
        ),
        c.XI_N: backend.tfd.HalfNormal(
            backend.np_float_dtype(5.0), name=c.XI_N
        ),
        c.ALPHA_M: backend.tfd.Uniform(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(1.0),
            name=c.ALPHA_M,
        ),
        c.ALPHA_RF: backend.tfd.Uniform(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(1.0),
            name=c.ALPHA_RF,
        ),
        c.ALPHA_OM: backend.tfd.Uniform(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(1.0),
            name=c.ALPHA_OM,
        ),
        c.ALPHA_ORF: backend.tfd.Uniform(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(1.0),
            name=c.ALPHA_ORF,
        ),
        c.EC_M: backend.tfd.TruncatedNormal(
            backend.np_float_dtype(0.8),
            backend.np_float_dtype(0.8),
            backend.np_float_dtype(0.1),
            backend.np_float_dtype(10.0),
            name=c.EC_M,
        ),
        c.EC_RF: backend.tfd.TransformedDistribution(
            backend.tfd.LogNormal(
                backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
            ),
            backend.bijectors.Shift(backend.np_float_dtype(0.1)),
            name=c.EC_RF,
        ),
        c.EC_OM: backend.tfd.TruncatedNormal(
            backend.np_float_dtype(0.8),
            backend.np_float_dtype(0.8),
            backend.np_float_dtype(0.1),
            backend.np_float_dtype(10.0),
            name=c.EC_OM,
        ),
        c.EC_ORF: backend.tfd.TransformedDistribution(
            backend.tfd.LogNormal(
                backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
            ),
            backend.bijectors.Shift(backend.np_float_dtype(0.1)),
            name=c.EC_ORF,
        ),
        c.SLOPE_M: backend.tfd.Deterministic(
            backend.np_float_dtype(1.0), name=c.SLOPE_M
        ),
        c.SLOPE_RF: backend.tfd.LogNormal(
            backend.np_float_dtype(0.7),
            backend.np_float_dtype(0.4),
            name=c.SLOPE_RF,
        ),
        c.SLOPE_OM: backend.tfd.Deterministic(
            backend.np_float_dtype(1.0), name=c.SLOPE_OM
        ),
        c.SLOPE_ORF: backend.tfd.LogNormal(
            backend.np_float_dtype(0.7),
            backend.np_float_dtype(0.4),
            name=c.SLOPE_ORF,
        ),
        c.SIGMA: backend.tfd.HalfNormal(
            backend.np_float_dtype(5.0), name=c.SIGMA
        ),
        c.ROI_M: backend.tfd.LogNormal(
            backend.np_float_dtype(0.2),
            backend.np_float_dtype(0.9),
            name=c.ROI_M,
        ),
        c.ROI_RF: backend.tfd.LogNormal(
            backend.np_float_dtype(0.2),
            backend.np_float_dtype(0.9),
            name=c.ROI_RF,
        ),
        c.MROI_M: backend.tfd.LogNormal(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(0.5),
            name=c.MROI_M,
        ),
        c.MROI_RF: backend.tfd.LogNormal(
            backend.np_float_dtype(0.0),
            backend.np_float_dtype(0.5),
            name=c.MROI_RF,
        ),
    }
    self.sample_broadcast = prior_distribution.PriorDistribution().broadcast(
        n_geos=_N_GEOS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        n_controls=_N_CONTROLS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        unique_sigma_for_each_geo=True,
        n_knots=_N_KNOTS,
        is_national=False,
        set_total_media_contribution_prior=False,
        kpi=1.0,
        total_spend=np.array([]),
    )

  def assert_distribution_params_are_equal(
      self,
      a: backend.tfd.Distribution | MutableMapping[str, Any],
      b: backend.tfd.Distribution | MutableMapping[str, Any],
  ):
    """Assert that two distributions are equal."""
    a_params = (
        a.parameters.copy()
        if isinstance(a, backend.tfd.Distribution)
        else copy.deepcopy(a)
    )
    b_params = (
        b.parameters.copy()
        if isinstance(b, backend.tfd.Distribution)
        else copy.deepcopy(b)
    )

    if c.DISTRIBUTION in a_params and c.DISTRIBUTION in b_params:
      self.assert_distribution_params_are_equal(
          a_params[c.DISTRIBUTION], b_params[c.DISTRIBUTION]
      )
      del a_params[c.DISTRIBUTION]
      del b_params[c.DISTRIBUTION]

    # Both should NOT have 'distribution' in parameters.
    self.assertNotIn(c.DISTRIBUTION, a_params)
    self.assertNotIn(c.DISTRIBUTION, b_params)
    self.assertEqual(a_params, b_params)

  def test_sample_distribution(self):
    distribution = prior_distribution.PriorDistribution()

    self.assert_distribution_params_are_equal(
        distribution.knot_values,
        self.sample_distributions[c.KNOT_VALUES],
    )
    self.assert_distribution_params_are_equal(
        distribution.tau_g_excl_baseline,
        self.sample_distributions[c.TAU_G_EXCL_BASELINE],
    )
    self.assert_distribution_params_are_equal(
        distribution.alpha_m, self.sample_distributions[c.ALPHA_M]
    )
    self.assert_distribution_params_are_equal(
        distribution.alpha_rf, self.sample_distributions[c.ALPHA_RF]
    )
    self.assert_distribution_params_are_equal(
        distribution.alpha_om, self.sample_distributions[c.ALPHA_OM]
    )
    self.assert_distribution_params_are_equal(
        distribution.alpha_orf, self.sample_distributions[c.ALPHA_ORF]
    )
    self.assert_distribution_params_are_equal(
        distribution.ec_m, self.sample_distributions[c.EC_M]
    )
    self.assert_distribution_params_are_equal(
        distribution.ec_rf, self.sample_distributions[c.EC_RF]
    )
    self.assert_distribution_params_are_equal(
        distribution.ec_om, self.sample_distributions[c.EC_OM]
    )
    self.assert_distribution_params_are_equal(
        distribution.ec_orf, self.sample_distributions[c.EC_ORF]
    )
    self.assert_distribution_params_are_equal(
        distribution.beta_m, self.sample_distributions[c.BETA_M]
    )
    self.assert_distribution_params_are_equal(
        distribution.beta_rf, self.sample_distributions[c.BETA_RF]
    )
    self.assert_distribution_params_are_equal(
        distribution.beta_om, self.sample_distributions[c.BETA_OM]
    )
    self.assert_distribution_params_are_equal(
        distribution.beta_orf, self.sample_distributions[c.BETA_ORF]
    )
    self.assert_distribution_params_are_equal(
        distribution.eta_m, self.sample_distributions[c.ETA_M]
    )
    self.assert_distribution_params_are_equal(
        distribution.eta_rf, self.sample_distributions[c.ETA_RF]
    )
    self.assert_distribution_params_are_equal(
        distribution.eta_om, self.sample_distributions[c.ETA_OM]
    )
    self.assert_distribution_params_are_equal(
        distribution.eta_orf, self.sample_distributions[c.ETA_ORF]
    )
    self.assert_distribution_params_are_equal(
        distribution.gamma_c, self.sample_distributions[c.GAMMA_C]
    )
    self.assert_distribution_params_are_equal(
        distribution.gamma_n, self.sample_distributions[c.GAMMA_N]
    )
    self.assert_distribution_params_are_equal(
        distribution.xi_c, self.sample_distributions[c.XI_C]
    )
    self.assert_distribution_params_are_equal(
        distribution.xi_n, self.sample_distributions[c.XI_N]
    )
    self.assert_distribution_params_are_equal(
        distribution.slope_m, self.sample_distributions[c.SLOPE_M]
    )
    self.assert_distribution_params_are_equal(
        distribution.slope_rf, self.sample_distributions[c.SLOPE_RF]
    )
    self.assert_distribution_params_are_equal(
        distribution.slope_om, self.sample_distributions[c.SLOPE_OM]
    )
    self.assert_distribution_params_are_equal(
        distribution.slope_orf, self.sample_distributions[c.SLOPE_ORF]
    )
    self.assert_distribution_params_are_equal(
        distribution.sigma, self.sample_distributions[c.SIGMA]
    )
    self.assert_distribution_params_are_equal(
        distribution.roi_m, self.sample_distributions[c.ROI_M]
    )
    self.assert_distribution_params_are_equal(
        distribution.roi_rf, self.sample_distributions[c.ROI_RF]
    )
    self.assert_distribution_params_are_equal(
        distribution.mroi_m, self.sample_distributions[c.MROI_M]
    )
    self.assert_distribution_params_are_equal(
        distribution.mroi_rf, self.sample_distributions[c.MROI_RF]
    )

  def test_has_deterministic_param_broadcasted_distribution_correct(self):
    for d in self.sample_distributions:
      is_deterministic_param = d in (c.SLOPE_M, c.SLOPE_OM)
      self.assertEqual(
          self.sample_broadcast.has_deterministic_param(d),
          is_deterministic_param,
      )

  def test_broadcast_preserves_distribution(self):
    distribution = prior_distribution.PriorDistribution()
    broadcast_distribution = distribution.broadcast(
        n_geos=_N_GEOS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        n_controls=_N_CONTROLS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        unique_sigma_for_each_geo=True,
        n_knots=_N_KNOTS,
        is_national=False,
        set_total_media_contribution_prior=False,
        kpi=1.0,
        total_spend=np.array([]),
    )

    scalar_distributions_list = [
        distribution.knot_values,
        distribution.tau_g_excl_baseline,
        distribution.alpha_m,
        distribution.alpha_rf,
        distribution.alpha_om,
        distribution.alpha_orf,
        distribution.ec_m,
        distribution.ec_rf,
        distribution.ec_om,
        distribution.ec_orf,
        distribution.beta_m,
        distribution.beta_rf,
        distribution.beta_om,
        distribution.beta_orf,
        distribution.eta_m,
        distribution.eta_rf,
        distribution.eta_om,
        distribution.eta_orf,
        distribution.gamma_c,
        distribution.gamma_n,
        distribution.xi_c,
        distribution.xi_n,
        distribution.slope_m,
        distribution.slope_rf,
        distribution.slope_om,
        distribution.slope_orf,
        distribution.sigma,
        distribution.roi_m,
        distribution.roi_rf,
        distribution.mroi_m,
        distribution.mroi_rf,
    ]

    broadcast_distributions_list = [
        broadcast_distribution.knot_values.parameters[c.DISTRIBUTION],
        broadcast_distribution.tau_g_excl_baseline.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.gamma_c.parameters[c.DISTRIBUTION],
        broadcast_distribution.gamma_n.parameters[c.DISTRIBUTION],
        broadcast_distribution.xi_c.parameters[c.DISTRIBUTION],
        broadcast_distribution.xi_n.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.sigma.parameters[c.DISTRIBUTION],
        broadcast_distribution.roi_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.roi_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.mroi_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.mroi_rf.parameters[c.DISTRIBUTION],
    ]

    # Compare Distributions.
    for scal, broad in zip(
        scalar_distributions_list, broadcast_distributions_list
    ):
      self.assert_distribution_params_are_equal(scal, broad)

  def test_broadcast_no_controls_preserves_distribution(self):
    distribution = prior_distribution.PriorDistribution()
    broadcast_distribution = distribution.broadcast(
        n_geos=_N_GEOS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        n_controls=0,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        unique_sigma_for_each_geo=True,
        n_knots=_N_KNOTS,
        is_national=False,
        set_total_media_contribution_prior=False,
        kpi=1.0,
        total_spend=np.array([]),
    )

    scalar_distributions_list = [
        distribution.knot_values,
        distribution.tau_g_excl_baseline,
        distribution.alpha_m,
        distribution.alpha_rf,
        distribution.alpha_om,
        distribution.alpha_orf,
        distribution.ec_m,
        distribution.ec_rf,
        distribution.ec_om,
        distribution.ec_orf,
        distribution.beta_m,
        distribution.beta_rf,
        distribution.beta_om,
        distribution.beta_orf,
        distribution.eta_m,
        distribution.eta_rf,
        distribution.eta_om,
        distribution.eta_orf,
        distribution.gamma_c,
        distribution.gamma_n,
        distribution.xi_c,
        distribution.xi_n,
        distribution.slope_m,
        distribution.slope_rf,
        distribution.slope_om,
        distribution.slope_orf,
        distribution.sigma,
        distribution.roi_m,
        distribution.roi_rf,
        distribution.mroi_m,
        distribution.mroi_rf,
    ]

    broadcast_distributions_list = [
        broadcast_distribution.knot_values.parameters[c.DISTRIBUTION],
        broadcast_distribution.tau_g_excl_baseline.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.alpha_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.ec_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.beta_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.eta_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.gamma_c.parameters[c.DISTRIBUTION],
        broadcast_distribution.gamma_n.parameters[c.DISTRIBUTION],
        broadcast_distribution.xi_c.parameters[c.DISTRIBUTION],
        broadcast_distribution.xi_n.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_om.parameters[c.DISTRIBUTION],
        broadcast_distribution.slope_orf.parameters[c.DISTRIBUTION],
        broadcast_distribution.sigma.parameters[c.DISTRIBUTION],
        broadcast_distribution.roi_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.roi_rf.parameters[c.DISTRIBUTION],
        broadcast_distribution.mroi_m.parameters[c.DISTRIBUTION],
        broadcast_distribution.mroi_rf.parameters[c.DISTRIBUTION],
    ]

    # Compare Distributions.
    for scal, broad in zip(
        scalar_distributions_list, broadcast_distributions_list
    ):
      self.assert_distribution_params_are_equal(scal, broad)

  @parameterized.named_parameters(('one_sigma', False), ('unique_sigmas', True))
  def test_broadcast_preserves_shape(self, unique_sigma_for_each_geo: bool):
    # Create prior distribution with beta_m broadcasted to n_media_channels and
    # other parameters as scalars.
    distribution = prior_distribution.PriorDistribution(
        beta_m=backend.tfd.BatchBroadcast(
            backend.tfd.HalfNormal(backend.np_float_dtype(5.0)),
            _N_MEDIA_CHANNELS,
            name=c.BETA_M,
        )
    )

    broadcast_distribution = distribution.broadcast(
        n_geos=_N_GEOS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        n_controls=_N_CONTROLS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        unique_sigma_for_each_geo=unique_sigma_for_each_geo,
        n_knots=_N_KNOTS,
        is_national=False,
        set_total_media_contribution_prior=False,
        kpi=1.0,
        total_spend=np.array([]),
    )

    # Validate `tau_g_excl_baseline` distribution.
    self.assertEqual(
        broadcast_distribution.tau_g_excl_baseline.batch_shape, (_N_GEOS - 1,)
    )

    # Validate `knot_values` distributions.
    self.assertEqual(
        broadcast_distribution.knot_values.batch_shape, (_N_KNOTS,)
    )

    # Validate `n_media_channels` shape distributions.
    n_media_channels_distributions_list = [
        broadcast_distribution.beta_m,
        broadcast_distribution.eta_m,
        broadcast_distribution.ec_m,
        broadcast_distribution.alpha_m,
        broadcast_distribution.slope_m,
        broadcast_distribution.roi_m,
        broadcast_distribution.mroi_m,
    ]
    for broad in n_media_channels_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_MEDIA_CHANNELS,))

    # Validate `n_rf_channels` shape distributions.
    n_rf_channels_distributions_list = [
        broadcast_distribution.beta_rf,
        broadcast_distribution.alpha_rf,
        broadcast_distribution.ec_rf,
        broadcast_distribution.eta_rf,
        broadcast_distribution.slope_rf,
        broadcast_distribution.roi_rf,
        broadcast_distribution.mroi_rf,
    ]
    for broad in n_rf_channels_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_RF_CHANNELS,))

    # Validate `n_organic_media_channels` shape distributions.
    n_organic_media_channels_distribution_list = [
        broadcast_distribution.beta_om,
        broadcast_distribution.eta_om,
        broadcast_distribution.alpha_om,
        broadcast_distribution.ec_om,
        broadcast_distribution.slope_om,
    ]
    for broad in n_organic_media_channels_distribution_list:
      self.assertEqual(broad.batch_shape, (_N_ORGANIC_MEDIA_CHANNELS,))

    # Validate `n_organic_rf_channels` shape distributions.
    n_organic_rf_channels_distribution_list = [
        broadcast_distribution.beta_orf,
        broadcast_distribution.eta_orf,
        broadcast_distribution.alpha_orf,
        broadcast_distribution.ec_orf,
        broadcast_distribution.slope_orf,
    ]
    for broad in n_organic_rf_channels_distribution_list:
      self.assertEqual(broad.batch_shape, (_N_ORGANIC_RF_CHANNELS,))

    # Validate `n_controls` shape distributions.
    n_controls_distributions_list = [
        broadcast_distribution.gamma_c,
        broadcast_distribution.xi_c,
    ]

    for broad in n_controls_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_CONTROLS,))

    # Validate `n_non_media_channels` shape distributions.
    n_non_media_distributions_list = [
        broadcast_distribution.gamma_n,
        broadcast_distribution.xi_n,
    ]

    for broad in n_non_media_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_NON_MEDIA_CHANNELS,))

    # Validate sigma.
    sigma_shape = (_N_GEOS,) if unique_sigma_for_each_geo else ()
    self.assertEqual(broadcast_distribution.sigma.batch_shape, sigma_shape)

  @parameterized.named_parameters(
      dict(
          testcase_name='scalar_deterministic',
          get_slope_m=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.7),
              backend.np_float_dtype(0.4),
              name=c.SLOPE_M,
          ),
      ),
      dict(
          testcase_name='scalar_non_deterministic',
          get_slope_m=lambda: backend.tfd.LogNormal(
              backend.np_float_dtype(1.0),
              backend.np_float_dtype(0.4),
              name=c.SLOPE_M,
          ),
      ),
      dict(
          testcase_name='list_deterministic',
          get_slope_m=lambda: backend.tfd.Deterministic(
              np.array(
                  [1.0, 1.1, 1.2, 1.3, 1.4, 1.5], dtype=backend.np_float_dtype
              ),
              backend.np_float_dtype(0.9),
              name=c.SLOPE_M,
          ),
      ),
      dict(
          testcase_name='list_non_deterministic',
          get_slope_m=lambda: backend.tfd.LogNormal(
              np.array(
                  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=backend.np_float_dtype
              ),
              backend.np_float_dtype(0.9),
              name=c.SLOPE_M,
          ),
      ),
  )
  def test_broadcast_custom_slope_m_raises_warning(
      self, get_slope_m: Callable[[], prior_distribution.PriorDistribution]
  ):
    slope_m = get_slope_m()
    distribution = prior_distribution.PriorDistribution(slope_m=slope_m)
    with warnings.catch_warnings(record=True) as warns:
      # Cause all warnings to always be triggered.
      warnings.simplefilter('always')
      distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=0,
          n_organic_rf_channels=0,
          n_controls=_N_CONTROLS,
          n_non_media_channels=0,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )
      self.assertLen(warns, 1)
      for w in warns:
        self.assertTrue(issubclass(w.category, UserWarning))
        self.assertIn(
            'Changing the prior for `slope_m` may lead to convex Hill curves.'
            ' This may lead to poor MCMC convergence and budget optimization'
            ' may no longer produce a global optimum.',
            str(w.message),
        )

  @parameterized.named_parameters(
      dict(
          testcase_name='roi_m',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              roi_m=backend.tfd.LogNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.ROI_M,
              )
          ),
      ),
      dict(
          testcase_name='alpha_m',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              alpha_m=backend.tfd.Uniform(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(1.0),
                  name=c.ALPHA_M,
              )
          ),
      ),
      dict(
          testcase_name='ec_m',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              ec_m=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.EC_M,
              )
          ),
      ),
      dict(
          testcase_name='slope_m',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              slope_m=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.SLOPE_M,
              )
          ),
      ),
      dict(
          testcase_name='eta_m',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              eta_m=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.ETA_M,
              )
          ),
      ),
      dict(
          testcase_name='beta_m',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              beta_m=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.BETA_M,
              )
          ),
      ),
  )
  def test_custom_priors_dont_match_media_channels(
      self, get_distribution: Callable[[], prior_distribution.PriorDistribution]
  ):
    distribution = get_distribution()
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Custom priors length (5) must match the  number of media channels '
        "(6), representing a a custom prior for each channel. If you can't "
        'determine a custom prior, consider using the default prior for that '
        'channel.',
    ):
      distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=0,
          n_organic_rf_channels=0,
          n_controls=_N_CONTROLS,
          n_non_media_channels=0,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='roi_rf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              roi_rf=backend.tfd.LogNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.ROI_RF,
              )
          ),
      ),
      dict(
          testcase_name='alpha_rf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              alpha_rf=backend.tfd.Uniform(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(1.0),
                  name=c.ALPHA_RF,
              )
          ),
      ),
      dict(
          testcase_name='ec_rf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              ec_rf=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.EC_RF,
              )
          ),
      ),
      dict(
          testcase_name='slope_rf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              slope_rf=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.SLOPE_RF,
              )
          ),
      ),
      dict(
          testcase_name='eta_rf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              eta_rf=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.ETA_RF,
              )
          ),
      ),
      dict(
          testcase_name='beta_rf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              beta_rf=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.BETA_RF,
              )
          ),
      ),
  )
  def test_custom_priors_dont_match_rf_channels(
      self, get_distribution: Callable[[], prior_distribution.PriorDistribution]
  ):
    distribution = get_distribution()
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Custom priors length (5) must match the number of RF channels (4), '
        "representing a custom prior for each channel. If you can't determine "
        'a custom prior, consider using the default prior for that channel.',
    ):
      distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=0,
          n_organic_rf_channels=0,
          n_controls=_N_CONTROLS,
          n_non_media_channels=0,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='alpha_om',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              alpha_om=backend.tfd.Uniform(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(1.0),
                  name=c.ALPHA_OM,
              )
          ),
      ),
      dict(
          testcase_name='ec_om',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              ec_om=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.EC_OM,
              )
          ),
      ),
      dict(
          testcase_name='slope_om',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              slope_om=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.SLOPE_OM,
              )
          ),
      ),
      dict(
          testcase_name='eta_om',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              eta_om=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.ETA_OM,
              )
          ),
      ),
      dict(
          testcase_name='beta_om',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              beta_om=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.BETA_OM,
              )
          ),
      ),
  )
  def test_custom_priors_dont_match_organic_media_channels(
      self, get_distribution: Callable[[], prior_distribution.PriorDistribution]
  ):
    distribution = get_distribution()
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Custom priors length (5) must match the  number of organic media '
        'channels (4), representing a custom prior for each channel. If you '
        "can't determine a custom prior, consider using the default prior for "
        'that channel.',
    ):
      distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
          n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
          n_controls=_N_CONTROLS,
          n_non_media_channels=_N_NON_MEDIA_CHANNELS,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='alpha_orf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              alpha_orf=backend.tfd.Uniform(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(1.0),
                  name=c.ALPHA_ORF,
              )
          ),
      ),
      dict(
          testcase_name='ec_orf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              ec_orf=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.EC_ORF,
              )
          ),
      ),
      dict(
          testcase_name='slope_orf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              slope_orf=backend.tfd.Deterministic(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.SLOPE_ORF,
              )
          ),
      ),
      dict(
          testcase_name='eta_orf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              eta_orf=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.ETA_ORF,
              )
          ),
      ),
      dict(
          testcase_name='beta_orf',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              beta_orf=backend.tfd.HalfNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.BETA_ORF,
              )
          ),
      ),
  )
  def test_custom_priors_dont_match_organic_rf_channels(
      self, get_distribution: Callable[[], prior_distribution.PriorDistribution]
  ):
    distribution = get_distribution()
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Custom priors length (5) must match the number of organic RF channels '
        "(1), representing a custom prior for each channel. If you can't "
        'determine a custom prior, consider using the default prior for that '
        'channel.',
    ):
      distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
          n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
          n_controls=_N_CONTROLS,
          n_non_media_channels=_N_NON_MEDIA_CHANNELS,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='gamma_c',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              gamma_c=backend.tfd.LogNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.GAMMA_C,
              )
          ),
      ),
      dict(
          testcase_name='xi_c',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              xi_c=backend.tfd.Uniform(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(1.0),
                  name=c.XI_C,
              )
          ),
      ),
  )
  def test_custom_priors_dont_match_controls(
      self, get_distribution: Callable[[], prior_distribution.PriorDistribution]
  ):
    distribution = get_distribution()
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Custom priors length (5) must match the number of control variables '
        '(3), representing a custom prior for each control variable. If you '
        "can't determine a custom prior, consider using the default prior for "
        'that variable.',
    ):
      distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=0,
          n_organic_rf_channels=0,
          n_controls=_N_CONTROLS,
          n_non_media_channels=0,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='gamma_n',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              gamma_n=backend.tfd.LogNormal(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(0.9),
                  name=c.GAMMA_N,
              )
          ),
      ),
      dict(
          testcase_name='xi_n',
          get_distribution=lambda: prior_distribution.PriorDistribution(
              xi_n=backend.tfd.Uniform(
                  np.array(
                      [0.1, 0.2, 0.3, 0.4, 0.5], dtype=backend.np_float_dtype
                  ),
                  backend.np_float_dtype(1.0),
                  name=c.XI_N,
              )
          ),
      ),
  )
  def test_custom_priors_dont_match_non_media(
      self, get_distribution: Callable[[], prior_distribution.PriorDistribution]
  ):
    distribution = get_distribution()
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Custom priors length (5) must match the number of non-media channels '
        "(2), representing a custom prior for each channel. If you can't "
        'determine a custom prior, consider using the default prior for that '
        'channel.',
    ):
      distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
          n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
          n_controls=_N_CONTROLS,
          n_non_media_channels=_N_NON_MEDIA_CHANNELS,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='with_deteremenistic_0',
          get_tau_g_excl_baseline=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.0), name='tau_g_excl_baseline'
          ),
          get_eta_m=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.0), name=c.ETA_M
          ),
          get_eta_rf=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.0), name=c.ETA_RF
          ),
          get_eta_om=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.0), name=c.ETA_OM
          ),
          get_eta_orf=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.0), name=c.ETA_ORF
          ),
          get_xi_c=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.0), name=c.XI_C
          ),
          get_xi_n=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0.0), name=c.XI_N
          ),
          number_of_warnings=0,
      ),
      dict(
          testcase_name='with_deteremenistic_1',
          get_tau_g_excl_baseline=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1.0), name='tau_g_excl_baseline'
          ),
          get_eta_m=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1.0), name=c.ETA_M
          ),
          get_eta_rf=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1.0), name=c.ETA_RF
          ),
          get_eta_om=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1.0), name=c.ETA_OM
          ),
          get_eta_orf=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1.0), name=c.ETA_ORF
          ),
          get_xi_c=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1.0), name=c.XI_C
          ),
          get_xi_n=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1.0), name=c.XI_N
          ),
          number_of_warnings=7,
      ),
      dict(
          testcase_name='with_non_deteremenistic_defaults',
          get_tau_g_excl_baseline=None,
          get_eta_m=None,
          get_eta_rf=None,
          get_eta_om=None,
          get_eta_orf=None,
          get_xi_c=None,
          get_xi_n=None,
          number_of_warnings=7,
      ),
  )
  def test_broadcast_national_distribution(
      self,
      get_tau_g_excl_baseline: Callable[[], backend.tfd.Distribution],
      get_eta_m: Callable[[], backend.tfd.Distribution],
      get_eta_rf: Callable[[], backend.tfd.Distribution],
      get_eta_om: Callable[[], backend.tfd.Distribution],
      get_eta_orf: Callable[[], backend.tfd.Distribution],
      get_xi_c: Callable[[], backend.tfd.Distribution],
      get_xi_n: Callable[[], backend.tfd.Distribution],
      number_of_warnings: int,
  ):
    tau_g_excl_baseline = (
        self.sample_distributions[c.TAU_G_EXCL_BASELINE]
        if not get_tau_g_excl_baseline
        else get_tau_g_excl_baseline()
    )
    eta_m = self.sample_distributions[c.ETA_M] if not get_eta_m else get_eta_m()
    eta_rf = (
        self.sample_distributions[c.ETA_RF] if not get_eta_rf else get_eta_rf()
    )
    eta_om = (
        self.sample_distributions[c.ETA_OM] if not get_eta_om else get_eta_om()
    )
    eta_orf = (
        self.sample_distributions[c.ETA_ORF]
        if not get_eta_orf
        else get_eta_orf()
    )
    xi_c = self.sample_distributions[c.XI_C] if not get_xi_c else get_xi_c()
    xi_n = self.sample_distributions[c.XI_N] if not get_xi_n else get_xi_n()

    # Create prior distribution with given parameters.
    distribution = prior_distribution.PriorDistribution(
        tau_g_excl_baseline=tau_g_excl_baseline,
        eta_m=eta_m,
        eta_rf=eta_rf,
        eta_om=eta_om,
        eta_orf=eta_orf,
        xi_c=xi_c,
        xi_n=xi_n,
    )

    with warnings.catch_warnings(record=True) as warns:
      # Cause all warnings to always be triggered.
      warnings.simplefilter('always')
      broadcast_distribution = distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
          n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
          n_controls=_N_CONTROLS,
          n_non_media_channels=_N_NON_MEDIA_CHANNELS,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=True,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )
      self.assertLen(warns, number_of_warnings)
      for w in warns:
        self.assertTrue(issubclass(w.category, UserWarning))
        self.assertIn(
            'Hierarchical distribution parameters must be deterministically'
            ' zero for national models.',
            str(w.message),
        )

    # Validate Deterministic(0) distributions.
    self.assertIsInstance(
        broadcast_distribution.tau_g_excl_baseline.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.tau_g_excl_baseline.parameters[
            c.DISTRIBUTION
        ].loc,
        0,
    )
    self.assertIsInstance(
        broadcast_distribution.eta_m.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.eta_m.parameters[c.DISTRIBUTION].loc, 0
    )
    self.assertIsInstance(
        broadcast_distribution.eta_rf.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.eta_rf.parameters[c.DISTRIBUTION].loc, 0
    )
    self.assertIsInstance(
        broadcast_distribution.eta_om.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.eta_om.parameters[c.DISTRIBUTION].loc, 0
    )
    self.assertIsInstance(
        broadcast_distribution.eta_orf.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.eta_orf.parameters[c.DISTRIBUTION].loc, 0
    )
    self.assertIsInstance(
        broadcast_distribution.xi_c.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.xi_c.parameters[c.DISTRIBUTION].loc, 0
    )
    self.assertIsInstance(
        broadcast_distribution.xi_n.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.xi_n.parameters[c.DISTRIBUTION].loc, 0
    )

    # Validate `knot_values` distributions.
    self.assertEqual(
        broadcast_distribution.knot_values.batch_shape, (_N_KNOTS,)
    )

    # Validate `tau_g_excl_baseline` distribution.
    self.assertEqual(
        broadcast_distribution.tau_g_excl_baseline.batch_shape,
        (_N_GEOS_NATIONAL - 1,),
    )

    # Validate `n_media_channels` shape distributions.
    n_media_channels_distributions_list = [
        broadcast_distribution.beta_m,
        broadcast_distribution.alpha_m,
        broadcast_distribution.ec_m,
        broadcast_distribution.eta_m,
        broadcast_distribution.slope_m,
        broadcast_distribution.roi_m,
        broadcast_distribution.mroi_m,
    ]
    for broad in n_media_channels_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_MEDIA_CHANNELS,))

    # Validate `n_rf_channels` shape distributions.
    n_rf_channels_distributions_list = [
        broadcast_distribution.beta_rf,
        broadcast_distribution.alpha_rf,
        broadcast_distribution.ec_rf,
        broadcast_distribution.eta_rf,
        broadcast_distribution.slope_rf,
        broadcast_distribution.roi_rf,
        broadcast_distribution.mroi_rf,
    ]
    for broad in n_rf_channels_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_RF_CHANNELS,))

    # Validate `n_organic_media_channels` shape distributions.
    n_organic_media_channels_distributions_list = [
        broadcast_distribution.beta_om,
        broadcast_distribution.alpha_om,
        broadcast_distribution.ec_om,
        broadcast_distribution.eta_om,
        broadcast_distribution.slope_om,
    ]
    for broad in n_organic_media_channels_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_ORGANIC_MEDIA_CHANNELS,))

    # Validate `n_organic_rf_channels` shape distributions.
    n_organic_rf_channels_distributions_list = [
        broadcast_distribution.beta_orf,
        broadcast_distribution.alpha_orf,
        broadcast_distribution.ec_orf,
        broadcast_distribution.eta_orf,
        broadcast_distribution.slope_orf,
    ]
    for broad in n_organic_rf_channels_distributions_list:
      self.assertEqual(broad.batch_shape, (_N_ORGANIC_RF_CHANNELS,))

    # Validate `n_controls` shape distributions.
    self.assertEqual(broadcast_distribution.gamma_c.batch_shape, (_N_CONTROLS,))
    self.assertEqual(broadcast_distribution.xi_c.batch_shape, (_N_CONTROLS,))

    # Validate `n_non_media_channels` shape distributions.
    self.assertEqual(
        broadcast_distribution.gamma_n.batch_shape, (_N_NON_MEDIA_CHANNELS,)
    )
    self.assertEqual(
        broadcast_distribution.xi_n.batch_shape, (_N_NON_MEDIA_CHANNELS,)
    )

    # Validate sigma -- should be a scalar batch since n_geos is 1 for national.
    self.assertEqual(broadcast_distribution.sigma.batch_shape, ())

  @parameterized.named_parameters(
      dict(
          testcase_name='all_zero',
          eta_m_loc=[0.0] * _N_MEDIA_CHANNELS,
          number_of_warnings=0,
      ),
      dict(
          testcase_name='some_nonzero',
          eta_m_loc=[0.0] * (_N_MEDIA_CHANNELS - 1) + [1.0],
          number_of_warnings=1,
      ),
  )
  def test_broadcast_national_batched_deterministic_eta_m(
      self, eta_m_loc: list[float], number_of_warnings: int
  ):
    # A per-channel (batched) Deterministic prior on a hierarchical parameter
    # passes the custom prior length check, so `broadcast` must handle it for
    # national models.
    distribution = prior_distribution.PriorDistribution(
        eta_m=backend.tfd.Deterministic(
            np.array(eta_m_loc, dtype=backend.np_float_dtype), name=c.ETA_M
        ),
    )

    with warnings.catch_warnings(record=True) as warns:
      warnings.simplefilter('always')
      broadcast_distribution = distribution.broadcast(
          n_geos=_N_GEOS_NATIONAL,
          n_media_channels=_N_MEDIA_CHANNELS,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
          n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
          n_controls=_N_CONTROLS,
          n_non_media_channels=_N_NON_MEDIA_CHANNELS,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=True,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )
    eta_m_warns = [w for w in warns if c.ETA_M in str(w.message)]
    self.assertLen(eta_m_warns, number_of_warnings)

    self.assertIsInstance(
        broadcast_distribution.eta_m.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.eta_m.batch_shape, (_N_MEDIA_CHANNELS,)
    )
    test_utils.assert_allequal(
        broadcast_distribution.eta_m.mean(), np.zeros(_N_MEDIA_CHANNELS)
    )

  def _broadcast_national_and_record_warnings(
      self,
      distribution: prior_distribution.PriorDistribution,
      **broadcast_kwargs: Any,
  ) -> tuple[prior_distribution.PriorDistribution, list[Any]]:
    kwargs = dict(
        n_geos=_N_GEOS_NATIONAL,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        n_controls=_N_CONTROLS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        unique_sigma_for_each_geo=True,
        n_knots=_N_KNOTS,
        is_national=True,
        set_total_media_contribution_prior=False,
        kpi=1.0,
        total_spend=np.array([]),
    )
    kwargs.update(broadcast_kwargs)
    with warnings.catch_warnings(record=True) as warns:
      warnings.simplefilter('always')
      broadcast_distribution = distribution.broadcast(**kwargs)
    return broadcast_distribution, warns

  @parameterized.product(
      (
          dict(
              param_name=c.ETA_RF,
              n_channels_arg='n_rf_channels',
              n_channels=_N_RF_CHANNELS,
          ),
          dict(
              param_name=c.ETA_OM,
              n_channels_arg='n_organic_media_channels',
              n_channels=_N_ORGANIC_MEDIA_CHANNELS,
          ),
          # `_N_ORGANIC_RF_CHANNELS` is 1, which doesn't cover mixed zero and
          # nonzero channels.
          dict(
              param_name=c.ETA_ORF,
              n_channels_arg='n_organic_rf_channels',
              n_channels=2,
          ),
          dict(
              param_name=c.XI_C,
              n_channels_arg='n_controls',
              n_channels=_N_CONTROLS,
          ),
          dict(
              param_name=c.XI_N,
              n_channels_arg='n_non_media_channels',
              n_channels=_N_NON_MEDIA_CHANNELS,
          ),
      ),
      (
          dict(last_channel_loc=0.0, number_of_warnings=0),
          dict(last_channel_loc=1.0, number_of_warnings=1),
      ),
  )
  def test_broadcast_national_batched_deterministic(
      self,
      param_name: str,
      n_channels_arg: str,
      n_channels: int,
      last_channel_loc: float,
      number_of_warnings: int,
  ):
    loc = np.zeros(n_channels, dtype=backend.np_float_dtype)
    loc[-1] = last_channel_loc
    distribution = prior_distribution.PriorDistribution(
        **{param_name: backend.tfd.Deterministic(loc, name=param_name)}
    )

    broadcast_distribution, warns = (
        self._broadcast_national_and_record_warnings(
            distribution, **{n_channels_arg: n_channels}
        )
    )

    param_warns = [
        w
        for w in warns
        if f'{param_name} has been automatically set' in str(w.message)
    ]
    self.assertLen(param_warns, number_of_warnings)
    broadcast_param = getattr(broadcast_distribution, param_name)
    self.assertIsInstance(
        broadcast_param.parameters[c.DISTRIBUTION], backend.tfd.Deterministic
    )
    self.assertEqual(broadcast_param.batch_shape, (n_channels,))
    test_utils.assert_allequal(broadcast_param.mean(), np.zeros(n_channels))

  def test_broadcast_national_batched_deterministic_tau_g_excl_baseline(self):
    # A national model has `n_geos - 1 = 0` non-baseline geos.
    distribution = prior_distribution.PriorDistribution(
        tau_g_excl_baseline=backend.tfd.Deterministic(
            np.zeros(_N_GEOS_NATIONAL - 1, dtype=backend.np_float_dtype),
            name=c.TAU_G_EXCL_BASELINE,
        ),
    )

    broadcast_distribution, warns = (
        self._broadcast_national_and_record_warnings(distribution)
    )

    tau_g_warns = [w for w in warns if c.TAU_G_EXCL_BASELINE in str(w.message)]
    self.assertEmpty(tau_g_warns)
    self.assertIsInstance(
        broadcast_distribution.tau_g_excl_baseline.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.tau_g_excl_baseline.batch_shape,
        (_N_GEOS_NATIONAL - 1,),
    )

  def test_broadcast_national_batched_non_deterministic_eta_m(self):
    distribution = prior_distribution.PriorDistribution(
        eta_m=backend.tfd.HalfNormal(
            np.ones(_N_MEDIA_CHANNELS, dtype=backend.np_float_dtype),
            name=c.ETA_M,
        ),
    )

    broadcast_distribution, warns = (
        self._broadcast_national_and_record_warnings(distribution)
    )

    eta_m_warns = [
        w
        for w in warns
        if f'{c.ETA_M} has been automatically set' in str(w.message)
    ]
    self.assertLen(eta_m_warns, 1)
    self.assertIsInstance(
        broadcast_distribution.eta_m.parameters[c.DISTRIBUTION],
        backend.tfd.Deterministic,
    )
    self.assertEqual(
        broadcast_distribution.eta_m.batch_shape, (_N_MEDIA_CHANNELS,)
    )
    test_utils.assert_allequal(
        broadcast_distribution.eta_m.mean(), np.zeros(_N_MEDIA_CHANNELS)
    )

  def test_correct_total_media_contribution_roi_prior_distribution(
      self,
  ):
    roi_m_dist = self.sample_distributions[c.ROI_M]
    roi_rf_dist = self.sample_distributions[c.ROI_RF]

    # Create prior distribution with given parameters.
    distribution = prior_distribution.PriorDistribution(
        roi_m=roi_m_dist,
        roi_rf=roi_rf_dist,
    )

    kpi = 1.0
    total_spend = np.ones(_N_MEDIA_CHANNELS + _N_RF_CHANNELS)
    broadcast_distribution = distribution.broadcast(
        n_geos=_N_GEOS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=0,
        n_organic_rf_channels=0,
        n_controls=_N_CONTROLS,
        n_non_media_channels=0,
        unique_sigma_for_each_geo=True,
        n_knots=_N_KNOTS,
        is_national=False,
        set_total_media_contribution_prior=True,
        kpi=kpi,
        total_spend=total_spend,
    )

    self.assertEqual(
        broadcast_distribution.roi_m.batch_shape, (_N_MEDIA_CHANNELS,)
    )
    self.assertIsInstance(
        broadcast_distribution.roi_m.parameters[c.DISTRIBUTION],
        backend.tfd.LogNormal,
    )
    expected_roi_m = prior_distribution._get_total_media_contribution_prior(
        kpi=kpi,
        total_spend=total_spend,
        name=c.ROI_M,
    )
    self.assert_distribution_params_are_equal(
        broadcast_distribution.roi_m.distribution, expected_roi_m
    )
    self.assertEqual(
        broadcast_distribution.roi_rf.batch_shape, (_N_RF_CHANNELS,)
    )
    self.assertIsInstance(
        broadcast_distribution.roi_m.parameters[c.DISTRIBUTION],
        backend.tfd.LogNormal,
    )
    expected_roi_rf = prior_distribution._get_total_media_contribution_prior(
        kpi=kpi,
        total_spend=total_spend,
        name=c.ROI_RF,
    )
    self.assert_distribution_params_are_equal(
        broadcast_distribution.roi_rf.distribution, expected_roi_rf
    )

  @parameterized.named_parameters(
      (c.KNOT_VALUES, c.KNOT_VALUES),
      (c.TAU_G_EXCL_BASELINE, c.TAU_G_EXCL_BASELINE),
      (c.BETA_M, c.BETA_M),
      (c.BETA_RF, c.BETA_RF),
      (c.BETA_OM, c.BETA_OM),
      (c.BETA_ORF, c.BETA_ORF),
      (c.ETA_M, c.ETA_M),
      (c.ETA_RF, c.ETA_RF),
      (c.ETA_OM, c.ETA_OM),
      (c.ETA_ORF, c.ETA_ORF),
      (c.GAMMA_C, c.GAMMA_C),
      (c.GAMMA_N, c.GAMMA_N),
      (c.XI_C, c.XI_C),
      (c.XI_N, c.XI_N),
      (c.ALPHA_M, c.ALPHA_M),
      (c.ALPHA_RF, c.ALPHA_RF),
      (c.ALPHA_OM, c.ALPHA_OM),
      (c.ALPHA_ORF, c.ALPHA_ORF),
      (c.EC_M, c.EC_M),
      (c.EC_RF, c.EC_RF),
      (c.EC_OM, c.EC_OM),
      (c.EC_ORF, c.EC_ORF),
      (c.SLOPE_M, c.SLOPE_M),
      (c.SLOPE_RF, c.SLOPE_RF),
      (c.SLOPE_OM, c.SLOPE_OM),
      (c.SLOPE_ORF, c.SLOPE_ORF),
      (c.SIGMA, c.SIGMA),
      (c.ROI_M, c.ROI_M),
      (c.ROI_RF, c.ROI_RF),
      (c.MROI_M, c.MROI_M),
      (c.MROI_RF, c.MROI_RF),
  )
  def test_getstate_correct(self, attribute):
    def _distribution_info(
        distribution: backend.tfd.Distribution,
    ) -> MutableMapping[str, Any]:
      info = distribution.parameters | {c.DISTRIBUTION_TYPE: type(distribution)}
      if c.DISTRIBUTION in info:
        info[c.DISTRIBUTION] = _distribution_info(distribution.distribution)
      return info

    expected_distribution_state = {
        c.KNOT_VALUES: _distribution_info(self.sample_broadcast.knot_values),
        c.TAU_G_EXCL_BASELINE: _distribution_info(
            self.sample_broadcast.tau_g_excl_baseline
        ),
        c.BETA_M: _distribution_info(self.sample_broadcast.beta_m),
        c.BETA_RF: _distribution_info(self.sample_broadcast.beta_rf),
        c.BETA_OM: _distribution_info(self.sample_broadcast.beta_om),
        c.BETA_ORF: _distribution_info(self.sample_broadcast.beta_orf),
        c.ETA_M: _distribution_info(self.sample_broadcast.eta_m),
        c.ETA_RF: _distribution_info(self.sample_broadcast.eta_rf),
        c.ETA_OM: _distribution_info(self.sample_broadcast.eta_om),
        c.ETA_ORF: _distribution_info(self.sample_broadcast.eta_orf),
        c.GAMMA_C: _distribution_info(self.sample_broadcast.gamma_c),
        c.GAMMA_N: _distribution_info(self.sample_broadcast.gamma_n),
        c.XI_C: _distribution_info(self.sample_broadcast.xi_c),
        c.XI_N: _distribution_info(self.sample_broadcast.xi_n),
        c.ALPHA_M: _distribution_info(self.sample_broadcast.alpha_m),
        c.ALPHA_RF: _distribution_info(self.sample_broadcast.alpha_rf),
        c.ALPHA_OM: _distribution_info(self.sample_broadcast.alpha_om),
        c.ALPHA_ORF: _distribution_info(self.sample_broadcast.alpha_orf),
        c.EC_M: _distribution_info(self.sample_broadcast.ec_m),
        c.EC_RF: _distribution_info(self.sample_broadcast.ec_rf),
        c.EC_OM: _distribution_info(self.sample_broadcast.ec_om),
        c.EC_ORF: _distribution_info(self.sample_broadcast.ec_orf),
        c.SLOPE_M: _distribution_info(self.sample_broadcast.slope_m),
        c.SLOPE_RF: _distribution_info(self.sample_broadcast.slope_rf),
        c.SLOPE_OM: _distribution_info(self.sample_broadcast.slope_om),
        c.SLOPE_ORF: _distribution_info(self.sample_broadcast.slope_orf),
        c.SIGMA: _distribution_info(self.sample_broadcast.sigma),
        c.ROI_M: _distribution_info(self.sample_broadcast.roi_m),
        c.ROI_RF: _distribution_info(self.sample_broadcast.roi_rf),
        c.MROI_M: _distribution_info(self.sample_broadcast.mroi_m),
        c.MROI_RF: _distribution_info(self.sample_broadcast.mroi_rf),
    }

    self.assert_distribution_params_are_equal(
        self.sample_broadcast.__getstate__().get(attribute),
        expected_distribution_state.get(attribute),
    )

  def test_setstate_correct(self):
    distribution = prior_distribution.PriorDistribution().broadcast(
        n_geos=_N_GEOS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        n_controls=_N_CONTROLS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        unique_sigma_for_each_geo=True,
        n_knots=_N_KNOTS,
        is_national=False,
        set_total_media_contribution_prior=False,
        kpi=1.0,
        total_spend=np.array([]),
    )
    distribution.__setstate__(distribution.__getstate__())

    for k, v in distribution.__dict__.items():
      self.assert_distribution_params_are_equal(
          v, self.sample_broadcast.__dict__[k]
      )

  def test_get_total_media_contribution_prior(self):
    distribution = prior_distribution._get_total_media_contribution_prior(
        kpi=1.0,
        total_spend=np.array([1, 2, 3]),
        name='name',
    )
    p_mean = c.P_MEAN
    p_sd = c.P_SD
    kpi = 1.0
    total_spend = np.array([1, 2, 3])
    roi_mean = p_mean * kpi / np.sum(total_spend)
    roi_sd = p_sd * kpi / np.sqrt(np.sum(np.power(total_spend, 2)))
    lognormal_sigma = backend.cast(
        np.sqrt(np.log(roi_sd**2 / roi_mean**2 + 1)), dtype=backend.float_dtype
    )
    lognormal_mu = backend.cast(
        np.log(roi_mean * np.exp(-(lognormal_sigma**2) / 2)),
        dtype=backend.float_dtype,
    )
    expected_distribution = backend.tfd.LogNormal(
        lognormal_mu, lognormal_sigma, name='name'
    )

    self.assert_distribution_params_are_equal(
        distribution.parameters, expected_distribution.parameters
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='same',
          get_a=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0), name='name_1'
          ),
          get_b=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(0), name='name_1'
          ),
          expected_result=True,
      ),
      dict(
          testcase_name='same_type_different_name',
          get_a=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1), name='name_1'
          ),
          get_b=lambda: backend.tfd.Deterministic(
              backend.np_float_dtype(1), name='name_2'
          ),
          expected_result=False,
      ),
      dict(
          testcase_name='same_type_different_params',
          get_a=lambda: backend.tfd.LogNormal(
              backend.np_float_dtype(0.7),
              backend.np_float_dtype(0.4),
              name='name_1',
          ),
          get_b=lambda: backend.tfd.LogNormal(
              backend.np_float_dtype(0.7),
              backend.np_float_dtype(0.6),
              name='name_1',
          ),
          expected_result=False,
      ),
      dict(
          testcase_name='same_complex_distributions',
          get_a=lambda: backend.tfd.TransformedDistribution(
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
              ),
              backend.bijectors.Shift(backend.np_float_dtype(0.1)),
              name='name_1',
          ),
          get_b=lambda: backend.tfd.TransformedDistribution(
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
              ),
              backend.bijectors.Shift(backend.np_float_dtype(0.1)),
              name='name_1',
          ),
          expected_result=True,
      ),
      dict(
          testcase_name='same_independent_multivariate_distributions',
          get_a=lambda: prior_distribution.IndependentMultivariateDistribution([
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
              ),
              backend.tfd.Normal(
                  backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
              ),
          ]),
          get_b=lambda: prior_distribution.IndependentMultivariateDistribution([
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
              ),
              backend.tfd.Normal(
                  backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
              ),
          ]),
          expected_result=True,
      ),
      dict(
          testcase_name='different_independent_multivariate_distributions',
          get_a=lambda: prior_distribution.IndependentMultivariateDistribution([
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
              ),
              backend.tfd.Normal(
                  backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
              ),
          ]),
          get_b=lambda: prior_distribution.IndependentMultivariateDistribution([
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.7), backend.np_float_dtype(0.4)
              ),
              backend.tfd.Normal(
                  backend.np_float_dtype(0.0), backend.np_float_dtype(2.0)
              ),
          ]),
          expected_result=False,
      ),
      dict(
          testcase_name='different_outer_complex_distributions',
          get_a=lambda: backend.tfd.BatchBroadcast(
              backend.tfd.HalfNormal(backend.np_float_dtype(5.0)), 3
          ),
          get_b=lambda: backend.tfd.BatchBroadcast(
              backend.tfd.HalfNormal(backend.np_float_dtype(5.0)), 7
          ),
          expected_result=False,
      ),
      dict(
          testcase_name='different_inner_complex_distributions',
          get_a=lambda: backend.tfd.BatchBroadcast(
              backend.tfd.HalfNormal(backend.np_float_dtype(5.0)), 3
          ),
          get_b=lambda: backend.tfd.BatchBroadcast(
              backend.tfd.Uniform(
                  backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
              ),
              3,
          ),
          expected_result=False,
      ),
      dict(
          testcase_name='different_simple_and_complex_distributions',
          get_a=lambda: backend.tfd.HalfNormal(backend.np_float_dtype(5.0)),
          get_b=lambda: backend.tfd.BatchBroadcast(
              backend.tfd.HalfNormal(backend.np_float_dtype(5.0)), 3
          ),
          expected_result=False,
      ),
      dict(
          testcase_name='different_complex_and_simple_distributions',
          get_a=lambda: backend.tfd.BatchBroadcast(
              backend.tfd.HalfNormal(backend.np_float_dtype(5.0)), 7
          ),
          get_b=lambda: backend.tfd.HalfNormal(backend.np_float_dtype(5.0)),
          expected_result=False,
      ),
      dict(
          testcase_name='different_batch_shape_same_values',
          get_a=lambda: backend.tfd.HalfNormal(
              np.array([0.5, 0.5], dtype=backend.np_float_dtype)
          ),
          get_b=lambda: backend.tfd.HalfNormal(backend.np_float_dtype(0.5)),
          expected_result=False,
      ),
  )
  def test_distributions_are_equal(
      self,
      get_a: Callable[[], backend.tfd.Distribution],
      get_b: Callable[[], backend.tfd.Distribution],
      expected_result: bool,
  ):
    a = get_a()
    b = get_b()
    self.assertEqual(
        prior_distribution.distributions_are_equal(a, b), expected_result
    )

  @parameterized.named_parameters(
      (
          'alpha_m_can_be_negative',
          'alpha_m',
          lambda: backend.tfd.Uniform(
              backend.np_float_dtype(-1), backend.np_float_dtype(1)
          ),
      ),
      (
          'alpha_m_can_exceed_one',
          'alpha_m',
          lambda: backend.tfd.Uniform(
              backend.np_float_dtype(0), backend.np_float_dtype(2)
          ),
      ),
      (
          'alpha_m_deterministic_negative_one',
          'alpha_m',
          lambda: backend.tfd.Deterministic(backend.np_float_dtype(-1)),
      ),
      (
          'alpha_m_deterministic_two',
          'alpha_m',
          lambda: backend.tfd.Deterministic(backend.np_float_dtype(2)),
      ),
      (
          'eta_m_can_be_negative',
          'eta_m',
          lambda: backend.tfd.Normal(
              backend.np_float_dtype(0), backend.np_float_dtype(1)
          ),
      ),
      (
          'eta_m_can_be_negative_truncated_normal',
          'eta_m',
          lambda: backend.tfd.TruncatedNormal(
              backend.np_float_dtype(0),
              backend.np_float_dtype(1),
              backend.np_float_dtype(-1),
              backend.np_float_dtype(1),
          ),
      ),
  )
  def test_validate_support_raises_value_error(
      self,
      param_name: str,
      get_dist: Callable[[], backend.tfd.Distribution],
  ):
    prior_distribution_kwargs = {param_name: get_dist()}
    with self.assertRaises(ValueError):
      prior_distribution.PriorDistribution(**prior_distribution_kwargs)

  @parameterized.named_parameters(
      dict(
          testcase_name='alpha_m_deterministic_prior_at_one',
          param_name='alpha_m',
          deterministic_value=1.0,
          expect_error=True,
      ),
      dict(
          testcase_name='ec_m_deterministic_prior_at_zero',
          param_name='ec_m',
          deterministic_value=0.0,
          expect_error=True,
      ),
      dict(
          testcase_name='slope_m_deterministic_prior_at_zero',
          param_name='slope_m',
          deterministic_value=0.0,
          expect_error=True,
      ),
      dict(
          testcase_name='alpha_m_deterministic_prior_at_zero',
          param_name='alpha_m',
          deterministic_value=0.0,
          expect_error=False,
      ),
      dict(
          testcase_name='eta_m_deterministic_prior_at_zero',
          param_name='eta_m',
          deterministic_value=0.0,
          expect_error=False,
      ),
  )
  def test_deterministic_prior_at_bound(
      self,
      param_name: str,
      deterministic_value: float,
      expect_error: bool,
  ):
    if expect_error:
      with self.assertRaisesRegex(
          ValueError,
          f'{param_name} was assigned a point mass',
      ):
        prior_distribution.PriorDistribution(**{
            param_name: backend.tfd.Deterministic(
                backend.np_float_dtype(deterministic_value)
            )
        })
    else:
      try:
        prior_distribution.PriorDistribution(**{
            param_name: backend.tfd.Deterministic(
                backend.np_float_dtype(deterministic_value)
            )
        })
      except ValueError:
        self.fail(
            f'Assigning Deterministic({deterministic_value}) prior to'
            f' {param_name} raises an unexpected ValueError.'
        )

  def test_truncated_normal_with_extreme_bounds(self):
    # Test TruncatedNormal distributions where the bounds are at extreme
    # percentiles of the untruncated distribution. TruncatedNormal is handled as
    # a special case because the `quantile` method fails to return the correct
    # support range in these cases. The distributions in this test were chosen
    # because the quantile method returns the following incorrect results:
    # 1) `tfd.TruncatedNormal(50, 0.5, 1, 51).quantile(0)` returns -inf
    # 2) `tfd.TruncatedNormal(50, 0.5, 49, 100).quantile(1)` return inf
    try:
      prior_distribution.PriorDistribution(
          eta_m=backend.tfd.TruncatedNormal(
              backend.np_float_dtype(50),
              backend.np_float_dtype(0.5),
              backend.np_float_dtype(1),
              backend.np_float_dtype(51),
          ),
          eta_rf=backend.tfd.TruncatedNormal(
              backend.np_float_dtype(50),
              backend.np_float_dtype(0.5),
              backend.np_float_dtype(49),
              backend.np_float_dtype(100),
          ),
      )
    except ValueError:
      self.fail(
          'TruncatedNormal distribution with extreme bounds raised an'
          ' unexpected ValueError.'
      )

  def test_independent_multivariate_truncated_normal_with_extreme_bounds(
      self,
  ):
    # Same as `test_truncated_normal_with_extreme_bounds`, but the
    # TruncatedNormal is a component of an IndependentMultivariateDistribution.
    # `tfd.TruncatedNormal(50, 0.5, 1, 51).quantile(0)` returns -inf, so the
    # support check must not rely on the `quantile` method of the component.
    try:
      prior_distribution.PriorDistribution(
          ec_m=prior_distribution.IndependentMultivariateDistribution([
              backend.tfd.TruncatedNormal(
                  backend.np_float_dtype(50),
                  backend.np_float_dtype(0.5),
                  backend.np_float_dtype(1),
                  backend.np_float_dtype(51),
              ),
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
              ),
          ]),
      )
    except ValueError:
      self.fail(
          'IndependentMultivariateDistribution with a TruncatedNormal'
          ' component with extreme bounds raised an unexpected ValueError.'
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='truncated_normal_below_minimum',
          param_name='ec_m',
          get_component=lambda: backend.tfd.TruncatedNormal(
              backend.np_float_dtype(1),
              backend.np_float_dtype(1),
              backend.np_float_dtype(-1),
              backend.np_float_dtype(2),
          ),
          error_regex='ec_m .* allows values less than the parameter minimum 0',
      ),
      dict(
          testcase_name='truncated_normal_above_maximum',
          param_name='alpha_m',
          get_component=lambda: backend.tfd.TruncatedNormal(
              backend.np_float_dtype(0.5),
              backend.np_float_dtype(0.1),
              backend.np_float_dtype(0),
              backend.np_float_dtype(2),
          ),
          error_regex=(
              'alpha_m .* allows values greater than the parameter maximum 1'
          ),
      ),
      dict(
          testcase_name='batch_broadcast_truncated_normal_below_minimum',
          param_name='ec_m',
          get_component=lambda: backend.tfd.BatchBroadcast(
              backend.tfd.TruncatedNormal(
                  backend.np_float_dtype(1),
                  backend.np_float_dtype(1),
                  backend.np_float_dtype(-1),
                  backend.np_float_dtype(2),
              ),
              (2,),
          ),
          error_regex='ec_m .* allows values less than the parameter minimum 0',
      ),
  )
  def test_independent_multivariate_component_outside_bounds_raises(
      self,
      param_name: str,
      get_component: Callable[[], backend.tfd.Distribution],
      error_regex: str,
  ):
    dist = prior_distribution.IndependentMultivariateDistribution([
        backend.tfd.Uniform(
            backend.np_float_dtype(0.1), backend.np_float_dtype(0.9)
        ),
        get_component(),
    ])
    with self.assertRaisesRegex(ValueError, error_regex):
      prior_distribution.PriorDistribution(**{param_name: dist})

  def test_independent_multivariate_deterministic_component_at_bound_raises(
      self,
  ):
    # `IndependentMultivariateDistribution` rejects a bare `Deterministic`
    # component, but not one wrapped in `BatchBroadcast`.
    dist = prior_distribution.IndependentMultivariateDistribution([
        backend.tfd.BatchBroadcast(
            backend.tfd.Deterministic(backend.np_float_dtype(1)), (2,)
        ),
        backend.tfd.BatchBroadcast(
            backend.tfd.Deterministic(backend.np_float_dtype(0)), (2,)
        ),
    ])
    with self.assertRaisesRegex(ValueError, 'ec_m was assigned a point mass'):
      prior_distribution.PriorDistribution(ec_m=dist)

  def test_batch_broadcast_independent_multivariate_deterministic_raises(self):
    # `tfd.BatchBroadcast` of a distribution that is not a `CompositeTensor`,
    # such as `IndependentMultivariateDistribution`, returns an instance of a
    # private base class of `tfd.BatchBroadcast`.
    dist = prior_distribution.IndependentMultivariateDistribution([
        backend.tfd.BatchBroadcast(
            backend.tfd.Deterministic(backend.np_float_dtype(1)), (1,)
        ),
        backend.tfd.BatchBroadcast(
            backend.tfd.Deterministic(backend.np_float_dtype(0)), (1,)
        ),
    ])
    with self.assertRaisesRegex(ValueError, 'ec_m was assigned a point mass'):
      prior_distribution.PriorDistribution(
          ec_m=backend.tfd.BatchBroadcast(dist, 2)
      )

  def test_broadcast_independent_multivariate_extreme_truncated_normal(self):
    # `broadcast` wraps each prior in `tfd.BatchBroadcast` and validates the
    # support again.
    prior = prior_distribution.PriorDistribution(
        ec_m=prior_distribution.IndependentMultivariateDistribution([
            backend.tfd.TruncatedNormal(
                backend.np_float_dtype(50),
                backend.np_float_dtype(0.5),
                backend.np_float_dtype(1),
                backend.np_float_dtype(51),
            ),
            backend.tfd.LogNormal(
                backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
            ),
        ]),
    )
    try:
      prior.broadcast(
          n_geos=_N_GEOS,
          n_media_channels=2,
          n_rf_channels=_N_RF_CHANNELS,
          n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
          n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
          n_controls=_N_CONTROLS,
          n_non_media_channels=_N_NON_MEDIA_CHANNELS,
          unique_sigma_for_each_geo=True,
          n_knots=_N_KNOTS,
          is_national=False,
          set_total_media_contribution_prior=False,
          kpi=1.0,
          total_spend=np.array([]),
      )
    except ValueError:
      self.fail(
          'Broadcasting an IndependentMultivariateDistribution with a'
          ' TruncatedNormal component with extreme bounds raised an'
          ' unexpected ValueError.'
      )

  def test_independent_multivariate_nested_batch_broadcast_component(self):
    # `IndependentMultivariateDistribution` wraps a scalar batch component in
    # another `tfd.BatchBroadcast`, so the component is wrapped twice.
    try:
      prior_distribution.PriorDistribution(
          ec_m=prior_distribution.IndependentMultivariateDistribution([
              backend.tfd.BatchBroadcast(
                  backend.tfd.TruncatedNormal(
                      backend.np_float_dtype(50),
                      backend.np_float_dtype(0.5),
                      backend.np_float_dtype(1),
                      backend.np_float_dtype(51),
                  ),
                  (),
              ),
              backend.tfd.LogNormal(
                  backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
              ),
          ]),
      )
    except ValueError:
      self.fail(
          'IndependentMultivariateDistribution with a BatchBroadcast'
          ' TruncatedNormal component with extreme bounds raised an'
          ' unexpected ValueError.'
      )

  def test_independent_multivariate_quantile_not_implemented_checks_others(
      self,
  ):

    class _NoQuantileDistribution(backend.tfd.Normal):

      def _quantile(self, value):
        raise NotImplementedError('Quantile is not implemented.')

    dist = prior_distribution.IndependentMultivariateDistribution([
        _NoQuantileDistribution(
            backend.np_float_dtype(0.5), backend.np_float_dtype(0.1)
        ),
        backend.tfd.Uniform(
            backend.np_float_dtype(0), backend.np_float_dtype(2)
        ),
    ])
    with self.assertWarnsRegex(
        UserWarning,
        'The prior distribution for alpha_m does not have a `quantile` method',
    ):
      with self.assertRaisesRegex(
          ValueError,
          'alpha_m .* allows values greater than the parameter maximum 1',
      ):
        prior_distribution.PriorDistribution(alpha_m=dist)

  def test_quantile_not_implemented_raises_warning(self):

    class _NoQuantileDistribution(backend.tfd.Normal):

      def _quantile(self, value):
        raise NotImplementedError('Quantile is not implemented.')

    with self.assertWarnsRegex(
        UserWarning,
        'The prior distribution for alpha_m does not have a `quantile` method',
    ):
      dist = _NoQuantileDistribution(
          backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
      )
      prior_distribution.PriorDistribution(alpha_m=dist)

  @parameterized.named_parameters(
      dict(
          testcase_name='mismatched_scalar_normal',
          param_name=c.KNOT_VALUES,
          get_mismatched_dist=lambda: backend.tfd.Normal(
              np.float32(0.0), np.float32(1.0)
          ),
      ),
      dict(
          testcase_name='mismatched_scalar_lognormal',
          param_name=c.ROI_M,
          get_mismatched_dist=lambda: backend.tfd.LogNormal(
              np.float32(0.2), np.float32(0.9)
          ),
      ),
      dict(
          testcase_name='mismatched_scalar_half_normal',
          param_name=c.BETA_M,
          get_mismatched_dist=lambda: backend.tfd.HalfNormal(np.float32(1.0)),
      ),
      dict(
          testcase_name='mismatched_scalar_uniform',
          param_name=c.ALPHA_M,
          get_mismatched_dist=lambda: backend.tfd.Uniform(
              np.float32(0.0), np.float32(1.0)
          ),
      ),
      dict(
          testcase_name='mismatched_scalar_deterministic',
          param_name=c.SLOPE_M,
          get_mismatched_dist=lambda: backend.tfd.Deterministic(
              np.float32(1.0)
          ),
      ),
      dict(
          testcase_name='mismatched_array_half_normal',
          param_name=c.BETA_M,
          get_mismatched_dist=lambda: backend.tfd.HalfNormal(
              np.array([0.2, 0.2], dtype=np.float32)
          ),
      ),
      dict(
          testcase_name='mismatched_array_uniform',
          param_name=c.ALPHA_M,
          get_mismatched_dist=lambda: backend.tfd.Uniform(
              np.array([0.1, 0.2], dtype=np.float32),
              np.array([0.8, 0.9], dtype=np.float32),
          ),
      ),
  )
  def test_prior_distribution_dtype_mismatch_raises_value_error(
      self,
      param_name: str,
      get_mismatched_dist: Callable[[], backend.tfd.Distribution],
  ):
    expected_dtype = backend.standardize_dtype(backend.float_dtype)
    if expected_dtype != 'float64':
      self.skipTest('Dtype mismatch validation runs in 64-bit environment.')

    mismatched_dist = get_mismatched_dist()
    with self.assertRaisesRegex(
        ValueError,
        f"The distribution for parameter '{param_name}' has dtype"
        r' float32, which does not match the expected backend'
        r' float dtype float64',
    ):
      prior_distribution.PriorDistribution(**{param_name: mismatched_dist})

  @parameterized.named_parameters(
      dict(
          testcase_name='matching_scalar_normal',
          param_name=c.KNOT_VALUES,
          get_dist=lambda: backend.tfd.Normal(
              backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
          ),
      ),
      dict(
          testcase_name='matching_scalar_lognormal',
          param_name=c.ROI_M,
          get_dist=lambda: backend.tfd.LogNormal(
              backend.np_float_dtype(0.2), backend.np_float_dtype(0.9)
          ),
      ),
      dict(
          testcase_name='matching_array_half_normal',
          param_name=c.BETA_M,
          get_dist=lambda: backend.tfd.HalfNormal(
              np.array([0.2, 0.2], dtype=backend.np_float_dtype)
          ),
      ),
  )
  def test_prior_distribution_matching_dtype_succeeds(
      self,
      param_name: str,
      get_dist: Callable[[], backend.tfd.Distribution],
  ):
    dist = get_dist()
    priors = prior_distribution.PriorDistribution(**{param_name: dist})
    self.assertEqual(getattr(priors, param_name), dist)


class PriorDistributionChangepointPriorsTest(test_utils.MeridianTestCase):

  def _broadcast(self, prior, **kwargs):
    return prior.broadcast(
        n_geos=_N_GEOS,
        n_media_channels=_N_MEDIA_CHANNELS,
        n_rf_channels=_N_RF_CHANNELS,
        n_organic_media_channels=_N_ORGANIC_MEDIA_CHANNELS,
        n_organic_rf_channels=_N_ORGANIC_RF_CHANNELS,
        n_controls=_N_CONTROLS,
        n_non_media_channels=_N_NON_MEDIA_CHANNELS,
        unique_sigma_for_each_geo=False,
        n_knots=_N_KNOTS,
        is_national=False,
        set_total_media_contribution_prior=False,
        kpi=1.0,
        total_spend=np.array([]),
        **kwargs,
    )

  def test_zeta_priors_are_the_last_fields(self):
    names = [
        f.name for f in dataclasses.fields(prior_distribution.PriorDistribution)
    ]
    self.assertEqual(names[-2:], [c.ZETA_M, c.ZETA_RF])

  def test_default_zeta_priors(self):
    prior = prior_distribution.PriorDistribution()
    for name in (c.ZETA_M, c.ZETA_RF):
      zeta = getattr(prior, name)
      self.assertIsInstance(zeta, backend.tfd.HalfNormal)
      test_utils.assert_allclose(zeta.scale, 0.5)
      self.assertEqual(zeta.name, name)

  @parameterized.parameters(c.ZETA_M, c.ZETA_RF)
  def test_negative_zeta_support_raises(self, name):
    with self.assertRaisesRegex(ValueError, f'{name} was assigned a prior'):
      prior_distribution.PriorDistribution(**{
          name: backend.tfd.Normal(
              backend.np_float_dtype(0.0), backend.np_float_dtype(1.0)
          )
      })

  def test_broadcast_shapes(self):
    zeta_m = backend.tfd.HalfNormal(
        np.array([0.3, 0.6], dtype=backend.np_float_dtype)
    )
    broadcast = self._broadcast(
        prior_distribution.PriorDistribution(zeta_m=zeta_m),
        n_changepoint_media_channels=2,
        n_changepoint_rf_channels=1,
    )
    self.assertEqual(broadcast.zeta_m.batch_shape, (2,))
    self.assertEqual(broadcast.zeta_rf.batch_shape, (1,))
    self.assertEqual(broadcast.roi_m.batch_shape, (_N_MEDIA_CHANNELS,))
    test_utils.assert_allclose(broadcast.zeta_m.distribution.scale, [0.3, 0.6])
    test_utils.assert_allclose(broadcast.zeta_rf.distribution.scale, 0.5)

  def test_broadcast_to_no_channels_with_changepoints(self):
    broadcast = self._broadcast(
        prior_distribution.PriorDistribution(),
        n_changepoint_media_channels=1,
        n_changepoint_rf_channels=0,
    )
    self.assertEqual(broadcast.zeta_m.batch_shape, (1,))
    self.assertEqual(broadcast.zeta_rf.batch_shape, (0,))

  def test_broadcast_without_changepoints_keeps_the_zeta_priors(self):
    # A custom prior whose length matches no number of channels: without
    # changepoints, it isn't broadcast or checked.
    zeta_m = backend.tfd.HalfNormal(
        np.array([0.3, 0.6], dtype=backend.np_float_dtype)
    )
    prior = prior_distribution.PriorDistribution(zeta_m=zeta_m)
    broadcast = self._broadcast(prior)
    self.assertIs(broadcast.zeta_m, zeta_m)
    self.assertIs(broadcast.zeta_rf, prior.zeta_rf)

  def test_broadcast_of_the_other_priors_ignores_changepoints(self):
    expected = self._broadcast(prior_distribution.PriorDistribution())
    broadcast = self._broadcast(
        prior_distribution.PriorDistribution(),
        n_changepoint_media_channels=1,
        n_changepoint_rf_channels=0,
    )
    for field in dataclasses.fields(prior_distribution.PriorDistribution):
      if field.name in c.CHANGEPOINT_PRIOR_PARAMETERS:
        continue
      self.assertTrue(
          prior_distribution.distributions_are_equal(
              getattr(broadcast, field.name), getattr(expected, field.name)
          ),
          msg=field.name,
      )

  @parameterized.named_parameters(
      ('media', c.ZETA_M, 'media', dict(n_changepoint_media_channels=3)),
      ('rf', c.ZETA_RF, 'RF', dict(n_changepoint_rf_channels=3)),
  )
  def test_broadcast_custom_zeta_length_mismatch_raises(
      self, name, channel_type, n_channels
  ):
    prior = prior_distribution.PriorDistribution(**{
        name: backend.tfd.HalfNormal(
            np.array([0.3, 0.6], dtype=backend.np_float_dtype)
        )
    })
    with self.assertRaisesRegex(
        ValueError,
        rf'Custom priors length \(2\) of `{name}` must match the number of'
        rf' {channel_type} channels with changepoints \(3\)',
    ):
      self._broadcast(prior, **n_channels)

  def test_setstate_fills_priors_added_after_pickling(self):
    prior = prior_distribution.PriorDistribution(
        zeta_m=backend.tfd.HalfNormal(backend.np_float_dtype(0.3))
    )
    # The state of a prior that was pickled before the zeta priors were added.
    state = prior.__getstate__()
    del state[c.ZETA_M]
    del state[c.ZETA_RF]
    restored = prior_distribution.PriorDistribution.__new__(
        prior_distribution.PriorDistribution
    )
    restored.__setstate__(state)
    default = prior_distribution.PriorDistribution()
    for field in dataclasses.fields(prior_distribution.PriorDistribution):
      self.assertTrue(
          prior_distribution.distributions_are_equal(
              getattr(restored, field.name), getattr(default, field.name)
          ),
          msg=field.name,
      )


class TestIndependentMultivariateDistribution(test_utils.MeridianTestCase):

  def test_parameter_properties(self):
    properties = (
        prior_distribution.IndependentMultivariateDistribution._parameter_properties(
            np.float32
        )
    )
    self.assertIn('distributions', properties)
    self.assertIsInstance(
        properties['distributions'], backend.util.BatchedComponentProperties
    )

  def test_contains_deterministic_fail(self):
    distributions = [
        backend.tfd.Normal(
            backend.np_float_dtype(0), backend.np_float_dtype(1)
        ),
        backend.tfd.Deterministic(backend.np_float_dtype(3.0)),
    ]

    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'IndependentMultivariateDistribution cannot contain `Deterministic` '
        'distributions. To implement a nearly deterministic element of this '
        'distribution, we recommend using `backend.tfd.Uniform` with a '
        'small range. For example to define a distribution that is nearly '
        '`Deterministic(1.0)`, use '
        '`tfp.distribution.Uniform(1.0 - 1e-9, 1.0 + 1e-9)`',
    ):
      _ = prior_distribution.IndependentMultivariateDistribution(distributions)

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
      )
  )
  def test_batch_shape_tensor(self, distributions):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)

    np.testing.assert_array_equal(
        distribution.batch_shape_tensor(), backend.to_tensor([3])
    )

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
          _INDEPENDENT_TEST_CASES['expected_distribution_batch_shapes'],
      )
  )
  def test_distribution_batch_shapes(
      self, distributions, expected_distribution_batch_shapes
  ):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)
    self.assertEqual(
        distribution._distribution_batch_shapes,
        expected_distribution_batch_shapes,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='scalar_sample',
          sample_kwargs=dict(),
          expected_shape=(2,),
      ),
      dict(
          testcase_name='three_sample',
          sample_kwargs=dict(sample_shape=3),
          expected_shape=(3, 2),
      ),
      dict(
          testcase_name='batch_sample_2d',
          sample_kwargs=dict(sample_shape=[2, 3]),
          expected_shape=(2, 3, 2),
      ),
  )
  def test_independent_bivariate_distribution_sample_shape(
      self,
      sample_kwargs: dict[str, Any],
      expected_shape: tuple[int, ...],
  ):
    distribution = prior_distribution.IndependentMultivariateDistribution([
        backend.tfd.Normal(
            backend.np_float_dtype(-10), backend.np_float_dtype(1)
        ),
        backend.tfd.Normal(
            backend.np_float_dtype(10), backend.np_float_dtype(1)
        ),
    ])
    sample = self.sample(distribution, **sample_kwargs)
    self.assertEqual(sample.shape, expected_shape)

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
          _INDEPENDENT_TEST_CASES['expected_quantile_0'],
      )
  )
  def test_independent_distribution_support_lower_bound(
      self, distributions, expected_quantile_0
  ):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)

    with self.subTest('0d'):
      lower_bound = distribution.quantile(0.0)
      np.testing.assert_allclose(lower_bound, expected_quantile_0, rtol=1e-5)

    with self.subTest('2d'):
      expected_2d = (expected_quantile_0, expected_quantile_0)
      lower_bound = distribution.quantile([[0.0], [0.0]])
      np.testing.assert_allclose(lower_bound, expected_2d, rtol=1e-5)

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
          _INDEPENDENT_TEST_CASES['expected_quantile_1'],
      )
  )
  def test_independent_distribution_support_upper_bound(
      self, distributions, expected_quantile_1
  ):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)
    with self.subTest('0d'):
      upper_bound = distribution.quantile(1.0)
      np.testing.assert_allclose(upper_bound, expected_quantile_1, rtol=1e-5)

    with self.subTest('2d'):
      expected_2d = (expected_quantile_1, expected_quantile_1)
      upper_bound = distribution.quantile([[1.0], [1.0]])
      np.testing.assert_allclose(upper_bound, expected_2d, rtol=1e-5)

  @parameterized.product(
      (
          dict(
              value=1.0,
              expected_broadcasted_value=np.array([1.0, 1.0, 1.0]),
          ),
          dict(
              value=[1.0],
              expected_broadcasted_value=np.array([1.0, 1.0, 1.0]),
          ),
          dict(
              value=[0.0, 0.5, 1.0],
              expected_broadcasted_value=np.array([0.0, 0.5, 1.0]),
          ),
          dict(
              value=[[0.0], [1.0]],
              expected_broadcasted_value=np.array(
                  [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
              ),
          ),
      ),
      distributions=_INDEPENDENT_TEST_CASES['distributions'],
  )
  def test_independent_distribution_broadcast_value(
      self,
      value,
      expected_broadcasted_value,
      distributions,
  ):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)
    broadcasted_value = distribution._broadcast_value(value)
    np.testing.assert_array_equal(
        broadcasted_value.shape, expected_broadcasted_value.shape
    )

    np.testing.assert_array_equal(broadcasted_value, expected_broadcasted_value)

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
          _INDEPENDENT_TEST_CASES['expected_log_prob'],
      )
  )
  def test_independent_distributions_log_prob(
      self, distributions, expected_log_prob
  ):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)

    value = [
        [-1.0, -1.0, -1.0],
        [-0.5, 0.5, 1.5],
        [0.5, 1.5, 2.5],
        [1.5, 2.5, 3.5],
        [10, 10, 10],
    ]

    with self.subTest('2d'):
      log_prob = distribution.log_prob(value)
      np.testing.assert_allclose(log_prob, expected_log_prob, rtol=1e-5)

    with self.subTest('3d'):
      log_prob = distribution.log_prob([value])
      np.testing.assert_allclose(log_prob, (expected_log_prob,), rtol=1e-5)

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
          _INDEPENDENT_TEST_CASES['expected_log_cdf'],
      )
  )
  def test_independent_distributions_log_cdf(
      self, distributions, expected_log_cdf
  ):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)
    value = [
        [-1.0, -1.0, -1.0],
        [-0.5, 0.5, 1.5],
        [0.5, 1.5, 2.5],
        [1.5, 2.5, 3.5],
        [100.0, 100.0, 100.0],
    ]

    with self.subTest('2d'):
      log_cdf = distribution.log_cdf(value)
      test_utils.assert_allclose(log_cdf, expected_log_cdf, rtol=1e-5)

    with self.subTest('3d'):
      log_cdf = distribution.log_cdf([value])
      test_utils.assert_allclose(log_cdf, (expected_log_cdf,), rtol=1e-5)

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
          _INDEPENDENT_TEST_CASES['expected_mean'],
      )
  )
  def test_independent_distributions_mean(self, distributions, expected_mean):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)
    mean = distribution.mean()
    np.testing.assert_allclose(mean, expected_mean, rtol=1e-5)

  @parameterized.named_parameters(
      *zip(
          _INDEPENDENT_TEST_CASES['name'],
          _INDEPENDENT_TEST_CASES['distributions'],
          _INDEPENDENT_TEST_CASES['expected_variance'],
      )
  )
  def test_independent_distributions_variance(
      self, distributions, expected_variance
  ):
    dists = [d() for d in distributions]
    distribution = prior_distribution.IndependentMultivariateDistribution(dists)
    variance = distribution.variance()
    np.testing.assert_allclose(variance, expected_variance, rtol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='identical_components',
          loc_scale_pairs=((0.2, 0.9), (0.2, 0.9)),
      ),
      dict(
          testcase_name='different_components',
          loc_scale_pairs=((0.2, 0.9), (1.0, 0.5)),
      ),
  )
  def test_sample_components_are_independent(self, loc_scale_pairs):
    distribution = prior_distribution.IndependentMultivariateDistribution([
        backend.tfd.LogNormal(
            backend.np_float_dtype(loc), backend.np_float_dtype(scale)
        )
        for loc, scale in loc_scale_pairs
    ])
    # Use a stateless seed from `RNGHandler`, as the prior sampler does.
    seed = backend.RNGHandler(42).get_next_seed()

    draws = np.asarray(distribution.sample(1000, seed=seed))

    log_draws = np.log(draws)
    corr = np.corrcoef(log_draws[:, 0], log_draws[:, 1])[0, 1]
    self.assertLess(abs(corr), 0.2)


class TestLognormalDistFromMeanStd(test_utils.MeridianTestCase):

  @parameterized.product(
      mean=(1.0, 2.0, 3.0),
      std=(1.0, 2.0, 3.0),
      input_type=(float, int, backend.np_float_dtype, backend.to_tensor),
  )
  def test_correct_mean_std_scalar(self, mean, std, input_type):
    mean = input_type(mean)
    std = input_type(std)

    dist = prior_distribution.lognormal_dist_from_mean_std(mean, std)

    np.testing.assert_allclose(dist.mean(), mean, rtol=1e-5)
    np.testing.assert_allclose(dist.stddev(), std, rtol=1e-5)

  @parameterized.product(
      mean=(
          (1.0,),
          (
              1.0,
              2.0,
          ),
      ),
      std=(
          (2.0,),
          (
              2.0,
              3.0,
          ),
      ),
      input_type=(tuple, list, np.array, backend.to_tensor),
  )
  def test_correct_mean_std_array(self, mean, std, input_type):
    mean = input_type(mean)
    std = input_type(std)

    dist = prior_distribution.lognormal_dist_from_mean_std(mean, std)

    expected_len = max(len(mean), len(std))
    expected_mean = np.broadcast_to(mean, expected_len)
    expected_std = np.broadcast_to(std, expected_len)

    np.testing.assert_allclose(dist.mean(), expected_mean, rtol=1e-5)
    np.testing.assert_allclose(dist.stddev(), expected_std, rtol=1e-5)


class TestLognormalDistFromRange(parameterized.TestCase):

  @parameterized.product(
      (
          dict(low=0.1, high=1.0),
          dict(low=1.0, high=10.0),
      ),
      mass_percent=(0.1, 0.8, 0.9, 0.95),
      input_type=(float, backend.np_float_dtype, backend.to_tensor),
  )
  def test_correct_quantile_scalar(
      self,
      low,
      high,
      mass_percent,
      input_type,
  ):
    low = input_type(low)
    high = input_type(high)

    dist = prior_distribution.lognormal_dist_from_range(low, high, mass_percent)

    mass_lower = 0.5 - mass_percent / 2
    mass_upper = 0.5 + mass_percent / 2

    np.testing.assert_allclose(dist.quantile(mass_lower), low, rtol=1e-5)
    np.testing.assert_allclose(dist.quantile(mass_upper), high, rtol=1e-5)

  @parameterized.product(
      (
          dict(low=0.1, high=(1.0,)),
          dict(low=0.1, high=(1.0, 2.0, 3.0)),
          dict(low=(0.1,), high=(1.0,)),
          dict(low=(0.1,), high=(1.0, 2.0, 3.0)),
          dict(low=(0.1,), high=1.0),
          dict(low=(0.1, 0.2, 0.3), high=1.0),
          dict(low=(0.1, 0.2, 0.3), high=(1.0,)),
          dict(low=(0.1, 0.2, 0.3), high=(1.0, 2.0, 3.0)),
      ),
      mass_percent=(0.1, 0.8, 0.9, (0.95,), (0.8, 0.9, 0.95)),
      input_type=(tuple, list, np.array, backend.to_tensor),
  )
  def test_correct_quantile_array(
      self,
      low,
      high,
      mass_percent,
      input_type,
  ):

    low = input_type(low) if isinstance(low, Iterable) else low
    high = input_type(high) if isinstance(high, Iterable) else high
    mass_percent = (
        input_type(mass_percent)
        if isinstance(mass_percent, Iterable)
        else mass_percent
    )

    expected_len = 1

    for var in (low, high, mass_percent):
      try:
        expected_len = max(expected_len, len(var))
      except TypeError:
        pass

    expected_low = np.broadcast_to(low, expected_len)
    expected_high = np.broadcast_to(high, expected_len)

    dist = prior_distribution.lognormal_dist_from_range(
        low, high, mass_percent=mass_percent
    )

    mass_lower = 0.5 - (np.asarray(mass_percent) / 2)
    mass_upper = 0.5 + (np.asarray(mass_percent) / 2)

    np.testing.assert_allclose(
        dist.quantile(mass_lower), expected_low, rtol=1e-5
    )
    np.testing.assert_allclose(
        dist.quantile(mass_upper), expected_high, rtol=1e-5
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='low_negative',
          low=-0.1,
          high=0.5,
      ),
      dict(
          testcase_name='low_zero',
          low=0.0,
          high=0.5,
      ),
      dict(
          testcase_name='high_less_than_low',
          low=1.0,
          high=0.5,
      ),
      dict(
          testcase_name='array_low_negative',
          low=(-0.1, 0.1),
          high=0.5,
      ),
      dict(
          testcase_name='array_low_zero',
          low=(0.0, 0.1),
          high=0.5,
      ),
      dict(
          testcase_name='array_high_less_than_low',
          low=(0.5, 1.0),
          high=(1.0, 0.75),
      ),
  )
  def test_out_of_bounds_low_high_raises_error(self, low, high):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "'low' and 'high' values must be positive and satisfy high > low.",
    ):
      _ = prior_distribution.lognormal_dist_from_range(low, high)

  @parameterized.named_parameters(
      dict(
          testcase_name='negative',
          mass_percent=-0.1,
      ),
      dict(
          testcase_name='greater_than_1',
          mass_percent=1.1,
      ),
      dict(
          testcase_name='array_negative',
          mass_percent=(-0.1, 0.5),
      ),
      dict(
          testcase_name='array_greater_than_1',
          mass_percent=(1.1, 0.5),
      ),
  )
  def test_out_of_bounds_mass_percent_raises_error(self, mass_percent):
    with self.assertRaisesWithLiteralMatch(
        ValueError, "'mass_percent' values must be between 0 and 1, exclusive."
    ):
      _ = prior_distribution.lognormal_dist_from_range(
          1.0, 2.0, mass_percent=mass_percent
      )


if __name__ == '__main__':
  absltest.main()
