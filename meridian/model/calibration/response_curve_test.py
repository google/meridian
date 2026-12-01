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

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from meridian import backend
from meridian import constants
from meridian.model.calibration import response_curve


class ChannelSpecTest(parameterized.TestCase):

  def test_defaults(self):
    spec = response_curve.ChannelSpec(channel_name="Search", total_spend=10.0)
    self.assertIsInstance(spec.roi_prior, backend.tfd.LogNormal)
    self.assertEqual(spec.roi_prior.name, constants.ROI_M)
    self.assertIsInstance(spec.ec_prior, backend.tfd.TruncatedNormal)
    self.assertIsInstance(spec.alpha_prior, backend.tfd.Uniform)
    self.assertEqual(spec.slope, response_curve.DEFAULT_SLOPE)
    self.assertIsInstance(spec.sigma_model_prior, backend.tfd.HalfNormal)
    self.assertAlmostEqual(float(spec.sigma_model_prior.scale), 0.05)
    self.assertEqual(spec.sigma_model_prior.name, "sigma_model")
    self.assertIsInstance(spec.eta_exp_prior, backend.tfd.HalfNormal)
    self.assertAlmostEqual(float(spec.eta_exp_prior.scale), 0.3)
    self.assertEqual(spec.eta_exp_prior.name, "eta_exp")
    self.assertEqual(spec.adstock_decay_spec, constants.GEOMETRIC_DECAY)
    self.assertIsNone(spec.roi_calibration_period)

  @parameterized.named_parameters(
      ("zero_spend", {"total_spend": 0.0}, "total_spend"),
      ("infinite_spend", {"total_spend": float("inf")}, "total_spend"),
      ("negative_slope", {"slope": -1.0}, "slope"),
      ("nan_slope", {"slope": float("nan")}, "slope"),
      ("bool_slope", {"slope": True}, "slope"),
      ("bad_decay", {"adstock_decay_spec": "linear"}, "adstock_decay_spec"),
      ("negative_max_lag", {"max_lag": -1}, "max_lag"),
      ("bool_max_lag", {"max_lag": True}, "max_lag"),
      ("float_max_lag", {"max_lag": 2.0}, "max_lag"),
      (
          "empty_calibration_period",
          {"roi_calibration_period": (False, False)},
          "roi_calibration_period",
      ),
  )
  def test_invalid_values_raise(self, overrides, message):
    kwargs: dict[str, Any] = {
        "channel_name": "Search",
        "total_spend": 10.0,
    } | overrides
    with self.assertRaisesRegex(ValueError, message):
      response_curve.ChannelSpec(**kwargs)

  # Distributions are built inside the test: JAX cannot run at import time.
  @parameterized.named_parameters(
      (
          "batched_roi_prior",
          "roi_prior",
          lambda: backend.tfd.LogNormal([0.2, 0.3], 0.9),
          "roi_prior must be a scalar",
      ),
      (
          "negative_support_sigma_model_prior",
          "sigma_model_prior",
          lambda: backend.tfd.Normal(0.0, 0.05),
          "sigma_model_prior must be a continuous distribution",
      ),
      (
          "negative_support_eta_exp_prior",
          "eta_exp_prior",
          lambda: backend.tfd.TruncatedNormal(0.0, 0.3, -1.0, 1.0),
          "eta_exp_prior must be a continuous distribution",
      ),
      (
          "discrete_sigma_model_prior",
          "sigma_model_prior",
          lambda: backend.tfd.Poisson(1.0),
          "sigma_model_prior must be a continuous distribution",
      ),
      (
          "point_mass_sigma_model_prior",
          "sigma_model_prior",
          lambda: backend.tfd.Deterministic(0.0),
          "sigma_model_prior must be a continuous distribution",
      ),
      (
          "shifted_down_eta_exp_prior",
          "eta_exp_prior",
          lambda: backend.tfd.TransformedDistribution(
              backend.tfd.InverseGamma(2.0, 1.0), backend.bijectors.Shift(-1.0)
          ),
          "eta_exp_prior must be a continuous distribution",
      ),
      (
          "negated_eta_exp_prior",
          "eta_exp_prior",
          lambda: backend.tfd.TransformedDistribution(
              backend.tfd.HalfNormal(1.0), backend.bijectors.Scale(-1.0)
          ),
          "eta_exp_prior must be a continuous distribution",
      ),
      (
          "shifted_up_real_line_sigma_model_prior",
          "sigma_model_prior",
          lambda: backend.tfd.TransformedDistribution(
              backend.tfd.Normal(0.0, 1.0), backend.bijectors.Shift(2000.0)
          ),
          "sigma_model_prior must be a continuous distribution",
      ),
  )
  def test_invalid_prior_raises(self, field_name, make_prior, message):
    kwargs: dict[str, Any] = {
        "channel_name": "Search",
        "total_spend": 10.0,
        field_name: make_prior(),
    }
    with self.assertRaisesRegex(ValueError, message):
      response_curve.ChannelSpec(**kwargs)

  @parameterized.product(
      field_name=(
          "roi_prior",
          "ec_prior",
          "alpha_prior",
          "sigma_model_prior",
          "eta_exp_prior",
      ),
      value=(0.1, None),
  )
  def test_non_distribution_prior_raises(self, field_name, value):
    kwargs: dict[str, Any] = {
        "channel_name": "Search",
        "total_spend": 10.0,
        field_name: value,
    }
    with self.assertRaisesRegex(TypeError, field_name):
      response_curve.ChannelSpec(**kwargs)

  # Distributions are built inside the test: JAX cannot run at import time.
  @parameterized.named_parameters(
      ("half_cauchy", lambda: backend.tfd.HalfCauchy(0.0, 0.1)),
      ("exponential", lambda: backend.tfd.Exponential(5.0)),
      ("log_normal", lambda: backend.tfd.LogNormal(-2.0, 0.5)),
      ("gamma", lambda: backend.tfd.Gamma(2.0, 20.0)),
      ("positive_uniform", lambda: backend.tfd.Uniform(0.0, 1.0)),
      (
          "shifted_up_half_normal",
          lambda: backend.tfd.TransformedDistribution(
              backend.tfd.HalfNormal(0.1), backend.bijectors.Shift(0.5)
          ),
      ),
  )
  def test_non_negative_priors_are_accepted(self, make_prior):
    sigma_model_prior = make_prior()
    eta_exp_prior = make_prior()
    spec = response_curve.ChannelSpec(
        channel_name="Search",
        total_spend=10.0,
        sigma_model_prior=sigma_model_prior,
        eta_exp_prior=eta_exp_prior,
        slope=2,
    )
    self.assertIs(spec.sigma_model_prior, sigma_model_prior)
    self.assertIs(spec.eta_exp_prior, eta_exp_prior)


if __name__ == "__main__":
  absltest.main()
