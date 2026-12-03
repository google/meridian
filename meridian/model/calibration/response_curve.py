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

"""Response curve calibration logic for Meridian."""

from __future__ import annotations

import dataclasses
import math
import numbers
from typing import Any

from meridian import backend
from meridian import constants
from meridian.model.calibration import constants as calibration_constants
import numpy as np

__all__ = [
    "ChannelSpec",
]

# Default (fixed) Hill slope.
DEFAULT_SLOPE = 1.0

# Stand-in for the ends of the real line when probing a prior's support. Large
# enough that any realistic shift of the support is negligible next to it, yet
# finite in float32.
_SUPPORT_PROBE_MAGNITUDE = 1e30


def _default_sigma_model_prior() -> backend.tfd.Distribution:
  return backend.tfd.HalfNormal(
      backend.np_float_dtype(0.05), name=calibration_constants.SIGMA_MODEL
  )


def _default_eta_exp_prior() -> backend.tfd.Distribution:
  return backend.tfd.HalfNormal(
      backend.np_float_dtype(0.3), name=calibration_constants.ETA_EXP
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ChannelSpec:
  """Priors and response function settings of one calibrated channel.

  Per-arm intercepts are not modeled: the experiment covariance and
  `sigma_model` account for counterfactual estimation error and model misfit.

  Attributes:
    channel_name: Name of the channel.
    total_spend: The channel's spend `C_m` in the Meridian model: its total
      spend, or its spend over `roi_calibration_period` when that is set.
    roi_calibration_period: Optional mask over Meridian's media time periods
      marking the channel's ROI calibration period, as compiled from the
      Meridian `ModelSpec.roi_calibration`. `ROI_m` then measures media
      executed during this period, matching Meridian's `roi_m` definition.
      `None` (default) uses all periods.
    roi_prior: Prior on `ROI_m`. Default is Meridian's default `roi_m` prior.
    ec_prior: Prior on `ec_m`. Default is Meridian's default `ec_m` prior.
    alpha_prior: Prior on `alpha_m`. Default is Meridian's default `alpha_m`
      prior.
    sigma_model_prior: Prior on `sigma_model`, the standard deviation of the
      model misfit term in Meridian's standardized per-capita KPI units. Only
      used when the channel has at least one time series experiment;
      `sigma_model` is fixed at 0 otherwise. Must be a continuous distribution
      on the non-negative reals. Default is `HalfNormal(0.05)`.
    eta_exp_prior: Prior on `eta_exp`, the standard deviation of the
      log-scale experiment effects: `kappa_e = exp(eta_exp * z_e)` with
      `z_e ~ Normal(0, 1)`. Only used when random effects are enabled. Must be
      a continuous distribution on the non-negative reals. Default is
      `HalfNormal(0.3)`.
    use_random_effects: If True and at least two experiments are registered,
      `kappa_e` is a log-normal random effect as described for
      `eta_exp_prior` (with a single experiment, falls back to `kappa_e = 1`
      with a warning); otherwise `kappa_e = 1` (complete pooling across
      experiments).
    slope: Fixed Hill slope `slope_m`.
    adstock_decay_spec: `'geometric'` or `'binomial'`.
    max_lag: Maximum adstock lag in Meridian time periods.
    hill_before_adstock: Whether Hill is applied before adstock.
  """

  channel_name: str
  total_spend: float
  roi_calibration_period: tuple[bool, ...] | None = None
  roi_prior: backend.tfd.Distribution = dataclasses.field(
      default_factory=lambda: calibration_constants.get_default_prior().roi_m
  )
  ec_prior: backend.tfd.Distribution = dataclasses.field(
      default_factory=lambda: calibration_constants.get_default_prior().ec_m
  )
  alpha_prior: backend.tfd.Distribution = dataclasses.field(
      default_factory=lambda: calibration_constants.get_default_prior().alpha_m
  )
  sigma_model_prior: backend.tfd.Distribution = dataclasses.field(
      default_factory=_default_sigma_model_prior
  )
  eta_exp_prior: backend.tfd.Distribution = dataclasses.field(
      default_factory=_default_eta_exp_prior
  )
  use_random_effects: bool = False
  slope: float = DEFAULT_SLOPE
  adstock_decay_spec: str = constants.GEOMETRIC_DECAY
  max_lag: int = constants.DEFAULT_MAX_LAG
  hill_before_adstock: bool = False

  def __post_init__(self) -> None:
    if self.roi_calibration_period is not None:
      period = tuple(
          bool(in_period) for in_period in self.roi_calibration_period
      )
      if not any(period):
        raise ValueError(
            "roi_calibration_period must include at least one period for"
            f" channel {self.channel_name!r}."
        )
      object.__setattr__(
          self, calibration_constants.ROI_CALIBRATION_PERIOD, period
      )
    for name in (
        calibration_constants.TOTAL_SPEND,
        calibration_constants.SLOPE,
    ):
      value = getattr(self, name)
      if not _is_positive_finite_number(value):
        raise ValueError(
            f"{name} must be a positive finite number. Got: {value!r} for"
            f" channel {self.channel_name!r}."
        )
    for name in calibration_constants.CHANNEL_SPEC_PRIORS:
      _validate_scalar_prior(name, getattr(self, name), self.channel_name)
    for name in calibration_constants.CHANNEL_SPEC_NON_NEGATIVE_PRIORS:
      if not _has_non_negative_support(getattr(self, name)):
        raise ValueError(
            f"{name} must be a continuous distribution on the non-negative"
            f" reals for channel {self.channel_name!r}."
        )
    if (
        not isinstance(self.adstock_decay_spec, str)
        or self.adstock_decay_spec not in constants.ADSTOCK_DECAY_FUNCTIONS
    ):
      raise ValueError(
          f"Invalid 'adstock_decay_spec': {self.adstock_decay_spec!r} for"
          f" channel {self.channel_name!r}. Valid options are:"
          f" {sorted(constants.ADSTOCK_DECAY_FUNCTIONS)}."
      )
    if (
        not isinstance(self.max_lag, int)
        or isinstance(self.max_lag, bool)
        or self.max_lag < 0
    ):
      raise ValueError(
          f"'max_lag' must be a non-negative integer. Got: {self.max_lag!r}"
      )


def _is_positive_finite_number(value: Any) -> bool:
  """Whether `value` is a positive finite real number (not a bool)."""
  if not isinstance(value, numbers.Real) or isinstance(value, bool):
    return False
  number = float(value)
  return math.isfinite(number) and number > 0.0


def _validate_scalar_prior(
    name: str, prior: Any, channel_name: str
) -> None:
  """Raises if `prior` is not a scalar `tfd.Distribution`."""
  if not isinstance(prior, backend.tfd.Distribution):
    raise TypeError(
        f"{name} must be a `tfd.Distribution`. Got: {prior!r} for channel"
        f" {channel_name!r}."
    )
  batch_shape = prior.batch_shape.as_list()
  event_shape = prior.event_shape.as_list()
  if batch_shape or event_shape:
    raise ValueError(
        f"{name} must be a scalar distribution for channel {channel_name!r}."
        f" Got batch shape {batch_shape} and event shape {event_shape}."
    )


def _has_non_negative_support(prior: backend.tfd.Distribution) -> bool:
  """Whether `prior` is continuous with support on the non-negative reals.

  Checked through the distribution's default event space bijector, which the
  sampler uses. It maps the real line monotonically onto the support (it may
  be increasing or decreasing), so its images of both ends of the real line
  are the ends of the support.

  Args:
    prior: A scalar distribution.

  Returns:
    False if the distribution has no scalar event space bijector (e.g. it is
    discrete or a point mass such as `tfd.Deterministic`) or its support
    extends below zero.
  """
  try:
    bijector = prior.experimental_default_event_space_bijector()
  except NotImplementedError:
    return False
  if bijector is None:
    return False
  # Point masses have an empty unconstrained space, which the sampler cannot
  # explore and on which `forward` of a scalar fails.
  if bijector.inverse_event_shape(prior.event_shape).as_list():
    return False
  ends = bijector.forward(
      backend.to_tensor(
          [-_SUPPORT_PROBE_MAGNITUDE, _SUPPORT_PROBE_MAGNITUDE],
          dtype=prior.dtype,
      )
  )
  return bool(np.all(np.asarray(ends) >= 0.0))
