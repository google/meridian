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

"""Constants specific to Meridian calibration module."""

from meridian.model import prior_distribution

# Constants for prior builder input argument names.
GEOX_RESULTS = "geox_results"
POINT_ESTIMATES = "point_estimates"
STANDARD_ERRORS = "standard_errors"
EXPERIMENT_KPI_TYPES = "experiment_kpi_types"
EXPERIMENT_TOTAL_SPENDS = "experiment_total_spends"
EXPERIMENT_START_DATES = "experiment_start_dates"
EXPERIMENT_END_DATES = "experiment_end_dates"
POINT_ESTIMATE_ADJUSTMENTS = "point_estimate_adjustments"
STANDARD_ERROR_ADJUSTMENTS = "standard_error_adjustments"

# Response curve calibration builder arguments that can be set per channel.
# Each is also a field of `response_curve.ChannelSpec`.
ROI_PRIOR = "roi_prior"
EC_PRIOR = "ec_prior"
ALPHA_PRIOR = "alpha_prior"
SIGMA_MODEL_PRIOR = "sigma_model_prior"
ETA_EXP_PRIOR = "eta_exp_prior"
SLOPE = "slope"
ADSTOCK_DECAY_SPEC = "adstock_decay_spec"

# Other `response_curve.ChannelSpec` fields.
TOTAL_SPEND = "total_spend"
ROI_CALIBRATION_PERIOD = "roi_calibration_period"

# `response_curve.ChannelSpec` prior fields, all scalar distributions.
CHANNEL_SPEC_PRIORS = (
    ROI_PRIOR,
    EC_PRIOR,
    ALPHA_PRIOR,
    SIGMA_MODEL_PRIOR,
    ETA_EXP_PRIOR,
)
# `response_curve.ChannelSpec` prior fields with non-negative support.
CHANNEL_SPEC_NON_NEGATIVE_PRIORS = (SIGMA_MODEL_PRIOR, ETA_EXP_PRIOR)

# Response curve calibration model parameter names.
SIGMA_MODEL = "sigma_model"
ETA_EXP = "eta_exp"


def get_default_prior() -> prior_distribution.PriorDistribution:
  """Returns the default prior distribution."""
  return prior_distribution.PriorDistribution()


# The default alpha parameter used in duration adjustments.
DEFAULT_ALPHA = 0.5

# The Z-score multiplier for a 95% confidence interval.
CONFIDENCE_LEVEL_Z_SCORE_95 = 1.96
