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

"""Public experiment data structures for Meridian's calibration framework.

This is the public module for calibration dataclasses such as `CalibrationData`
and `CalibrationOutput`. `meridian.model.calibration.base.CalibrationData` and
`meridian.model.calibration.base.CalibrationOutput` are deprecated aliases that
emit a `DeprecationWarning`.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import datetime
import enum
import warnings

from meridian import backend
from meridian import constants
from meridian.model.calibration import constants as calibration_constants

__all__ = [
    "CalibratedExperiment",
    "CalibrationData",
    "CalibrationOutput",
    "ExperimentInfo",
    "ExperimentResult",
    "SourceType",
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExperimentResult:
  """The experiment result used for calibration.

  Attributes:
    point_estimate: The point estimate of the incrementality experiment result
      (e.g. ROI or IKPC).
    standard_error: The uncertainty of the incrementality experiment result.
      Must be positive.

  Raises:
    ValueError: If the experiment shows statistically significant negative lift
      as determined by the 95% confidence interval having a negative upper
      bound or if the standard error is not positive.
  """

  point_estimate: float
  standard_error: float

  def __post_init__(self) -> None:
    if self.standard_error is None or self.standard_error <= 0.0:
      raise ValueError(
          f"Standard error must be positive. Got: {self.standard_error}"
      )

    ci_upper_bound = (
        self.point_estimate
        + calibration_constants.CONFIDENCE_LEVEL_Z_SCORE_95
        * self.standard_error
    )
    if ci_upper_bound < 0.0:
      raise ValueError(
          "The experiment shows statistically significant negative lift:"
          " the 95% confidence interval has a negative upper bound "
          f" ({ci_upper_bound:.4f})."
      )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExperimentInfo:
  """Incrementality experiment metadata for calibration.

  Attributes:
    total_spend: The total spend covered by the incrementality experiment.
    experiment_start_date: The start date of the incrementality experiment. The
      first day the experiment was active.
    experiment_end_date: The end date of the incrementality experiment. The last
      day the experiment was active.
  """

  total_spend: float
  experiment_start_date: datetime.date
  experiment_end_date: datetime.date

  def __post_init__(self) -> None:
    if self.total_spend is None or self.total_spend <= 0.0:
      raise ValueError(f"Total spend must be positive. Got: {self.total_spend}")
    if self.experiment_start_date >= self.experiment_end_date:
      raise ValueError(
          "Experiment start date must be before the experiment end date."
      )
    if self.experiment_end_date > datetime.date.today():
      warnings.warn(
          f"Experiment end date ({self.experiment_end_date}) is in the future. "
          "Calibration results using incomplete experiments may be unreliable "
          "or incorrect.",
          UserWarning,
      )

  @property
  def avg_daily_spend(self) -> float:
    """Returns the average spend per day of the experiment."""
    days = (self.experiment_end_date - self.experiment_start_date).days
    if days <= 0:
      raise ValueError(
          "Experiment duration must be at least 1 day. Got starting date"
          f" {self.experiment_start_date} and ending date"
          f" {self.experiment_end_date}."
      )
    return self.total_spend / days


class SourceType(enum.StrEnum):
  """Source type representing the origin of the calibration experiment."""

  MERIDIAN_GEOX = "MeridianGeoX"
  GENERIC = "Generic"


@dataclasses.dataclass(kw_only=True)
class CalibrationData:
  """Calibration input data structure for all incrementality experiment sources.

  Attributes:
    experiment_result: The `ExperimentResult` containing point estimate and
      standard error.
    experiment_info: The `ExperimentInfo` containing experiment details for
      calibration.
    point_estimate_adjustment: The optional point estimate (gamma) adjustment.
    standard_error_adjustment: The optional standard error (tau) adjustment.
    source_type: Source type representing the origin of the calibration
      experiment. Default is `SourceType.GENERIC`.
  """

  experiment_result: ExperimentResult
  experiment_info: ExperimentInfo
  point_estimate_adjustment: float | None = None
  standard_error_adjustment: float | None = None
  source_type: SourceType = SourceType.GENERIC


@dataclasses.dataclass(frozen=True, kw_only=True)
class CalibratedExperiment:
  """Calibration metrics and adjustments for a single experiment.

  Attributes:
    source_type: Source type representing the origin of the calibration
      experiment.
    raw_experiment_result: Experiment result before adjustments.
    adjusted_experiment_result: Experiment result after adjustments.
    tau_spend: Spend standard error adjustment.
    tau_recency: Recency standard error adjustment.
    tau_duration: Duration standard error adjustment.
    gamma_duration: Duration point estimate adjustment.
    user_point_estimate_adjustment: User-specified point estimate adjustment, or
      None.
    user_standard_error_adjustment: User-specified standard error adjustment, or
      None.
  """

  source_type: SourceType
  raw_experiment_result: ExperimentResult
  adjusted_experiment_result: ExperimentResult
  tau_spend: float
  tau_recency: float
  tau_duration: float
  gamma_duration: float
  user_point_estimate_adjustment: float | None = None
  user_standard_error_adjustment: float | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class CalibrationOutput:
  """Outputs and diagnostics for a channel's prior calibration.

  Attributes:
    channel_name: Name of the channel.
    experiments: A sequence of calibrated experiments.
    baseline_prior: The baseline prior distribution, or None.
    intermediary_prior: The prior distribution before parameterization.
    adstock_decay_spec: The adstock decay specification used during calibration.
      Default is 'geometric'.
    max_lag: The maximum lag value used during calibration. Default is 8.
  """

  channel_name: str
  experiments: Sequence[CalibratedExperiment] = dataclasses.field(
      default_factory=list
  )
  baseline_prior: backend.tfd.Distribution | None = None
  intermediary_prior: backend.tfd.Distribution
  adstock_decay_spec: str = constants.GEOMETRIC_DECAY
  max_lag: int = constants.DEFAULT_MAX_LAG
