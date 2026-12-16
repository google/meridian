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

"""Base structures for Meridian's calibration framework."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
from typing import Any, TYPE_CHECKING
import warnings

from meridian import backend
from meridian import constants
from meridian.model import prior_distribution
from meridian.model.calibration import constants as calibration_constants
from meridian.model.calibration import experiments
from meridian.model.calibration import roi

__all__ = [
    "CalibratedDistribution",
    "CalibratedExperiment",
    "CalibratedPriors",
    "CalibrationInput",
    "CalibrationRegistry",
    "CalibrationRegistryResult",
    "ExperimentInfo",
    "ExperimentResult",
    "SourceType",
]

# Re-exported from `experiments`, which `roi` imports instead of this module to
# avoid an import cycle.
CalibratedExperiment = experiments.CalibratedExperiment
ExperimentInfo = experiments.ExperimentInfo
ExperimentResult = experiments.ExperimentResult
SourceType = experiments.SourceType

if TYPE_CHECKING:
  CalibrationData = experiments.CalibrationData
  CalibrationOutput = experiments.CalibrationOutput
else:
  _DEPRECATED_EXPERIMENTS_ALIASES: Mapping[str, type[Any]] = {
      "CalibrationData": experiments.CalibrationData,
      "CalibrationOutput": experiments.CalibrationOutput,
  }

  def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    if name in _DEPRECATED_EXPERIMENTS_ALIASES:
      warnings.warn(
          f"`meridian.model.calibration.base.{name}` is deprecated and will be"
          " removed in a future version. Use"
          f" `meridian.model.calibration.experiments.{name}` instead.",
          DeprecationWarning,
          stacklevel=2,
      )
      return _DEPRECATED_EXPERIMENTS_ALIASES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclasses.dataclass(kw_only=True)
class CalibrationInput:
  """Channel-level container composing one or more incrementality experiment sources.

  Attributes:
    channel_name: Name of the channel for which the calibration information is
      associated.
    total_spend: The total spend of the channel in the Meridian model.
    baseline_prior: The `tfd.Distribution` representing the baseline prior for
      the KPI. If provided, the baseline prior will regularize the
      incrementality experiment results. Default is None. If None, an improper
      uniform distribution over the positive real numbers is used.
    adstock_decay_spec: Adstock decay specification used in duration
      adjustments. This can be either `'geometric'` or `'binomial'`, or a
      Mapping from channel name to the decay function string. Default is
      `'geometric'`.
    alpha: The decay rate parameter (between 0 and 1 inclusive) used for
      duration adjustments. It determines the proportion of the total media
      effect captured during the experiment window. This can be either a float
      or a Mapping from channel name to float. Default is `0.5`.
  """

  channel_name: str
  total_spend: float
  baseline_prior: backend.tfd.Distribution | None = None
  adstock_decay_spec: str = constants.GEOMETRIC_DECAY
  alpha: float = calibration_constants.DEFAULT_ALPHA
  _configs: list[experiments.CalibrationData] = dataclasses.field(
      default_factory=list, init=False, repr=False
  )

  def __post_init__(self) -> None:
    if self.total_spend is None:
      raise ValueError("Total channel spend is required.")
    if self.total_spend <= 0.0:
      raise ValueError(
          f"Total channel spend must be positive. Got: {self.total_spend}"
          f" for channel {self.channel_name!r}."
      )

    if self.baseline_prior is not None:
      try:
        mean_val = self.baseline_prior.mean()
        var_val = self.baseline_prior.variance()
        log_prob_val = self.baseline_prior.log_prob(
            backend.to_tensor([0.0], dtype=backend.float_dtype)
        )
        if backend.reduce_any(~backend.is_finite(mean_val)):
          raise ValueError(
              f"The baseline prior for channel {self.channel_name!r} is"
              f" invalid: mean is non-finite (got: {mean_val})."
          )
        if backend.reduce_any(~backend.is_finite(var_val)):
          raise ValueError(
              f"The baseline prior for channel {self.channel_name!r} is"
              f" invalid: variance is non-finite (got: {var_val})."
          )
        if backend.reduce_any(backend.is_nan(log_prob_val)):
          raise ValueError(
              f"The baseline prior for channel {self.channel_name!r} is"
              f" invalid: log_prob returns NaN (got: {log_prob_val})."
          )
      except (AttributeError, NotImplementedError, ValueError) as e:
        raise ValueError(
            f"The baseline prior for channel {self.channel_name!r} is invalid:"
            " failed to evaluate mean, variance, or log_prob on inputs."
        ) from e

  def add_calibration_data(
      self, config: experiments.CalibrationData
  ) -> None:
    """Attaches a resolved `experiments.CalibrationData` to this container.

    Args:
      config: The `experiments.CalibrationData` to attach.

    Raises:
      ValueError: If the experiment spend exceeds the total channel spend.
    """
    if (
        self.total_spend is not None
        and config.experiment_info.total_spend is not None
        and config.experiment_info.total_spend > self.total_spend
    ):
      raise ValueError(
          f"Experiment spend ({config.experiment_info.total_spend}) cannot"
          f" exceed total channel spend ({self.total_spend}) for channel"
          f" {self.channel_name!r}."
      )
    self._configs.append(config)

  @property
  def configs(self) -> Sequence[experiments.CalibrationData]:
    """The registered calibration configs."""
    return self._configs


@dataclasses.dataclass(frozen=True, kw_only=True)
class CalibrationRegistryResult:
  """Contains the calibrated distributions and diagnostic outputs from the registry."""

  distributions: Mapping[str, backend.tfd.Distribution]
  outputs: Mapping[str, experiments.CalibrationOutput]


@dataclasses.dataclass(kw_only=True)
class CalibrationRegistry:
  """Central registry for managing calibration.

  This registry stores channel-level incrementality experiment results and
  information for calibration and delegates calibration calls to the appropriate
  calibration strategy.
  """

  _inputs: list[CalibrationInput] = dataclasses.field(
      default_factory=list, init=False, repr=False
  )

  def add_input(self, data: CalibrationInput) -> None:
    """Registers calibration input for a channel.

    Args:
      data: The CalibrationInput to register.
    """
    self._inputs.append(data)

  def get_roi_distributions_by_channel(
      self,
      last_modeled_date: datetime.date,
      *,
      max_lag: int,
      interval_days: int,
      model_duration_days: int,
  ) -> CalibrationRegistryResult:
    """Retrieves calibrated ROI distributions for media and reach & frequency channels.

    Args:
      last_modeled_date: The last date of the modeled period in the Meridian
        model.
      max_lag: The maximum lag value in model intervals.
      interval_days: The interval size of the Meridian model time coordinates in
        days.
      model_duration_days: The number of days in the modeled period of the
        Meridian model.

    Returns:
      A `CalibrationRegistryResult` containing the mappings of channel names
      to ROI distributions and calibration outputs.

    Raises:
      ValueError: If a baseline prior was provided for a channel, but no
        experiments were found.
    """
    distributions = {}
    outputs = {}
    for cal_input in self._inputs:
      configs = cal_input.configs
      if cal_input.baseline_prior is not None and not configs:
        raise ValueError(
            "Baseline prior was provided for channel"
            f" {cal_input.channel_name!r}, but no experiments were found. A"
            " baseline prior can only be used to regularize active experiment"
            " results."
        )
      if configs:
        calibrated_prior, calibration_output = roi.get_calibrated_roi_prior(
            calibration_data=configs,
            channel_name=cal_input.channel_name,
            total_channel_spend=cal_input.total_spend,
            last_modeled_date=last_modeled_date,
            baseline_prior=cal_input.baseline_prior,
            adstock_decay_function=cal_input.adstock_decay_spec,
            alpha=cal_input.alpha,
            max_lag=max_lag,
            interval_days=interval_days,
            model_duration_days=model_duration_days,
        )
        distributions[cal_input.channel_name] = calibrated_prior
        outputs[cal_input.channel_name] = calibration_output
    return CalibrationRegistryResult(
        distributions=distributions, outputs=outputs
    )


class CalibratedDistribution(
    prior_distribution.IndependentMultivariateDistribution
):
  """Container for a joint distribution supporting calibration information.

  This class extends `IndependentMultivariateDistribution` to store calibration
  information for each channel in the joint distribution.

  Note: Not all channels in the joint distribution are necessarily calibrated.
  """

  def __init__(
      self,
      distributions: (
          Sequence[backend.tfd.Distribution] | backend.tfd.Distribution
      ),
      is_calibrated: Sequence[bool],
      calibration_outputs: (
          Sequence[experiments.CalibrationOutput | None] | None
      ) = None,
      validate_args: bool = False,
      allow_nan_stats: bool = True,
      name: str | None = None,
  ):
    """Initializes a batch of independent distributions with calibration info.

    Args:
      distributions: List of `tfd.Distribution` from which to construct a
        multivariate distribution, or a single `tfd.Distribution`. If a single
        distribution is provided and it is scalar, it will be broadcasted to
        match the number of channels (length of `is_calibrated`). The
        distributions must have scalar or one dimensional batch shapes; the
        resulting batch shape will be the sum of the underlying batch shapes.
      is_calibrated: A sequence of booleans indicating if the corresponding
        channel is calibrated. Must be the same length as the total number of
        channels.
      calibration_outputs: A sequence of optional calibration outputs for each
        channel. If a channel is calibrated without using `CalibrationBuilder`,
        `is_calibrated` will be `True` and the calibration output will be
        `None`. In this case, no visualizations will be shown for calibration
        experiments (as for non-calibrated channels), but no channel calibration
        will be recommended (as for calibrated channels).
      validate_args: Python `bool`. When `True` distribution parameters are
        checked for validity despite possibly degrading runtime performance.
        When `False` invalid inputs may silently render incorrect outputs.
        Default value is `False`.
      allow_nan_stats: Python `bool`. When `True`, statistics (e.g., mean, mode,
        variance) use the value "`NaN`" to indicate the result is undefined.
        When `False`, an exception is raised if one or more of the statistic's
        batch members are undefined. Default value is `True`.
      name: Python `str` name prefixed to Ops created by this class. Default
        value is 'Calibrated' followed by the names of the underlying
        distributions.

    Raises:
      ValueError: Under the following conditions:
        - The length of `is_calibrated` does not match the total number of
          channels.
        - The length of `calibration_outputs` does not match the total number
          of channels.
        - A channel has a non-None calibration output but `is_calibrated` is
          False.
    """
    if isinstance(distributions, backend.tfd.Distribution):
      if distributions.is_scalar_batch():
        n_channels = len(is_calibrated)
        distributions = backend.tfd.BatchBroadcast(distributions, (n_channels,))
      distributions = [distributions]

    if name is None:
      name = "-".join([constants.CALIBRATED] + [d.name for d in distributions])

    super().__init__(
        distributions=distributions,
        validate_args=validate_args,
        allow_nan_stats=allow_nan_stats,
        name=name,
    )

    total_channels = self.batch_shape[0]

    if len(is_calibrated) != total_channels:
      raise ValueError(
          f"is_calibrated length ({len(is_calibrated)}) must match total"
          f" number of channels ({total_channels})."
      )

    if calibration_outputs is None:
      calibration_outputs = [None] * total_channels
    elif len(calibration_outputs) != total_channels:
      raise ValueError(
          f"calibration_outputs length ({len(calibration_outputs)}) must match"
          f" total number of channels ({total_channels})."
      )

    for i, (is_cal, output) in enumerate(
        zip(is_calibrated, calibration_outputs)
    ):
      if output is not None and not is_cal:
        raise ValueError(
            f"Channel {i} has a non-None calibration output but is_calibrated"
            " is False."
        )

    self._is_calibrated = tuple(bool(x) for x in is_calibrated)
    self._calibration_outputs = tuple(calibration_outputs)
    self._parameters.update({
        constants.IS_CALIBRATED: self._is_calibrated,
        constants.CALIBRATION_OUTPUTS: self._calibration_outputs,
    })

  @classmethod
  def _parameter_properties(cls, dtype, num_classes=None):
    return dict(
        distributions=backend.util.BatchedComponentProperties(
            event_ndims=lambda self: [0 for _ in self.distributions]
        )
    )

  def get_calibration_status(self) -> tuple[bool, ...]:
    """Returns a tuple of booleans indicating if each channel is calibrated."""
    return self._is_calibrated

  @property
  def calibration_outputs(
      self,
  ) -> tuple[experiments.CalibrationOutput | None, ...]:
    """Returns a tuple of calibration outputs for each channel."""
    return self._calibration_outputs


@dataclasses.dataclass(frozen=True, kw_only=True)
class CalibratedPriors:
  """Calibrated prior distributions.

  Attributes:
    roi_m: The calibrated prior distribution for paid media channels.
    roi_rf: The calibrated prior distribution for reach & frequency channels.
  """

  roi_m: CalibratedDistribution | None = None
  roi_rf: CalibratedDistribution | None = None
