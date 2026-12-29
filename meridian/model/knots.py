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

"""Auxiliary functions for knots calculations."""

from collections.abc import Collection, Sequence
import copy
import dataclasses
import math
import pprint
from typing import Any

from meridian import backend
from meridian import constants
from meridian.data import input_data
import numpy as np
from scipy import interpolate
from statsmodels.regression import linear_model

__all__ = [
    'KnotInfo',
    'compute_knot_rotation_matrix',
    'get_knot_info',
    'l1_distance_weights',
]


def _find_left_knot_indices(
    *,
    times: np.ndarray,
    knot_locations: np.ndarray,
) -> Sequence[int]:
  """Return the index of the left neighboring knot for each time point.

  Args:
    times: Times `0, 1, 2,..., (n_times-1)`.
    knot_locations: The location of knots within `0, 1, 2,..., (n_times-1)`.

  Returns:
    A list of indices of the left neighboring knot for each time point. The
    length of the list is equal to the length of `times`.
    - If a time point is at or before the first knot, the index is 0.
    - If a time point is at or after the last knot, the index is `n_knots - 1`.
    - Otherwise, it's the index of the knot just to the left.
  """
  n_knots = len(knot_locations)
  # Find indices such that knot_locations[i-1] < times <= knot_locations[i]
  insert_indices = np.searchsorted(knot_locations, times, side='right')
  left_knot_indices = insert_indices - 1

  # Handle edge cases for times before the first knot
  left_knot_indices[times < knot_locations[0]] = 0
  # Handle edge cases for times at or after the last knot
  left_knot_indices[times >= knot_locations[-1]] = n_knots - 1

  return left_knot_indices  # pyrefly: ignore[bad-return]


def l1_distance_weights(
    n_times: int, knot_locations: np.ndarray[int, np.dtype[int]]  # pyrefly: ignore[bad-specialization]
) -> np.ndarray:
  """Computes weights at knots for every time period.

  The two neighboring knots inform the weight estimate of a particular time
  period. The amount each of the two neighboring knots inform the weight at a
  time period depends on how close (L1 distance) they are to the time period. If
  a time point coincides with a knot location, then 100% weight is given to that
  knot. If a time point lies outside the range of knots, then 100% weight is
  given to the nearest endpoint knot.

  This function computes an `(n_knots, n_times)` array of weights that are used
  to model trend and seasonality. For a given time, the array contains at most
  two non-zero weights. The weights are inversely proportional to the L1
  distance from the given time to the neighboring knots. The two weights are
  normalized such that they sum to 1.

  Args:
    n_times: The number of time points.
    knot_locations: The location of knots within `0, 1, 2,..., (n_times-1)`.

  Returns:
    A weight array with dimensions `(n_knots, n_times)` with values summing up
    to 1 for each time period when summing over knots.
  """
  if knot_locations.ndim != 1:
    raise ValueError('`knot_locations` must be one-dimensional.')
  if not np.all(knot_locations == np.sort(knot_locations)):
    raise ValueError('`knot_locations` must be sorted.')
  if len(knot_locations) <= 1:
    raise ValueError('Number of knots must be greater than 1.')
  if len(knot_locations) != len(np.unique(knot_locations)):
    raise ValueError('`knot_locations` must be unique.')
  if np.any(knot_locations < 0):  # pyrefly: ignore[unsupported-operation]
    raise ValueError('knot_locations must be non-negative.')
  if np.any(knot_locations >= n_times):  # pyrefly: ignore[unsupported-operation]
    raise ValueError('knot_locations must be less than `n_times`.')

  times = np.arange(n_times)
  time_minus_knot = abs(knot_locations[:, np.newaxis] - times[np.newaxis, :])  # pyrefly: ignore[unsupported-operation]

  w = np.zeros(time_minus_knot.shape, dtype=backend.np_float_dtype)
  left_knot_indices = _find_left_knot_indices(
      times=times, knot_locations=knot_locations  # pyrefly: ignore[bad-argument-type]
  )

  for t in times:
    left_idx = left_knot_indices[t]  # pyrefly: ignore[bad-index]
    current_time = times[t]

    if current_time in knot_locations:
      # If time is exactly at a knot, give all weight to that knot.
      knot_idx = np.where(knot_locations == current_time)[0][0]
      w[knot_idx, t] = 1.0
    elif current_time < knot_locations[0] or current_time > knot_locations[-1]:
      # Outside the knot range, assign full weight to the closest endpoint knot.
      w[left_idx, t] = 1.0
    else:
      # Time is between left_idx and left_idx + 1.
      left_dist = time_minus_knot[left_idx, t]
      right_dist = time_minus_knot[left_idx + 1, t]
      total_dist = left_dist + right_dist

      # Assign weight inversely proportional to distance.
      # The closer knot gets more weight.
      w[left_idx, t] = right_dist / total_dist
      w[left_idx + 1, t] = left_dist / total_dist

  return w


def _get_equally_spaced_knot_locations(n_times, n_knots):
  """Equally spaced knot locations starting at the endpoints."""
  return np.linspace(0, n_times - 1, n_knots, dtype=int)


def compute_knot_rotation_matrix(
    weights: np.ndarray,
    time_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
  r"""Computes an orthonormal rotation matrix and norm for knots.

  For knots $$b$$ of dimension $$K$$, the aggregate baseline across time
  contributed by knots is:

  $$\sum_t \text{time\_weights}_t \cdot \mu_t = \sum_k W_k b_k = W^T b$$

  where $$W_k = \sum_t \text{weights}[k, t] \cdot \text{time\_weights}[t]$$ (or
  $$W_k = \sum_t \text{weights}[k, t]$$ when `time_weights` is `None`).

  This function constructs an orthonormal matrix
  $$Q \in \mathbb{R}^{K \times K}$$ (satisfying $$Q Q^T = I$$ and $$Q = Q^T$$)
  whose first row is $$u = W / \|W\|_2$$ via a closed-form Householder
  reflection. Under the rotated basis $$\tilde{b} = Q b$$ (or
  $$b = Q^T \tilde{b}$$), the sum satisfies:

  $$W^T b = \|W\|_2 \cdot \tilde{b}_0$$

  which decouples the aggregate baseline constraint entirely onto the scalar
  $$\tilde{b}_0$$.

  Args:
    weights: An array of shape (n_knots, n_times) containing knot weights.
    time_weights: An optional array of shape (n_times,) containing outcome
      weights per time period. If None, uniform weights of 1.0 are used.

  Returns:
    A tuple (rotation_matrix, norm_w):
      rotation_matrix: An orthonormal float array of shape (n_knots, n_knots).
      norm_w: The Euclidean L2 norm of the knot weight sums.
  """
  if time_weights is None:
    w = np.sum(weights, axis=-1)
  else:
    w = np.sum(weights * np.asarray(time_weights)[np.newaxis, :], axis=-1)
  k = len(w)
  norm_w = float(np.linalg.norm(w))
  if np.any(w < 0.0) or norm_w <= 0.0 or not np.isfinite(norm_w):
    raise ValueError(
        'Weighted knot sums must be non-negative with a strictly positive L2'
        f' norm, but got `norm_w={norm_w}`. Please ensure `weights` and'
        ' `time_weights` are non-negative and have non-zero overlap.'
    )
  if k == 1:
    return np.ones((1, 1), dtype=weights.dtype), norm_w

  u = w / norm_w
  if np.isclose(u[0], 1.0):
    return np.eye(k, dtype=weights.dtype), norm_w
  # Householder reflection mapping e_0 to u.
  v = u.copy()
  v[0] -= 1.0
  q = np.eye(k, dtype=weights.dtype) - np.outer(v, v) / (1.0 - u[0])
  return q, norm_w


@dataclasses.dataclass(frozen=True)
class KnotInfo:
  """Contains the number of knots, knot locations, and weights.

  Attributes:
    n_knots: The number of knots
    knot_locations: The location of knots
    weights: The weights used to multiply with the knot values to get time-
      varying coefficients.
  """

  n_knots: int
  knot_locations: np.ndarray[int, np.dtype[int]]  # pyrefly: ignore[bad-specialization]
  weights: np.ndarray[int, np.dtype[float]]  # pyrefly: ignore[bad-specialization]

  @property
  def rotation_matrix(self) -> np.ndarray:
    """Orthonormal `(n_knots, n_knots)` rotation matrix for knots.

    Constructed via `compute_knot_rotation_matrix` using uniform time weights.
    Its first row aligns with the unit vector of knot weight sums across time,
    isolating the unweighted aggregate time-effect sum onto the first rotated
    knot coordinate.
    """
    return compute_knot_rotation_matrix(self.weights)[0]  # pyrefly: ignore[bad-argument-type]

  @property
  def norm_w(self) -> float:
    """Euclidean L2 norm of the knot weight sums across time.

    Computed via `compute_knot_rotation_matrix` using uniform time weights.
    Represents the scaling factor relating the first rotated knot coordinate to
    the unweighted sum of time effects across all time periods.
    """
    return compute_knot_rotation_matrix(self.weights)[1]  # pyrefly: ignore[bad-argument-type]


def get_knot_info(
    n_times: int,
    knots: int | Collection[int] | None,
    enable_aks: bool = False,
    data: input_data.InputData | None = None,
    is_national: bool = False,
) -> KnotInfo:
  """Returns the number of knots, knot locations, and weights.

  Args:
    n_times: The number of time periods in the data.
    knots: An optional integer or a collection of integers indicating the knots
      used to estimate time effects. When `knots` is a collection of integers,
      the knot locations are provided by that collection. Zero corresponds to a
      knot at the first time period, one corresponds to a knot at the second
      time, ..., and `(n_times - 1)` corresponds to a knot at the last time
      period. When `knots` is an integer, then there are knots with locations
      equally spaced across the time periods (including knots at zero and
      `(n_times - 1)`. When `knots` is `1`, there is a single common regression
      coefficient used for all time periods. If `knots` is `None` or an empty
      collection, then the numbers of knots used is equal to the number of time
      periods. This is equivalent to each time period having its own regression
      coefficient.
    enable_aks: A boolean indicating whether to use the Automatic Knot Selection
      algorithm to select optimal number of knots for running the model instead
      of the default 1 for national and n_times for non-national models.
    data: An Optional InputData object used by the Automatic Knot Selection
      algorithm to calculate optimal number of knots from the provided Input
      Data.
    is_national: A boolean indicator whether to adapt the knot information for a
      national model.

  Returns:
    A KnotInfo that contains the number of knots, the location of knots, and the
    weights used to multiply with the knot values to get time-varying
    coefficients.
  """
  if enable_aks:
    if data is None:
      raise ValueError(
          'If enable_aks is true then input data must be provided.'
      )
    # `automatic_knot_selection` always returns at least one knot, so the
    # fallback for an empty collection below is never reached through AKS.
    knots = AKS(data).automatic_knot_selection().knots
  if isinstance(knots, int):
    if knots < 1:
      raise ValueError('If knots is an integer, it must be at least 1.')
    elif knots > n_times:
      raise ValueError(
          f'The number of knots ({knots}) cannot be greater than the number of'
          f' time periods in the kpi ({n_times}).'
      )
    elif is_national and knots == n_times:
      raise ValueError(
          f'Number of knots ({knots}) must be less than number of time periods'
          f' ({n_times}) in a nationally aggregated model.'
      )
    n_knots = knots
    knot_locations = _get_equally_spaced_knot_locations(n_times, n_knots)
  elif isinstance(knots, Collection) and len(knots) > 0:
    if any(k < 0 for k in knots):
      raise ValueError('Knots must be all non-negative.')
    if any(k >= n_times for k in knots):
      raise ValueError(
          'Knots must all be less than the number of time periods.'
      )
    n_knots = len(knots)
    # np.unique also sorts
    knot_locations = np.unique(knots)  # pyrefly: ignore[no-matching-overload]
  else:
    # knots is None or an empty collection
    n_knots = 1 if is_national else n_times
    knot_locations = _get_equally_spaced_knot_locations(n_times, n_knots)

  if n_knots == 1:
    weights = np.ones((1, n_times), dtype=backend.np_float_dtype)
  else:
    weights = l1_distance_weights(n_times, knot_locations)

  return KnotInfo(n_knots, knot_locations, weights)  # pyrefly: ignore[bad-argument-type]


@dataclasses.dataclass(frozen=True)
class AKSResult:
  knots: np.ndarray[int, np.dtype[int]]  # pyrefly: ignore[bad-specialization]
  model: linear_model.OLS


class AKS:
  """Class for automatically selecting knots in Meridian Core Library."""

  _BASE_PENALTY = np.logspace(-1, 2, 100)
  _DEGREE = 1

  def __init__(self, data: input_data.InputData):
    self._data = data

  def automatic_knot_selection(
      self,
      base_penalty: np.ndarray | None = None,
      min_internal_knots: int = 0,
      max_internal_knots: int | None = None,
      required_knots: Collection[int] | None = None,
      excluded_knots: Collection[int] | None = None,
      restrict_to_right_of_required_knots: bool = False,
  ) -> AKSResult:
    """Calculates the optimal number of knots for Meridian model using Automatic knot selection with A-spline.

    Args:
      base_penalty: A vector of positive penalty values. The adaptive spline
        regression is performed for every value of penalty.
      min_internal_knots: The minimum number of internal knots considered by
        the knot search. Defaults to 0, which allows candidates with no
        internal knots; such a candidate is mapped to a single knot (see
        `Returns`). At least one initial candidate knot is always required (and
        at least one internal knot of degrees of freedom when
        `max_internal_knots` is None), regardless of this value.
      max_internal_knots: The maximum number of internal knots. If None, this
        value is calculated as the number of initial knots minus the total count
        of all treatment and control variables. Otherwise, the user-provided
        value will be used.
      required_knots: An optional collection of user-defined knot locations that
        must be included in the final model.
      excluded_knots: An optional collection of user-defined knot locations that
        must not be included in the final model. If None, the second to the last
        time point will be excluded to ensure that the algorithm has sufficient
        degrees of freedom to function.
      restrict_to_right_of_required_knots: If True, candidate knots strictly to
        the left of the maximum required knot are removed from the candidate
        pool, leaving only the required knots and those to the right of them.

    Returns:
      Selected knots and the corresponding B-spline model. At least one knot is
      always returned. If at least one internal knot is selected, boundary knots
      (min and max time) are added to ensure full time coverage. If no internal
      knots are selected, a single knot at the start time is returned,
      representing a flat line, that is a common intercept for all time periods.

    Raises:
      ValueError: If the same knot is both required and excluded.
      ValueError: If the required knots are not legitimate knot locations (note
        that if `excluded_knots` is None, the last internal knot is excluded by
        default, so requiring it without explicitly setting `excluded_knots`
        will raise this error).
      ValueError: If the number of required knots exceeds `max_internal_knots`.
      ValueError: If `restrict_to_right_of_required_knots` is True but
        `required_knots` is empty or None.
      ValueError: If the allowed range of internal knots does not contain any of
        the available knot lengths.
      ValueError: If the adaptive ridge procedure in `aspline` fails to converge
        for all penalty values within its maximum number of iterations.
    """

    if base_penalty is None:
      base_penalty = self._BASE_PENALTY
    n_times = len(self._data.time)
    n_geos = len(self._data.geo)

    y_tensor = self._data.scaled_centered_kpi
    y = np.reshape(y_tensor, (n_geos * n_times,))
    x = np.reshape(
        np.repeat([range(n_times)], n_geos, axis=0), (n_geos * n_times,)
    )

    excluded_knots_arr = (
        np.unique(excluded_knots)  # pyrefly: ignore[no-matching-overload]
        if excluded_knots is not None and len(excluded_knots) > 0
        else None
    )
    required_knots_arr = (
        np.unique(required_knots)  # pyrefly: ignore[no-matching-overload]
        if required_knots is not None and len(required_knots) > 0
        else None
    )

    if (
        excluded_knots_arr is not None
        and required_knots_arr is not None
        and np.isin(excluded_knots_arr, required_knots_arr).any()
    ):
      raise ValueError('The same knot cannot be both required and excluded.')

    knots = self._calculate_initial_knots(x, excluded_knots_arr)
    max_internal_knots = self._calculate_and_validate_max_internal_knots(
        knots, min_internal_knots, max_internal_knots
    )
    geo_scaling_factor = 1 / np.sqrt(len(self._data.geo))
    penalty = geo_scaling_factor * base_penalty

    if required_knots_arr is not None:
      if not np.all(np.isin(required_knots_arr, knots)):
        raise ValueError(
            'The required knots are not legitimate knot locations.'
        )
      if len(required_knots_arr) > max_internal_knots:
        raise ValueError(
            'The number of required knots exceeds `max_internal_knots`.'
        )

      if restrict_to_right_of_required_knots:
        max_req_knot = np.max(required_knots_arr)
        # Keep only required knots or those strictly to the right
        mask = np.isin(knots, required_knots_arr) | (knots > max_req_knot)
        knots = knots[mask]
      aspline = self.aspline(
          x=x,
          y=y,
          knots=knots,
          penalty=penalty,
          required_knots=required_knots_arr,
      )
    else:
      if restrict_to_right_of_required_knots:
        raise ValueError(
            '`restrict_to_right_of_required_knots` can only be True if'
            ' `required_knots` are provided and not empty.'
        )
      aspline = self.aspline(x=x, y=y, knots=knots, penalty=penalty)
    # Ensure defined knot range covers at least one of the available knot sets.
    available_knots_lengths = np.unique(
        np.fromiter(
            (len(x) for x in aspline[constants.KNOTS_SELECTED]), dtype=int
        )
    ).tolist()
    if not any(
        min_internal_knots <= k <= max_internal_knots
        for k in available_knots_lengths
    ):
      raise ValueError(
          f'The range [{min_internal_knots}, {max_internal_knots}] does not'
          ' contain any of the available knot lengths:'
          f' {pprint.pformat(available_knots_lengths)}'
      )

    n_knots = np.array([len(x) for x in aspline[constants.KNOTS_SELECTED]])
    feasible_idx = np.where(
        (n_knots >= min_internal_knots) & (n_knots <= max_internal_knots)
    )[0]
    information_criterion = aspline[constants.AIC][feasible_idx]
    knots_sel = [aspline[constants.KNOTS_SELECTED][i] for i in feasible_idx]
    model = [aspline[constants.MODEL][i] for i in feasible_idx]
    opt_idx = max(
        np.where(information_criterion == min(information_criterion))[0]
    )

    selected_knots = knots_sel[opt_idx]
    start_knot = int(x.min())
    if selected_knots.size > 0:
      end_knot = int(x.max())
      selected_knots = np.unique(
          np.concatenate((selected_knots, [start_knot, end_knot]))
      )
    else:
      selected_knots = np.array([start_knot])

    return AKSResult(selected_knots, model[opt_idx])  # pyrefly: ignore[bad-argument-type]

  def _get_bspline_matrix(self, x, knots):
    """Replaces patsy.highlevel.dmatrix('bs(...)', ...)"""
    # Pad knots at boundaries to match patsy's 'bs()' behavior
    t = np.concatenate((
        [x.min()] * (self._DEGREE + 1),
        np.sort(knots),
        [x.max()] * (self._DEGREE + 1),
    ))
    # Create design matrix (standard numpy array)
    return interpolate.BSpline.design_matrix(x, t, self._DEGREE).toarray()

  def _calculate_initial_knots(
      self,
      x: np.ndarray,
      excluded_knots: np.ndarray | None = None,
  ) -> np.ndarray:
    """Calculates initial knots based on unique x values.

    Args:
      x: A flattened array of indexed time coordinates, repeated n_geos times.
        e.g. [0, 1, 2, 3, ..., 0, 1, 2, 3, ...].
      excluded_knots: Array of knots to exclude from initial knots.

    Returns:
      The calculated knots.
    """
    x_vals_unique = np.unique(x)
    min_x_data, max_x_data = x_vals_unique.min(), x_vals_unique.max()
    knots = x_vals_unique[
        (x_vals_unique > min_x_data) & (x_vals_unique < max_x_data)
    ]
    knots = np.sort(np.unique(knots))
    # If `excluded_knots` is None, drop one knot from the set of all knots
    # because the algorithm requires one fewer degree of freedom than the total
    # number of knots to function. Dropping the final knot is a natural and
    # practical choice because it often has minimal impact on the overall model
    # fit.
    if excluded_knots is None:
      excluded_knots = (
          np.array([knots[-1]]) if len(knots) > 0 else np.array([], dtype=int)
      )

    if not np.all(np.isin(excluded_knots, knots)):
      raise ValueError(
          'The excluded knots are not legitimate knot locations.'
      )
    is_included = ~np.isin(knots, excluded_knots)
    knots = knots[is_included]
    return knots

  def _calculate_and_validate_max_internal_knots(
      self,
      knots: np.ndarray,
      min_internal_knots: int = 0,
      max_internal_knots: int | None = None,
  ) -> int:
    """Calculates the max internal knots, and validates the range.

    Args:
      knots: Initial knots to calculate max internal knots from.
      min_internal_knots: The minimum number of internal knots.
      max_internal_knots: The maximum number of internal knots. If None, this
        value will be calculated, otherwise will use user provided value.

    Returns:
      The maximum number of internal knots.
    """
    n_features = sum(
        len(feature) if feature is not None else 0
        for feature in [
            self._data.media_channel,
            self._data.rf_channel,
            self._data.organic_media_channel,
            self._data.organic_rf_channel,
            self._data.non_media_channel,
            self._data.control_variable,
        ]
    )

    if max(1, min_internal_knots) > len(knots):
      raise ValueError(
          'The minimum number of internal knots cannot be greater than the'
          ' total number of initial knots.'
      )
    if max_internal_knots is None:
      max_internal_knots = len(knots) - n_features
      min_internal_knots = max(1, min_internal_knots)
    if max_internal_knots < min_internal_knots:
      raise ValueError(
          'The maximum number of internal knots cannot be less than the minimum'
          ' number of internal knots.'
      )
    return max_internal_knots

  def aspline(
      self,
      x: np.ndarray,
      y: np.ndarray,
      knots: np.ndarray,
      penalty: np.ndarray,
      required_knots: np.ndarray | None = None,
      max_iterations: int = 1000,
      epsilon: float = 1e-5,
      tol: float = 1e-6,
  ) -> dict[str, Any]:
    """Fits B-splines with automatic knot selection.

    Args:
      x: A flattened array of indexed time coordinates, repeated n_geos times.
        E.g., [0, 1, 2, 3, ..., 0, 1, 2, 3, ...].
      y: The flattened array of KPI values that have been population-scaled and
        mean-centered by geo.
      knots: Internal knots used for spline regression.
      penalty: A vector of positive penalty values. The adaptive spline
        regression is performed for every value of penalty.
      required_knots: Array of required internal knots.
      max_iterations: Maximum number of iterations in the main loop.
      epsilon: Value of the constant in the adaptive ridge procedure (see
        Frommlet, F., Nuel, G. (2016) An Adaptive Ridge Procedure for L0
        Regularization.)
      tol: The tolerance chosen to diagnose convergence of the adaptive ridge
        procedure.

    Returns:
      A dictionary of the following items:
        selection_coefs: A list of selection coefficients for every value of
        penalty.
        knots_selected: A list of selected knots for every value of penalty.
        model: A list of fitted models for every value of penalty.
        regression_coefs: A list of estimated regression coefficients for every
        value of penalty.
        selected_matrix: A matrix of selected knots for every value of penalty.
        aic: A list of AIC values for every value of penalty.
        bic: A list of BIC values for every value of penalty.
        ebic: A list of EBIC values for every value of penalty.

    Raises:
      ValueError: If `x` or `y` is not 1-dimensional, or if the adaptive ridge
        procedure fails to converge across all penalty values within
        `max_iterations`.
    """
    if x.ndim != 1 or y.ndim != 1:
      raise ValueError(
          'Provided x and y args for aspline must both be 1 dimensional!'
      )

    xmat = self._get_bspline_matrix(x, knots)
    nrow, ncol = xmat.shape

    xx = xmat.T.dot(xmat)
    xy = xmat.T.dot(y)
    xx_rot = np.concatenate(
        [
            self._mat2rot(xx + (1e-20 * np.identity(ncol))),
            np.zeros(ncol, dtype=backend.np_float_dtype)[:, np.newaxis],
        ],
        axis=1,
    )
    sigma0sq = linear_model.OLS(y, xmat).fit().mse_resid
    model, x_sel, knots_sel, sel_ls, par_ls, aic, bic, ebic, dim, loglik = (
        [None] * len(penalty) for _ in range(10)
    )
    old_sel, w = [
        np.ones(ncol - self._DEGREE - 1, dtype=backend.np_float_dtype)
        for _ in range(2)
    ]
    par = np.ones(ncol, dtype=backend.np_float_dtype)

    is_required = np.isin(knots, required_knots)  # pyrefly: ignore[bad-argument-type, no-matching-overload]
    # Setting weight to 1.0 penalizes the required knots according to
    # non-adaptive ridge regression.
    w[is_required] = 1.0

    index_penalty = 0
    for _ in range(max_iterations):
      par = self._weighted_ridge_solver(
          xx_rot, xy, self._DEGREE, penalty[index_penalty], w, old_par=par  # pyrefly: ignore[bad-argument-type]
      )
      par_diff = np.diff(par, n=self._DEGREE + 1)  # pyrefly: ignore[no-matching-overload]

      w = 1 / (par_diff**2 + epsilon**2)
      # Override the adaptive weight to 1.0 for required knots. This prevents
      # the weight from approaching infinity (which would drop the knot), while
      # maintaining a standard Ridge penalty to prevent the spline from
      # overfitting.
      w[is_required] = 1.0

      sel = w * par_diff**2
      sel[is_required] = 1.0

      converge = np.max(abs(old_sel - sel)) < tol
      if converge:
        sel_ls[index_penalty] = sel
        knots_sel[index_penalty] = knots[sel > 0.99]

        design_mat = self._get_bspline_matrix(x, knots_sel[index_penalty])
        x_sel[index_penalty] = design_mat
        bs_model = linear_model.OLS(y, x_sel[index_penalty]).fit()
        model[index_penalty] = bs_model
        coefs = np.zeros(ncol, dtype=backend.np_float_dtype)
        idx = np.concatenate([sel > 0.99, np.repeat(True, self._DEGREE + 1)])
        coefs[idx] = bs_model.params
        par_ls[index_penalty] = coefs  # pyrefly: ignore[unsupported-operation]

        loglik[index_penalty] = np.sum(bs_model.resid**2 / sigma0sq) / 2
        dim[index_penalty] = len(knots_sel[index_penalty]) + self._DEGREE + 1  # pyrefly: ignore[bad-argument-type, unsupported-operation]
        aic[index_penalty] = 2 * dim[index_penalty] + 2 * loglik[index_penalty]  # pyrefly: ignore[unsupported-operation]
        bic[index_penalty] = (
            np.log(nrow) * dim[index_penalty] + 2 * loglik[index_penalty]  # pyrefly: ignore[unsupported-operation]
        )
        ebic[index_penalty] = bic[index_penalty] + 2 * np.log(  # pyrefly: ignore[unsupported-operation]
            backend.np_float_dtype(math.comb(ncol, design_mat.shape[1]))
        )
        index_penalty = index_penalty + 1
      if index_penalty > len(penalty) - 1:
        break
      old_sel = sel

    if index_penalty < len(penalty):
      raise ValueError(
          'Automatic Knot Selection (AKS) did not converge across all'
          f' {len(penalty)} penalty values within a shared budget of'
          f' {max_iterations} iterations ({index_penalty}/{len(penalty)}'
          ' converged). Disable AKS (`enable_aks=False`) and specify `knots`'
          ' manually.'
      )

    sel_mat = np.round(np.stack(sel_ls, axis=-1), 1)  # pyrefly: ignore[no-matching-overload]
    return {
        constants.SELECTION_COEFS: sel_ls,
        constants.KNOTS_SELECTED: knots_sel,
        constants.MODEL: model,
        constants.REGRESSION_COEFS: par_ls,
        constants.SELECTED_MATRIX: sel_mat,
        constants.AIC: np.array(aic),
        constants.BIC: np.array(bic),
        constants.EBIC: np.array(ebic),
    }

  def _mat2rot(self, band_mat: np.ndarray) -> np.ndarray:
    """Rotates a symmetric band matrix to get the rotated matrix associated.

    Each column of the rotated matrix corresponds to a diagonal. The first
    column is the main diagonal, the second one is the upper-diagonal and so on.
    Artificial 0s are placed at the end of each column if necessary.

    Args:
      band_mat: The band square matrix to be rotated.

    Returns:
      The rotated matrix of band_mat.
    """
    p = band_mat.shape[1]
    l = 0
    for i in range(p):
      lprime = np.where(band_mat[i, :] != 0)[0]
      l = np.maximum(l, lprime[len(lprime) - 1] - i)

    rot_mat = np.zeros([p, l + 1], dtype=backend.np_float_dtype)
    rot_mat[:, 0] = np.diag(band_mat)
    if l > 0:
      for j in range(l):
        rot_mat[:, j + 1] = np.concatenate([
            np.diag(band_mat[range(p - j - 1), :][:, range(j + 1, p)]),
            np.zeros(j + 1, dtype=backend.np_float_dtype),
        ])
    return rot_mat

  def _band_weight(self, w: np.ndarray, diff: int) -> np.ndarray:
    """Creates the penalty matrix for A-Spline.

    Args:
      w: Vector of weights.
      diff: Order of the differences to be applied to the parameters. Must be a
        strictly positive integer.

    Returns:
      Weighted penalty matrix D'diag(w)D, where
      D = diff(diag(len(w) + diff), differences = diff)}. Only the non-null
      superdiagonals of the weight matrix are returned, each column
      corresponding to a diagonal.
    """
    ws = len(w)
    rows = ws + diff
    cols = diff + 1

    # Compute the entries of the difference matrix
    binom = np.zeros(cols, dtype=np.int32)
    for i in range(cols):
      binom[i] = math.comb(diff, i) * (-1) ** i

    # Compute the limit indices
    ind_mat = np.zeros([rows, 2], dtype=np.int32)
    for ind in range(rows):
      ind_mat[ind, 0] = 0 if ind - diff < 0 else ind - diff
      ind_mat[ind, 1] = ind if ind < ws - 1 else ws - 1

    # Main loop
    result = np.zeros([rows, cols])
    for j in range(cols):
      for i in range(rows - j):
        temp = 0.0
        for k in range(ind_mat[i + j, 0], ind_mat[i, 1] + 1):
          temp += binom[i - k] * binom[i + j - k] * w[k]
        result[i, j] = temp

    return result

  def _ldl(self, rot_mat: np.ndarray) -> np.ndarray:
    """Solves the Fast LDL decomposition of symmetric band matrix of length k.

    Args:
      rot_mat: Rotated row-wised matrix of dimensions n*k, with first column
        corresponding to the diagonal, the second to the first super-diagonal
        and so on.

    Returns:
      Solution of the LDL decomposition.
    """
    n = rot_mat.shape[0]
    m = rot_mat.shape[1] - 1
    rot_mat_new = copy.deepcopy(rot_mat)
    for i in range(1, n + 1):
      j0 = np.maximum(1, i - m)
      for j in range(j0, i + 1):
        for k in range(j0, j):
          rot_mat_new[j - 1, i - j] -= (
              rot_mat_new[k - 1, i - k]
              * rot_mat_new[k - 1, j - k]
              * rot_mat_new[k - 1, 0]
          )
        if i > j:
          rot_mat_new[j - 1, i - j] /= rot_mat_new[j - 1, 0]

    return rot_mat_new

  def _bandsolve_kernel(
      self, rot_mat: np.ndarray, rhs_mat: np.ndarray
  ) -> np.ndarray:
    """Solves the symmetric bandlinear system Ax = b.

    This is the kernel function that solves the system, where A is the rotated
    form of the band matrix and b is the right hand side.

    Args:
      rot_mat: Band square matrix in the rotated form. It's the visual rotation
        by 90 degrees of the matrix, where subdiagonal are discarded.
      rhs_mat: right hand side of the equation. Can be either a vector or a
        matrix. If not supplied, the function return the inverse of rot_mat.

    Returns:
      Solution of the linear problem.
    """
    rot_mat_ldl = self._ldl(rot_mat)
    x = copy.deepcopy(rhs_mat)
    n = rot_mat.shape[0]
    k = rot_mat_ldl.shape[1] - 1
    l = rhs_mat.shape[1]

    for l in range(l):
      # solve b=inv(L)b
      for i in range(2, n + 1):
        jmax = np.minimum(i - 1, k)
        for j in range(1, jmax + 1):
          x[i - 1, l] -= rot_mat_ldl[i - j - 1, j] * x[i - j - 1, l]

      # solve b=b/D
      for i in range(n):
        x[i, l] /= rot_mat_ldl[i, 0]

      # solve b=inv(t(L))b=inv(L*D*t(L))b
      for i in range(n - 1, 0, -1):
        jmax = np.minimum(n - i, k)
        for j in range(1, jmax + 1):
          x[i - 1, l] -= rot_mat_ldl[i - 1, j] * x[i + j - 1, l]

    return x

  def _bandsolve(self, rot_mat: np.ndarray, rhs_mat: np.ndarray) -> np.ndarray:
    """Solves the symmetric bandlinear system Ax = b.

    Here A is the rotated form of the band matrix and b is the right hand side.

    Args:
      rot_mat: Band square matrix in the rotated form. It's the visual rotation
        by 90 degrees of the matrix, where subdiagonal are discarded.
      rhs_mat: right hand side of the equation. Can be either a vector or a
        matrix. If not supplied, the function return the inverse of rot_mat.

    Returns:
      Solution of the linear problem.
    """

    nrow = rot_mat.shape[0]
    ncol = rot_mat.shape[1]
    if (nrow == ncol) & (rot_mat[nrow - 1, ncol - 1] != 0):
      raise ValueError('rot_mat should be a rotated matrix!')
    if rot_mat[nrow - 1, 1] != 0:
      raise ValueError('rot_mat should be a rotated matrix!')
    if len(rhs_mat) != nrow:
      raise ValueError('Dimension problem!')

    return self._bandsolve_kernel(rot_mat, rhs_mat[:, np.newaxis])

  def _weighted_ridge_solver(
      self,
      xx_rot: np.ndarray,
      xy: np.ndarray,
      degree: int,
      penalty: float,
      w: np.ndarray,
      old_par: np.ndarray,
      max_iterations: int = 1000,
      tol: float = 1e-8,
  ) -> np.ndarray | None:
    """Fits B-Splines with weighted penalization over differences of parameters.

    Args:
      xx_rot: The matrix X'X where X is the design matrix. This argument is
        given in the form of a band matrix, i.e., successive columns represent
        superdiagonals.
      xy: The vector of currently estimated points X'y, where y is the
        y-coordinate of the data.
      degree: The degree of the B-splines.
      penalty: Positive penalty constant.
      w: Vector of weights. The case w = np.ones(xx_rot.shape[0] - degree - 1)
        corresponds to fitting P-splines with difference order degree + 1. See
        Eilers, P., Marx, B. (1996) Flexible smoothing with B-splines and
        penalties.
      old_par: The previous parameter vector.
      max_iterations: Maximum number of Newton-Raphson iterations to be
        computed.
      tol: The tolerance chosen to diagnose convergence of the adaptive ridge
        procedure.

    Returns:
      The estimated parameter of the spline regression.
    """

    def _hessian_solver(par, xx_rot, xy, penalty, w, diff):
      """Inverts the hessian and multiplies it by the score.

      Args:
        par: The parameter vector.
        xx_rot: The matrix X'X where X is the design matrix. This argument is
          given in the form of a rotated band matrix, i.e., successive columns
          represent superdiagonals.
        xy: The vector of currently estimated points X'y, where y is the
          y-coordinate of the data.
        penalty: Positive penalty constant.
        w: Vector of weights.
        diff: The order of the differences of the parameter. Equals degree + 1
          in adaptive spline regression.

      Returns:
        The solution of the linear system: (X'X + penalty*D'WD)^{-1} X'y - par
      """
      if xx_rot.shape[1] != diff + 1:
        raise ValueError('Error: xx_rot must have diff + 1 columns')
      return (
          self._bandsolve(xx_rot + penalty * self._band_weight(w, diff), xy)[
              :, 0
          ]
          - par
      )

    par = None
    for _ in range(max_iterations):
      par = old_par + _hessian_solver(
          par=old_par,
          xx_rot=xx_rot,
          xy=xy,
          penalty=penalty,
          w=w,
          diff=degree + 1,
      )
      index = old_par != 0
      rel_error = np.max(abs(par - old_par)[index] / abs(old_par)[index])
      if rel_error < tol:
        break
      old_par = par

    return par
