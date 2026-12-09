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

"""This module contains common validation functions for Meridian data."""

from collections.abc import Sequence
import datetime as dt

from meridian import constants
import numpy as np
import xarray as xr

__all__ = [
    "check_coords_match",
    "validate_time_coord_format",
]


def validate_time_coord_format(array: xr.DataArray | None):
  """Validates the `time` dimensions format of the selected DataArray.

  The `time` dimension of the selected array must have labels that are
  formatted in the Meridian conventional `"yyyy-mm-dd"` format.

  Args:
    array: An optional DataArray to validate.
  """
  if array is None:
    return

  # The component data arrays from the input data builders that call this helper
  # method should only have one of either `media_time` or `time` as its time
  # dimension.
  target_coords = [constants.TIME, constants.MEDIA_TIME]

  for coord_name in target_coords:
    if (values := array.coords.get(coord_name)) is not None:
      for time in values:
        try:
          dt.datetime.strptime(time.item(), constants.DATE_FORMAT)
        except (TypeError, ValueError) as exc:
          raise ValueError(
              f"Invalid {coord_name} label: {time.item()!r}. "
              f"Expected format: '{constants.DATE_FORMAT}'"
          ) from exc


def check_coords_match(dim: str, arrays: Sequence[xr.DataArray | None]):
  """Verifies that the coordinates of the appropriate arrays match."""
  arrays = [arr for arr in arrays if arr is not None and dim in arr.coords]
  if not arrays:
    return
  first_coords = arrays[0].coords[dim].values  # pyrefly: ignore[missing-attribute]
  for arr in arrays[1:]:
    if not np.array_equal(arr.coords[dim].values, first_coords):  # pyrefly: ignore[missing-attribute]
      name = arr.name if arr.name is not None else "Unnamed"  # pyrefly: ignore[missing-attribute]
      raise ValueError(
          f"`{dim}` coordinates of array `{name}` don't match."
      )


def resolve_name_indices(
    names: Sequence[str],
    universe: Sequence[str],
    *,
    spec_name: str,
    dim_name: str,
) -> list[int]:
  """Resolves coordinate names to their positional indices.

  Args:
    names: The names to resolve.
    universe: The ordered coordinate values to resolve against.
    spec_name: The `ModelSpec` attribute being compiled, used in error messages.
    dim_name: The input data dimension being resolved against, used in error
      messages.

  Returns:
    The index of each name in `universe`, in the order given.

  Raises:
    ValueError: If any name is absent from `universe`.
  """
  index_of = {name: index for index, name in enumerate(universe)}
  unknown = [name for name in names if name not in index_of]
  if unknown:
    raise ValueError(
        f"`{spec_name}` refers to {dim_name} that are not in the input data:"
        f" {sorted(unknown)}. Available {dim_name}: {sorted(universe)}."
    )
  return [index_of[name] for name in names]
