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

"""Backend Abstraction Layer for Meridian."""

import abc
from collections.abc import Callable
import contextvars
import dataclasses
import functools
import itertools
import os
import queue
import threading
from typing import Any, Optional, Sequence, Tuple, TYPE_CHECKING, Union
import warnings

from meridian.backend import config
import numpy as np
from typing_extensions import Literal


# The conditional imports in this module are a deliberate design choice for the
# backend abstraction layer. The TFP-on-JAX substrate provides a nearly
# identical API to the standard TFP library, making an alias-based approach more
# pragmatic than a full Abstract Base Class implementation, which would require
# extensive boilerplate.
# pylint: disable=g-import-not-at-top,g-bad-import-order

_DEFAULT_INT = "int64"

_TENSORFLOW_TILE_KEYWORD = "multiples"
_JAX_TILE_KEYWORD = "reps"

_ARG_AUTOGRAPH = "autograph"
_ARG_JIT_COMPILE = "jit_compile"
_ARG_STATIC_ARGNUMS = "static_argnums"
_ARG_STATIC_ARGNAMES = "static_argnames"

_DEFAULT_SEED_DTYPE = "int32"
_MAX_INT32 = np.iinfo(np.int32).max

if TYPE_CHECKING:
  import jax as _jax
  import tensorflow as _tf

  TensorShapeInstance = Union[_tf.TensorShape, Tuple[int, ...]]

SeedType = Any

__all__ = [
    "ExtensionType",
    "RNGHandler",
    "Tensor",
    "TensorShape",
    "adstock_process",
    "computation_backend",
    "computation_precision",
    "config",
    "make_ndarray",
    "make_tensor_proto",
    "result_type",
    "set_random_seed",
    "stabilize_rf_roi_grid",
    "standardize_dtype",
    "to_tensor",
    "vectorized_map",
    "xla_windowed_adaptive_nuts",
]


def standardize_dtype(dtype: Any) -> str:
  """Converts a backend-specific dtype to a standard string representation.

  Args:
    dtype: A backend-specific dtype object (e.g., tf.DType, np.dtype).

  Returns:
    A canonical string representation of the dtype (e.g., 'float32').
  """

  # Handle None explicitly, as np.dtype(None) defaults to float64.

  if dtype is None:
    return str(None)

  if hasattr(dtype, "as_numpy_dtype"):
    dtype = dtype.as_numpy_dtype

  try:
    return np.dtype(dtype).name
  except TypeError:
    return str(dtype)


def result_type(*types: Any) -> str:
  """Infers the result dtype from a list of input types, backend-agnostically.

  This acts as the single source of truth for type promotion rules. The
  promotion logic is designed to be consistent across all backends.

  Rule: If any input is a float, the result is float32. Otherwise, the result
  is int64 to match NumPy/JAX's default behavior for precision.

  Args:
    *types: A variable number of type objects (e.g., `<class 'int'>`,
      np.dtype('float32')).

  Returns:
    A string representing the promoted dtype.
  """
  standardized_types = []
  for t in types:
    if t is None:
      continue
    try:
      # Standardize the input type before checking promotion rules.
      standardized_types.append(standardize_dtype(t))
    except Exception:  # pylint: disable=broad-except
      # Fallback if standardization fails for an unexpected type.
      standardized_types.append(str(t))

  if any("float" in t for t in standardized_types):
    return _DEFAULT_FLOAT
  return _DEFAULT_INT


def _resolve_dtype(dtype: Optional[Any], *args: Any) -> str:
  """Resolves the final dtype for an operation.

  If a dtype is explicitly provided, it's returned. Otherwise, it infers the
  dtype from the input arguments using the backend-agnostic `result_type`
  promotion rules.

  Args:
    dtype: The user-provided dtype, which may be None.
    *args: The input arguments to the operation, used for dtype inference.

  Returns:
    A string representing the resolved dtype.
  """
  if dtype is not None:
    return standardize_dtype(dtype)

  input_types = [
      getattr(arg, "dtype", type(arg)) for arg in args if arg is not None
  ]
  return result_type(*input_types)


# --- Private Backend-Specific Implementations ---
def _jax_stabilize_rf_roi_grid(
    spend_grid: np.ndarray,
    outcome_grid: np.ndarray,
    n_rf_channels: int,
) -> np.ndarray:
  """Stabilizes the RF ROI grid for JAX using a stable index lookup."""
  new_outcome_grid = outcome_grid.copy()
  rf_slice = slice(-n_rf_channels, None)
  rf_spend_grid = spend_grid[:, rf_slice]
  rf_outcome_grid = new_outcome_grid[:, rf_slice]

  last_valid_indices = np.sum(~np.isnan(rf_spend_grid), axis=0) - 1
  channel_indices = np.arange(n_rf_channels)

  ref_spend = rf_spend_grid[last_valid_indices, channel_indices]
  ref_outcome = rf_outcome_grid[last_valid_indices, channel_indices]

  rf_roi = np.divide(
      ref_outcome,
      ref_spend,
      out=np.zeros_like(ref_outcome, dtype=np.float64),
      where=(ref_spend != 0),
  )

  new_outcome_grid[:, rf_slice] = rf_roi * rf_spend_grid
  return new_outcome_grid


def _tf_stabilize_rf_roi_grid(
    spend_grid: np.ndarray,
    outcome_grid: np.ndarray,
    n_rf_channels: int,
) -> np.ndarray:
  """Stabilizes the RF ROI grid for TF using nanmax logic."""
  new_outcome_grid = outcome_grid.copy()
  rf_slice = slice(-n_rf_channels, None)
  rf_outcome_max = np.nanmax(new_outcome_grid[:, rf_slice], axis=0)
  rf_spend_max = np.nanmax(spend_grid[:, rf_slice], axis=0)

  rf_roi = np.divide(
      rf_outcome_max,
      rf_spend_max,
      out=np.zeros_like(rf_outcome_max, dtype=np.float64),
      where=(rf_spend_max != 0),
  )

  new_outcome_grid[:, rf_slice] = rf_roi * spend_grid[:, rf_slice]
  return new_outcome_grid


def _jax_arange(
    start: Any,
    stop: Optional[Any] = None,
    step: Any = 1,
    dtype: Optional[Any] = None,
) -> "_jax.Array":
  """JAX implementation for arange."""

  # Import locally to make the function self-contained.

  import jax.numpy as jnp

  resolved_dtype = _resolve_dtype(dtype, start, stop, step)
  return jnp.arange(start, stop, step=step, dtype=resolved_dtype)


def _tf_arange(
    start: Any,
    stop: Optional[Any] = None,
    step: Any = 1,
    dtype: Optional[Any] = None,
) -> "_tf.Tensor":
  """TensorFlow implementation for arange."""
  import tensorflow as tf

  resolved_dtype = _resolve_dtype(dtype, start, stop, step)
  try:
    return tf.range(start, limit=stop, delta=step, dtype=resolved_dtype)
  except tf.errors.NotFoundError:
    result = tf.range(start, limit=stop, delta=step, dtype=tf.float32)
    return tf.cast(result, resolved_dtype)


def _jax_cast(x: Any, dtype: Any) -> "_jax.Array":
  """JAX implementation for cast."""
  return jax_ops.asarray(x, dtype=dtype)


def _jax_vectorized_map(fn: Any, elems: Any) -> Any:
  """JAX implementation for vectorized_map."""
  import jax  # pylint: disable=redefined-outer-name

  return jax.vmap(fn)(elems)


def _tf_vectorized_map(fn: Any, elems: Any) -> Any:
  """TensorFlow implementation for vectorized_map."""
  import tensorflow as tf

  return tf.vectorized_map(fn, elems)


def _jax_eye(n: int, dtype: Optional[Any] = None) -> "_jax.Array":
  """Returns an `n` x `n` identity matrix.

  Args:
    n: Number of rows and columns in the output matrix.
    dtype: Optional element dtype. Defaults to the active backend float dtype.

  Returns:
    A JAX array of shape `(n, n)` with ones on the diagonal and zeros elsewhere.
  """
  import jax.numpy as jnp

  resolved_dtype = (
      _DEFAULT_FLOAT if dtype is None else standardize_dtype(dtype)
  )
  return jnp.eye(n, dtype=resolved_dtype)


def _tf_eye(n: int, dtype: Optional[Any] = None) -> "_tf.Tensor":
  """Returns an `n` x `n` identity matrix.

  Args:
    n: Number of rows and columns in the output matrix.
    dtype: Optional element dtype. Defaults to the active backend float dtype.

  Returns:
    A TensorFlow tensor of shape `(n, n)` with ones on the diagonal and zeros
    elsewhere.
  """
  import tensorflow as tf

  resolved_dtype = (
      _DEFAULT_FLOAT if dtype is None else standardize_dtype(dtype)
  )
  return tf.eye(n, dtype=resolved_dtype)


def _jax_cholesky_solve(chol: Any, rhs: Any) -> "_jax.Array":
  """Solves `(chol @ chol.T) @ x = rhs` given a lower-triangular Cholesky factor.

  Args:
    chol: Lower-triangular Cholesky factor of shape `(..., n, n)`.
    rhs: Right-hand side tensor. Treated as a vector (or batch of vectors) of
      shape `(..., n)` when `len(rhs.shape) == len(chol.shape) - 1`, or as a
      matrix (or batch of matrices) of shape `(..., n, k)` when `rhs` has the
      same rank as `chol`.

  Returns:
    A JAX array with the same shape as `rhs` containing the solution `x`.
  """
  import jax.scipy.linalg as jsp_linalg

  rhs_is_1d = len(rhs.shape) == len(chol.shape) - 1
  rhs_2d = rhs[..., None] if rhs_is_1d else rhs
  solved = jsp_linalg.cho_solve((chol, True), rhs_2d)
  return solved[..., 0] if rhs_is_1d else solved


def _tf_cholesky_solve(chol: Any, rhs: Any) -> "_tf.Tensor":
  """Solves `(chol @ chol.T) @ x = rhs` given a lower-triangular Cholesky factor.

  Args:
    chol: Lower-triangular Cholesky factor of shape `(..., n, n)`.
    rhs: Right-hand side tensor. Treated as a vector (or batch of vectors) of
      shape `(..., n)` when `len(rhs.shape) == len(chol.shape) - 1`, or as a
      matrix (or batch of matrices) of shape `(..., n, k)` when `rhs` has the
      same rank as `chol`.

  Returns:
    A TensorFlow tensor with the same shape as `rhs` containing the solution
    `x`.
  """
  import tensorflow as tf

  rhs_is_1d = len(rhs.shape) == len(chol.shape) - 1
  rhs_2d = rhs[..., None] if rhs_is_1d else rhs
  solved = tf.linalg.cholesky_solve(chol, rhs_2d)
  return solved[..., 0] if rhs_is_1d else solved


def _jax_logdet_positive_definite(matrix: Any) -> "_jax.Array":
  """Computes `log(det(matrix))` for a symmetric positive-definite matrix.

  Args:
    matrix: Symmetric positive-definite matrix (or batch of matrices) of shape
      `(..., n, n)`.

  Returns:
    A JAX array of shape `(...)` containing the natural log-determinant.
  """
  import jax.numpy as jnp

  return jnp.linalg.slogdet(matrix)[1]


def _tf_logdet_positive_definite(matrix: Any) -> "_tf.Tensor":
  """Computes `log(det(matrix))` for a symmetric positive-definite matrix.

  Args:
    matrix: Symmetric positive-definite matrix (or batch of matrices) of shape
      `(..., n, n)`.

  Returns:
    A TensorFlow tensor of shape `(...)` containing the natural log-determinant.
  """
  import tensorflow as tf

  return tf.linalg.logdet(matrix)


def _check_scalar_output(value: Any, fn_name: str) -> None:
  """Raises `ValueError` if `value` is not a scalar tensor."""
  shape = getattr(value, "shape", None)
  if shape is None:
    raise ValueError(
        f"`{fn_name}` requires `fn` to return a scalar tensor; got"
        f" {type(value).__name__}."
    )
  if len(shape) != 0:
    raise ValueError(
        f"`{fn_name}` requires `fn` to return a scalar tensor; got shape"
        f" {tuple(shape)}."
    )


def _jax_value_and_grad(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
  """Returns a compiled callable computing `(fn(x), grad(fn)(x))`.

  Args:
    fn: Differentiable scalar-valued function of a single tensor argument `x`.

  Returns:
    A JIT-compiled callable mapping `x` to `(value, gradient)`, where `gradient`
    has the same shape and dtype as `x` (zeros if `fn(x)` does not depend on
    `x`).

  Raises:
    ValueError: If `fn(x)` is not a scalar tensor.
  """
  import jax  # pylint: disable=redefined-outer-name

  def _scalar_fn(x):
    val = fn(x)
    _check_scalar_output(val, "value_and_grad")
    return val

  return jax.jit(jax.value_and_grad(_scalar_fn))


def _tf_value_and_grad(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
  """Returns a compiled callable computing `(fn(x), grad(fn)(x))`.

  Args:
    fn: Differentiable scalar-valued function of a single tensor argument `x`.

  Returns:
    A `tf.function`-compiled callable mapping `x` to `(value, gradient)`, where
    `gradient` has the same shape and dtype as `x` (zeros if `fn(x)` does not
    depend on `x`).

  Raises:
    ValueError: If `fn(x)` is not a scalar tensor.
  """
  import tensorflow as tf

  @tf.function(autograph=False)
  def _val_and_grad(x):
    with tf.GradientTape() as tape:
      tape.watch(x)
      val = fn(x)
      _check_scalar_output(val, "value_and_grad")
    grad = tape.gradient(
        val, x, unconnected_gradients=tf.UnconnectedGradients.ZERO
    )
    return val, grad

  return _val_and_grad


def _jax_hessian(fn: Callable[[Any], Any], x: Any) -> "_jax.Array":
  """Computes the exact Hessian matrix of scalar-valued `fn` at 1-D `x`.

  Args:
    fn: Twice-differentiable scalar-valued function of a 1-D tensor.
    x: 1-D point `(n,)` at which to evaluate the Hessian.

  Returns:
    A JAX array of shape `(n, n)` with `x.dtype` containing the Hessian matrix.

  Raises:
    ValueError: If `x` is not a 1-D tensor or `fn(x)` is not a scalar tensor.
  """
  import jax  # pylint: disable=redefined-outer-name
  import jax.numpy as jnp

  if len(x.shape) != 1:
    raise ValueError(
        f"`hessian` requires a 1-D tensor `x`; got shape {tuple(x.shape)}."
    )
  if int(x.shape[0]) == 0:
    _check_scalar_output(fn(x), "hessian")
    return jnp.zeros((0, 0), dtype=x.dtype)

  def _scalar_fn(point):
    value = fn(point)
    _check_scalar_output(value, "hessian")
    return value

  return jax.jit(jax.hessian(_scalar_fn))(x)


def _tf_hessian(fn: Callable[[Any], Any], x: Any) -> "_tf.Tensor":
  """Computes the exact Hessian matrix of scalar-valued `fn` at 1-D `x`.

  Args:
    fn: Twice-differentiable scalar-valued function of a 1-D tensor.
    x: 1-D point `(n,)` at which to evaluate the Hessian.

  Returns:
    A TensorFlow tensor of shape `(n, n)` with `x.dtype` containing the Hessian
    matrix.

  Raises:
    ValueError: If `x` is not a 1-D tensor or `fn(x)` is not a scalar tensor.
  """
  import tensorflow as tf

  if len(x.shape) != 1:
    raise ValueError(
        f"`hessian` requires a 1-D tensor `x`; got shape {tuple(x.shape)}."
    )
  if int(x.shape[0]) == 0:
    _check_scalar_output(fn(x), "hessian")
    return tf.zeros((0, 0), dtype=x.dtype)

  reached_jacobian = False

  def _make_hessian_fn(use_pfor: bool):
    @tf.function(autograph=False)
    def _hessian(point):
      nonlocal reached_jacobian
      with tf.GradientTape() as outer_tape:
        outer_tape.watch(point)
        with tf.GradientTape() as inner_tape:
          inner_tape.watch(point)
          value = fn(point)
          _check_scalar_output(value, "hessian")
        gradient = inner_tape.gradient(
            value, point, unconnected_gradients=tf.UnconnectedGradients.ZERO
        )
      reached_jacobian = True
      return outer_tape.jacobian(
          gradient,
          point,
          unconnected_gradients=tf.UnconnectedGradients.ZERO,
          experimental_use_pfor=use_pfor,
      )

    return _hessian

  # TensorFlow's `pfor` converter rejects VJPs of repeated-label `einsum` ops
  # (e.g., `ii->i` whose backward pass emits `i->ii`), so retry with sequential
  # `while_loop` Jacobian evaluation when `pfor` conversion fails.
  try:
    return _make_hessian_fn(use_pfor=True)(x)
  except (
      tf.errors.InvalidArgumentError,
      ValueError,
      NotImplementedError,
  ):
    if not reached_jacobian:
      raise
    return _make_hessian_fn(use_pfor=False)(x)


def _jax_divide_no_nan(x, y):
  """JAX implementation for divide_no_nan."""
  import jax.numpy as jnp

  return jnp.where(y != 0, jnp.divide(x, y), 0.0)


def _jax_function_wrapper(func=None, **kwargs):
  """A wrapper for jax.jit that handles TF-like args and static args.

  This wrapper provides compatibility with TensorFlow's `tf.function` arguments
  and improves ergonomics when decorating class methods in JAX.

  By default, if neither `static_argnums` nor `static_argnames` are provided, it
  defaults `static_argnums` to `(0,)`. This assumes the function is a method
  where the first argument (`self` or `cls`) should be treated as static.

  To disable this behavior for plain functions, explicitly provide an empty
  tuple: `@backend.function(static_argnums=())`.

  Args:
    func: The function to wrap.
    **kwargs: Keyword arguments passed to jax.jit. TF-specific arguments (like
      `jit_compile`) are ignored.

  Returns:
    The wrapped function or a decorator.
  """
  jit_kwargs = kwargs.copy()

  jit_kwargs.pop(_ARG_JIT_COMPILE, None)
  jit_kwargs.pop(_ARG_AUTOGRAPH, None)

  if _ARG_STATIC_ARGNUMS in jit_kwargs:
    if not jit_kwargs[_ARG_STATIC_ARGNUMS]:
      jit_kwargs.pop(_ARG_STATIC_ARGNUMS)
  else:
    jit_kwargs[_ARG_STATIC_ARGNUMS] = (0,)

  decorator = functools.partial(jax.jit, **jit_kwargs)

  if func:
    return decorator(func)
  return decorator


def _tf_function_wrapper(func=None, **kwargs):
  """A wrapper for tf.function that ignores JAX-specific arguments."""
  import tensorflow as tf

  kwargs.pop(_ARG_STATIC_ARGNAMES, None)
  kwargs.pop(_ARG_STATIC_ARGNUMS, None)

  decorator = tf.function(**kwargs)

  if func:
    return decorator(func)
  return decorator


def _jax_compile_temporary_function(
    func: Callable[..., Any],
) -> Callable[..., Any]:
  """Compiles a function that its caller creates anew on every call.

  Args:
    func: The function to compile.

  Returns:
    `func` compiled with `jax.jit`.
  """
  import jax  # pylint: disable=redefined-outer-name

  return jax.jit(func)


def _tf_compile_temporary_function(
    func: Callable[..., Any],
) -> Callable[..., Any]:
  """Returns `func` uncompiled when its caller creates it anew on every call.

  TensorFlow does not free a discarded compiled function, so compiling a new
  function on every call would leak memory.

  Args:
    func: The function to return uncompiled.

  Returns:
    `func` unchanged.
  """
  return func


def _jax_nanmedian(a, axis=None):
  """JAX implementation for nanmedian."""
  import jax.numpy as jnp

  return jnp.nanmedian(a, axis=axis)


def _tf_nanmedian(a, axis=None):
  """TensorFlow implementation for nanmedian using numpy_function."""
  import tensorflow as tf

  return tf.numpy_function(
      lambda x: np.nanmedian(x, axis=axis).astype(x.dtype), [a], a.dtype
  )


def _jax_numpy_function(*args, **kwargs):  # pylint: disable=unused-argument
  raise NotImplementedError(
      "backend.numpy_function is not implemented for the JAX backend."
  )


def _jax_make_tensor_proto(values, dtype=None, shape=None):  # pylint: disable=unused-argument
  """JAX implementation for make_tensor_proto."""
  # pylint: disable=g-direct-tensorflow-import
  from tensorflow.core.framework import tensor_pb2
  from tensorflow.core.framework import tensor_shape_pb2
  from tensorflow.core.framework import types_pb2
  # pylint: enable=g-direct-tensorflow-import

  if not isinstance(values, np.ndarray):
    values = np.array(values)

  if dtype:
    numpy_dtype = np.dtype(dtype)
    values = values.astype(numpy_dtype)
  else:
    numpy_dtype = values.dtype

  dtype_map = {
      np.dtype(np.float16): types_pb2.DT_HALF,
      np.dtype(np.float32): types_pb2.DT_FLOAT,
      np.dtype(np.float64): types_pb2.DT_DOUBLE,
      np.dtype(np.int32): types_pb2.DT_INT32,
      np.dtype(np.uint8): types_pb2.DT_UINT8,
      np.dtype(np.uint16): types_pb2.DT_UINT16,
      np.dtype(np.uint32): types_pb2.DT_UINT32,
      np.dtype(np.uint64): types_pb2.DT_UINT64,
      np.dtype(np.int16): types_pb2.DT_INT16,
      np.dtype(np.int8): types_pb2.DT_INT8,
      np.dtype(np.int64): types_pb2.DT_INT64,
      np.dtype(np.complex64): types_pb2.DT_COMPLEX64,
      np.dtype(np.complex128): types_pb2.DT_COMPLEX128,
      np.dtype(np.bool_): types_pb2.DT_BOOL,
      # Note: String types are handled outside the map.
  }
  proto_dtype = dtype_map.get(numpy_dtype)
  if proto_dtype is None and numpy_dtype.kind in ("S", "U"):
    proto_dtype = types_pb2.DT_STRING

  if proto_dtype is None:
    raise TypeError(
        f"Unsupported dtype for TensorProto conversion: {numpy_dtype}"
    )

  proto = tensor_pb2.TensorProto(
      dtype=proto_dtype,
      tensor_shape=tensor_shape_pb2.TensorShapeProto(
          dim=[
              tensor_shape_pb2.TensorShapeProto.Dim(size=d)
              for d in values.shape
          ]
      ),
  )

  if proto_dtype != types_pb2.DT_STRING and values.size > 1:
    proto.tensor_content = values.tobytes()
  else:
    flat_values = values.flatten()
    if proto_dtype == types_pb2.DT_FLOAT:
      proto.float_val.extend(flat_values)
    elif proto_dtype == types_pb2.DT_DOUBLE:
      proto.double_val.extend(flat_values)
    elif proto_dtype == types_pb2.DT_INT32:
      proto.int_val.extend(flat_values)
    elif proto_dtype == types_pb2.DT_INT64:
      proto.int64_val.extend(flat_values)
    elif proto_dtype == types_pb2.DT_BOOL:
      proto.bool_val.extend(flat_values)
    elif proto_dtype == types_pb2.DT_UINT32:
      proto.uint32_val.extend(flat_values)
    elif proto_dtype == types_pb2.DT_UINT64:
      proto.uint64_val.extend(flat_values)
    elif proto_dtype == types_pb2.DT_STRING:
      proto.string_val.extend(
          [v.encode("utf-8") if isinstance(v, str) else v for v in flat_values]
      )
    else:
      proto.tensor_content = values.tobytes()

  return proto


def _jax_make_ndarray(proto):
  """JAX implementation for make_ndarray."""
  # pylint: disable=g-direct-tensorflow-import
  from tensorflow.core.framework import types_pb2
  # pylint: enable=g-direct-tensorflow-import

  dtype_map = {
      types_pb2.DT_HALF: np.float16,
      types_pb2.DT_FLOAT: np.float32,
      types_pb2.DT_DOUBLE: np.float64,
      types_pb2.DT_INT32: np.int32,
      types_pb2.DT_UINT8: np.uint8,
      types_pb2.DT_UINT16: np.uint16,
      types_pb2.DT_UINT32: np.uint32,
      types_pb2.DT_UINT64: np.uint64,
      types_pb2.DT_INT16: np.int16,
      types_pb2.DT_INT8: np.int8,
      types_pb2.DT_INT64: np.int64,
      types_pb2.DT_COMPLEX64: np.complex64,
      types_pb2.DT_COMPLEX128: np.complex128,
      types_pb2.DT_BOOL: np.bool_,
      types_pb2.DT_STRING: np.bytes_,
  }
  if proto.dtype not in dtype_map:
    raise TypeError(f"Unsupported TensorProto dtype: {proto.dtype}")

  shape = [d.size for d in proto.tensor_shape.dim]
  dtype = dtype_map[proto.dtype]

  if proto.tensor_content:
    num_elements = np.prod(shape).item() if shape else 0
    # When deserializing a string from tensor_content, the itemsize is not
    # explicitly stored. We must infer it from the content length and shape.
    if dtype == np.bytes_ and num_elements > 0:
      content_len = len(proto.tensor_content)
      itemsize = content_len // num_elements
      if itemsize * num_elements != content_len:
        raise ValueError(
            "Tensor content size is not a multiple of the number of elements"
            " for string dtype."
        )
      dtype = np.dtype(f"S{itemsize}")

    return (
        np.frombuffer(proto.tensor_content, dtype=dtype).copy().reshape(shape)
    )

  # Fallback for protos that store data in val fields instead of tensor_content.
  if dtype == np.float32:
    val_field = proto.float_val
  elif dtype == np.float64:
    val_field = proto.double_val
  elif dtype == np.int32:
    val_field = proto.int_val
  elif dtype == np.int64:
    val_field = proto.int64_val
  elif dtype == np.bool_:
    val_field = proto.bool_val
  else:
    if proto.string_val:
      return np.array(proto.string_val, dtype=np.bytes_).reshape(shape)
    if not any(shape):
      return np.array([], dtype=dtype).reshape(shape)
    raise TypeError(
        f"Unsupported dtype for TensorProto value field fallback: {dtype}"
    )

  return np.array(val_field, dtype=dtype).reshape(shape)


def _jax_get_indices_where(condition):
  """JAX implementation for get_indices_where."""
  import jax.numpy as jnp

  return jnp.stack(jnp.where(condition), axis=-1)


def _tf_get_indices_where(condition):
  """TensorFlow implementation for get_indices_where."""
  import tensorflow as tf

  return tf.where(condition)


def _jax_split(value, num_or_size_splits, axis=0):
  """JAX implementation for split that accepts size splits."""
  import jax.numpy as jnp

  if not isinstance(num_or_size_splits, int):
    # `jnp.split` requires concrete (static) indices. Computing them with
    # `jnp.cumsum` yields tracers under `jax.jit`, which raises a
    # `ConcretizationTypeError`. Use NumPy so the indices stay static.
    indices = np.cumsum(np.asarray(num_or_size_splits))[:-1].tolist()
    return jnp.split(value, indices, axis=axis)

  return jnp.split(value, num_or_size_splits, axis=axis)


def _jax_tile(*args, **kwargs):
  """JAX wrapper for tile that supports the `multiples` keyword argument."""
  import jax.numpy as jnp

  if _TENSORFLOW_TILE_KEYWORD in kwargs:
    kwargs[_JAX_TILE_KEYWORD] = kwargs.pop(_TENSORFLOW_TILE_KEYWORD)
  return jnp.tile(*args, **kwargs)


def _jax_unique_with_counts(x):
  """JAX implementation for unique_with_counts."""
  import jax.numpy as jnp

  y, counts = jnp.unique(x, return_counts=True)
  # The TF version returns a tuple of (y, idx, count). The idx is not used in
  # the calling code, so we can return None for it to maintain tuple structure.
  return y, None, counts


def _tf_unique_with_counts(x):
  """TensorFlow implementation for unique_with_counts."""
  import tensorflow as tf

  return tf.unique_with_counts(x)


def _jax_boolean_mask(tensor, mask, axis=None):
  """JAX implementation for boolean_mask that supports an axis argument."""
  import jax.numpy as jnp

  if axis is None:
    axis = 0
  mask = jnp.asarray(mask)
  tensor_swapped = jnp.moveaxis(tensor, axis, 0)
  masked = tensor_swapped[mask]
  return jnp.moveaxis(masked, 0, axis)


def _tf_boolean_mask(tensor, mask, axis=None):
  """TensorFlow implementation for boolean_mask."""
  import tensorflow as tf

  return tf.boolean_mask(tensor, mask, axis=axis)


def _jax_gather(params, indices, axis=0):
  """JAX implementation for gather with axis support."""
  import jax.numpy as jnp

  if isinstance(params, (list, tuple)):
    params = np.array(params)

  # JAX can't JIT-compile operations on string or object arrays. We detect
  # these types and fall back to standard NumPy operations.
  if isinstance(params, np.ndarray) and params.dtype.kind in ("S", "U", "O"):
    return np.take(params, np.asarray(indices), axis=axis)

  return jnp.take(params, indices, axis=axis)


def _tf_gather(params, indices, axis=0):
  """TensorFlow implementation for gather."""
  import tensorflow as tf

  return tf.gather(params, indices, axis=axis)


def _jax_fill(dims, value):
  """JAX implementation for fill."""
  import jax.numpy as jnp

  return jnp.full(dims, value)


def _tf_fill(dims, value):
  """TensorFlow implementation for fill."""
  import tensorflow as tf

  return tf.fill(dims, value)


def _jax_argmax(tensor, axis=None):
  """JAX implementation for argmax, aligned with TensorFlow's default.

  This function finds the indices of the maximum values along a specified axis.
  Crucially, it mimics the default behavior of TensorFlow's `tf.argmax`, where
  if `axis` is `None`, the operation defaults to `axis=0`. This differs from
  NumPy's and JAX's native `argmax` behavior, which would flatten the array
  before finding the index.

  Args:
    tensor: The input JAX array.
    axis: An integer specifying the axis along which to find the index of the
      maximum value. If `None`, it defaults to `0` to match TensorFlow's
      behavior.

  Returns:
    A JAX array containing the indices of the maximum values.
  """
  import jax.numpy as jnp

  if axis is None:
    axis = 0
  return jnp.argmax(tensor, axis=axis)


def _tf_argmax(tensor, axis=None):
  """TensorFlow implementation for argmax."""
  import tensorflow as tf

  return tf.argmax(tensor, axis=axis)


def _jax_broadcast_dynamic_shape(shape_x, shape_y):
  """JAX implementation for broadcast_dynamic_shape."""
  import jax.numpy as jnp

  return jnp.broadcast_shapes(shape_x, shape_y)


def _jax_tensor_shape(dims):
  """JAX implementation for TensorShape."""
  if isinstance(dims, int):
    return (dims,)

  return tuple(dims)


def _jax_transpose(a, perm=None):
  """JAX wrapper for transpose to support the 'perm' keyword argument."""
  import jax.numpy as jnp

  return jnp.transpose(a, axes=perm)


def _jax_get_seed_data(seed: Any) -> Optional[np.ndarray]:
  """Extracts the underlying numerical data from a JAX PRNGKey."""
  if seed is None:
    return None

  return np.array(jax.random.key_data(seed))


def _tf_get_seed_data(seed: Any) -> Optional[np.ndarray]:
  """Converts a TensorFlow-style seed into a NumPy array."""
  if seed is None:
    return None
  return np.array(seed)


def _jax_convert_to_tensor(data, dtype=None):
  """Converts data to a JAX array, handling strings as NumPy arrays.

  This function explicitly unwraps objects with a `.values` attribute (e.g.,
  pandas.DataFrame, xarray.DataArray) to access the underlying NumPy array,
  provided that `.values` is not a method. This takes precedence over the
  `__array__` protocol.

  It also handles precision mismatches: if `data` is float64 and `dtype` is
  not specified, and JAX x64 mode is disabled (default), it issues a warning
  and explicitly casts to float32 to match the backend default and prevent
  silent precision loss or type errors in downstream operations.

  Args:
    data: The data to convert.
    dtype: The desired data type.

  Returns:
    A JAX array, or a NumPy array if the dtype is a string type.
  """
  # Unwrap xarray.DataArray, pandas.Series, and pandas.DataFrame objects.
  # These objects wrap the underlying NumPy array in a .values attribute.
  if hasattr(data, "values") and not callable(data.values):
    data = data.values

  # Convert to numpy array upfront to simplify dtype inspection below.
  # A standard Python float is 64-bit, and this conversion allows the
  # subsequent logic to correctly detect and handle potential float64
  # downcasting for scalar inputs.
  if isinstance(data, (list, tuple, float)):
    data = np.array(data)

  # JAX does not natively support string tensors in the same way TF does.
  # If a string dtype is requested, or if the data is inherently strings,
  # we fall back to a standard NumPy array.
  is_string_target = False
  if dtype is not None:
    try:
      if np.dtype(dtype).kind in ("S", "U"):
        is_string_target = True
    except TypeError:
      # This can happen if dtype is not a valid dtype specifier,
      # let jax.asarray handle it.
      pass

  is_string_data = isinstance(data, np.ndarray) and data.dtype.kind in (
      "S",
      "U",
  )

  if is_string_target:
    return np.array(data, dtype=dtype)

  if dtype is None and is_string_data:
    return data

  # If the user provides float64 data but does not request a specific dtype,
  # and JAX 64-bit mode is disabled, JAX would implicitly truncate.
  # We cast to float32 and warn the user to prevent silent mismatches.
  if dtype is None:
    is_float64_input = hasattr(data, "dtype") and data.dtype == np.float64
    if is_float64_input:
      if not jax.config.jax_enable_x64:
        warnings.warn(
            "Input data is float64. Casting to float32 to match backend "
            "default precision.",
            UserWarning,
        )
        dtype = jax_ops.float32

  return jax_ops.asarray(data, dtype=dtype)


def _tf_nanmean(a, axis=None, keepdims=False):
  import tensorflow.experimental.numpy as tnp

  return tf_backend.convert_to_tensor(
      tnp.nanmean(a, axis=axis, keepdims=keepdims)
  )


def _tf_nansum(a, axis=None, keepdims=False):
  import tensorflow.experimental.numpy as tnp

  return tf_backend.convert_to_tensor(
      tnp.nansum(a, axis=axis, keepdims=keepdims)
  )


def _tf_nanvar(a, axis=None, keepdims=False):
  """Calculates variance ignoring NaNs, strictly returning a Tensor."""
  import tensorflow as tf
  import tensorflow.experimental.numpy as tnp
  # We implement two-pass variance to correctly handle NaNs and ensure
  # all operations remain within the TF graph (maintaining differentiability).
  a_tensor = tf.convert_to_tensor(a)
  mean = tnp.nanmean(a_tensor, axis=axis, keepdims=True)
  sq_diff = tf.math.squared_difference(a_tensor, mean)
  var = tnp.nanmean(sq_diff, axis=axis, keepdims=keepdims)
  return tf.convert_to_tensor(var)


def _jax_one_hot(
    indices, depth, on_value=None, off_value=None, axis=None, dtype=None
):
  """JAX implementation for one_hot."""
  import jax.numpy as jnp

  resolved_dtype = _resolve_dtype(dtype, on_value, off_value, 1, 0)
  jax_axis = -1 if axis is None else axis

  one_hot_result = jax.nn.one_hot(
      indices, num_classes=depth, dtype=jnp.dtype(resolved_dtype), axis=jax_axis
  )

  on_val = 1 if on_value is None else on_value
  off_val = 0 if off_value is None else off_value

  if on_val == 1 and off_val == 0:
    return one_hot_result

  on_tensor = jnp.array(on_val, dtype=jnp.dtype(resolved_dtype))
  off_tensor = jnp.array(off_val, dtype=jnp.dtype(resolved_dtype))

  return jnp.where(one_hot_result == 1, on_tensor, off_tensor)


def _jax_roll(a, shift, axis=None):
  """JAX implementation for roll."""
  import jax.numpy as jnp

  return jnp.roll(a, shift, axis=axis)


def _tf_roll(a, shift: Sequence[int], axis=None):
  """TensorFlow implementation for roll that handles axis=None."""
  import tensorflow as tf

  if axis is None:
    original_shape = tf.shape(a)
    flat_tensor = tf.reshape(a, [-1])
    rolled_flat = tf.roll(flat_tensor, shift=shift, axis=0)
    return tf.reshape(rolled_flat, original_shape)
  return tf.roll(a, shift, axis=axis)


def _jax_enable_op_determinism():
  """No-op for JAX. Determinism is handled via stateless PRNGKeys."""
  warnings.warn(
      "op determinism is a TensorFlow-specific concept and has no effect when"
      " using the JAX backend."
  )


def _tf_block_until_ready(tensors: Any) -> Any:
  """Returns `tensors` unchanged: TensorFlow eager execution is synchronous.

  This is the TensorFlow counterpart of `jax.block_until_ready`, which waits for
  the asynchronously dispatched computation of a structure of arrays.

  Args:
    tensors: Any structure of tensors.

  Returns:
    `tensors`, unchanged.
  """
  return tensors


# --- Backend Initialization ---
_BACKEND = config.get_backend()

# We expose standardized functions directly at the module level (backend.foo)
# to provide a consistent, NumPy-like API across backends. The '_ops' object
# is a private member for accessing the full, raw backend library if necessary,
# but usage should prefer the top-level standardized functions.

if _BACKEND == config.Backend.JAX:
  import jax
  import jax.numpy as jax_ops
  import tensorflow_probability.substrates.jax as tfp_jax
  from jax import tree_util

  class ExtensionType:
    """A JAX-compatible stand-in for tf.experimental.ExtensionType.

    This class registers itself as a JAX Pytree node, allowing it to be passed
    through JIT-compiled functions.
    """

    def __init_subclass__(cls, **kwargs):
      super().__init_subclass__(**kwargs)
      tree_util.register_pytree_node(
          cls,
          cls._tree_flatten,
          cls._tree_unflatten,
      )

    def _tree_flatten(self):
      """Flattens the object for JAX tracing.

      Fields containing JAX arrays (or convertibles) are treated as children.
      Fields containing strings or NumPy string arrays must be treated as
      auxiliary data because JAX cannot trace non-numeric/non-boolean data.

      Returns:
        A tuple of (children, aux_data), where children are the
        tracer-compatible parts of the object, and aux_data contains auxiliary
        information needed for unflattening.
      """
      d = vars(self)
      all_keys = sorted(d.keys())
      children = []
      aux = {}
      children_keys = []

      for k in all_keys:
        v = d[k]
        # Identify string data to prevent JAX tracing errors.
        # 'S' is zero-terminated bytes (fixed-width), 'U' is unicode string.
        is_numpy_string = isinstance(v, np.ndarray) and v.dtype.kind in (
            "S",
            "U",
        )
        is_plain_string = isinstance(v, str)
        is_string_sequence = isinstance(v, (tuple, list)) and all(
            isinstance(x, str) for x in v
        )

        if is_numpy_string or is_plain_string or is_string_sequence:
          aux[k] = v
        else:
          children.append(v)
          children_keys.append(k)
      return children, (aux, children_keys)

    @classmethod
    def _tree_unflatten(cls, aux_and_keys, children):
      aux, children_keys = aux_and_keys
      obj = cls.__new__(cls)
      vars(obj).update(aux)
      for k, v in zip(children_keys, children):
        setattr(obj, k, v)
      return obj

  class _JaxErrors:
    # pylint: disable=invalid-name
    ResourceExhaustedError = MemoryError
    InvalidArgumentError = ValueError
    # pylint: enable=invalid-name

  class _JaxRandom:
    """Provides JAX-based random number generation utilities.

    This class mirrors the structure needed by `RNGHandler` for JAX.
    """

    @staticmethod
    def prng_key(seed):
      return jax.random.PRNGKey(seed)

    @staticmethod
    def split(key):
      return jax.random.split(key)

    @staticmethod
    def generator_from_seed(seed):
      raise NotImplementedError("JAX backend does not use Generators.")

    @staticmethod
    def stateless_split(seed: Any, num: int = 2):
      raise NotImplementedError(
          "Direct stateless splitting from an integer seed is not the primary"
          " pattern used in the JAX backend. Use `backend.random.split(key)`"
          " instead."
      )

    @staticmethod
    def stateless_randint(key, shape, minval, maxval, dtype=jax_ops.int32):
      """Wrapper for jax.random.randint."""
      return jax.random.randint(
          key, shape, minval=minval, maxval=maxval, dtype=dtype
      )

    @staticmethod
    def stateless_uniform(
        key, shape, dtype=jax_ops.float32, minval=0.0, maxval=1.0
    ):
      """Replacement for tfp_jax.random.stateless_uniform using jax.random.uniform."""
      return jax.random.uniform(
          key, shape=shape, dtype=dtype, minval=minval, maxval=maxval
      )

    @staticmethod
    def sanitize_seed(seed):
      return tfp_jax.random.sanitize_seed(seed)

    @staticmethod
    def split_seed(seed: Any, n: int = 2) -> Any:
      """Splits a TFP-style seed into `n` independent seeds.

      Args:
        seed: A JAX PRNG key.
        n: The number of seeds to return.

      Returns:
        An array of `n` seeds, indexable along the first axis.
      """
      return tfp_jax.random.split_seed(seed, n=n)

  random = _JaxRandom()

  # Arguments of the NUTS sampler that configure the compiled computation and
  # must therefore be known at compile time.
  _NUTS_STATIC_ARGNAMES = (
      "joint_dist",
      "n_chains",
      "n_draws",
      "num_adaptation_steps",
      "dual_averaging_kwargs",
      "max_tree_depth",
      "unrolled_leapfrog_steps",
      "parallel_iterations",
      "return_final_kernel_results",
      "discard_tuning",
  )

  @functools.partial(jax.jit, static_argnames=_NUTS_STATIC_ARGNAMES)
  def _jax_xla_windowed_adaptive_nuts(**kwargs):
    """JAX-specific JIT wrapper for the NUTS sampler."""
    kwargs["seed"] = random.prng_key(kwargs["seed"])
    return experimental.mcmc.windowed_adaptive_nuts(**kwargs)

  _STOP_CALLBACK_DISPATCHER = object()

  class _StepCallbackDispatcher:
    """Delivers NUTS step callbacks on one persistent Python thread.

    `jax.debug.callback` invokes Python from an XLA C++ worker thread whose
    temporary `PyThreadState` is destroyed after each step. Every step would
    otherwise appear to `threading.local()` and `threading.current_thread()` as
    a brand-new `_DummyThread`. In Jupyter/Colab kernels (`ipykernel`), writing
    output or updating a progress widget from a `_DummyThread` allocates a ZMQ
    event pipe that garbage collection never closes because
    `_DummyThread.is_alive()` stays `True`, exhausting libzmq's socket limit
    around 1,000 draws and deadlocking the kernel. Forwarding step counts
    through a queue to a single real `threading.Thread` keeps callbacks on one
    reusable thread that terminates cleanly when sampling finishes.
    """

    def __init__(self, callback: Callable[[int], None]):
      """Initializes the dispatcher for one sampling call."""
      self._callback = callback
      self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
      self._failed = False
      self._stop_immediately = False
      ctx = contextvars.copy_context()
      self._thread = threading.Thread(
          target=ctx.run,
          args=(self._run,),
          name="meridian-nuts-progress",
          daemon=True,
      )

    def start(self) -> None:
      """Starts the background callback worker thread."""
      self._thread.start()

    def enqueue(self, n_divergent: int) -> None:
      """Enqueues one completed step's divergent-chain count."""
      self._queue.put(n_divergent)

    def close(self, *, drain: bool = True) -> None:
      """Signals the worker to exit and waits for it to terminate."""
      if not drain:
        self._stop_immediately = True
      self._queue.put(_STOP_CALLBACK_DISPATCHER)
      if self._thread.ident is not None:
        self._thread.join()

    def _run(self) -> None:
      """Drains step counts and invokes the callback in FIFO order."""
      while True:
        item = self._queue.get()
        if item is _STOP_CALLBACK_DISPATCHER or self._stop_immediately:
          return
        try:
          self._callback(item)
        except Exception as e:  # pylint: disable=broad-exception-caught
          # An exception raised by progress reporting must never abort sampling
          # or kill the worker thread. Report the first failure once and keep
          # calling the callback since the failure may be transient.
          if not self._failed:
            self._failed = True
            warnings.warn(
                f"The MCMC step callback raised {e!r}; sampling continues and"
                " further failures of the callback are not reported.",
                RuntimeWarning,
            )

  # Step callback dispatchers of the NUTS sampler runs in flight, keyed by the
  # handle that `xla_windowed_adaptive_nuts` passes into the compiled sampler.
  # Looking the dispatcher up at run time lets one compiled sampler serve every
  # run.
  _nuts_step_callbacks: dict[int, _StepCallbackDispatcher] = {}
  _nuts_step_callback_handles = itertools.count()

  def _report_nuts_step(handle, has_stepped, n_divergent) -> None:
    """Forwards one step of the compiled NUTS sampler to its dispatcher.

    Runs on the host, through `jax.debug.callback`, for every step that the
    sampler traces. Only enqueues the integer count; the callback itself runs
    on the dispatcher's persistent Python thread.

    Args:
      handle: Key of the step callback dispatcher in `_nuts_step_callbacks`.
      has_stepped: Scalar boolean, whether any chain took a leapfrog step.
      n_divergent: Scalar count of chains whose transition diverged.
    """
    if not has_stepped:
      return
    dispatcher = _nuts_step_callbacks.get(int(handle))
    if dispatcher is None:
      return
    dispatcher.enqueue(int(n_divergent))

  def _jax_nuts_step_reporting_trace_fn(handle):
    """Returns the default NUTS trace function, reporting every step to host."""

    def trace_fn(state, bijector, is_adapting, kernel_results):
      trace = experimental.mcmc.default_nuts_trace_fn(
          state, bijector, is_adapting, kernel_results
      )
      # TFP evaluates the trace function once on the initial state, before the
      # first step, to allocate the trace arrays. That evaluation takes no
      # leapfrog steps, whereas every NUTS transition takes at least one.
      # Reducing to scalars on device avoids copying per-chain arrays to host.
      # The callback is ordered because the step callback classifies the steps
      # by their arrival order.
      jax.debug.callback(
          _report_nuts_step,
          handle,
          jax_ops.any(trace["n_steps"] > 0),
          jax_ops.count_nonzero(trace["diverging"]),
          ordered=True,
      )
      return trace

    return trace_fn

  def _drop_adaptation_draws(result, num_adaptation_steps):
    """Drops the adaptation draws from a `windowed_adaptive_nuts` result."""
    # Only the draws and the trace have the draws along their first axis; the
    # final kernel results, when requested, do not.
    drop = lambda x: x[num_adaptation_steps:]
    return result._replace(
        all_states=tree_util.tree_map(drop, result.all_states),
        trace=tree_util.tree_map(drop, result.trace),
    )

  @functools.partial(jax.jit, static_argnames=_NUTS_STATIC_ARGNAMES)
  def _jax_xla_windowed_adaptive_nuts_reporting_steps(
      step_callback_handle, **kwargs
  ):
    """JIT wrapper for the NUTS sampler that reports every step to the host.

    TFP calls the trace function only for the draws after adaptation. To report
    the adaptation steps too, the sampler runs with `discard_tuning=False` and
    drops the adaptation draws itself. The kernel, the adaptation schedule, the
    seeds and the outputs are the same as those of
    `_jax_xla_windowed_adaptive_nuts`.

    Args:
      step_callback_handle: Key of the step callback in `_nuts_step_callbacks`.
      **kwargs: Arguments of `tfp.experimental.mcmc.windowed_adaptive_nuts`,
        except `trace_fn`.

    Returns:
      The sampler output, as `tfp.experimental.mcmc.windowed_adaptive_nuts`
      returns it.
    """
    kwargs["seed"] = random.prng_key(kwargs["seed"])
    num_adaptation_steps = kwargs.get("num_adaptation_steps", 500)
    discard_tuning = kwargs.pop("discard_tuning", True)
    result = experimental.mcmc.windowed_adaptive_nuts(
        trace_fn=_jax_nuts_step_reporting_trace_fn(step_callback_handle),
        discard_tuning=False,
        **kwargs,
    )
    return result if not discard_tuning else _drop_adaptation_draws(
        result, num_adaptation_steps
    )

  class _FlatUnconstrainedTarget(tfp_jax.distributions.Distribution):
    """A distribution over one flat, unconstrained vector, given its density.

    Only `log_prob` is meaningful. It is the single node of the joint
    distribution that `_flat_windowed_adaptive_nuts` hands to
    `windowed_adaptive_nuts` together with an explicit initial state, so it is
    never actually sampled.
    """

    def __init__(self, target_log_prob_fn, event_size, dtype):
      parameters = dict(locals())
      self._target_log_prob_fn = target_log_prob_fn
      self._event_size = event_size
      super().__init__(
          dtype=dtype,
          reparameterization_type=tfp_jax.distributions.FULLY_REPARAMETERIZED,
          validate_args=False,
          allow_nan_stats=True,
          parameters=parameters,
          name="FlatUnconstrainedTarget",
      )

    def _batch_shape(self):
      return []

    def _batch_shape_tensor(self):
      return jax_ops.zeros([0], dtype=jax_ops.int32)

    def _event_shape(self):
      return [self._event_size]

    def _event_shape_tensor(self):
      return jax_ops.array([self._event_size], dtype=jax_ops.int32)

    def _log_prob(self, x):
      return self._target_log_prob_fn(x)

    def _sample_n(self, n, seed=None):
      # Joint distributions trace `sample` abstractly to infer dtypes and
      # shapes; the values are never used.
      del seed
      return jax_ops.zeros([n, self._event_size], dtype=self.dtype)

    def _default_event_space_bijector(self):
      return tfp_jax.bijectors.Identity()

  class _SplitWithoutEmptyParts(tfp_jax.bijectors.Split):
    """`Split` along the last axis that omits zero-size parts.

    Zero-size parts (for example, parameters with `Deterministic` priors) are
    never concatenated into or sliced out of the flat vector, avoiding an XLA
    StableHLO `SliceOpConcatSimplify` compiler crash on empty slices at non-zero
    offsets while preserving per-part shapes and dtypes.
    """

    def __init__(
        self, num_or_size_splits, axis=-1, validate_args=False, name="split"
    ):
      sizes = tuple(int(s) for s in np.asarray(num_or_size_splits).tolist())
      if int(axis) != -1 or any(s < 0 for s in sizes):
        raise ValueError(
            "_SplitWithoutEmptyParts requires axis=-1 and non-negative static"
            f" split sizes; got axis={axis!r}, sizes={sizes!r}."
        )
      self._static_sizes = sizes
      self._has_empty = 0 in sizes
      non_empty = [s for s in sizes if s > 0]
      self._non_empty_split_indices = tuple(
          int(i) for i in np.cumsum(non_empty)[:-1]
      )
      super().__init__(
          num_or_size_splits=num_or_size_splits,
          axis=axis,
          validate_args=validate_args,
          name=name,
      )

    def _forward(self, x):
      if not self._has_empty:
        return super()._forward(x)
      self._validate_input_shape(x.shape)
      if not any(self._static_sizes):
        return [
            jax_ops.zeros(x.shape[:-1] + (0,), dtype=x.dtype)
            for _ in self._static_sizes
        ]
      if self._non_empty_split_indices:
        non_empty_parts = iter(
            jax_ops.split(x, self._non_empty_split_indices, axis=-1)
        )
      else:
        non_empty_parts = iter((x,))
      return [
          next(non_empty_parts)
          if size > 0
          else jax_ops.zeros(x.shape[:-1] + (0,), dtype=x.dtype)
          for size in self._static_sizes
      ]

    def _inverse(self, y):
      if not self._has_empty:
        return super()._inverse(y)
      parts = [jax_ops.asarray(part) for part in y]
      self._validate_output_shapes([part.shape for part in parts])
      non_empty = [
          part for part, size in zip(parts, self._static_sizes) if size > 0
      ]
      if not non_empty:
        return jax_ops.zeros(parts[0].shape[:-1] + (0,), dtype=parts[0].dtype)
      if len(non_empty) == 1:
        return non_empty[0]
      return jax_ops.concatenate(non_empty, axis=-1)

  def _flat_unconstraining_bijector(pinned_dist):
    """Returns a bijector from one flat unconstrained vector to the latents.

    Applies the same per-latent transformation as `windowed_adaptive_nuts`
    (each latent's default event-space bijector, with its unconstrained value
    flattened to one dimension), after splitting the vector into the latents.

    Args:
      pinned_dist: The pinned joint distribution of the latents.

    Returns:
      A bijector whose `forward` maps a `[..., event_size]` tensor to the
      structure of `pinned_dist`, where `event_size` is the total number of
      unconstrained values.
    """
    bijectors_lib = tfp_jax.bijectors
    unconstrain_and_restructure = bijectors_lib.Chain([
        pinned_dist.experimental_default_event_space_bijector(),
        bijectors_lib.pack_sequence_as(pinned_dist.event_shape_tensor()),
    ])
    unconstrained_shapes = [
        tuple(int(d) for d in shape)
        for shape in unconstrain_and_restructure.inverse_event_shape(
            pinned_dist.event_shape
        )
    ]
    sizes = [
        int(np.prod(shape, dtype=np.int64)) for shape in unconstrained_shapes
    ]
    bijector = bijectors_lib.Chain([
        unconstrain_and_restructure,
        bijectors_lib.JointMap([
            bijectors_lib.Reshape(event_shape_out=shape, event_shape_in=[-1])
            for shape in unconstrained_shapes
        ]),
        _SplitWithoutEmptyParts(sizes, axis=-1),
    ])
    return bijector

  _WINDOWED_ADAPTIVE_NUTS_KWARGS = frozenset({
      "n_draws",
      "joint_dist",
      "n_chains",
      "num_adaptation_steps",
      "current_state",
      "init_step_size",
      "dual_averaging_kwargs",
      "max_tree_depth",
      "max_energy_diff",
      "unrolled_leapfrog_steps",
      "parallel_iterations",
      "trace_fn",
      "return_final_kernel_results",
      "discard_tuning",
      "chain_axis_names",
      "seed",
  })

  def _flat_windowed_adaptive_nuts(**kwargs):
    """Runs `windowed_adaptive_nuts` on one flat unconstrained state vector.

    `windowed_adaptive_nuts` keeps one state part per latent variable, so the
    per-step work outside the target density (momentum, kinetic energy, mass
    matrix and step size updates, U-turn checks) is repeated for every latent.
    Meridian models have dozens of latents, so on GPU these small per-part
    operations become hundreds of kernel launches per leapfrog step.

    This wrapper runs the same algorithm with the same unconstrained
    parameterization, initial state and kernel seed, but on a single state
    part: the latents' unconstrained values concatenated into one vector. The
    target density is the latents' log density plus the log-Jacobian of the
    unconstraining bijector, as in `windowed_adaptive_nuts`. Draws are mapped
    back to the latent structure before they are returned. Because the
    momentum is drawn for one part instead of many, the draws are not
    identical to the per-part sampler, but they come from the same posterior.

    Args:
      **kwargs: Arguments of `windowed_adaptive_nuts`, plus pins of the joint
        distribution. Only the default trace function, or one that wraps it,
        is supported.

    Returns:
      Same as `windowed_adaptive_nuts`.
    """
    joint_dist = kwargs.pop("joint_dist")
    n_chains = kwargs.pop("n_chains")
    current_state = kwargs.pop("current_state", None)
    seed = random.prng_key(kwargs.pop("seed"))
    pins = {
        name: kwargs.pop(name)
        for name in list(kwargs)
        if name not in _WINDOWED_ADAPTIVE_NUTS_KWARGS
    }
    setup = _flat_nuts_setup(
        joint_dist, n_chains, current_state=current_state, seed=seed, **pins
    )
    result = experimental.mcmc.windowed_adaptive_nuts(
        joint_dist=setup.target,
        n_chains=n_chains,
        current_state=[setup.initial_state],
        seed=seed,
        **kwargs,
    )
    if hasattr(result, "all_states"):
      return result._replace(
          all_states=setup.bijector.forward(result.all_states[0])
      )
    return setup.bijector.forward(result[0])

  @functools.partial(jax.jit, static_argnames=_NUTS_STATIC_ARGNAMES)
  def _jax_xla_flat_windowed_adaptive_nuts(**kwargs):
    """JIT wrapper for the NUTS sampler on one flat state vector."""
    return _flat_windowed_adaptive_nuts(**kwargs)

  @functools.partial(jax.jit, static_argnames=_NUTS_STATIC_ARGNAMES)
  def _jax_xla_flat_windowed_adaptive_nuts_reporting_steps(
      step_callback_handle, **kwargs
  ):
    """Flat-state `_jax_xla_windowed_adaptive_nuts_reporting_steps`."""
    num_adaptation_steps = kwargs.get("num_adaptation_steps", 500)
    discard_tuning = kwargs.pop("discard_tuning", True)
    result = _flat_windowed_adaptive_nuts(
        trace_fn=_jax_nuts_step_reporting_trace_fn(step_callback_handle),
        discard_tuning=False,
        **kwargs,
    )
    return result if not discard_tuning else _drop_adaptation_draws(
        result, num_adaptation_steps
    )

  @dataclasses.dataclass(frozen=True, kw_only=True)
  class _FlatNutsSetup:
    """The flat target, initial state and bijector for flat NUTS.

    Attributes:
      target: A one-part joint distribution whose log density is the
        parameters' log density in flat unconstrained space.
      initial_state: The `[n_chains, event_size]` initial state.
      bijector: The bijector from the flat space to the parameter structure.
    """

    target: Any
    initial_state: Any
    bijector: Any

  def _flat_nuts_setup(
      joint_dist, n_chains, *, current_state, seed, **pins
  ) -> _FlatNutsSetup:
    """Builds the flat target, initial state and bijector for flat NUTS.

    Args:
      joint_dist: The joint distribution passed to `windowed_adaptive_nuts`.
      n_chains: Number of chains, as an int or a list of one int.
      current_state: Optional initial state in the structure of the pinned
        `joint_dist`. If `None`, it is drawn as `windowed_adaptive_nuts` does.
      seed: The PRNG key passed to `windowed_adaptive_nuts`.
      **pins: Values passed to `joint_dist.experimental_pin`.

    Returns:
      The flat target, initial state and bijector.
    """
    n_chains = [n_chains] if isinstance(n_chains, int) else list(n_chains)
    pinned_dist = joint_dist.experimental_pin(**pins) if pins else joint_dist
    bijector = _flat_unconstraining_bijector(pinned_dist)

    if current_state is None:
      # Same initialization and seed as `windowed_adaptive_nuts`: uniform(-2, 2)
      # in unconstrained space, retried until the density is finite.
      init_seed, _ = tfp_jax.random.split_seed(
          tfp_jax.random.sanitize_seed(seed), n=2
      )
      current_state = experimental.mcmc.retry_init(
          experimental.mcmc.init_near_unconstrained_zero(pinned_dist).sample,
          target_fn=pinned_dist.unnormalized_log_prob,
          sample_shape=n_chains,
          seed=init_seed,
      )
    flat_init = bijector.inverse(current_state)
    event_size = int(flat_init.shape[-1])

    def flat_target_log_prob(flat_state):
      log_prob = pinned_dist.unnormalized_log_prob(bijector.forward(flat_state))
      return log_prob + bijector.forward_log_det_jacobian(
          flat_state, event_ndims=1
      )

    flat_dist = tfp_jax.distributions.JointDistributionSequential([
        _FlatUnconstrainedTarget(
            flat_target_log_prob, event_size, flat_init.dtype
        )
    ])
    return _FlatNutsSetup(
        target=flat_dist, initial_state=flat_init, bijector=bijector
    )

  # TODO: Remove the `MERIDIAN_FLAT_NUTS` opt-out and the per-part
  # sampler in the next major version (Meridian 3.0).
  _FLAT_NUTS_TRUE_VALUES = frozenset({"", "1", "true", "yes"})
  _FLAT_NUTS_FALSE_VALUES = frozenset({"0", "false", "no"})

  def _flat_nuts_enabled() -> bool:
    """Whether NUTS runs on one flat state (default) or one part per parameter.

    Returns:
      `False` if the `MERIDIAN_FLAT_NUTS` environment variable is `0`, `false`
      or `no` (any case), and `True` if it is unset, empty, `1`, `true` or
      `yes`.

    Raises:
      ValueError: If `MERIDIAN_FLAT_NUTS` has any other value.
    """
    value = os.environ.get("MERIDIAN_FLAT_NUTS", "").strip().lower()
    if value in _FLAT_NUTS_TRUE_VALUES:
      return True
    if value in _FLAT_NUTS_FALSE_VALUES:
      return False
    raise ValueError(
        f"Invalid MERIDIAN_FLAT_NUTS value {value!r}. Use 'true' (the"
        " default) or 'false'."
    )

  def xla_windowed_adaptive_nuts(
      *, step_callback: Optional[Callable[[int], None]] = None, **kwargs
  ):
    """Runs `tfp.experimental.mcmc.windowed_adaptive_nuts` compiled with XLA.

    By default, all unconstrained parameters are packed into one flat state
    vector, which samples from the same posterior with fewer GPU operations per
    step. To use one state part per parameter instead, set the
    `MERIDIAN_FLAT_NUTS` environment variable to `false`.

    Args:
      step_callback: Optional callable invoked on the host after every MCMC
        step, adaptation steps included, with the number of chains whose
        transition diverged. It runs on a single background Python thread for
        the duration of the call and must be fast; exceptions it raises are
        reported as warnings. Reporting steps holds the
        adaptation draws in device memory until the run finishes, which raises
        the draw-buffer memory by `num_adaptation_steps / n_draws`. Reporting
        steps relies on the default trace function, so it cannot be combined
        with a custom `trace_fn`.
      **kwargs: Arguments of `tfp.experimental.mcmc.windowed_adaptive_nuts`.

    Returns:
      The sampler output, as `tfp.experimental.mcmc.windowed_adaptive_nuts`
      returns it.

    Raises:
      ValueError: If both `step_callback` and `trace_fn` are given, if a custom
        `trace_fn` is given while the flat state is in use, or if
        `MERIDIAN_FLAT_NUTS` has an unrecognized value.
    """
    flat = _flat_nuts_enabled()
    trace_fn = kwargs.get("trace_fn")
    if (
        flat
        and step_callback is None
        and trace_fn is not None
        and trace_fn is not experimental.mcmc.default_nuts_trace_fn
    ):
      raise ValueError(
          "A custom `trace_fn` receives the sampler state, which is one flat"
          " vector by default. To use a custom `trace_fn`, set the"
          " `MERIDIAN_FLAT_NUTS` environment variable to `false`."
      )
    if step_callback is None:
      if flat:
        return _jax_xla_flat_windowed_adaptive_nuts(**kwargs)
      # TODO: Delete this per-part fallback in Meridian 3.0.
      return _jax_xla_windowed_adaptive_nuts(**kwargs)
    if "trace_fn" in kwargs:
      raise ValueError(
          "`step_callback` cannot be combined with a custom `trace_fn`:"
          " reporting the MCMC steps relies on the default trace function."
      )
    handle = next(_nuts_step_callback_handles)
    dispatcher = _StepCallbackDispatcher(step_callback)
    completed = False
    try:
      _nuts_step_callbacks[handle] = dispatcher
      dispatcher.start()
      reporting_sampler = (
          _jax_xla_flat_windowed_adaptive_nuts_reporting_steps
          if flat
          else _jax_xla_windowed_adaptive_nuts_reporting_steps
      )
      result = reporting_sampler(handle, **kwargs)
      # Wait for the run and for its pending step callbacks, so that every
      # step has been enqueued before the dispatcher drains and exits.
      result = jax.block_until_ready(result)
      jax.effects_barrier()
      completed = True
    finally:
      _nuts_step_callbacks.pop(handle, None)
      dispatcher.close(drain=completed)
    return result

  def _jax_adstock_process_conv(
      media: "_jax.Array", weights: "_jax.Array", n_times_output: int
  ) -> "_jax.Array":
    """JAX implementation for adstock_process using convolution (GPU optimized).

    This function applies an adstock process to media spend data using a
    convolutional approach. The weights represent the adstock decay over time.

    Args:
      media: A JAX array of media spend. Expected shape is `(batch_dims, n_geos,
        n_times_in, n_channels)`.
      weights: A JAX array of adstock weights. Expected shape is `(batch_dims,
        n_channels, window_size)`, where `batch_dims` must be broadcastable to
        the batch dimensions of `media`.
      n_times_output: The number of time periods in the output. This corresponds
        to `n_times_in - window_size + 1`.

    Returns:
      A JAX array representing the adstocked media, with shape
      `(batch_dims, n_geos, n_times_output, n_channels)`.
    """

    batch_dims = weights.shape[:-2]
    if media.shape[:-3] != batch_dims:
      media = jax_ops.broadcast_to(media, batch_dims + media.shape[-3:])

    n_geos = media.shape[-3]
    n_times_in = media.shape[-2]
    n_channels = media.shape[-1]
    window_size = weights.shape[-1]

    perm = list(range(media.ndim))
    perm[-2], perm[-1] = perm[-1], perm[-2]
    media_transposed = jax_ops.transpose(media, perm)
    media_reshaped = jax_ops.reshape(media_transposed, (1, -1, n_times_in))

    total_channels = media_reshaped.shape[1]
    weights = jax_ops.asarray(weights, dtype=media.dtype)
    weights_expanded = jax_ops.expand_dims(weights, -3)
    weights_tiled = jax_ops.broadcast_to(
        weights_expanded, batch_dims + (n_geos, n_channels, window_size)
    )
    kernel_reshaped = jax_ops.reshape(
        weights_tiled, (total_channels, 1, window_size)
    )

    dn = jax.lax.conv_dimension_numbers(
        media_reshaped.shape, kernel_reshaped.shape, ("NCH", "OIH", "NCH")
    )

    out = jax.lax.conv_general_dilated(
        lhs=media_reshaped,
        rhs=kernel_reshaped,
        window_strides=(1,),
        padding="VALID",
        lhs_dilation=(1,),
        rhs_dilation=(1,),
        dimension_numbers=dn,
        feature_group_count=total_channels,
        precision=jax.lax.Precision.HIGHEST,
    )

    t_out = out.shape[-1]
    out_reshaped = jax_ops.reshape(
        out, batch_dims + (n_geos, n_channels, t_out)
    )
    perm_back = list(range(out_reshaped.ndim))
    perm_back[-2], perm_back[-1] = perm_back[-1], perm_back[-2]
    out_final = jax_ops.transpose(out_reshaped, perm_back)

    return out_final[..., :n_times_output, :]

  def _jax_adstock_process_cpu(
      media: "_jax.Array", weights: "_jax.Array", n_times_output: int
  ) -> "_jax.Array":
    """JAX implementation for adstock_process using stack/einsum (CPU optimized).

    This mirrors the TensorFlow implementation logic to avoid the memory
    overhead of lowering convolution to matrix multiplication on CPU.

    Args:
      media: A JAX array of media spend.
      weights: A JAX array of adstock weights.
      n_times_output: The number of time periods in the output.

    Returns:
      A JAX array representing the adstocked media.
    """
    window_size = weights.shape[-1]
    window_list = [
        media[..., i : i + n_times_output, :] for i in range(window_size)
    ]
    windowed = jax_ops.stack(window_list)
    # The weights shape is (..., channels, window_size).
    # The windowed shape is (window_size, ..., geos, time_out, channels).
    # We contract over window_size.
    return jax_ops.einsum("...cw,w...gtc->...gtc", weights, windowed)

  def _jax_adstock_process(
      media: "_jax.Array", weights: "_jax.Array", n_times_output: int
  ) -> "_jax.Array":
    """Dispatches adstock_process to the appropriate implementation."""
    if jax.default_backend() == "cpu":
      return _jax_adstock_process_cpu(media, weights, n_times_output)
    else:
      return _jax_adstock_process_conv(media, weights, n_times_output)

  _ops = jax_ops
  errors = _JaxErrors()
  Tensor = jax.Array
  tfd = tfp_jax.distributions
  bijectors = tfp_jax.bijectors
  experimental = tfp_jax.experimental
  mcmc = tfp_jax.mcmc
  util = tfp_jax.util
  _convert_to_tensor = _jax_convert_to_tensor

  # Standardized Public API
  absolute = _ops.abs
  adstock_process = _jax_adstock_process
  allclose = _ops.allclose
  arange = _jax_arange
  argmax = _jax_argmax
  block_until_ready = jax.block_until_ready
  boolean_mask = _jax_boolean_mask
  broadcast_dynamic_shape = _jax_broadcast_dynamic_shape
  broadcast_to = _ops.broadcast_to
  cast = _jax_cast
  cholesky = _ops.linalg.cholesky
  cholesky_solve = _jax_cholesky_solve
  compile_temporary_function = _jax_compile_temporary_function
  concatenate = _ops.concatenate
  cumsum = _ops.cumsum
  divide = _ops.divide
  divide_no_nan = _jax_divide_no_nan
  einsum = _ops.einsum
  enable_op_determinism = _jax_enable_op_determinism
  equal = _ops.equal
  exp = _ops.exp
  expand_dims = _ops.expand_dims
  eye = _jax_eye
  fill = _jax_fill
  function = _jax_function_wrapper
  vectorized_map = _jax_vectorized_map
  gather = _jax_gather
  get_indices_where = _jax_get_indices_where
  get_seed_data = _jax_get_seed_data
  hessian = _jax_hessian
  is_finite = _ops.isfinite
  is_nan = _ops.isnan
  log = _ops.log
  logdet_positive_definite = _jax_logdet_positive_definite
  make_ndarray = _jax_make_ndarray
  make_tensor_proto = _jax_make_tensor_proto
  nanmean = jax_ops.nanmean
  nanmedian = _jax_nanmedian
  nansum = jax_ops.nansum
  nanvar = jax_ops.nanvar
  numpy_function = _jax_numpy_function
  one_hot = _jax_one_hot
  ones = _ops.ones
  ones_like = _ops.ones_like
  rank = _ops.ndim
  reduce_any = _ops.any
  searchsorted = _ops.searchsorted
  minimum = _ops.minimum
  maximum = _ops.maximum
  floor = _ops.floor
  reduce_max = _ops.max
  reduce_mean = _ops.mean
  reduce_min = _ops.min
  reduce_std = _ops.std
  reduce_sum = _ops.sum
  repeat = _ops.repeat
  reshape = _ops.reshape
  roll = _jax_roll
  split = _jax_split
  sqrt = _ops.sqrt
  stack = _ops.stack
  squeeze = _ops.squeeze
  tile = _jax_tile
  transpose = _jax_transpose
  unique_with_counts = _jax_unique_with_counts
  value_and_grad = _jax_value_and_grad
  where = _ops.where
  zeros = _ops.zeros
  zeros_like = _ops.zeros_like

  float_dtype = _ops.float64 if jax.config.jax_enable_x64 else _ops.float32
  np_float_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
  _DEFAULT_FLOAT = "float64" if jax.config.jax_enable_x64 else "float32"
  bool_ = _ops.bool_
  newaxis = _ops.newaxis
  TensorShape = _jax_tensor_shape  # pylint: disable=invalid-name
  int32 = _ops.int32
  string = np.bytes_

  stabilize_rf_roi_grid = _jax_stabilize_rf_roi_grid

  def set_random_seed(seed: int) -> None:  # pylint: disable=unused-argument
    warnings.warn(
        "backend.set_random_seed is a no-op in JAX. Randomness is managed "
        "statelessly via PRNGKeys passed to sampling methods."
    )

elif _BACKEND == config.Backend.TENSORFLOW:
  import tensorflow as tf_backend
  import tensorflow_probability as tfp

  _ops = tf_backend
  errors = _ops.errors

  Tensor = tf_backend.Tensor
  ExtensionType = _ops.experimental.ExtensionType

  class _TfRandom:
    """Provides TensorFlow-based random number generation utilities.

    This class mirrors the structure needed by `RNGHandler` for TensorFlow.
    """

    @staticmethod
    def prng_key(seed):
      raise NotImplementedError(
          "TensorFlow backend does not use explicit PRNG keys for"
          " standard sampling."
      )

    @staticmethod
    def split(key):
      raise NotImplementedError(
          "TensorFlow backend does not implement explicit key splitting."
      )

    @staticmethod
    def generator_from_seed(seed):
      return tf_backend.random.Generator.from_seed(seed)

    @staticmethod
    def stateless_split(
        seed: "tf_backend.Tensor", num: int = 2
    ) -> "tf_backend.Tensor":
      return tf_backend.random.experimental.stateless_split(seed, num=num)

    @staticmethod
    def stateless_randint(
        seed: "tf_backend.Tensor",
        shape: "TensorShapeInstance",
        minval: int,
        maxval: int,
        dtype: Any = _DEFAULT_SEED_DTYPE,
    ) -> "tf_backend.Tensor":
      return tf_backend.random.stateless_uniform(
          shape=shape, seed=seed, minval=minval, maxval=maxval, dtype=dtype
      )

    @staticmethod
    def stateless_uniform(
        seed, shape, minval=0, maxval=None, dtype=tf_backend.float32
    ):
      return tf_backend.random.stateless_uniform(
          shape=shape, seed=seed, minval=minval, maxval=maxval, dtype=dtype
      )

    @staticmethod
    def sanitize_seed(seed):
      return tfp.random.sanitize_seed(seed)

    @staticmethod
    def split_seed(seed: Any, n: int = 2) -> Any:
      """Splits a TFP-style seed into `n` independent seeds.

      Args:
        seed: A stateless seed (a pair of integers or an `int32[2]` Tensor), or
          a Python `int`. An `int` seed is first converted to a stateless seed
          with stateful sampling, as `tfp.random.sanitize_seed` does.
        n: The number of seeds to return.

      Returns:
        A list of `n` stateless seeds.
      """
      return tfp.random.split_seed(seed, n=n)

  random = _TfRandom()

  @tf_backend.function(autograph=False, jit_compile=True)
  def _tf_xla_windowed_adaptive_nuts(**kwargs):
    """TensorFlow-specific XLA wrapper for the NUTS sampler."""
    return experimental.mcmc.windowed_adaptive_nuts(**kwargs)

  def xla_windowed_adaptive_nuts(
      *, step_callback: Optional[Callable[[int], None]] = None, **kwargs
  ):
    """Runs `tfp.experimental.mcmc.windowed_adaptive_nuts` compiled with XLA.

    Args:
      step_callback: Accepted for compatibility with the JAX backend and
        ignored: an XLA-compiled TensorFlow function cannot call back into
          Python, so TensorFlow cannot report individual MCMC steps.
      **kwargs: Arguments of `tfp.experimental.mcmc.windowed_adaptive_nuts`.

    Returns:
      The sampler output, as `tfp.experimental.mcmc.windowed_adaptive_nuts`
      returns it.
    """
    del step_callback  # Unsupported on TensorFlow, see the docstring.
    return _tf_xla_windowed_adaptive_nuts(**kwargs)

  def _tf_adstock_process(
      media: "_tf.Tensor", weights: "_tf.Tensor", n_times_output: int
  ) -> "_tf.Tensor":
    """TensorFlow implementation for adstock_process using loop/einsum.

    This function applies an adstock process to media spend data. It achieves
    this by creating a windowed view of the `media` tensor and then using
    `tf.einsum` to efficiently compute the weighted sum based on the provided
    `weights`. The `weights` tensor defines the decay effect over a specific
    `window_size`. The output is truncated to `n_times_output` periods.

    Args:
      media: Input media tensor. Expected shape is `(..., num_geos,
        num_times_in, num_channels)`. The `...` represents optional batch
        dimensions.
      weights: Adstock weights tensor. Expected shape is `(..., num_channels,
        window_size)`. The batch dimensions must be broadcast-compatible with
        those in `media`.
      n_times_output: The number of time periods to output. This should be less
        than or equal to `num_times_in - window_size + 1`.

    Returns:
      A tensor of shape `(..., num_geos, n_times_output, num_channels)`
      representing the adstocked media.
    """

    window_size = weights.shape[-1]
    window_list = [
        media[..., i : i + n_times_output, :] for i in range(window_size)
    ]
    windowed = tf_backend.stack(window_list)
    return tf_backend.einsum("...cw,w...gtc->...gtc", weights, windowed)

  tfd = tfp.distributions
  bijectors = tfp.bijectors
  experimental = tfp.experimental
  mcmc = tfp.mcmc
  util = tfp.util
  _convert_to_tensor = _ops.convert_to_tensor

  # Standardized Public API
  absolute = _ops.math.abs
  adstock_process = _tf_adstock_process
  allclose = _ops.experimental.numpy.allclose
  arange = _tf_arange
  argmax = _tf_argmax
  block_until_ready = _tf_block_until_ready
  boolean_mask = _tf_boolean_mask
  broadcast_dynamic_shape = _ops.broadcast_dynamic_shape
  broadcast_to = _ops.broadcast_to
  cast = _ops.cast
  cholesky = _ops.linalg.cholesky
  cholesky_solve = _tf_cholesky_solve
  compile_temporary_function = _tf_compile_temporary_function
  concatenate = _ops.concat
  cumsum = _ops.cumsum
  divide = _ops.divide
  divide_no_nan = _ops.math.divide_no_nan
  einsum = _ops.einsum
  enable_op_determinism = _ops.config.experimental.enable_op_determinism
  equal = _ops.equal
  exp = _ops.math.exp
  expand_dims = _ops.expand_dims
  eye = _tf_eye
  fill = _tf_fill
  function = _tf_function_wrapper
  vectorized_map = _tf_vectorized_map
  gather = _tf_gather
  get_indices_where = _tf_get_indices_where
  get_seed_data = _tf_get_seed_data
  hessian = _tf_hessian
  is_finite = _ops.math.is_finite
  is_nan = _ops.math.is_nan
  log = _ops.math.log
  logdet_positive_definite = _tf_logdet_positive_definite
  make_ndarray = _ops.make_ndarray
  make_tensor_proto = _ops.make_tensor_proto
  nanmean = _tf_nanmean
  nanmedian = _tf_nanmedian
  nansum = _tf_nansum
  nanvar = _tf_nanvar
  numpy_function = _ops.numpy_function
  one_hot = _ops.one_hot
  ones = _ops.ones
  ones_like = _ops.ones_like
  rank = _ops.rank
  reduce_any = _ops.reduce_any
  searchsorted = _ops.searchsorted
  minimum = _ops.minimum
  maximum = _ops.maximum
  floor = _ops.floor
  reduce_max = _ops.reduce_max
  reduce_mean = _ops.reduce_mean
  reduce_min = _ops.reduce_min
  reduce_std = _ops.math.reduce_std
  reduce_sum = _ops.reduce_sum
  repeat = _ops.repeat
  reshape = _ops.reshape
  roll = _tf_roll
  set_random_seed = tf_backend.keras.utils.set_random_seed
  split = _ops.split
  sqrt = _ops.math.sqrt
  stack = _ops.stack
  squeeze = _ops.squeeze
  tile = _ops.tile
  transpose = _ops.transpose
  unique_with_counts = _tf_unique_with_counts
  value_and_grad = _tf_value_and_grad
  where = _ops.where
  zeros = _ops.zeros
  zeros_like = _ops.zeros_like

  stabilize_rf_roi_grid = _tf_stabilize_rf_roi_grid

  float_dtype = _ops.float32
  np_float_dtype = np.float32
  _DEFAULT_FLOAT = "float32"
  bool_ = _ops.bool
  newaxis = _ops.newaxis
  TensorShape = _ops.TensorShape
  int32 = _ops.int32
  string = _ops.string

else:
  raise ValueError(f"Unsupported backend: {_BACKEND}")
# pylint: enable=g-import-not-at-top,g-bad-import-order


def _extract_int_seed(s: Any) -> Optional[int]:
  """Attempts to extract a scalar Python integer from various input types.

  Args:
    s: The input seed, which can be an int, Tensor, or array-like object.

  Returns:
    A Python integer if a scalar integer can be extracted, otherwise None.
  """
  try:
    if isinstance(s, int):
      return s

    value = np.asarray(s)

    if value.ndim == 0 and np.issubdtype(value.dtype, np.integer):
      return int(value)
  # A broad exception is used here because the input `s` can be of many types
  # (e.g., JAX PRNGKey) which may cause np.asarray or other operations to fail
  # in unpredictable ways. The goal is to safely attempt extraction and fail
  # gracefully.
  except Exception:  # pylint: disable=broad-except
    return None
  return None


class _BaseRNGHandler(abc.ABC):
  """A backend-agnostic abstract base class for random number generation state.

  This handler provides a stateful-style interface for consuming randomness,
  abstracting away the differences between JAX's stateless PRNG keys and
  TensorFlow's paradigms.

  Attributes:
    _seed_input: The original seed object provided during initialization.
    _int_seed: A Python integer extracted from the seed, if possible.
  """

  def __init__(self, seed: SeedType):
    """Initializes the RNG handler.

    Args:
      seed: The initial seed. The accepted type depends on the backend. For JAX,
        this must be an integer. For TensorFlow, this can be an integer, a
        sequence of two integers, or a Tensor. If None, the handler becomes a
        no-op, returning None for all seed requests.
    """
    self._seed_input = seed
    self._int_seed: Optional[int] = _extract_int_seed(seed)

  @abc.abstractmethod
  def get_kernel_seed(self) -> Any:
    """Provides a backend-appropriate sanitized seed/key for an MCMC kernel.

    This method exposes the current state of the handler in the format expected
    by the backend's MCMC machinery. It does not advance the internal state.

    Returns:
      A backend-specific seed object (e.g., a JAX PRNGKey or a TF Tensor).
    """
    raise NotImplementedError

  @abc.abstractmethod
  def get_next_seed(self) -> Any:
    """Provides the appropriate seed object for the next sequential operation.

    This is primarily used for prior sampling and typically advances the
    internal state.

    Returns:
      A backend-specific seed object for a single random operation.
    """
    raise NotImplementedError

  @abc.abstractmethod
  def advance_handler(self) -> "_BaseRNGHandler":
    """Creates a new, independent RNGHandler for a subsequent operation.

    This method is used to generate a new handler derived deterministically
    from the current handler's state.

    Returns:
      A new, independent `RNGHandler` instance.
    """
    raise NotImplementedError


class _JaxRNGHandler(_BaseRNGHandler):
  """JAX implementation of the RNGHandler using explicit key splitting."""

  def __init__(self, seed: SeedType):
    """Initializes the JAX RNG handler.

    Args:
      seed: The initial seed, which must be a Python integer, a sequence of two
        integers, a scalar integer Tensor/array, or None.

    Raises:
      ValueError: If the provided seed is invalid.
    """
    super().__init__(seed)
    self._key: Optional["_jax.Array"] = None

    if seed is None:
      # Automatically generate a seed if none is provided, allowing JAX
      # to function similarly to other backends where None is acceptable.
      seed = np.random.randint(_MAX_INT32)
      self._int_seed = seed

    if (
        isinstance(seed, jax.Array)  # pylint: disable=undefined-variable
        and seed.shape == (2,)
        and seed.dtype == jax_ops.uint32  # pylint: disable=undefined-variable
    ):
      self._key = seed
      return

    try:
      seed_arr = np.asarray(seed)
      if seed_arr.shape == (2,) and np.issubdtype(seed_arr.dtype, np.integer):
        self._key = jax_ops.asarray(seed_arr, dtype=jax_ops.uint32)
        return
    except (TypeError, ValueError):
      pass

    if self._int_seed is None:
      raise ValueError(
          "JAX backend requires a seed that is an integer, a sequence of two"
          f" integers, or a scalar array, but got: {type(seed)} with value"
          f" {seed!r}"
      )

    self._key = random.prng_key(self._int_seed)

  def get_kernel_seed(self) -> Any:
    if self._key is None:
      return None
    _, subkey = random.split(self._key)
    return int(jax.random.randint(subkey, (), 0, 2**31 - 1))  # pylint: disable=undefined-variable

  def get_next_seed(self) -> Any:
    if self._key is None:
      return None
    self._key, subkey = random.split(self._key)
    return subkey

  def advance_handler(self) -> "_JaxRNGHandler":
    if self._key is None:
      return _JaxRNGHandler(None)

    self._key, subkey_for_new_handler = random.split(self._key)
    new_seed_tensor = random.stateless_randint(  # pyrefly: ignore[missing-argument]
        key=subkey_for_new_handler,  # pyrefly: ignore[unexpected-keyword]
        shape=(),
        minval=0,
        maxval=_MAX_INT32,
        dtype=_DEFAULT_SEED_DTYPE,
    )
    return _JaxRNGHandler(np.asarray(new_seed_tensor).item())


class _TFRNGHandler(_BaseRNGHandler):
  """A stateless-style RNG handler for TensorFlow.

  This handler canonicalizes any seed input into a single stateless seed Tensor.
  """

  def __init__(self, seed: SeedType):
    """Initializes the TensorFlow RNG handler.

    Args:
      seed: The initial seed. Can be an integer, a sequence of two integers, a
        corresponding Tensor, or None. It will be sanitized and stored
        internally as a single stateless seed Tensor.
    """
    super().__init__(seed)
    self._seed_state: Optional["_tf.Tensor"] = None

    if seed is None:
      return

    if isinstance(seed, Sequence) and len(seed) != 2:
      raise ValueError(
          "Invalid seed: Must be either a single integer (stateful seed) or a"
          " pair of two integers (stateless seed). See"
          " [tfp.random.sanitize_seed](https://www.tensorflow.org/probability/api_docs/python/tfp/random/sanitize_seed)"
          " for details."
      )

    if isinstance(seed, int):
      seed_to_sanitize = (seed, seed)
    else:
      seed_to_sanitize = seed

    self._seed_state = random.sanitize_seed(seed_to_sanitize)

  def get_kernel_seed(self) -> Any:
    """Provides the current stateless seed of the handler without advancing it."""
    return self._seed_state

  def get_next_seed(self) -> Any:
    """Returns a new unique seed and advances the handler's internal state."""
    if self._seed_state is None:
      return None
    new_seed, next_state = random.stateless_split(self._seed_state)
    self._seed_state = next_state
    return new_seed

  def advance_handler(self) -> "_TFRNGHandler":
    """Creates a new handler from a new seed and advances the current handler."""
    if self._seed_state is None:
      return _TFRNGHandler(None)
    seed_for_new_handler, next_state = random.stateless_split(self._seed_state)
    self._seed_state = next_state
    return _TFRNGHandler(seed_for_new_handler)


if _BACKEND == config.Backend.JAX:
  RNGHandler = _JaxRNGHandler
elif _BACKEND == config.Backend.TENSORFLOW:
  RNGHandler = _TFRNGHandler
else:
  raise ImportError(f"RNGHandler not implemented for backend: {_BACKEND}")


def to_tensor(data: Any, dtype: Optional[Any] = None) -> Tensor:
  """Converts input data to the currently active backend tensor type.

  Args:
    data: The data to convert.
    dtype: The desired data type of the resulting tensor. The accepted types
      depend on the active backend (e.g., jax.numpy.dtype or tf.DType).

  Returns:
    A tensor representation of the data for the active backend.
  """

  return _convert_to_tensor(data, dtype=dtype)


def computation_backend() -> config.ComputationBackend:
  """Returns the active computation backend determined by inspecting the Tensor class.

  This ensures that the reported backend matches the actual tensor
  implementation
  being used, regardless of the global configuration state which might have
  changed
  after import.

  Returns:
    The ComputationBackend enum corresponding to the active Tensor class.
  """
  tensor_module = Tensor.__module__

  if "jax" in tensor_module:
    return config.ComputationBackend.JAX

  if "tensorflow" in tensor_module:
    return config.ComputationBackend.TENSORFLOW

  return config.ComputationBackend.COMPUTATION_BACKEND_UNSPECIFIED


def computation_precision() -> config.ComputationPrecision:
  """Returns the active computation precision.

  Returns:
    The ComputationPrecision enum corresponding to the active precision.

  Raises:
    ValueError: If `_DEFAULT_FLOAT` is an unsupported format.
  """
  if _DEFAULT_FLOAT == "float32":
    return config.ComputationPrecision.FLOAT32
  if _DEFAULT_FLOAT == "float64":
    return config.ComputationPrecision.FLOAT64

  raise ValueError(f"Unsupported computation precision: {_DEFAULT_FLOAT}")
