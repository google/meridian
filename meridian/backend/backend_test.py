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

"""Tests for the backend abstraction layer."""

# pylint: disable=g-import-not-at-top

import contextlib
import contextvars
import dataclasses
import importlib
import os
import sys
import threading
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import immutabledict
import jax
import jax.numpy as jnp
from meridian import backend
from meridian.backend import config
from meridian.backend import test_utils
import numpy as np
import pandas as pd
import tensorflow as tf
import xarray as xr


def _unload_backend_modules():
  """Unloads backend modules from Python's cache."""
  modules_to_unload = ["meridian.backend.config", "meridian.backend"]
  for mod_name in modules_to_unload:
    sys.modules.pop(mod_name, None)


def _reload_backend_modules():
  """Reloads backend modules to a clean, default state."""
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    if "meridian.backend.config" in sys.modules:
      importlib.reload(sys.modules["meridian.backend.config"])
    else:
      importlib.import_module("meridian.backend.config")
    if "meridian.backend" in sys.modules:
      importlib.reload(sys.modules["meridian.backend"])
    else:
      importlib.import_module("meridian.backend")


def setUpModule():
  """Loads the TensorFlow backend once, before any test patches `sys.modules`.

  `BackendInitializationTest` and `BackendJaxX64Test` restore `sys.modules`
  after each test, which drops every module that the test imported for the
  first time. TensorFlow modules register global state when they are imported
  and fail when they are imported a second time. If one of those tests is the
  first in its shard to load the TensorFlow backend, later TensorFlow tests in
  that shard fail with errors such as "The proto value '10' is already
  registered". Which tests share a shard changes whenever a test is added, so
  the TensorFlow backend is loaded here, where nothing is dropped afterwards.
  """
  original_backend = config.get_backend()
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", (UserWarning, FutureWarning))
    config.set_backend(config.Backend.TENSORFLOW)
    importlib.reload(backend)
    config.set_backend(original_backend)
    importlib.reload(backend)


class BackendInitializationTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()

    def restore_and_reload():
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sys.modules["meridian.backend.config"] = config
        sys.modules["meridian.backend"] = backend
        importlib.reload(config)
        importlib.reload(backend)

    self.addCleanup(restore_and_reload)
    self.enter_context(mock.patch.dict(os.environ))
    self.enter_context(mock.patch.dict(sys.modules))

    # Unload backend modules from Python's cache. This is to ensure that the
    # module's initialization logic is re-run for each test under different
    # environment variable conditions.
    _unload_backend_modules()

  def tearDown(self):
    super().tearDown()
    # Reload the backend modules to a clean, default state for subsequent tests.
    _reload_backend_modules()

  def _import_backend_modules(self):
    from meridian.backend import config as config_mod  # pylint: disable=reimported
    from meridian import backend as backend_mod  # pylint: disable=reimported

    return config_mod, backend_mod

  def test_default_backend(self):
    if "MERIDIAN_BACKEND" in os.environ:
      del os.environ["MERIDIAN_BACKEND"]

    with warnings.catch_warnings():
      warnings.simplefilter("error", FutureWarning)
      config_mod, backend_mod = self._import_backend_modules()

    self.assertEqual(config_mod.get_backend(), config_mod.Backend.JAX)
    self.assertIs(backend_mod.Tensor, jax.Array)

  @parameterized.named_parameters(
      ("lowercase", "tensorflow"),
      ("uppercase", "TENSORFLOW"),
  )
  def test_env_var_tensorflow(self, env_value):
    os.environ["MERIDIAN_BACKEND"] = env_value

    with self.assertWarns(FutureWarning) as cm:
      config_mod, backend_mod = self._import_backend_modules()

    self.assertIn(
        config_mod.TENSORFLOW_DEPRECATION_WARNING,
        str(cm.warning),
    )
    self.assertEqual(config_mod.get_backend(), config_mod.Backend.TENSORFLOW)
    self.assertIs(backend_mod.Tensor, tf.Tensor)

  def test_env_var_tensorflow_warns_once(self):
    os.environ["MERIDIAN_BACKEND"] = "tensorflow"

    with self.assertWarns(FutureWarning):
      config_mod, _ = self._import_backend_modules()

    # Second call within the same process lifecycle should not warn again.
    with warnings.catch_warnings():
      warnings.simplefilter("error", FutureWarning)
      config_mod._warn_tensorflow_deprecated()

  @parameterized.named_parameters(
      ("lowercase", "jax"),
      ("uppercase", "JAX"),
  )
  def test_env_var_jax(self, env_value):
    os.environ["MERIDIAN_BACKEND"] = env_value

    with warnings.catch_warnings():
      warnings.simplefilter("error", FutureWarning)
      config_mod, backend_mod = self._import_backend_modules()

    self.assertEqual(config_mod.get_backend(), config_mod.Backend.JAX)
    self.assertIs(backend_mod.Tensor, jax.Array)

  def test_env_var_invalid(self):
    os.environ["MERIDIAN_BACKEND"] = "pytorch"

    with self.assertWarns(RuntimeWarning) as cm:
      config_mod, backend_mod = self._import_backend_modules()

    self.assertIn(
        "Invalid MERIDIAN_BACKEND environment variable: 'pytorch'",
        str(cm.warning),
    )
    self.assertEqual(config_mod.get_backend(), config_mod.Backend.JAX)
    self.assertIs(backend_mod.Tensor, jax.Array)


_TF = config.Backend.TENSORFLOW.value
_JAX = config.Backend.JAX.value
_ALL_BACKENDS = [_TF, _JAX]


class BackendJaxX64Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()

    def restore_and_reload():
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sys.modules["meridian.backend.config"] = config
        sys.modules["meridian.backend"] = backend
        importlib.reload(config)
        importlib.reload(backend)

    self.addCleanup(restore_and_reload)
    self.enter_context(mock.patch.dict(os.environ))
    self.enter_context(mock.patch.dict(sys.modules))

    # Unload backend modules from Python's cache. This is to ensure that the
    # module's initialization logic is re-run for each test under different
    # environment variable conditions.
    _unload_backend_modules()

    # Ensure jax_enable_x64 is reset after each test.
    original_jax_x64 = jax.config.jax_enable_x64
    self.addCleanup(
        lambda: jax.config.update("jax_enable_x64", original_jax_x64)
    )

  def tearDown(self):
    super().tearDown()
    _reload_backend_modules()

  def _import_backend_modules(self):
    from meridian.backend import config as config_mod  # pylint: disable=reimported
    from meridian import backend as backend_mod  # pylint: disable=reimported

    return config_mod, backend_mod

  @parameterized.named_parameters(
      dict(
          testcase_name="default_unset",
          env_value=None,
          expected_x64=True,
          expected_float_dtype=jnp.float64,
          expected_np_float_dtype=np.float64,
          expected_default_float="float64",
      ),
      dict(
          testcase_name="enabled_1",
          env_value="1",
          expected_x64=True,
          expected_float_dtype=jnp.float64,
          expected_np_float_dtype=np.float64,
          expected_default_float="float64",
      ),
      dict(
          testcase_name="enabled_true",
          env_value="true",
          expected_x64=True,
          expected_float_dtype=jnp.float64,
          expected_np_float_dtype=np.float64,
          expected_default_float="float64",
      ),
      dict(
          testcase_name="enabled_True",
          env_value="True",
          expected_x64=True,
          expected_float_dtype=jnp.float64,
          expected_np_float_dtype=np.float64,
          expected_default_float="float64",
      ),
      dict(
          testcase_name="disabled_0",
          env_value="0",
          expected_x64=False,
          expected_float_dtype=jnp.float32,
          expected_np_float_dtype=np.float32,
          expected_default_float="float32",
      ),
      dict(
          testcase_name="disabled_false",
          env_value="false",
          expected_x64=False,
          expected_float_dtype=jnp.float32,
          expected_np_float_dtype=np.float32,
          expected_default_float="float32",
      ),
      dict(
          testcase_name="disabled_empty",
          env_value="",
          expected_x64=False,
          expected_float_dtype=jnp.float32,
          expected_np_float_dtype=np.float32,
          expected_default_float="float32",
      ),
  )
  def test_jax_x64_env_var(
      self,
      env_value,
      expected_x64,
      expected_float_dtype,
      expected_np_float_dtype,
      expected_default_float,
  ):
    if env_value is None:
      if "MERIDIAN_ENABLE_JAX_X64" in os.environ:
        del os.environ["MERIDIAN_ENABLE_JAX_X64"]
    else:
      os.environ["MERIDIAN_ENABLE_JAX_X64"] = env_value
    os.environ["MERIDIAN_BACKEND"] = "JAX"

    with warnings.catch_warnings():
      warnings.simplefilter("ignore", UserWarning)
      _, backend_mod = self._import_backend_modules()

    expected_precision = (
        config.ComputationPrecision.FLOAT64
        if expected_default_float == "float64"
        else config.ComputationPrecision.FLOAT32
    )

    self.assertEqual(
        (
            jax.config.jax_enable_x64,
            backend_mod.float_dtype,
            backend_mod.np_float_dtype,
            backend_mod._DEFAULT_FLOAT,
            backend_mod.computation_precision(),
        ),
        (
            expected_x64,
            expected_float_dtype,
            expected_np_float_dtype,
            expected_default_float,
            expected_precision,
        ),
    )

  def test_jax_x64_env_var_ignored_for_tf(self):
    os.environ["MERIDIAN_ENABLE_JAX_X64"] = "True"
    os.environ["MERIDIAN_BACKEND"] = "tensorflow"

    with self.assertWarns(FutureWarning):
      _, backend_mod = self._import_backend_modules()

    self.assertEqual(
        (
            backend_mod.float_dtype,
            backend_mod.np_float_dtype,
            backend_mod._DEFAULT_FLOAT,
            backend_mod.computation_precision(),
        ),
        (
            tf.float32,
            np.float32,
            "float32",
            config.ComputationPrecision.FLOAT32,
        ),
    )


class BackendTest(parameterized.TestCase):

  @contextlib.contextmanager
  def _set_jax_x64(self, enabled):
    """Temporarily sets the jax_enable_x64 flag using the JAX API."""
    original = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", enabled)
    try:
      yield
    finally:
      jax.config.update("jax_enable_x64", original)
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        importlib.reload(backend)

  def setUp(self):
    super().setUp()
    self._original_backend = config.get_backend()
    self._original_jax_x64 = jax.config.jax_enable_x64

  def tearDown(self):
    super().tearDown()
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", (UserWarning, FutureWarning))
      config.set_backend(self._original_backend)
      jax.config.update("jax_enable_x64", self._original_jax_x64)
      importlib.reload(backend)

  def _set_backend_for_test(
      self, backend_name: str, *, jax_x64: bool | None = None
  ):
    env_overrides = (
        {"MERIDIAN_ENABLE_JAX_X64": "true" if jax_x64 else "false"}
        if jax_x64 is not None
        else {}
    )
    with mock.patch.dict(os.environ, env_overrides):
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        config.set_backend(backend_name)
      importlib.reload(backend)

  @parameterized.named_parameters(
      ("tensorflow_enum", _TF, _TF, True),
      ("jax_enum", _JAX, _JAX, True),
      ("tensorflow_str", _TF, _TF, False),
      ("jax_str_caps", "JAX", _JAX, False),
  )
  def test_set_backend(self, input_value, expected_str, is_enum_input):
    expected_backend = config.Backend(expected_str)

    if is_enum_input:
      backend_selection = config.Backend(input_value)
    else:
      backend_selection = input_value

    if expected_backend == config.Backend.TENSORFLOW:
      config._TF_DEPRECATION_WARNED = False
      with self.assertWarns(FutureWarning) as cm:
        config.set_backend(backend_selection)
      self.assertIn(
          config.TENSORFLOW_DEPRECATION_WARNING,
          str(cm.warning),
      )
    else:
      with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        config.set_backend(backend_selection)

    importlib.reload(backend)

    self.assertEqual(config.get_backend(), expected_backend)

    if expected_backend == config.Backend.JAX:
      self.assertIs(backend.Tensor, jax.Array)
    else:
      self.assertIs(backend.Tensor, tf.Tensor)

  def test_invalid_backend_string(self):
    with self.assertRaisesRegex(ValueError, "Invalid backend string"):
      config.set_backend("invalid_backend")

  def test_invalid_backend_type(self):
    with self.assertRaisesRegex(
        ValueError, "Backend must be a Backend enum member or a string."
    ):
      config.set_backend(123)

  def test_set_random_seed_warns_for_jax(self):
    self._set_backend_for_test(_JAX)
    with self.assertWarns(UserWarning) as cm:
      backend.set_random_seed(0)
    self.assertIn("is a no-op in JAX", str(cm.warning))

  @parameterized.named_parameters(
      ("numpy_int32", np.int32, "int32"),
      ("tf_float64", tf.float64, "float64"),
      ("jax_bfloat16", jnp.bfloat16, "bfloat16"),
      ("python_int", int, np.dtype(int).name),
      ("python_float", float, np.dtype(float).name),
      ("string", "float32", "float32"),
      ("none_type", None, "None"),
  )
  def test_standardize_dtype(self, dtype_in, expected_str):
    self.assertEqual(backend.standardize_dtype(dtype_in), expected_str)

  @parameterized.named_parameters(
      dict(testcase_name="no_args", types=[], expected="int64"),
      dict(testcase_name="only_int", types=[int, np.int32], expected="int64"),
      dict(
          testcase_name="only_float",
          types=[float, np.float64],
          expected="float32",
      ),
      dict(
          testcase_name="mixed_int_float",
          types=[int, float],
          expected="float32",
      ),
      dict(
          testcase_name="mixed_np_int_float",
          types=[np.int32, np.float32],
          expected="float32",
      ),
      dict(
          testcase_name="mixed_tf_int_float",
          types=[tf.int32, tf.float64],
          expected="float32",
      ),
      dict(
          testcase_name="mixed_jax_int_float",
          types=[jnp.int64, jnp.float32],
          expected="float32",
      ),
      dict(
          testcase_name="with_none",
          types=[int, None, float],
          expected="float32",
      ),
      dict(testcase_name="only_none", types=[None, None], expected="int64"),
  )
  def test_result_type(self, types, expected):
    if expected == "float32":
      expected = backend._DEFAULT_FLOAT
    self.assertEqual(backend.result_type(*types), expected)

  def test_result_type_tensorflow(self):
    self._set_backend_for_test(_TF)
    self.assertEqual(backend.result_type(float), "float32")
    self.assertEqual(backend.result_type(int, float), "float32")
    self.assertEqual(backend.result_type(int), "int64")

  def test_result_type_jax_default_float64(self):
    self._set_backend_for_test(_JAX)
    self.assertEqual(backend.result_type(float), "float64")
    self.assertEqual(backend.result_type(int, float), "float64")
    self.assertEqual(backend.result_type(int), "int64")

  def test_result_type_jax_x64_disabled(self):
    self._set_backend_for_test(_JAX)
    with self._set_jax_x64(False):
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        importlib.reload(backend)
      self.assertEqual(backend.result_type(float), "float32")

  @parameterized.named_parameters(
      ("tensorflow", _TF),
      ("jax", _JAX),
  )
  def test_to_tensor_from_list(self, backend_name):
    self._set_backend_for_test(backend_name)

    py_list = [1.0, 2.0, 3.0]
    list_tensor = backend.to_tensor(py_list)

    if backend_name == _JAX:
      self.assertIsInstance(list_tensor, jax.Array)
      self.assertEqual(list_tensor.dtype, jnp.float64)

      tensor_f64 = backend.to_tensor(py_list, dtype=jnp.float64)
      self.assertEqual(tensor_f64.dtype, jnp.float64)
    else:
      self.assertIsInstance(list_tensor, tf.Tensor)
      self.assertEqual(list_tensor.dtype, tf.float32)

      tensor_f64 = backend.to_tensor(py_list, dtype=tf.float64)
      self.assertEqual(tensor_f64.dtype, tf.float64)

  @parameterized.named_parameters(
      ("tensorflow", _TF),
      ("jax", _JAX),
  )
  def test_to_tensor_from_numpy(self, backend_name):
    self._set_backend_for_test(backend_name)

    np_array = np.array([4.0, 5.0, 6.0], dtype=np.float64)
    np_tensor = backend.to_tensor(np_array)

    if backend_name == _JAX:
      self.assertIsInstance(np_tensor, jax.Array)
      # JAX preserves float64 NumPy arrays when x64 is enabled by default.
      self.assertEqual(np_tensor.dtype, jnp.float64)
    else:
      self.assertIsInstance(np_tensor, tf.Tensor)
      self.assertEqual(np_tensor.dtype, tf.float64)

  @parameterized.named_parameters(
      ("tensorflow", _TF),
      ("jax", _JAX),
  )
  def test_to_tensor_strings(self, backend_name):
    self._set_backend_for_test(backend_name)
    data = ["a", "b", "c"]
    t = backend.to_tensor(data, dtype=backend.string)

    if backend_name == _JAX:
      # JAX backend uses numpy unicode strings
      self.assertIsInstance(t, np.ndarray)
      self.assertEqual(t.dtype.kind, "S")
      test_utils.assert_allequal(t, np.array(data, dtype=np.bytes_))
    else:
      # TensorFlow natively supports string tensors (bytes).
      self.assertIsInstance(t, tf.Tensor)
      self.assertEqual(t.dtype, tf.string)
      expected = np.array([b"a", b"b", b"c"], dtype=object)
      test_utils.assert_allequal(np.array(t).astype(object), expected)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_to_tensor_ignores_values_method(self, backend_name):
    """Tests that objects with a .values() method are not wrongly unwrapped."""
    self._set_backend_for_test(backend_name)

    class ContainerWithMethod:

      def __init__(self, data):
        self._data = np.array(data)

      def values(self):
        """A method named values, distinct from a property."""
        return self._data

      def __array__(self, *args, **kwargs):  # pylint: disable=unused-argument
        """Numpy array protocol support."""
        return self._data

    input_data = [1, 2, 3]
    container = ContainerWithMethod(input_data)

    tensor = backend.to_tensor(container)

    self.assertIsInstance(tensor, backend.Tensor)
    test_utils.assert_allequal(tensor, np.array(input_data))

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_to_tensor_unwraps_containers(self, backend_name):
    """Tests that to_tensor handles container objects correctly."""
    self._set_backend_for_test(backend_name)

    class Container:

      def __init__(self, values):
        self.values = values

      # Implementing __array__ makes this object compatible with
      # np.asarray() and tf.convert_to_tensor(), simulating Pandas/Xarray
      # behavior.
      def __array__(self, *args, **kwargs):  # pylint: disable=unused-argument
        return self.values

    data = np.array([1, 2, 3], dtype=np.int32)
    container = Container(data)

    tensor = backend.to_tensor(container)

    self.assertIsInstance(tensor, backend.Tensor)
    test_utils.assert_allequal(tensor, data)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_to_tensor_defaults_float64_behavior(self, backend_name):
    """Tests backend-specific default handling of float64 inputs."""
    self._set_backend_for_test(backend_name)

    f64_data = np.array([1.1, 2.2, 3.3], dtype=np.float64)
    tensor = backend.to_tensor(f64_data)

    if backend_name == _JAX:
      # JAX backend defaults to float64
      self.assertEqual(tensor.dtype, backend.float_dtype)
      test_utils.assert_allclose(tensor, f64_data)
    else:
      self.assertEqual(tensor.dtype, tf.float64)
      test_utils.assert_allclose(tensor, f64_data)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_to_tensor_respects_explicit_dtype(self, backend_name):
    """Tests that explicit dtype arguments override defaults/containers."""
    self._set_backend_for_test(backend_name)

    class Container:

      def __init__(self, values):
        self.values = values

      def __array__(self):
        return self.values

    f64_data = np.array([1.0, 2.0], dtype=np.float64)
    container = Container(f64_data)

    tensor = backend.to_tensor(container, dtype=backend.int32)

    self.assertEqual(tensor.dtype, backend.int32)
    test_utils.assert_allequal(tensor, np.array([1, 2], dtype=np.int32))

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_block_until_ready(self, backend_name):
    self._set_backend_for_test(backend_name)
    structure = {
        "vector": backend.to_tensor([1.0, 2.0]) + backend.to_tensor([3.0, 4.0]),
        "pair": (backend.to_tensor(5), backend.to_tensor([6, 7])),
    }

    ready = backend.block_until_ready(structure)

    self.assertEqual(ready.keys(), structure.keys())
    self.assertIsInstance(ready["vector"], backend.Tensor)
    test_utils.assert_allclose(ready["vector"], np.array([4.0, 6.0]))
    test_utils.assert_allequal(ready["pair"][0], np.array(5))
    test_utils.assert_allequal(ready["pair"][1], np.array([6, 7]))

  def test_to_tensor_warns_on_implicit_downcast_x64_disabled_for_jax(self):
    """Tests warning issue when float64 is cast to float32 (x64 disabled)."""
    self._set_backend_for_test(_JAX)

    f64_data = np.array([1.1, 2.2], dtype=np.float64)

    # Mock jax_enable_x64 to return False, simulating x64 disabled
    with self._set_jax_x64(False):
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        tensor = backend.to_tensor(f64_data)

        relevant_warnings = [
            x for x in w if "Casting to float32" in str(x.message)
        ]
        self.assertNotEmpty(relevant_warnings)
        self.assertEqual(tensor.dtype, jnp.float32)

  def test_to_tensor_defers_to_jax_default_when_x64_enabled_for_jax(self):
    """Tests no warning is issued when x64 is enabled."""
    self._set_backend_for_test(_JAX)

    f64_data = np.array([1.1, 2.2], dtype=np.float64)

    with self._set_jax_x64(True):
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        tensor = backend.to_tensor(f64_data)

        relevant_warnings = [
            x for x in w if "Casting to float32" in str(x.message)
        ]
        self.assertEmpty(relevant_warnings)

        # With x64 mode enabled via the mock, JAX will preserve the float64
        # dtype. We verify our function does the same and does not issue a
        # warning.
        expected_dtype = jnp.array(f64_data).dtype
        self.assertEqual(tensor.dtype, expected_dtype)

  def test_to_tensor_no_warn_explicit_dtype_for_jax(self):
    """Tests that explicit dtype prevents the downcast warning."""
    self._set_backend_for_test(_JAX)

    f64_data = np.array([1.1, 2.2], dtype=np.float64)

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      tensor = backend.to_tensor(f64_data, dtype=backend.float_dtype)

      relevant_warnings = [
          x for x in w if "Casting to float32" in str(x.message)
      ]
      self.assertEmpty(relevant_warnings)
      self.assertEqual(tensor.dtype, backend.float_dtype)

  def test_to_tensor_warns_on_scalar_float_downcast_for_jax(self):
    """Tests that a warning is issued when scalar float is implicitly cast."""
    self._set_backend_for_test(_JAX)

    with self._set_jax_x64(False):
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        tensor = backend.to_tensor(1.234)

        relevant_warnings = [
            x for x in w if "Casting to float32" in str(x.message)
        ]
        self.assertNotEmpty(relevant_warnings)
        self.assertEqual(tensor.dtype, jnp.float32)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_to_tensor_supports_pandas_series(self, backend_name):
    self._set_backend_for_test(backend_name)
    pd_data = pd.Series([1.1, 2.2, 3.3], name="test_series")

    with warnings.catch_warnings():
      warnings.simplefilter("ignore", category=UserWarning)
      tensor = backend.to_tensor(pd_data)

    self.assertIsInstance(tensor, backend.Tensor)
    if backend_name == _JAX:
      self.assertEqual(tensor.dtype, backend.float_dtype)
      test_utils.assert_allclose(tensor, pd_data.values)
    else:
      self.assertEqual(tensor.dtype, tf.float64)
      test_utils.assert_allclose(tensor, pd_data.values)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_to_tensor_supports_xarray_dataarray(self, backend_name):
    self._set_backend_for_test(backend_name)
    xr_data = xr.DataArray([4.4, 5.5], dims="x", name="test_da")

    with warnings.catch_warnings():
      warnings.simplefilter("ignore", category=UserWarning)
      tensor = backend.to_tensor(xr_data)

    self.assertIsInstance(tensor, backend.Tensor)
    if backend_name == _JAX:
      self.assertEqual(tensor.dtype, backend.float_dtype)
      test_utils.assert_allclose(tensor, xr_data.values)
    else:
      self.assertEqual(tensor.dtype, tf.float64)
      test_utils.assert_allclose(tensor, xr_data.values)

  _concatenate_test_cases = [
      dict(
          testcase_name="axis_0",
          tensors_in=[[[1, 2], [3, 4]], [[5, 6]]],
          kwargs={"axis": 0},
          expected=np.array([[1, 2], [3, 4], [5, 6]]),
      ),
      dict(
          testcase_name="axis_1",
          tensors_in=[[[1, 2], [3, 4]], [[5], [7]]],
          kwargs={"axis": 1},
          expected=np.array([[1, 2, 5], [3, 4, 7]]),
      ),
      dict(
          testcase_name="1d_tensors",
          tensors_in=[[1, 2], [3, 4]],
          kwargs={"axis": 0},
          expected=np.array([1, 2, 3, 4]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_concatenate_test_cases,
  )
  def test_concatenate(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensors = [backend.to_tensor(t) for t in test_case["tensors_in"]]
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.concatenate(tensors, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _transpose_test_cases = [
      dict(
          testcase_name="2d_default_no_perm",
          tensor_in=np.array([[1, 2, 3], [4, 5, 6]]),
          kwargs={},
          expected=np.array([[1, 4], [2, 5], [3, 6]]),
      ),
      dict(
          testcase_name="3d_with_perm_keyword",
          tensor_in=np.arange(24).reshape((2, 3, 4)),
          kwargs={"perm": [2, 0, 1]},
          expected=np.transpose(
              np.arange(24).reshape((2, 3, 4)), axes=(2, 0, 1)
          ),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS, test_case=_transpose_test_cases
  )
  def test_transpose(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.transpose(tensor, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _broadcast_dynamic_shape_test_cases = [
      dict(
          testcase_name="broadcast_scalar_to_vector",
          shape_x=(1,),
          shape_y=(3,),
          expected=(3,),
      ),
      dict(
          testcase_name="broadcast_vector_to_matrix",
          shape_x=(3,),
          shape_y=(2, 3),
          expected=(2, 3),
      ),
      dict(
          testcase_name="broadcast_different_shapes",
          shape_x=(2, 1),
          shape_y=(1, 3),
          expected=(2, 3),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_broadcast_dynamic_shape_test_cases,
  )
  def test_broadcast_dynamic_shape(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    shape_x = test_case["shape_x"]
    shape_y = test_case["shape_y"]
    expected = test_case["expected"]

    result = backend.broadcast_dynamic_shape(shape_x, shape_y)

    test_utils.assert_allclose(result, expected)

  _tensor_shape_test_cases = [
      dict(testcase_name="from_int", dims=5, expected=(5,)),
      dict(testcase_name="from_list", dims=[2, 3], expected=(2, 3)),
      dict(testcase_name="from_tuple", dims=(4, 1), expected=(4, 1)),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_tensor_shape_test_cases,
  )
  def test_tensor_shape(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    dims = test_case["dims"]
    expected = test_case["expected"]

    result = backend.TensorShape(dims)

    test_utils.assert_allequal(result, expected)

  _arange_test_cases = [
      dict(
          testcase_name="stop_only_defaults_to_int64",
          args=[5],
          kwargs={},
          expected=np.array([0, 1, 2, 3, 4], dtype=np.int64),
      ),
      dict(
          testcase_name="start_and_stop_defaults_to_int64",
          args=[2, 6],
          kwargs={},
          expected=np.array([2, 3, 4, 5], dtype=np.int64),
      ),
      dict(
          testcase_name="start_stop_and_step_defaults_to_int64",
          args=[1, 10, 2],
          kwargs={},
          expected=np.array([1, 3, 5, 7, 9], dtype=np.int64),
      ),
      dict(
          testcase_name="with_dtype_int16",
          args=[3],
          kwargs={"dtype": np.int16},
          expected=np.array([0, 1, 2], dtype=np.int16),
      ),
      dict(
          testcase_name="with_float_input_defaults_to_float",
          args=[5.0],
          kwargs={},
          expected=np.arange(5.0),
      ),
      dict(
          testcase_name="explicit_dtype_tf",
          args=[3],
          kwargs={"dtype": tf.float32},
          expected=np.array([0.0, 1.0, 2.0], dtype=np.float32),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_arange_test_cases,
  )
  def test_arange(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)

    args = test_case["args"]
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    if "dtype" not in kwargs and any(isinstance(a, float) for a in args):
      expected = expected.astype(backend.np_float_dtype)

    result = backend.arange(*args, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

    self.assertEqual(
        backend.standardize_dtype(result.dtype),
        backend.standardize_dtype(expected.dtype),
    )

  _argmax_test_cases = [
      dict(
          testcase_name="1d",
          tensor_in=[1, 5, 2],
          kwargs={},
          expected=np.array(1),
      ),
      dict(
          testcase_name="2d_no_axis",
          tensor_in=[[1, 5, 2], [8, 3, 4]],
          kwargs={},
          expected=np.array([1, 0, 1]),
      ),
      dict(
          testcase_name="2d_axis_1",
          tensor_in=[[1, 5, 2], [8, 3, 4]],
          kwargs={"axis": 1},
          expected=np.array([1, 0]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_argmax_test_cases,
  )
  def test_argmax(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.argmax(tensor, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _fill_test_cases = [
      dict(
          testcase_name="simple_shape",
          kwargs={"dims": (2, 3), "value": 5.0},
          expected=np.full((2, 3), 5.0),
      ),
      dict(
          testcase_name="int_value",
          kwargs={"dims": [4], "value": 1},
          expected=np.full([4], 1),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_fill_test_cases,
  )
  def test_fill(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.fill(**kwargs)
    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _gather_test_cases = [
      dict(
          testcase_name="1d_tensor",
          tensor_in=[10, 20, 30, 40],
          indices=[0, 3, 1],
          kwargs={},
          expected=np.array([10, 40, 20]),
      ),
      dict(
          testcase_name="2d_tensor",
          tensor_in=[[1, 2], [3, 4], [5, 6]],
          indices=[2, 0],
          kwargs={},
          expected=np.array([[5, 6], [1, 2]]),
      ),
      dict(
          testcase_name="2d_tensor_axis_1",
          tensor_in=[[1, 2], [3, 4], [5, 6]],
          indices=[1, 0],
          kwargs={"axis": 1},
          expected=np.array([[2, 1], [4, 3], [6, 5]]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_gather_test_cases,
  )
  def test_gather(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    indices = backend.to_tensor(test_case["indices"])
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.gather(tensor, indices, **kwargs)
    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_gather_strings(self, backend_name):
    self._set_backend_for_test(backend_name)
    params = ["channel_A", "channel_B", "channel_C"]
    indices = backend.to_tensor([0, 2])
    expected = np.array(["channel_A", "channel_C"])

    result = backend.gather(params, indices)

    # JAX gather on strings returns numpy array (as strings aren't jax types)
    if backend_name == _JAX:
      self.assertIsInstance(result, np.ndarray)
      test_utils.assert_allequal(result, expected)
    else:
      self.assertIsInstance(result, backend.Tensor)
      test_utils.assert_allequal(result.numpy().astype(str), expected)

  _boolean_mask_test_cases = [
      dict(
          testcase_name="1d",
          tensor_in=[1, 2, 3, 4],
          mask=[True, False, True, False],
          expected=np.array([1, 3]),
      ),
      dict(
          testcase_name="2d",
          tensor_in=[[1, 2], [3, 4]],
          mask=[[True, False], [False, True]],
          expected=np.array([1, 4]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_boolean_mask_test_cases,
  )
  def test_boolean_mask(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    mask = backend.to_tensor(test_case["mask"])
    expected = test_case["expected"]

    result = backend.boolean_mask(tensor, mask)
    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _boolean_mask_with_axis_test_cases = [
      dict(
          testcase_name="axis_0",
          tensor_in=[[1, 2], [3, 4], [5, 6]],
          mask=[True, False, True],
          axis=0,
          expected=np.array([[1, 2], [5, 6]]),
      ),
      dict(
          testcase_name="axis_1",
          tensor_in=[[1, 2, 3], [4, 5, 6]],
          mask=[False, True, True],
          axis=1,
          expected=np.array([[2, 3], [5, 6]]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_boolean_mask_with_axis_test_cases,
  )
  def test_boolean_mask_with_axis(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    mask = backend.to_tensor(test_case["mask"])
    axis = test_case["axis"]
    expected = test_case["expected"]

    result = backend.boolean_mask(tensor, mask, axis=axis)
    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="positional_arg",
          call=lambda t: backend.tile(t, [2]),
          expected=np.array([4, 5, 4, 5]),
      ),
      dict(
          testcase_name="keyword_arg_multiples",
          call=lambda t: backend.tile(t, multiples=[2]),
          expected=np.array([4, 5, 4, 5]),
      ),
  )
  def test_tile_signature_compatibility(self, call, expected):
    tiled_tensor = call(backend.to_tensor([4, 5]))
    test_utils.assert_allequal(tiled_tensor, expected)

  @parameterized.named_parameters(
      ("tensorflow", _TF),
      ("jax", _JAX),
  )
  def test_unique_with_counts(self, backend_name):
    self._set_backend_for_test(backend_name)
    tensor_in = backend.to_tensor([1, 2, 1, 3, 2, 1])
    expected_y = np.array([1, 2, 3])
    expected_counts = np.array([3, 2, 1])

    y, _, counts = backend.unique_with_counts(tensor_in)
    self.assertIsInstance(y, backend.Tensor)
    self.assertIsInstance(counts, backend.Tensor)
    test_utils.assert_allclose(y, expected_y)
    test_utils.assert_allclose(counts, expected_counts)

  _get_indices_where_test_cases = [
      dict(
          testcase_name="1d",
          condition=[True, False, True],
          expected=np.array([[0], [2]]),
      ),
      dict(
          testcase_name="2d",
          condition=[[True, False], [False, True]],
          expected=np.array([[0, 0], [1, 1]]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_get_indices_where_test_cases,
  )
  def test_get_indices_where(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    condition = backend.to_tensor(test_case["condition"])
    expected = test_case["expected"]

    result = backend.get_indices_where(condition)
    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _split_test_cases = [
      dict(
          testcase_name="by_num_sections_even",
          tensor_in=np.arange(6),
          split_arg=3,
          kwargs={"axis": 0},
          expected=[np.array([0, 1]), np.array([2, 3]), np.array([4, 5])],
      ),
      dict(
          testcase_name="by_sizes",
          tensor_in=np.arange(7),
          split_arg=[1, 3, 3],
          kwargs={"axis": 0},
          expected=[np.array([0]), np.array([1, 2, 3]), np.array([4, 5, 6])],
      ),
      dict(
          testcase_name="by_sizes_2d_axis1",
          tensor_in=np.arange(12).reshape(2, 6),
          split_arg=[2, 1, 3],
          kwargs={"axis": 1},
          expected=[
              np.array([[0, 1], [6, 7]]),
              np.array([[2], [8]]),
              np.array([[3, 4, 5], [9, 10, 11]]),
          ],
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_split_test_cases,
  )
  def test_split(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    split_arg = test_case["split_arg"]
    kwargs = test_case["kwargs"]
    expected_list = test_case["expected"]

    result_list = backend.split(tensor, split_arg, **kwargs)

    self.assertLen(result_list, len(expected_list))
    for result, expected in zip(result_list, expected_list):
      self.assertIsInstance(result, backend.Tensor)
      test_utils.assert_allclose(result, expected)

  @parameterized.named_parameters(*_split_test_cases)
  def test_split_under_jax_jit(self, tensor_in, split_arg, kwargs, expected):
    # Regression test for b/569843768: split indices must be static under jit.
    self._set_backend_for_test(_JAX)

    @jax.jit
    def f(x):
      return backend.split(x, split_arg, **kwargs)

    result_list = f(jnp.asarray(tensor_in))

    self.assertLen(result_list, len(expected))
    for result, exp in zip(result_list, expected):
      test_utils.assert_allclose(result, exp)

  def test_jax_extension_type_is_pytree(self):
    self._set_backend_for_test(_JAX)

    @dataclasses.dataclass
    class MyType(backend.ExtensionType):
      x: backend.Tensor
      y: int
      z: str

    obj = MyType(x=jnp.ones(3), y=5, z="hello")

    # Test flattening/unflattening implicitly via jit
    @jax.jit
    def f(input_obj):
      return input_obj.x * input_obj.y

    res = f(obj)
    test_utils.assert_allclose(res, jnp.ones(3) * 5)

  _nanmedian_test_cases = [
      dict(
          testcase_name="1d_with_nan",
          tensor_in=np.array([1.0, np.nan, 3.0, 5.0]),
          kwargs={},
          expected=np.array(3.0),
      ),
      dict(
          testcase_name="2d_axis_0",
          tensor_in=np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, np.nan]]),
          kwargs={"axis": 0},
          expected=np.array([2.0, 15.0]),
      ),
      dict(
          testcase_name="2d_axis_1",
          tensor_in=np.array([[1.0, 10.0, np.nan], [np.nan, 20.0, 30.0]]),
          kwargs={"axis": 1},
          expected=np.array([5.5, 25.0]),
      ),
      dict(
          testcase_name="all_nan",
          tensor_in=np.array([np.nan, np.nan]),
          kwargs={},
          expected=np.array(np.nan),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_nanmedian_test_cases,
  )
  def test_nanmedian(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.nanmedian(tensor, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _nanmean_test_cases = [
      dict(
          testcase_name="1d_with_nan",
          tensor_in=np.array([1.0, np.nan, 3.0, 5.0]),
          kwargs={},
          expected=np.array(3.0),
      ),
      dict(
          testcase_name="2d_axis_0",
          tensor_in=np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, np.nan]]),
          kwargs={"axis": 0},
          expected=np.array([2.0, 15.0]),
      ),
      dict(
          testcase_name="2d_axis_1_keepdims",
          tensor_in=np.array([[1.0, 10.0, np.nan], [np.nan, 20.0, 30.0]]),
          kwargs={"axis": 1, "keepdims": True},
          expected=np.array([[5.5], [25.0]]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_nanmean_test_cases,
  )
  def test_nanmean(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.nanmean(tensor, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _nansum_test_cases = [
      dict(
          testcase_name="1d_with_nan",
          tensor_in=np.array([1.0, np.nan, 3.0, 5.0]),
          kwargs={},
          expected=np.array(9.0),
      ),
      dict(
          testcase_name="2d_axis_0",
          tensor_in=np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, np.nan]]),
          kwargs={"axis": 0},
          expected=np.array([4.0, 30.0]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_nansum_test_cases,
  )
  def test_nansum(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.nansum(tensor, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _nanvar_test_cases = [
      dict(
          testcase_name="1d_with_nan",
          tensor_in=np.array([1.0, np.nan, 3.0, 5.0]),
          kwargs={},
          expected=np.var([1.0, 3.0, 5.0]),
      ),
      dict(
          testcase_name="2d_axis_0",
          tensor_in=np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, np.nan]]),
          kwargs={"axis": 0},
          expected=np.array([np.var([1.0, 3.0]), np.var([10.0, 20.0])]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_nanvar_test_cases,
  )
  def test_nanvar(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(test_case["tensor_in"])
    kwargs = test_case["kwargs"]
    expected = test_case["expected"]

    result = backend.nanvar(tensor, **kwargs)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected)

  _stabilize_rf_roi_grid_test_cases = [
      dict(
          testcase_name="equivalent_case_max_outcome_on_last_row",
          spend_grid=np.array([
              [10.0, 100.0],
              [20.0, 200.0],
              [30.0, 300.0],
              [np.nan, 400.0],
          ]),
          outcome_grid=np.array([
              [1.0, 15.0],
              [2.0, 30.0],
              [2.7, 45.0],
              [np.nan, 60.0],
          ]),
          n_rf_channels=2,
          expected_tf=np.array([
              [0.9, 15.0],
              [1.8, 30.0],
              [2.7, 45.0],
              [np.nan, 60.0],
          ]),
          expected_jax=np.array([
              [0.9, 15.0],
              [1.8, 30.0],
              [2.7, 45.0],
              [np.nan, 60.0],
          ]),
      ),
      dict(
          testcase_name="divergent_case_max_outcome_not_on_last_row",
          #  The maximum outcome for the first channel (2.5) is
          #  on a different row than the maximum spend (30.0). This causes the
          #  TF logic to calculate an incorrect reference ROI, while the
          #  index-based JAX logic finds the ROI at the highest spend point.
          spend_grid=np.array([
              [10.0, 100.0],
              [20.0, 200.0],
              [30.0, 300.0],
              [np.nan, 400.0],
          ]),
          outcome_grid=np.array([
              [1.0, 15.0],
              [2.5, 30.0],
              [2.1, 45.0],
              [np.nan, 60.0],
          ]),
          n_rf_channels=2,
          expected_tf=np.array([
              [0.833333, 15.0],
              [1.666666, 30.0],
              [2.5, 45.0],
              [np.nan, 60.0],
          ]),
          expected_jax=np.array([
              [0.7, 15.0],
              [1.4, 30.0],
              [2.1, 45.0],
              [np.nan, 60.0],
          ]),
      ),
  ]

  @parameterized.product(
      backend_name=_ALL_BACKENDS,
      test_case=_stabilize_rf_roi_grid_test_cases,
  )
  def test_stabilize_rf_roi_grid(self, backend_name, test_case):
    self._set_backend_for_test(backend_name)
    spend_grid = test_case["spend_grid"]
    outcome_grid = test_case["outcome_grid"]
    n_rf_channels = test_case["n_rf_channels"]

    if backend_name == _JAX:
      expected = test_case["expected_jax"]
    else:
      expected = test_case["expected_tf"]

    result = backend.stabilize_rf_roi_grid(
        spend_grid, outcome_grid, n_rf_channels
    )

    # The function should return a new grid, not modify in-place.
    self.assertFalse(np.all(result == outcome_grid))
    test_utils.assert_allclose(result, expected, atol=1e-6)

  _adstock_process_data_shapes = [
      immutabledict.immutabledict(
          testcase_name="simple_dimensions",
          media_shape=(2, 10, 2),  # geos, time, channels
          weights_shape=(2, 3),  # channels, window_size
          n_times_output=8,
      ),
      immutabledict.immutabledict(
          testcase_name="with_batch_dims",
          media_shape=(2, 2, 10, 2),  # batch, geos, time, channels
          weights_shape=(2, 2, 3),  # batch, channels, window_size
          n_times_output=8,
      ),
      immutabledict.immutabledict(
          testcase_name="broadcast_batch_dims",
          media_shape=(1, 2, 10, 2),  # batch=1 broadcast to match weights
          weights_shape=(5, 2, 3),  # batch=5
          n_times_output=8,
      ),
  ]

  _adstock_process_backend_configs = [
      dict(backend_name=_TF, impl_mode="auto"),
      dict(backend_name=_JAX, impl_mode="auto"),
      dict(backend_name=_JAX, impl_mode="cpu"),
      dict(backend_name=_JAX, impl_mode="conv"),
  ]

  @parameterized.product(
      shape_config=_adstock_process_data_shapes,
      run_config=_adstock_process_backend_configs,
  )
  def test_adstock_process(self, shape_config, run_config):
    backend_name = run_config["backend_name"]
    impl_mode = run_config["impl_mode"]

    self._set_backend_for_test(backend_name)

    rng = np.random.default_rng(seed=123)
    media = backend.to_tensor(rng.standard_normal(shape_config["media_shape"]))
    weights = backend.to_tensor(rng.random(shape_config["weights_shape"]))
    n_times_output = shape_config["n_times_output"]

    media_np = np.array(media)
    weights_np = np.array(weights)
    window_size = weights_np.shape[-1]
    window_list = [
        media_np[..., i : i + n_times_output, :] for i in range(window_size)
    ]
    windowed = np.stack(window_list, axis=0)
    expected = np.einsum("...cw,w...gtc->...gtc", weights_np, windowed)

    mock_contexts = {
        "cpu": mock.patch("jax.default_backend", return_value="cpu"),
        "conv": mock.patch("jax.default_backend", return_value="gpu"),
    }
    test_context = mock_contexts.get(impl_mode, contextlib.nullcontext())

    with test_context:
      result = backend.adstock_process(media, weights, n_times_output)

    self.assertIsInstance(result, backend.Tensor)
    test_utils.assert_allclose(result, expected, atol=1e-5, rtol=1e-5)

  @parameterized.product(
      [
          dict(
              input_data=np.array([0, 1, 2, 3, 4]),
              shift=2,
              axis=None,
              expected=np.array([3, 4, 0, 1, 2]),
          ),
          dict(
              input_data=np.array([[0, 1], [2, 3]]),
              shift=1,
              axis=0,
              expected=np.array([[2, 3], [0, 1]]),
          ),
          dict(
              input_data=np.array([[0, 1], [2, 3]]),
              shift=-1,
              axis=1,
              expected=np.array([[1, 0], [3, 2]]),
          ),
      ],
      backend_name=_ALL_BACKENDS,
  )
  def test_roll(self, backend_name, input_data, shift, axis, expected):
    """Tests that backend.roll works consistently across backends."""
    self._set_backend_for_test(backend_name)
    tensor = backend.to_tensor(input_data)
    result = backend.roll(tensor, shift, axis=axis)
    test_utils.assert_allequal(result, expected)

  @parameterized.product(
      [
          dict(
              indices=np.array([0, 2]),
              depth=3,
              on_value=None,
              off_value=None,
              axis=None,
              dtype=None,
              expected=np.array([[1, 0, 0], [0, 0, 1]]),
          ),
          dict(
              indices=np.array([1, 0]),
              depth=2,
              on_value=1.0,
              off_value=-1.0,
              axis=None,
              dtype=backend.np_float_dtype,
              expected=np.array(
                  [[-1.0, 1.0], [1.0, -1.0]], dtype=backend.np_float_dtype
              ),
          ),
          dict(
              indices=np.array([0, 1]),
              depth=2,
              on_value=5,
              off_value=1,
              axis=None,
              dtype=np.int32,
              expected=np.array([[5, 1], [1, 5]], dtype=np.int32),
          ),
          dict(
              indices=np.array([0, 1, 0]),
              depth=2,
              on_value=None,
              off_value=None,
              axis=0,
              dtype=None,
              expected=np.array([[1, 0, 1], [0, 1, 0]]),
          ),
      ],
      backend_name=_ALL_BACKENDS,
  )
  def test_one_hot(
      self,
      backend_name,
      indices,
      depth,
      on_value,
      off_value,
      axis,
      dtype,
      expected,
  ):
    """Tests that backend.one_hot works consistently across backends."""
    self._set_backend_for_test(backend_name)
    result = backend.one_hot(
        indices,
        depth,
        on_value=on_value,
        off_value=off_value,
        axis=axis,
        dtype=dtype,
    )
    test_utils.assert_allequal(result, expected)
    if dtype:
      # JAX can promote integer dtypes, so we just check kind
      self.assertEqual(
          np.dtype(backend.standardize_dtype(result.dtype)).kind,
          np.dtype(expected.dtype).kind,
      )

  @parameterized.product(
      [
          dict(
              arr=np.array([1.1, 2.2, 3.3], dtype=backend.np_float_dtype),
          ),
          dict(
              arr=np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32),
          ),
          dict(arr=np.array([True, False, True])),
          dict(
              arr=np.array([b"hello", b"world"], dtype=np.bytes_),
          ),
          dict(
              arr=np.array([], dtype=backend.np_float_dtype),
          ),
          dict(
              arr=np.array(1.5, dtype=backend.np_float_dtype),
          ),
          dict(
              arr=np.array([1.5], dtype=backend.np_float_dtype),
          ),
      ],
      backend_name=_ALL_BACKENDS,
  )
  def test_tensor_proto_roundtrip(self, backend_name, arr):
    """Tests proto conversion roundtrip for both backends."""
    self._set_backend_for_test(backend_name)
    proto = backend.make_tensor_proto(arr)
    result_arr = backend.make_ndarray(proto)
    test_utils.assert_allequal(
        result_arr,
        arr,
        err_msg=f"Roundtrip failed for dtype {arr.dtype}",
    )
    if backend_name == _TF and arr.dtype.kind in ("S", "U"):
      # tf.make_ndarray converts string protos to numpy arrays of dtype=object
      # containing bytes. The content is correct, but the dtype differs.
      self.assertEqual(result_arr.dtype.kind, "O")
    else:
      self.assertEqual(result_arr.dtype, arr.dtype)

  @parameterized.named_parameters(
      dict(
          testcase_name="tensorflow",
          backend_name=_TF,
          expected_enum=config.ComputationBackend.TENSORFLOW,
          expected_module_substring="tensorflow",
      ),
      dict(
          testcase_name="jax",
          backend_name=_JAX,
          expected_enum=config.ComputationBackend.JAX,
          expected_module_substring="jax",
      ),
  )
  def test_computation_backend(
      self,
      backend_name: str,
      expected_enum: config.ComputationBackend,
      expected_module_substring: str,
  ) -> None:
    """Tests that computation_backend() correctly introspects the active backend."""
    self._set_backend_for_test(backend_name)

    self.assertEqual(backend.computation_backend(), expected_enum)

    tensor_module = backend.Tensor.__module__
    self.assertIn(expected_module_substring, tensor_module)

  @parameterized.named_parameters(
      dict(
          testcase_name="tensorflow",
          backend_name=_TF,
          jax_x64=None,
          expected_default_dtype="float32",
          expected_f64_dtype="float64",
      ),
      dict(
          testcase_name="jax_float64",
          backend_name=_JAX,
          jax_x64=True,
          expected_default_dtype="float64",
          expected_f64_dtype="float64",
      ),
      dict(
          testcase_name="jax_float32",
          backend_name=_JAX,
          jax_x64=False,
          expected_default_dtype="float32",
          expected_f64_dtype="float32",
      ),
  )
  def test_eye_and_sqrt(
      self,
      backend_name: str,
      jax_x64: bool | None,
      expected_default_dtype: str,
      expected_f64_dtype: str,
  ) -> None:
    self._set_backend_for_test(backend_name, jax_x64=jax_x64)
    ident_default = backend.eye(4)
    self.assertIsInstance(ident_default, backend.Tensor)
    self.assertEqual(ident_default.dtype, backend.float_dtype)
    self.assertEqual(
        backend.standardize_dtype(ident_default.dtype), expected_default_dtype
    )
    test_utils.assert_allclose(ident_default, np.eye(4))

    with warnings.catch_warnings():
      warnings.simplefilter("ignore", UserWarning)
      ident_f64 = backend.eye(3, dtype=np.float64)
    self.assertEqual(
        backend.standardize_dtype(ident_f64.dtype), expected_f64_dtype
    )
    test_utils.assert_allclose(ident_f64, np.eye(3, dtype=np.float64))

    values = backend.to_tensor([0.0, 1.0, 4.0, 9.0], dtype=backend.float_dtype)
    roots = backend.sqrt(values)
    self.assertIsInstance(roots, backend.Tensor)
    self.assertEqual(roots.dtype, backend.float_dtype)
    test_utils.assert_allclose(roots, np.array([0.0, 1.0, 2.0, 3.0]))

  @parameterized.named_parameters(
      ("tensorflow", _TF, None),
      ("jax_float64", _JAX, True),
      ("jax_float32", _JAX, False),
  )
  def test_cholesky_solve_and_logdet(
      self, backend_name: str, jax_x64: bool | None
  ) -> None:
    self._set_backend_for_test(backend_name, jax_x64=jax_x64)
    rng = np.random.default_rng(7)
    base = rng.normal(size=(2, 4, 4)).astype(np.float64)
    spd_batch_np = np.einsum("bij,bkj->bik", base, base) + 2.0 * np.eye(4)
    spd_single_np = spd_batch_np[0]
    rhs_1d_np = rng.normal(size=(4,)).astype(np.float64)
    rhs_2d_np = rng.normal(size=(4, 3)).astype(np.float64)
    rhs_batch_1d_np = rng.normal(size=(2, 4)).astype(np.float64)
    rhs_batch_2d_np = rng.normal(size=(2, 4, 3)).astype(np.float64)

    spd_single = backend.to_tensor(spd_single_np, dtype=backend.float_dtype)
    chol_single = backend.cholesky(spd_single)
    self.assertEqual(chol_single.dtype, backend.float_dtype)
    test_utils.assert_allclose(
        chol_single, np.linalg.cholesky(spd_single_np), rtol=1e-5, atol=1e-5
    )

    sol_1d = backend.cholesky_solve(
        chol_single, backend.to_tensor(rhs_1d_np, dtype=backend.float_dtype)
    )
    self.assertEqual(tuple(sol_1d.shape), (4,))
    self.assertEqual(sol_1d.dtype, backend.float_dtype)
    test_utils.assert_allclose(
        sol_1d, np.linalg.solve(spd_single_np, rhs_1d_np), rtol=1e-5, atol=1e-5
    )

    sol_2d = backend.cholesky_solve(
        chol_single, backend.to_tensor(rhs_2d_np, dtype=backend.float_dtype)
    )
    self.assertEqual(tuple(sol_2d.shape), (4, 3))
    self.assertEqual(sol_2d.dtype, backend.float_dtype)
    test_utils.assert_allclose(
        sol_2d, np.linalg.solve(spd_single_np, rhs_2d_np), rtol=1e-5, atol=1e-5
    )

    spd_batch = backend.to_tensor(spd_batch_np, dtype=backend.float_dtype)
    chol_batch = backend.cholesky(spd_batch)
    sol_b1d = backend.cholesky_solve(
        chol_batch,
        backend.to_tensor(rhs_batch_1d_np, dtype=backend.float_dtype),
    )
    self.assertEqual(tuple(sol_b1d.shape), (2, 4))
    self.assertEqual(sol_b1d.dtype, backend.float_dtype)
    expected_b1d = np.stack(
        [np.linalg.solve(spd_batch_np[i], rhs_batch_1d_np[i]) for i in range(2)]
    )
    test_utils.assert_allclose(sol_b1d, expected_b1d, rtol=1e-5, atol=1e-5)

    sol_b2d = backend.cholesky_solve(
        chol_batch,
        backend.to_tensor(rhs_batch_2d_np, dtype=backend.float_dtype),
    )
    self.assertEqual(tuple(sol_b2d.shape), (2, 4, 3))
    self.assertEqual(sol_b2d.dtype, backend.float_dtype)
    expected_b2d = np.stack(
        [np.linalg.solve(spd_batch_np[i], rhs_batch_2d_np[i]) for i in range(2)]
    )
    test_utils.assert_allclose(sol_b2d, expected_b2d, rtol=1e-5, atol=1e-5)

    logdet_single = backend.logdet_positive_definite(spd_single)
    self.assertEqual(logdet_single.dtype, backend.float_dtype)
    test_utils.assert_allclose(
        logdet_single,
        np.linalg.slogdet(spd_single_np)[1],
        rtol=1e-5,
        atol=1e-5,
    )
    logdet_batch = backend.logdet_positive_definite(spd_batch)
    self.assertEqual(tuple(logdet_batch.shape), (2,))
    self.assertEqual(logdet_batch.dtype, backend.float_dtype)
    test_utils.assert_allclose(
        logdet_batch,
        np.linalg.slogdet(spd_batch_np)[1],
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.named_parameters(
      ("tensorflow", _TF, None),
      ("jax_float64", _JAX, True),
      ("jax_float32", _JAX, False),
  )
  def test_value_and_grad_and_hessian(
      self, backend_name: str, jax_x64: bool | None
  ) -> None:
    self._set_backend_for_test(backend_name, jax_x64=jax_x64)
    amat_np = np.array(
        [
            [4.0, 0.5, -0.3, 0.2, 0.1],
            [0.5, 3.0, 0.4, -0.1, 0.0],
            [-0.3, 0.4, 2.5, 0.3, -0.2],
            [0.2, -0.1, 0.3, 5.0, 0.6],
            [0.1, 0.0, -0.2, 0.6, 3.5],
        ],
        dtype=np.float64,
    )
    bvec_np = np.array([1.2, -0.7, 0.3, 2.1, -1.5], dtype=np.float64)
    point_np = np.array([0.4, -0.3, 0.7, -0.2, 0.5], dtype=np.float64)

    amat = backend.to_tensor(amat_np, dtype=backend.float_dtype)
    bvec = backend.to_tensor(bvec_np, dtype=backend.float_dtype)
    point = backend.to_tensor(point_np, dtype=backend.float_dtype)

    def fn(x):
      quad = 0.5 * backend.einsum("i,ij,j->", x, amat, x)
      lin = backend.einsum("i,i->", bvec, x)
      nonlin = backend.reduce_sum(backend.exp(0.2 * x))
      return quad + lin + nonlin

    vg_fn = backend.value_and_grad(fn)
    val, grad = vg_fn(point)
    expected_val = (
        0.5 * point_np @ amat_np @ point_np
        + bvec_np @ point_np
        + np.sum(np.exp(0.2 * point_np))
    )
    expected_grad = (
        amat_np @ point_np + bvec_np + 0.2 * np.exp(0.2 * point_np)
    )
    expected_hess = amat_np + np.diag(0.04 * np.exp(0.2 * point_np))

    self.assertEqual(grad.dtype, backend.float_dtype)
    test_utils.assert_allclose(val, expected_val, rtol=1e-5, atol=1e-5)
    test_utils.assert_allclose(grad, expected_grad, rtol=1e-5, atol=1e-5)

    const_vg_fn = backend.value_and_grad(
        lambda x: backend.to_tensor(3.5, dtype=backend.float_dtype)
    )
    const_val, const_grad = const_vg_fn(point)
    test_utils.assert_allclose(const_val, 3.5, rtol=1e-5, atol=1e-5)
    self.assertEqual(tuple(const_grad.shape), (5,))
    self.assertEqual(const_grad.dtype, backend.float_dtype)
    test_utils.assert_allclose(const_grad, np.zeros(5))

    hess = backend.hessian(fn, point)
    self.assertEqual(hess.dtype, backend.float_dtype)
    test_utils.assert_allclose(hess, expected_hess, rtol=1e-5, atol=1e-5)

    empty = backend.zeros((0,), dtype=backend.float_dtype)
    hess_empty = backend.hessian(backend.reduce_sum, empty)
    self.assertEqual(tuple(hess_empty.shape), (0, 0))
    self.assertEqual(hess_empty.dtype, backend.float_dtype)

    with self.assertRaisesRegex(ValueError, "1-D"):
      backend.hessian(
          backend.reduce_sum, backend.zeros((), dtype=backend.float_dtype)
      )
    with self.assertRaisesRegex(ValueError, "1-D"):
      backend.hessian(
          backend.reduce_sum, backend.zeros((2, 2), dtype=backend.float_dtype)
      )

    # Non-scalar and non-tensor outputs fail fast uniformly across backends,
    # and errors originating inside `fn` do not trigger a redundant TF retry.
    for bad_fn in (
        lambda z: z[:1],
        lambda z: z,
        lambda z: (z[0], z[1]),
    ):
      with self.assertRaisesRegex(ValueError, "scalar tensor"):
        backend.value_and_grad(bad_fn)(point)
      trace_calls = 0

      def counted_bad_fn(z, target_fn=bad_fn):
        nonlocal trace_calls
        trace_calls += 1
        return target_fn(z)

      with self.assertRaisesRegex(ValueError, "scalar tensor"):
        backend.hessian(counted_bad_fn, point)
      self.assertEqual(trace_calls, 1)

    with self.assertRaisesRegex(ValueError, "scalar tensor"):
      backend.hessian(lambda z: z, empty)

    fn_error_calls = 0

    def raising_fn(z):
      nonlocal fn_error_calls
      fn_error_calls += 1
      raise ValueError(f"bad input {z.shape}")

    with self.assertRaisesRegex(ValueError, "bad input"):
      backend.hessian(raising_fn, point)
    self.assertEqual(fn_error_calls, 1)

    # Verify ops whose VJP uses repeated output labels (e.g. `einsum('ii->i')`)
    # also differentiate cleanly through `backend.hessian` on both backends.
    diag_point = backend.to_tensor(
        np.array([0.3, -0.4, 0.5], dtype=np.float64), dtype=backend.float_dtype
    )

    def diag_einsum_fn(z):
      mat = backend.eye(3, dtype=z.dtype) + backend.einsum("i,j->ij", z, z)
      return backend.reduce_sum(backend.einsum("ii->i", mat) ** 2)

    # f(z) = sum_i (1 + z_i^2)^2 => d2f/dz_i^2 = 4 + 12 z_i^2 (off-diag 0).
    expected_diag_hess = np.diag(
        4.0 + 12.0 * np.array([0.3, -0.4, 0.5], dtype=np.float64) ** 2
    )
    test_utils.assert_allclose(
        backend.hessian(diag_einsum_fn, diag_point),
        expected_diag_hess,
        rtol=1e-5,
        atol=1e-5,
    )


class BackendFunctionWrappersTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._original_backend = config.get_backend()

  def tearDown(self):
    super().tearDown()
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", (UserWarning, FutureWarning))
      config.set_backend(self._original_backend)
    importlib.reload(backend)

  def _set_backend_for_test(self, backend_name: str):
    if config.get_backend().value != backend_name:
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        config.set_backend(backend_name)
      importlib.reload(backend)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_function_wrapper_simple_decorator(self, backend_name):
    self._set_backend_for_test(backend_name)

    # Explicitly setting static_argnums=() ensures that JAX does not default
    # to making the first argument static, which is correct for this plain
    # function.
    @backend.function(static_argnums=())
    def add_one(x):
      return x + 1

    result = add_one(backend.to_tensor(5))
    test_utils.assert_allclose(result, 6)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_function_wrapper_ignores_cross_backend_args(self, backend_name):
    self._set_backend_for_test(backend_name)

    # This tests that TF ignores JAX args (static_arg*) and JAX ignores TF args
    # (jit_compile). We must set static_argnums=() because this is a standalone
    # function.
    @backend.function(
        autograph=False,
        jit_compile=True,
        static_argnames="should_be_ignored_by_tf",
        static_argnums=(),
    )
    def add_one(
        x,
        should_be_ignored_by_tf=False,
    ):
      if should_be_ignored_by_tf:
        return x + 2
      return x + 1

    result = add_one(backend.to_tensor(5))
    test_utils.assert_allclose(result, 6)

  def test_jax_function_handles_static_args_on_methods(self):
    self._set_backend_for_test(_JAX)

    class MyProcessor:

      def __init__(self, increment):
        self._increment = increment

      @backend.function(static_argnames="as_static")
      def process(self, x, as_static: bool):
        if as_static:
          return x + self._increment
        else:
          return x - self._increment

    processor = MyProcessor(increment=10)
    result = processor.process(backend.to_tensor(5), as_static=True)
    test_utils.assert_allclose(result, 15)

  def test_jax_function_implicit_static_self(self):
    self._set_backend_for_test(_JAX)

    class SimpleAdder:

      def __init__(self, bias):
        self.bias = bias

      @backend.function
      def add_bias(self, x):
        return x + self.bias

    adder = SimpleAdder(bias=5.0)
    result = adder.add_bias(backend.to_tensor(10.0))
    test_utils.assert_allclose(result, 15.0)

    # Since self is static, changing an attribute is ignored by the compiled
    # function.
    adder.bias = 100.0
    result2 = adder.add_bias(backend.to_tensor(10.0))
    test_utils.assert_allclose(result2, 15.0)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_compile_temporary_function(self, backend_name):
    self._set_backend_for_test(backend_name)

    def add_one(x):
      return x + 1

    add_one_compiled = backend.compile_temporary_function(add_one)
    test_utils.assert_allclose(add_one_compiled(backend.to_tensor(5)), 6)

  def test_tf_compile_temporary_function_returns_func_unchanged(self):
    self._set_backend_for_test(_TF)

    def add_one(x):
      return x + 1

    self.assertIs(backend.compile_temporary_function(add_one), add_one)

  def test_jax_compile_temporary_function_compiles(self):
    self._set_backend_for_test(_JAX)
    n_python_calls = 0

    def add_one(x):
      nonlocal n_python_calls
      n_python_calls += 1
      return x + 1

    add_one_compiled = backend.compile_temporary_function(add_one)
    add_one_compiled(backend.to_tensor(5))
    add_one_compiled(backend.to_tensor(6))
    # A compiled function runs its Python body once, when it's compiled.
    self.assertEqual(n_python_calls, 1)


class RNGHandlerTest(BackendTest):

  # Helper to compare JAX keys, as they cannot be converted to NumPy directly.
  def _assert_key_equal(self, key1, key2):
    if key1 is None and key2 is None:
      return
    self.assertIsNotNone(key1)
    self.assertIsNotNone(key2)
    data1 = jax.random.key_data(key1)
    data2 = jax.random.key_data(key2)
    test_utils.assert_allequal(data1, data2)

  def _assert_key_not_equal(self, key1, key2):
    if key1 is None or key2 is None:
      self.assertNotEqual(key1, key2)
      return
    data1 = jax.random.key_data(key1)
    data2 = jax.random.key_data(key2)
    self.assertFalse(np.array_equal(data1, data2))

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_correct_class_is_exposed(self, backend_name):
    """Verifies that the correct concrete RNGHandler class is exposed."""
    self._set_backend_for_test(backend_name)
    # We need to access the private classes for this check.
    # pylint: disable=protected-access
    if backend_name == _JAX:
      self.assertIs(backend.RNGHandler, backend._JaxRNGHandler)
    else:
      self.assertIs(backend.RNGHandler, backend._TFRNGHandler)
    # pylint: enable=protected-access

  @parameterized.named_parameters(
      dict(
          testcase_name="tensorflow",
          backend_name=_TF,
          assert_fn_name="assertIsNone",
      ),
      dict(
          testcase_name="jax",
          backend_name=_JAX,
          assert_fn_name="assertIsNotNone",
      ),
  )
  def test_initialization_with_none_seed_is_noop(
      self, backend_name, assert_fn_name
  ):
    """Verifies behavior when initialized with None."""
    self._set_backend_for_test(backend_name)
    handler = backend.RNGHandler(None)
    assertion = getattr(self, assert_fn_name)

    self.assertIsNone(handler._seed_input)
    assertion(handler.get_next_seed())
    assertion(handler.get_kernel_seed())

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_initialization_with_integer_seed(self, backend_name):
    """Tests that the handler initializes its internal state correctly."""
    self._set_backend_for_test(backend_name)
    seed = 12345
    handler = backend.RNGHandler(seed)

    self.assertEqual(handler._seed_input, seed)
    self.assertEqual(handler._int_seed, seed)

    if backend_name == _JAX:
      # The kernel seed should be a reproducible integer derived from the key.
      key = jax.random.PRNGKey(seed)
      _, subkey = jax.random.split(key)
      expected_int_seed = int(jax.random.randint(subkey, (), 0, 2**31 - 1))
      self.assertEqual(handler.get_kernel_seed(), expected_int_seed)
    else:
      # TF Regression Safety: Must match (s, s) behavior.
      # The legacy handler explicitly converts int -> (int, int) before
      # sanitizing.
      expected_kernel_seed = backend.random.sanitize_seed((seed, seed))
      test_utils.assert_allequal(
          handler.get_kernel_seed(), expected_kernel_seed
      )

  def test_tf_initialization_with_sequence_seed(self):
    """Tests TF initialization with a stateless sequence seed."""
    self._set_backend_for_test(_TF)
    seed_seq = [42, 99]
    handler = backend.RNGHandler(seed_seq)

    self.assertEqual(handler._seed_input, seed_seq)
    self.assertIsNone(handler._int_seed)

    expected_kernel_seed = backend.random.sanitize_seed(seed_seq)
    test_utils.assert_allequal(handler.get_kernel_seed(), expected_kernel_seed)

  def test_tf_initialization_with_tensor_int_seed(self):
    """Tests TF initialization with a scalar EagerTensor containing an int."""
    self._set_backend_for_test(_TF)
    seed_val = 777
    seed_tensor = tf.constant(seed_val, dtype=tf.int32)
    handler = backend.RNGHandler(seed_tensor)

    self.assertEqual(handler._int_seed, seed_val)

    expected_kernel_seed = backend.random.sanitize_seed(seed_tensor)
    test_utils.assert_allequal(handler.get_kernel_seed(), expected_kernel_seed)

  def test_tf_initialization_with_tensor_stateless_seed(self):
    """Tests TF initialization with an EagerTensor stateless seed."""
    self._set_backend_for_test(_TF)
    seed_tensor = tf.constant([42, 99], dtype=tf.int32)
    handler = backend.RNGHandler(seed_tensor)

    # Cannot extract a single Python integer from a non-scalar tensor.
    self.assertIsNone(handler._int_seed)

    expected_kernel_seed = backend.random.sanitize_seed(seed_tensor)
    test_utils.assert_allequal(handler.get_kernel_seed(), expected_kernel_seed)

  def test_jax_initialization_with_scalar_array_seed(self):
    """JAX should accept scalar arrays."""
    self._set_backend_for_test(_JAX)
    seed_val = 555
    seed_array = jnp.array(seed_val, dtype=jnp.int32)
    handler = backend.RNGHandler(seed_array)

    self.assertEqual(handler._int_seed, seed_val)

  def test_jax_initialization_with_prng_key(self):
    """JAX should accept an existing PRNGKey."""
    self._set_backend_for_test(_JAX)
    seed_key = jax.random.PRNGKey(42)
    handler = backend.RNGHandler(seed_key)

    self._assert_key_equal(handler._key, seed_key)

  def test_jax_initialization_with_sequence_seed(self):
    """JAX should accept a sequence of two integers as a stateless seed."""
    self._set_backend_for_test(_JAX)
    seed_seq = [1, 1]
    handler = backend.RNGHandler(seed_seq)

    self.assertEqual(handler._seed_input, seed_seq)
    self.assertIsNone(handler._int_seed)
    self.assertIsInstance(handler._key, jax.Array)
    self.assertEqual(handler._key.shape, (2,))
    self.assertEqual(handler._key.dtype, jnp.uint32)

  def test_jax_initialization_with_non_scalar_array_raises(self):
    """JAX must not be initialized with a non-scalar array."""
    self._set_backend_for_test(_JAX)
    seed_array = jnp.array([42, 99, 123])
    with self.assertRaisesRegex(
        ValueError, "JAX backend requires a seed that is an integer"
    ):
      backend.RNGHandler(seed_array)

  def test_tf_initialization_with_invalid_sequence_length_raises(self):
    """Tests that TF initialization validates sequence length (Req 2)."""
    self._set_backend_for_test(_TF)
    with self.assertRaisesRegex(
        ValueError, r"Invalid seed: Must be either.*or a pair"
    ):
      backend.RNGHandler([1, 2, 3])

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_get_next_seed_backend_specific_behavior(self, backend_name):
    """Validates the distinct seed generation logic for each backend."""
    self._set_backend_for_test(backend_name)
    seed = 42
    handler = backend.RNGHandler(seed)

    initial_kernel_seed = handler.get_kernel_seed()

    seed1 = handler.get_next_seed()
    seed2 = handler.get_next_seed()

    if backend_name == _TF:
      self.assertIsInstance(seed1, backend.Tensor)
      self.assertIsInstance(seed2, backend.Tensor)
      self.assertFalse(np.array_equal(seed1.numpy(), seed2.numpy()))
      test_utils.assert_not_allequal(
          handler.get_kernel_seed(), initial_kernel_seed
      )
    elif backend_name == _JAX:
      self.assertIsInstance(seed1, jax.Array)
      self.assertIsInstance(seed2, jax.Array)
      self._assert_key_not_equal(seed1, seed2)
      self.assertNotEqual(handler.get_kernel_seed(), initial_kernel_seed)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_get_next_seed_is_reproducible(self, backend_name):
    """Ensures two handlers with the same seed produce the same sequence."""
    self._set_backend_for_test(backend_name)
    seed = 99
    handler1 = backend.RNGHandler(seed)
    handler2 = backend.RNGHandler(seed)

    seq1 = [handler1.get_next_seed() for _ in range(3)]
    seq2 = [handler2.get_next_seed() for _ in range(3)]

    for s1, s2 in zip(seq1, seq2):
      if backend_name == _JAX:
        self._assert_key_equal(s1, s2)
      else:
        test_utils.assert_allequal(s1, s2)

  @parameterized.named_parameters(
      dict(
          testcase_name="tensorflow",
          backend_name=_TF,
          assert_fn_name="assertIsNone",
      ),
      dict(
          testcase_name="jax",
          backend_name=_JAX,
          assert_fn_name="assertIsNotNone",
      ),
  )
  def test_advance_handler_with_none_seed(self, backend_name, assert_fn_name):
    """Tests advancing a handler initialized with None."""
    self._set_backend_for_test(backend_name)
    handler = backend.RNGHandler(None)
    new_handler = handler.advance_handler()
    assertion = getattr(self, assert_fn_name)

    self.assertIsNot(handler, new_handler)
    assertion(new_handler._seed_input)
    assertion(handler.get_next_seed())
    assertion(new_handler.get_kernel_seed())

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_advance_handler_provides_independent_handlers(self, backend_name):
    """Ensures advance_handler generates new handlers with different states."""
    self._set_backend_for_test(backend_name)
    seed = 101
    handler = backend.RNGHandler(seed)

    initial_kernel_seed = handler.get_kernel_seed()

    new_handler1 = handler.advance_handler()

    if backend_name == _JAX:
      self.assertNotEqual(handler.get_kernel_seed(), initial_kernel_seed)
    else:
      test_utils.assert_not_allequal(
          handler.get_kernel_seed(), initial_kernel_seed
      )

    if backend_name == _JAX:
      new_handler2 = handler.advance_handler()
    else:
      new_handler2 = new_handler1.advance_handler()

    self.assertIsNot(handler, new_handler1)
    self.assertIsNot(new_handler1, new_handler2)

    kernel_seed1 = new_handler1.get_kernel_seed()
    kernel_seed2 = new_handler2.get_kernel_seed()

    if backend_name == _JAX:
      self.assertNotEqual(kernel_seed1, initial_kernel_seed)
      self.assertNotEqual(kernel_seed1, kernel_seed2)
    else:
      self.assertFalse(np.array_equal(kernel_seed1, initial_kernel_seed))
      self.assertFalse(np.array_equal(kernel_seed1, kernel_seed2))

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_advance_handler_is_reproducible(self, backend_name):
    """Tests that the sequence of advanced handlers is deterministic."""
    self._set_backend_for_test(backend_name)
    seed = 202
    handler1_start = backend.RNGHandler(seed)
    handler2_start = backend.RNGHandler(seed)

    # Simulate an MCMC loop by iteratively advancing the handlers.
    seq1 = []
    h1 = handler1_start
    for _ in range(3):
      if backend_name == _TF:
        h1 = h1.advance_handler()
        seq1.append(h1.get_kernel_seed())
      else:
        new_h1 = h1.advance_handler()
        seq1.append(new_h1.get_kernel_seed())

    seq2 = []
    h2 = handler2_start
    for _ in range(3):
      if backend_name == _TF:
        h2 = h2.advance_handler()
        seq2.append(h2.get_kernel_seed())
      else:
        new_h2 = h2.advance_handler()
        seq2.append(new_h2.get_kernel_seed())

    for s1, s2 in zip(seq1, seq2):
      if backend_name == _JAX:
        self.assertEqual(s1, s2)
      else:
        test_utils.assert_allequal(s1, s2)

    if backend_name == _JAX:
      self.assertNotEqual(seq1[0], seq1[1])
      self.assertNotEqual(seq1[1], seq1[2])
    else:
      self.assertFalse(np.array_equal(seq1[0], seq1[1]))
      self.assertFalse(np.array_equal(seq1[1], seq1[2]))

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_random_split_seed_is_deterministic(self, backend_name):
    self._set_backend_for_test(backend_name)
    seed = backend.RNGHandler(42).get_next_seed()

    seeds1 = backend.random.split_seed(seed, n=3)
    seeds2 = backend.random.split_seed(seed, n=3)

    self.assertLen(seeds1, 3)
    for s1, s2 in zip(seeds1, seeds2):
      test_utils.assert_allequal(
          backend.get_seed_data(s1), backend.get_seed_data(s2)
      )

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_random_split_seed_returns_distinct_seeds(self, backend_name):
    self._set_backend_for_test(backend_name)
    seed = backend.RNGHandler(42).get_next_seed()

    seeds = backend.random.split_seed(seed, n=3)

    seed_data = [backend.get_seed_data(s) for s in seeds]
    seed_data.append(backend.get_seed_data(seed))
    unique_seeds = {tuple(np.asarray(s).ravel()) for s in seed_data}
    self.assertLen(unique_seeds, 4)

  def test_tf_random_split_seed_accepts_int_seed(self):
    self._set_backend_for_test(_TF)

    seeds = backend.random.split_seed(42, n=2)

    self.assertLen(seeds, 2)
    for s in seeds:
      self.assertEqual(np.asarray(s).shape, (2,))
    self.assertFalse(np.array_equal(seeds[0], seeds[1]))


class JitCompatibilityTest(BackendTest):
  """Ensures core backend functions operate correctly under JIT compilation."""

  def _compile_and_run(self, func, *args, **kwargs):
    """Wraps the function in a JIT block and runs it."""
    jitted_func = backend.function(static_argnums=())(func)
    # First run triggers compilation
    res1 = jitted_func(*args, **kwargs)
    # Second run uses cached compilation
    res2 = jitted_func(*args, **kwargs)
    return res1, res2

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_jit_basic_ops(self, backend_name):
    """Tests common arithmetic and array ops under JIT."""
    self._set_backend_for_test(backend_name)

    def ops_func(a, b):
      x = backend.concatenate([a, b], axis=0)
      y = backend.expand_dims(x, axis=-1)
      z = backend.reduce_sum(y)
      w = backend.log(backend.exp(z))
      return w

    a = backend.to_tensor([1.0, 2.0])
    b = backend.to_tensor([3.0, 4.0])
    res1, res2 = self._compile_and_run(ops_func, a, b)
    test_utils.assert_allclose(res1, res2)
    # Ensure actual computation matches expected output
    test_utils.assert_allclose(res1, 10.0)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_jit_gather_and_where(self, backend_name):
    """Tests gather and where under JIT (consistent implementation)."""
    self._set_backend_for_test(backend_name)

    def indexing_func(params, indices, mask):
      g = backend.gather(params, indices)
      return backend.where((mask) & (g > 2.0), g, 0.0)

    params = backend.to_tensor([1.0, 2.0, 3.0, 4.0])
    indices = backend.to_tensor([0, 1, 2, 3])
    mask = backend.to_tensor([True, False, True, True])

    res1, res2 = self._compile_and_run(indexing_func, params, indices, mask)
    test_utils.assert_allclose(res1, res2)

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_jit_boolean_mask_dynamic_shape(self, backend_name):
    """Tests boolean_mask under JIT, expecting failure only on JAX."""
    self._set_backend_for_test(backend_name)

    def mask_func(x, mask):
      # Dynamic output shape. Allowed in TF graphs, not in JAX compiled frames.
      return backend.boolean_mask(x, mask)

    x = backend.to_tensor([1.0, 2.0, 3.0, 4.0])
    mask = backend.to_tensor([True, False, True, True])

    if backend_name == _JAX:
      with self.assertRaises(
          (TypeError, jax.errors.NonConcreteBooleanIndexError)
      ):
        self._compile_and_run(mask_func, x, mask)
    else:
      res1, res2 = self._compile_and_run(mask_func, x, mask)
      test_utils.assert_allclose(res1, res2)
      test_utils.assert_allclose(
          res1, np.array([1.0, 3.0, 4.0], dtype=backend.np_float_dtype)
      )

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_jit_aggregate_ops(self, backend_name):
    """Tests reduction/aggregation ops under JIT."""
    self._set_backend_for_test(backend_name)

    def agg_func(x):
      return backend.stack([
          backend.reduce_min(x),
          backend.reduce_max(x),
          backend.reduce_mean(x),
          backend.reduce_std(x),
      ])

    x = backend.to_tensor([1.0, 2.0, 3.0])
    res1, res2 = self._compile_and_run(agg_func, x)
    test_utils.assert_allclose(res1, res2)


class XlaWindowedAdaptiveNutsTest(BackendTest):
  """Tests for the backend.xla_windowed_adaptive_nuts wrapper."""

  def _get_test_model(self, dims=2):
    """Defines a simple multivariate Gaussian model using the active backend."""
    tfd = backend.tfd
    loc = backend.zeros(dims, dtype=backend.float_dtype)
    scale_diag = backend.ones(dims, dtype=backend.float_dtype)
    return tfd.JointDistributionNamed(
        {"x": tfd.MultivariateNormalDiag(loc=loc, scale_diag=scale_diag)}
    )

  def _run_sampling(
      self,
      backend_name,
      model,
      seed_int,
      n_chains,
      n_draws,
      num_adaptation_steps,
      **kwargs,
  ):
    """Helper to execute the sampler reproducibly from an integer seed."""
    handler = backend.RNGHandler(seed_int)
    kernel_seed = handler.get_kernel_seed()

    if backend_name == _JAX:
      self.assertIsInstance(kernel_seed, int)
    else:
      self.assertIsInstance(kernel_seed, backend.Tensor)
      self.assertLen(kernel_seed.shape, 1)

    if backend_name == _JAX:
      if "dual_averaging_kwargs" in kwargs:
        kwargs["dual_averaging_kwargs"] = immutabledict.immutabledict(
            kwargs["dual_averaging_kwargs"]
        )

    draws, trace = backend.xla_windowed_adaptive_nuts(
        joint_dist=model,
        n_chains=n_chains,
        n_draws=n_draws,
        num_adaptation_steps=num_adaptation_steps,
        seed=kernel_seed,
        **kwargs,
    )
    return draws, trace

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_execution_and_shapes(self, backend_name):
    """Verifies execution, static arg handling (immutabledict), and output shapes."""
    self._set_backend_for_test(backend_name)

    dims = 3
    model = self._get_test_model(dims=dims)
    n_chains = 4
    n_draws = 8
    num_adaptation_steps = 5

    draws, trace = self._run_sampling(
        backend_name=backend_name,
        model=model,
        seed_int=42,
        n_chains=n_chains,
        n_draws=n_draws,
        num_adaptation_steps=num_adaptation_steps,
        max_tree_depth=5,  # Test another static arg
        dual_averaging_kwargs={"target_accept_prob": 0.8},
    )

    self.assertIn("x", draws)
    x_draws = draws["x"]
    self.assertEqual(tuple(x_draws.shape), (n_draws, n_chains, dims))
    self.assertIsInstance(x_draws, backend.Tensor)

    self.assertIsInstance(trace, dict)
    self.assertIn("step_size", trace)

    expected_trace_shape = (n_draws,)
    self.assertEqual(tuple(trace["step_size"].shape), expected_trace_shape)
    final_step_size = trace["step_size"][-1]
    self.assertEqual(tuple(final_step_size.shape), ())

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_reproducibility(self, backend_name):
    """Ensures the sampling is reproducible given the same initial seed."""
    self._set_backend_for_test(backend_name)

    model = self._get_test_model(dims=2)
    common_args = dict(
        backend_name=backend_name,
        model=model,
        n_chains=2,
        n_draws=5,
        num_adaptation_steps=3,
        seed_int=123,
    )

    # Running twice with the same seed must yield identical results.
    draws1, trace1 = self._run_sampling(**common_args)
    draws2, trace2 = self._run_sampling(**common_args)

    test_utils.assert_allclose(draws1["x"], draws2["x"])
    test_utils.assert_allclose(trace1["step_size"], trace2["step_size"])

    if "is_accepted" in trace1 and "is_accepted" in trace2:
      test_utils.assert_allequal(trace1["is_accepted"], trace2["is_accepted"])

  @parameterized.named_parameters(("tensorflow", _TF), ("jax", _JAX))
  def test_different_seeds_produce_different_results(self, backend_name):
    """Ensures different seeds yield different results."""
    self._set_backend_for_test(backend_name)

    model = self._get_test_model(dims=2)
    common_args = dict(
        backend_name=backend_name,
        model=model,
        n_chains=2,
        n_draws=5,
        num_adaptation_steps=3,
    )

    draws1, _ = self._run_sampling(seed_int=101, **common_args)
    draws2, _ = self._run_sampling(seed_int=202, **common_args)

    draws1_np = np.array(draws1["x"])
    draws2_np = np.array(draws2["x"])
    self.assertFalse(
        np.allclose(draws1_np, draws2_np),
        msg=(
            "Draws from different seeds were identical. This may indicate an"
            " issue with JAX JIT compilation caching the seed incorrectly."
        ),
    )

  def _run_sampling_with_and_without_step_callback(self, backend_name):
    """Samples twice from one seed and returns both outputs and the steps."""
    model = self._get_test_model(dims=2)
    common_args = dict(
        backend_name=backend_name,
        model=model,
        n_chains=2,
        n_draws=5,
        num_adaptation_steps=3,
        seed_int=123,
    )
    plain = self._run_sampling(**common_args)
    n_divergent_per_step = []
    reported = self._run_sampling(
        step_callback=n_divergent_per_step.append, **common_args
    )
    return plain, reported, n_divergent_per_step

  def _assert_same_sampler_output(self, expected, actual):
    draws, trace = expected
    draws_actual, trace_actual = actual
    test_utils.assert_allequal(draws["x"], draws_actual["x"])
    self.assertEqual(trace.keys(), trace_actual.keys())
    for key in trace:
      test_utils.assert_allequal(trace[key], trace_actual[key])

  def test_step_callback_does_not_change_results_jax(self):
    """The step-reporting sampler must draw exactly what the plain one draws."""
    self._set_backend_for_test(_JAX)

    plain, reported, n_divergent_per_step = (
        self._run_sampling_with_and_without_step_callback(_JAX)
    )

    self._assert_same_sampler_output(plain, reported)
    # Every adaptation step and every draw is reported, exactly once.
    self.assertLen(n_divergent_per_step, 3 + 5)
    for n_divergent in n_divergent_per_step:
      self.assertIsInstance(n_divergent, int)
      self.assertBetween(n_divergent, 0, 2)

  def test_step_callback_is_ignored_tensorflow(self):
    """XLA-compiled TensorFlow functions cannot call back into Python."""
    self._set_backend_for_test(_TF)

    plain, reported, n_divergent_per_step = (
        self._run_sampling_with_and_without_step_callback(_TF)
    )

    self._assert_same_sampler_output(plain, reported)
    self.assertEmpty(n_divergent_per_step)

  def test_step_callback_reports_divergent_transitions_jax(self):
    """Reported divergences must add up to the `diverging` trace."""
    self._set_backend_for_test(_JAX)

    model = self._get_test_model(dims=2)
    n_divergent_per_step = []
    num_adaptation_steps = 2
    # A huge step size makes the leapfrog integrator diverge on every step.
    _, trace = self._run_sampling(
        backend_name=_JAX,
        model=model,
        n_chains=2,
        n_draws=6,
        num_adaptation_steps=num_adaptation_steps,
        seed_int=5,
        init_step_size=1e6,
        step_callback=n_divergent_per_step.append,
    )

    n_divergent_in_trace = int(np.count_nonzero(np.asarray(trace["diverging"])))
    self.assertGreater(n_divergent_in_trace, 0)
    self.assertEqual(
        sum(n_divergent_per_step[num_adaptation_steps:]), n_divergent_in_trace
    )

  def test_step_callback_preserves_final_kernel_results_jax(self):
    self._set_backend_for_test(_JAX)

    model = self._get_test_model(dims=2)
    common_args = dict(
        joint_dist=model,
        n_chains=2,
        n_draws=5,
        num_adaptation_steps=3,
        return_final_kernel_results=True,
    )
    steps = []

    plain = backend.xla_windowed_adaptive_nuts(
        seed=backend.RNGHandler(123).get_kernel_seed(), **common_args
    )
    reported = backend.xla_windowed_adaptive_nuts(
        seed=backend.RNGHandler(123).get_kernel_seed(),
        step_callback=steps.append,
        **common_args,
    )

    self.assertLen(steps, 3 + 5)
    self.assertEqual(tuple(reported.all_states["x"].shape), (5, 2, 2))
    self.assertEqual(tuple(reported.trace["step_size"].shape), (5,))
    test_utils.assert_allequal(plain.all_states["x"], reported.all_states["x"])
    plain_leaves = jax.tree_util.tree_leaves(plain.final_kernel_results)
    reported_leaves = jax.tree_util.tree_leaves(reported.final_kernel_results)
    self.assertLen(reported_leaves, len(plain_leaves))
    for plain_leaf, reported_leaf in zip(plain_leaves, reported_leaves):
      # The kernel results carry the sampler's PRNG key, which NumPy cannot
      # compare unless unwrapped.
      if jnp.issubdtype(
          getattr(plain_leaf, "dtype", None), jax.dtypes.prng_key
      ):
        plain_leaf = jax.random.key_data(plain_leaf)
        reported_leaf = jax.random.key_data(reported_leaf)
      test_utils.assert_allequal(plain_leaf, reported_leaf)

  def test_step_callback_keeps_tuning_draws_when_not_discarded_jax(self):
    self._set_backend_for_test(_JAX)

    model = self._get_test_model(dims=2)
    common_args = dict(
        backend_name=_JAX,
        model=model,
        n_chains=2,
        n_draws=5,
        num_adaptation_steps=3,
        seed_int=123,
        discard_tuning=False,
    )
    steps = []

    plain = self._run_sampling(**common_args)
    reported = self._run_sampling(step_callback=steps.append, **common_args)

    self.assertLen(steps, 3 + 5)
    self.assertEqual(tuple(reported[0]["x"].shape), (3 + 5, 2, 2))
    self._assert_same_sampler_output(plain, reported)

  def test_step_callback_rejects_custom_trace_fn_jax(self):
    self._set_backend_for_test(_JAX)

    model = self._get_test_model(dims=2)
    with self.assertRaisesRegex(ValueError, "custom `trace_fn`"):
      self._run_sampling(
          backend_name=_JAX,
          model=model,
          n_chains=2,
          n_draws=5,
          num_adaptation_steps=3,
          seed_int=123,
          trace_fn=lambda *args: (),
          step_callback=lambda n_divergent: None,
      )

  def test_step_callback_without_num_adaptation_steps_uses_default_jax(self):
    self._set_backend_for_test(_JAX)

    model = self._get_test_model(dims=1)
    steps = []
    draws, trace = backend.xla_windowed_adaptive_nuts(
        joint_dist=model,
        n_chains=1,
        n_draws=2,
        seed=backend.RNGHandler(11).get_kernel_seed(),
        step_callback=steps.append,
    )

    # Default `num_adaptation_steps` in TFP is 500.
    self.assertLen(steps, 500 + 2)
    self.assertEqual(tuple(draws["x"].shape), (2, 1, 1))
    self.assertEqual(tuple(trace["step_size"].shape), (2,))

  def test_step_callbacks_of_consecutive_runs_are_isolated_jax(self):
    self._set_backend_for_test(_JAX)

    model = self._get_test_model(dims=2)
    common_args = dict(
        backend_name=_JAX,
        model=model,
        n_chains=2,
        n_draws=4,
        num_adaptation_steps=2,
    )
    first_steps = []
    second_steps = []

    self._run_sampling(
        seed_int=1, step_callback=first_steps.append, **common_args
    )
    self._run_sampling(
        seed_int=2, step_callback=second_steps.append, **common_args
    )

    self.assertLen(first_steps, 6)
    self.assertLen(second_steps, 6)

  def test_step_callback_exception_does_not_abort_sampling_jax(self):
    self._set_backend_for_test(_JAX)

    def failing_step_callback(n_divergent: int) -> None:
      del n_divergent
      raise ValueError("progress sink unavailable")

    model = self._get_test_model(dims=2)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      draws, _ = self._run_sampling(
          backend_name=_JAX,
          model=model,
          n_chains=2,
          n_draws=4,
          num_adaptation_steps=2,
          seed_int=7,
          step_callback=failing_step_callback,
      )

    self.assertEqual(tuple(draws["x"].shape), (4, 2, 2))
    # The callback failed on all 6 steps, but the failure is reported once.
    runtime_warnings = [w for w in caught if w.category is RuntimeWarning]
    self.assertLen(runtime_warnings, 1)
    self.assertIn("progress sink unavailable", str(runtime_warnings[0].message))

  def test_step_callback_runs_on_single_persistent_python_thread_jax(self):
    self._set_backend_for_test(_JAX)

    test_ctx = contextvars.ContextVar("step_callback_ctx", default="unset")
    seen_threads = []
    seen_ctx_values = []

    def record_thread(n_divergent: int) -> None:
      del n_divergent
      seen_threads.append(threading.current_thread())
      seen_ctx_values.append(test_ctx.get())

    model = self._get_test_model(dims=2)
    token = test_ctx.set("caller-context")
    try:
      self._run_sampling(
          backend_name=_JAX,
          model=model,
          n_chains=2,
          n_draws=10,
          num_adaptation_steps=5,
          seed_int=13,
          step_callback=record_thread,
      )
    finally:
      test_ctx.reset(token)

    self.assertLen(seen_threads, 15)
    self.assertEqual(seen_ctx_values, ["caller-context"] * 15)
    unique_threads = set(seen_threads)
    self.assertLen(unique_threads, 1)
    worker_thread = next(iter(unique_threads))
    # Must be a real Python Thread (not a per-step _DummyThread) that exits
    # cleanly once sampling finishes so notebook kernels reclaim its resources.
    self.assertIs(type(worker_thread), threading.Thread)
    self.assertFalse(worker_thread.is_alive())


class FlatWindowedAdaptiveNutsTest(parameterized.TestCase):
  """Tests NUTS on one flat state, the default (`MERIDIAN_FLAT_NUTS`)."""

  def setUp(self):
    super().setUp()
    self._original_backend = config.get_backend()
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", FutureWarning)
      config.set_backend(_JAX)
    importlib.reload(backend)
    env = dict(os.environ)
    env.pop("MERIDIAN_FLAT_NUTS", None)
    self.enter_context(mock.patch.dict(os.environ, env, clear=True))

  def tearDown(self):
    super().tearDown()
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", (UserWarning, FutureWarning))
      config.set_backend(self._original_backend)
    importlib.reload(backend)

  def _get_pinned_model(self):
    """A model with constrained, multi-dimensional and simplex latents."""
    tfd = backend.tfd

    def model():
      scale = yield tfd.HalfNormal(
          backend.to_tensor(1.0, dtype=backend.float_dtype), name="scale"
      )
      loc = yield tfd.Normal(
          backend.zeros([2, 3], dtype=backend.float_dtype), 1.0, name="loc"
      )
      weights = yield tfd.Dirichlet(
          backend.ones([3], dtype=backend.float_dtype), name="weights"
      )
      yield tfd.Normal(
          backend.reduce_sum(loc * weights, axis=-1), scale, name="obs"
      )

    joint_dist = tfd.JointDistributionCoroutineAutoBatched(model)
    return joint_dist.experimental_pin(
        obs=backend.to_tensor([0.5, -1.0], dtype=backend.float_dtype)
    )

  def test_flat_target_and_init_match_windowed_sampling(self):
    windowed_sampling = importlib.import_module(
        "tensorflow_probability.substrates.jax.experimental.mcmc."
        "windowed_sampling"
    )
    pinned = self._get_pinned_model()
    seed = jax.random.PRNGKey(7)
    setup_seed, _ = windowed_sampling.samplers.split_seed(seed, n=2)
    target, init, *_ = windowed_sampling._setup_mcmc(  # pylint: disable=protected-access
        pinned, n_chains=[4], seed=setup_seed
    )

    flat_nuts_setup = getattr(backend, "_flat_nuts_setup")
    setup = flat_nuts_setup(pinned, 4, current_state=None, seed=seed)
    flat_dist, flat_init, bijector = (
        setup.target,
        setup.initial_state,
        setup.bijector,
    )

    # scale: 1, loc: 6, weights: 2 (a 3-simplex is 2-dimensional).
    self.assertEqual(tuple(flat_init.shape), (4, 9))
    test_utils.assert_allclose(flat_init, jnp.concatenate(init, axis=-1))
    points = jax.random.normal(jax.random.PRNGKey(1), [5, 4, 9])
    points = points.astype(flat_init.dtype)
    split_points = jnp.split(points, [1, 7], axis=-1)
    test_utils.assert_allclose(
        flat_dist.unnormalized_log_prob([points]),
        target(*split_points),
        rtol=1e-6,
    )
    latents = bijector.forward(points)
    self.assertEqual(tuple(latents.loc.shape), (5, 4, 2, 3))
    test_utils.assert_allclose(
        backend.reduce_sum(latents.weights, axis=-1), jnp.ones([5, 4])
    )
    test_utils.assert_allclose(
        bijector.inverse(latents), points, rtol=1e-6, atol=1e-6
    )

  def _set_flat_nuts_env(self, value):
    if value is not None:
      self.enter_context(
          mock.patch.dict(os.environ, {"MERIDIAN_FLAT_NUTS": value})
      )

  def _patch_samplers(self, reporting: bool):
    suffix = "_reporting_steps" if reporting else ""
    flat = self.enter_context(
        mock.patch.object(
            backend,
            f"_jax_xla_flat_windowed_adaptive_nuts{suffix}",
            autospec=True,
        )
    )
    per_part = self.enter_context(
        mock.patch.object(
            backend, f"_jax_xla_windowed_adaptive_nuts{suffix}", autospec=True
        )
    )
    return flat, per_part

  # TODO: Remove with the `MERIDIAN_FLAT_NUTS` opt-out.
  @parameterized.named_parameters(
      ("default", None),
      ("empty", ""),
      ("true", "true"),
      ("one", "1"),
      ("yes_upper", " YES "),
  )
  def test_uses_flat_sampler_by_default_or_when_enabled(self, value):
    self._set_flat_nuts_env(value)
    flat, per_part = self._patch_samplers(reporting=False)
    backend.xla_windowed_adaptive_nuts(n_draws=1)
    flat.assert_called_once_with(n_draws=1)
    per_part.assert_not_called()

  # TODO: Remove with the `MERIDIAN_FLAT_NUTS` opt-out.
  @parameterized.named_parameters(
      ("false", "false"),
      ("false_upper", " FALSE "),
      ("zero", "0"),
      ("no", "no"),
  )
  def test_uses_per_part_sampler_when_disabled(self, value):
    self._set_flat_nuts_env(value)
    flat, per_part = self._patch_samplers(reporting=False)
    backend.xla_windowed_adaptive_nuts(n_draws=1)
    per_part.assert_called_once_with(n_draws=1)
    flat.assert_not_called()

  # TODO: Remove with the `MERIDIAN_FLAT_NUTS` opt-out.
  @parameterized.named_parameters(("typo", "flase"), ("off", "off"))
  def test_rejects_unrecognized_environment_variable(self, value):
    self._set_flat_nuts_env(value)
    flat, per_part = self._patch_samplers(reporting=False)
    with self.assertRaisesRegex(ValueError, "Invalid MERIDIAN_FLAT_NUTS"):
      backend.xla_windowed_adaptive_nuts(n_draws=1)
    flat.assert_not_called()
    per_part.assert_not_called()

  def test_flat_sampler_rejects_custom_trace_fn(self):
    flat, _ = self._patch_samplers(reporting=False)
    with self.assertRaisesRegex(ValueError, "custom `trace_fn`"):
      backend.xla_windowed_adaptive_nuts(
          n_draws=1, trace_fn=lambda *args: args[0]
      )
    flat.assert_not_called()

  # TODO: Remove with the `MERIDIAN_FLAT_NUTS` opt-out.
  def test_per_part_sampler_accepts_custom_trace_fn(self):
    self._set_flat_nuts_env("false")
    _, per_part = self._patch_samplers(reporting=False)
    trace_fn = lambda *args: args[0]
    backend.xla_windowed_adaptive_nuts(n_draws=1, trace_fn=trace_fn)
    per_part.assert_called_once_with(n_draws=1, trace_fn=trace_fn)

  def test_step_callback_uses_flat_reporting_sampler_by_default(self):
    flat, per_part = self._patch_samplers(reporting=True)
    backend.xla_windowed_adaptive_nuts(
        step_callback=lambda n_divergent: None, n_draws=1
    )
    flat.assert_called_once_with(mock.ANY, n_draws=1)
    per_part.assert_not_called()

  def test_step_callback_dispatcher_cleans_up_on_sampler_error(self):
    flat, _ = self._patch_samplers(reporting=True)
    captured: list[tuple[int, object]] = []

    def fail_sampler(handle, **kwargs):
      del kwargs
      callbacks = getattr(backend, "_nuts_step_callbacks")
      dispatcher = callbacks[handle]
      captured.append((handle, dispatcher))
      getattr(backend, "_report_nuts_step")(handle, True, 1)
      raise RuntimeError("sampler failed")

    flat.side_effect = fail_sampler
    with self.assertRaisesRegex(RuntimeError, "sampler failed"):
      backend.xla_windowed_adaptive_nuts(
          step_callback=lambda n_divergent: None, n_draws=1
      )

    self.assertLen(captured, 1)
    handle, dispatcher = captured[0]
    self.assertNotIn(handle, getattr(backend, "_nuts_step_callbacks"))
    self.assertFalse(getattr(dispatcher, "_thread").is_alive())

  # TODO: Remove with the `MERIDIAN_FLAT_NUTS` opt-out.
  def test_step_callback_uses_per_part_reporting_sampler_when_disabled(self):
    self._set_flat_nuts_env("false")
    flat, per_part = self._patch_samplers(reporting=True)
    backend.xla_windowed_adaptive_nuts(
        step_callback=lambda n_divergent: None, n_draws=1
    )
    per_part.assert_called_once_with(mock.ANY, n_draws=1)
    flat.assert_not_called()

  # TODO: Remove with the per-part sampler.
  def test_output_matches_per_part_sampler_structure(self):
    pinned = self._get_pinned_model()
    args = dict(
        joint_dist=pinned,
        n_chains=3,
        n_draws=6,
        num_adaptation_steps=4,
        max_tree_depth=4,
        seed=11,
    )
    flat_states, flat_trace = backend.xla_windowed_adaptive_nuts(**args)
    with mock.patch.dict(
        os.environ, {"MERIDIAN_FLAT_NUTS": "false"}
    ):
      states, trace = backend.xla_windowed_adaptive_nuts(**args)

    self.assertEqual(flat_states._fields, states._fields)
    for name in states._fields:
      self.assertEqual(
          getattr(flat_states, name).shape, getattr(states, name).shape
      )
    self.assertEqual(set(flat_trace), set(trace))
    for name in ("step_size", "target_log_prob", "n_steps", "diverging"):
      self.assertEqual(flat_trace[name].shape, trace[name].shape)
    self.assertTrue(np.all(np.asarray(flat_states.scale) > 0))

  def test_samples_known_posterior(self):
    # x ~ Normal(0, 1) (5-dim), y ~ Normal(x, 0.5): the posterior of x is
    # Normal(0.8 * y, 1 / sqrt(5)).
    tfd = backend.tfd
    y = backend.to_tensor(
        [-1.0, -0.5, 0.0, 0.5, 1.0], dtype=backend.float_dtype
    )
    joint_dist = tfd.JointDistributionNamed({
        "x": tfd.Normal(backend.zeros([5], dtype=backend.float_dtype), 1.0),
        "y": lambda x: tfd.Normal(x, 0.5),
    })
    states, _ = backend.xla_windowed_adaptive_nuts(
        joint_dist=joint_dist,
        n_chains=4,
        n_draws=1000,
        num_adaptation_steps=300,
        seed=3,
        y=y,
    )

    x = np.asarray(states["x"]).reshape(-1, 5)
    test_utils.assert_allclose(x.mean(axis=0), 0.8 * np.asarray(y), atol=0.05)
    test_utils.assert_allclose(x.std(axis=0), 1 / np.sqrt(5), rtol=0.1)

  def _make_empty_latent_pinned_model(self, layout: str):
    """Builds a pinned joint distribution with zero-size unconstrained parts."""
    tfd = backend.tfd
    dtype = backend.float_dtype
    zero = backend.to_tensor(0.0, dtype=dtype)
    one = backend.to_tensor(1.0, dtype=dtype)
    two = backend.to_tensor(2.0, dtype=dtype)

    def fixed_part(name: str, val=two):
      # A scalar `Deterministic` prior has unconstrained shape (0,), so its
      # slice from the flat vector feeds TFP's pad helper directly without an
      # intervening reshape.
      return tfd.Deterministic(val, name=name)

    def model():
      if layout == "empty_first":
        fixed = yield fixed_part("fixed")
        scale = yield tfd.HalfNormal(one, name="scale")
        loc = yield tfd.Normal(backend.zeros([2], dtype=dtype), 1.0, name="loc")
      elif layout == "empty_middle":
        scale = yield tfd.HalfNormal(one, name="scale")
        fixed = yield fixed_part("fixed")
        loc = yield tfd.Normal(backend.zeros([2], dtype=dtype), 1.0, name="loc")
      elif layout == "empty_last":
        scale = yield tfd.HalfNormal(one, name="scale")
        loc = yield tfd.Normal(backend.zeros([2], dtype=dtype), 1.0, name="loc")
        fixed = yield fixed_part("fixed")
      elif layout == "several_empties":
        scale = yield tfd.HalfNormal(one, name="scale")
        _ = yield tfd.Sample(
            tfd.Normal(zero, 1.0), sample_shape=0, name="empty_vec"
        )
        fixed_a = yield fixed_part("fixed_a", two)
        fixed_b = yield tfd.BatchBroadcast(
            tfd.Deterministic(one), 1, name="fixed_b"
        )
        loc = yield tfd.Normal(backend.zeros([2], dtype=dtype), 1.0, name="loc")
        fixed_end = yield fixed_part("fixed_end", one)
        fixed = fixed_a + backend.reduce_sum(fixed_b, axis=-1) - fixed_end
      elif layout == "single_non_empty_with_empties":
        fixed_a = yield fixed_part("fixed_a", two)
        scale = yield tfd.HalfNormal(one, name="scale")
        fixed_b = yield tfd.BatchBroadcast(
            tfd.Deterministic(one), 1, name="fixed_b"
        )
        fixed = fixed_a + backend.reduce_sum(fixed_b, axis=-1)
        loc = backend.ones([2], dtype=dtype)
      elif layout == "all_empty":
        fixed = yield fixed_part("fixed_a", two)
        fixed_b = yield tfd.BatchBroadcast(
            tfd.Deterministic(one), 1, name="fixed_b"
        )
        scale = backend.reduce_sum(fixed_b, axis=-1)[..., None]
        loc = backend.ones([2], dtype=dtype)
      else:
        raise ValueError(f"Unknown layout: {layout}")
      yield tfd.Normal(loc * fixed[..., None], scale, name="obs")

    joint_dist = tfd.JointDistributionCoroutineAutoBatched(model)
    return joint_dist.experimental_pin(
        obs=backend.to_tensor([0.5, -1.0], dtype=dtype)
    )

  @staticmethod
  def _iter_jaxpr_eqns(jaxpr_or_closed):
    jaxpr = getattr(jaxpr_or_closed, "jaxpr", jaxpr_or_closed)
    for eqn in jaxpr.eqns:
      yield eqn
      for param in eqn.params.values():
        items = param if isinstance(param, (list, tuple)) else (param,)
        for item in items:
          if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
            yield from FlatWindowedAdaptiveNutsTest._iter_jaxpr_eqns(item)

  @parameterized.named_parameters(
      ("empty_first", "empty_first", (0, 1, 2)),
      ("empty_middle", "empty_middle", (1, 0, 2)),
      ("empty_last", "empty_last", (1, 2, 0)),
      ("several_empties", "several_empties", (1, 0, 0, 0, 2, 0)),
      (
          "single_non_empty_with_empties",
          "single_non_empty_with_empties",
          (0, 1, 0),
      ),
      ("all_empty", "all_empty", (0, 0)),
  )
  def test_flat_sampler_omits_zero_size_parts_from_concat_and_slice(
      self, layout: str, part_sizes: tuple[int, ...]
  ):
    windowed_sampling = importlib.import_module(
        "tensorflow_probability.substrates.jax.experimental.mcmc."
        "windowed_sampling"
    )
    pinned = self._make_empty_latent_pinned_model(layout)
    seed = jax.random.PRNGKey(7)
    setup_seed, _ = windowed_sampling.samplers.split_seed(seed, n=2)
    target, init, *_ = windowed_sampling._setup_mcmc(  # pylint: disable=protected-access
        pinned, n_chains=[4], seed=setup_seed
    )

    flat_nuts_setup = getattr(backend, "_flat_nuts_setup")
    setup = flat_nuts_setup(pinned, 4, current_state=None, seed=seed)
    flat_dist, flat_init, bijector = (
        setup.target,
        setup.initial_state,
        setup.bijector,
    )

    event_size = sum(part_sizes)
    self.assertEqual(tuple(flat_init.shape), (4, event_size))
    non_empty_init = [part for part, size in zip(init, part_sizes) if size > 0]
    if non_empty_init:
      test_utils.assert_allclose(
          flat_init, jnp.concatenate(non_empty_init, axis=-1)
      )

    points = jax.random.normal(
        jax.random.PRNGKey(1), [5, 4, event_size], dtype=flat_init.dtype
    )
    offsets = np.cumsum(part_sizes)[:-1]
    split_points = jnp.split(points, offsets, axis=-1)
    test_utils.assert_allclose(
        flat_dist.unnormalized_log_prob([points]),
        target(*split_points),
        rtol=1e-6,
    )
    latents = bijector.forward(points)
    test_utils.assert_allclose(
        bijector.inverse(latents), points, rtol=1e-6, atol=1e-6
    )

    inverse_eqns = list(
        self._iter_jaxpr_eqns(jax.make_jaxpr(bijector.inverse)(latents))
    )
    for eqn in inverse_eqns:
      if eqn.primitive.name == "concatenate":
        for invar in eqn.invars:
          self.assertNotIn(0, invar.aval.shape)

    forward_eqns = list(
        self._iter_jaxpr_eqns(jax.make_jaxpr(bijector.forward)(points))
    )
    for eqn in forward_eqns:
      if eqn.primitive.name == "slice":
        for outvar in eqn.outvars:
          self.assertNotIn(0, outvar.aval.shape)

    if event_size > 0:
      flat_nuts = getattr(backend, "_flat_windowed_adaptive_nuts")
      sampler_jaxpr = jax.make_jaxpr(
          lambda: flat_nuts(
              joint_dist=pinned,
              n_chains=2,
              n_draws=2,
              num_adaptation_steps=1,
              max_tree_depth=2,
              seed=5,
          )
      )()
      for eqn in self._iter_jaxpr_eqns(sampler_jaxpr):
        if eqn.primitive.name == "concatenate" and eqn.outvars[0].aval.shape[
            -1:
        ] == (event_size,):
          for invar in eqn.invars:
            self.assertNotIn(0, invar.aval.shape)
        if eqn.primitive.name == "slice" and eqn.invars[0].aval.shape[-1:] == (
            event_size,
        ):
          for outvar in eqn.outvars:
            self.assertNotIn(0, outvar.aval.shape)

  @parameterized.named_parameters(
      ("empty_first", "empty_first"),
      ("empty_middle", "empty_middle"),
      ("empty_last", "empty_last"),
      ("several_empties", "several_empties"),
      ("single_non_empty_with_empties", "single_non_empty_with_empties"),
  )
  def test_compiles_and_samples_with_zero_size_unconstrained_parts(
      self, layout: str
  ):
    pinned = self._make_empty_latent_pinned_model(layout)
    args = dict(
        joint_dist=pinned,
        n_chains=2,
        n_draws=4,
        num_adaptation_steps=2,
        max_tree_depth=3,
        seed=5,
    )
    flat_states, flat_trace = backend.xla_windowed_adaptive_nuts(**args)
    expected_shapes = pinned.event_shape
    expected_dtypes = pinned.dtype
    self.assertEqual(flat_states._fields, expected_shapes._fields)
    for name in expected_shapes._fields:
      self.assertEqual(
          tuple(getattr(flat_states, name).shape),
          (4, 2) + tuple(getattr(expected_shapes, name)),
          msg=name,
      )
      self.assertEqual(
          getattr(flat_states, name).dtype,
          getattr(expected_dtypes, name),
          msg=name,
      )
    self.assertEqual(
        set(flat_trace),
        {
            "step_size",
            "target_log_prob",
            "n_steps",
            "diverging",
            "variance_scaling",
            "is_accepted",
            "accept_ratio",
            "tune",
        },
    )
    self.assertEqual(tuple(flat_trace["step_size"].shape), (4,))
    for name in ("target_log_prob", "n_steps", "diverging"):
      self.assertEqual(tuple(flat_trace[name].shape), (4, 2), msg=name)
    if layout == "several_empties":
      with mock.patch.dict(os.environ, {"MERIDIAN_FLAT_NUTS": "false"}):
        states, trace = backend.xla_windowed_adaptive_nuts(**args)
      self.assertEqual(flat_states._fields, states._fields)
      self.assertEqual(set(flat_trace), set(trace))
      for name in ("step_size", "target_log_prob", "n_steps", "diverging"):
        self.assertEqual(flat_trace[name].shape, trace[name].shape)
    if layout in ("several_empties", "single_non_empty_with_empties"):
      if layout == "several_empties":
        self.assertEqual(tuple(flat_states.empty_vec.shape), (4, 2, 0))
      test_utils.assert_allclose(flat_states.fixed_a, np.full((4, 2), 2.0))
      test_utils.assert_allclose(flat_states.fixed_b, np.full((4, 2, 1), 1.0))
    else:
      test_utils.assert_allclose(flat_states.fixed, np.full((4, 2), 2.0))

  def test_draws_identical_when_no_part_is_empty(self):
    pinned = self._get_pinned_model()
    flat_nuts = getattr(backend, "_flat_windowed_adaptive_nuts")

    def run_sampler():
      return flat_nuts(
          joint_dist=pinned,
          n_chains=3,
          n_draws=6,
          num_adaptation_steps=4,
          max_tree_depth=4,
          seed=11,
      )

    actual_lowered = jax.jit(run_sampler).lower()
    actual_states, actual_trace = actual_lowered.compile()()

    with mock.patch.object(
        backend, "_SplitWithoutEmptyParts", backend.tfp_jax.bijectors.Split
    ):
      expected_lowered = jax.jit(run_sampler).lower()
      expected_states, expected_trace = expected_lowered.compile()()

    self.assertEqual(actual_lowered.as_text(), expected_lowered.as_text())
    # Exact lowered StableHLO proves graph identity; allow 1-ULP runtime drift
    # across separate XLA CPU compilations under fastbuild/coverage.
    for name in expected_states._fields:
      test_utils.assert_allclose(
          getattr(actual_states, name),
          getattr(expected_states, name),
          rtol=1e-13,
          atol=1e-13,
          err_msg=name,
      )
    for name in ("step_size", "target_log_prob"):
      test_utils.assert_allclose(
          actual_trace[name],
          expected_trace[name],
          rtol=1e-13,
          atol=1e-13,
          err_msg=name,
      )
    for name in ("n_steps", "diverging"):
      np.testing.assert_array_equal(
          np.asarray(actual_trace[name]),
          np.asarray(expected_trace[name]),
          err_msg=name,
      )

  @parameterized.named_parameters(
      ("non_last_axis", [1, 2], -2),
      ("negative_size", [1, -1], -1),
  )
  def test_split_without_empty_parts_rejects_invalid_args(self, sizes, axis):
    split_cls = getattr(backend, "_SplitWithoutEmptyParts")
    with self.assertRaisesRegex(ValueError, "_SplitWithoutEmptyParts requires"):
      split_cls(sizes, axis=axis)


if __name__ == "__main__":
  absltest.main()
