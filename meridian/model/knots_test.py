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

from collections.abc import Collection
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from meridian import constants
from meridian.data import input_data
from meridian.data import test_utils
from meridian.model import knots
import numpy as np


class L1DistanceWeightsTest(parameterized.TestCase):
  """Tests for knots.l1_distance_weights()."""

  @parameterized.named_parameters(
      (
          "knots at 0 and 2",
          np.array([0, 2]),
          np.array([[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]]),
      ),
      (
          "knots at 0 and 1",
          np.array([0, 1]),
          np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]),
      ),
      (
          "knots at 1 and 2",
          np.array([1, 2]),
          np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
      ),
      ("full knots", np.array([0, 1, 2]), np.eye(3)),
  )
  def test_correctness(self, knot_locations, expected):
    """Check correctness."""
    knot_locations = knot_locations.astype(np.int32)
    result = knots.l1_distance_weights(3, knot_locations)
    self.assertTrue(np.allclose(result, expected))

  @parameterized.named_parameters(
      ("knots not 1D", np.array([[1, 5]]), "must be one-dimensional"),
      ("knots not sorted", np.array([5, 1]), "must be sorted"),
      ("at least two knots", np.array([5]), "must be greater than 1"),
      ("knots not unique", np.array([1, 5, 5]), "must be unique"),
      ("negative knot", np.array([-1, 5]), "must be non-negative"),
      ("all negative knots", np.array([-5, -1]), "must be non-negative"),
      ("knot too big", np.array([5, 10]), "must be less than `n_times`"),
      ("all knots too big", np.array([10, 11]), "must be less than `n_times`"),
  )
  def test_error_checking(self, knot_locations, error_str):
    """Tests that proper errors are raised with impermissible arguments."""
    knot_locations = knot_locations.astype(np.int32)
    with self.assertRaisesRegex(ValueError, error_str):
      knots.l1_distance_weights(10, knot_locations)


class GetKnotInfoTest(parameterized.TestCase):
  """Tests for knots.get_knot_info()."""

  @parameterized.named_parameters(
      dict(
          testcase_name="list_no_right_endpoint",
          n_times=5,
          knots_param=[0, 2, 3],
          is_national=False,
          expected_n_knots=3,
          expected_knot_locations=[0, 2, 3],
          expected_weights=np.array([
              [1, 0.5, 0, 0, 0],
              [0, 0.5, 1, 0, 0],
              [0, 0, 0, 1, 1],
          ]),
      ),
      dict(
          testcase_name="list_no_left_endpoint",
          n_times=5,
          knots_param=[2, 4],
          is_national=False,
          expected_n_knots=2,
          expected_knot_locations=[2, 4],
          expected_weights=np.array([
              [1, 1, 1, 0.5, 0],
              [0, 0, 0, 0.5, 1],
          ]),
      ),
      dict(
          testcase_name="list_no_endpoints",
          n_times=5,
          knots_param=[2, 3],
          is_national=False,
          expected_n_knots=2,
          expected_knot_locations=[2, 3],
          expected_weights=np.array([
              [1, 1, 1, 0, 0],
              [0, 0, 0, 1, 1],
          ]),
      ),
      dict(
          testcase_name="list_both_endpoints",
          n_times=5,
          knots_param=[0, 2, 4],
          is_national=False,
          expected_n_knots=3,
          expected_knot_locations=[0, 2, 4],
          expected_weights=np.array([
              [1, 0.5, 0, 0, 0],
              [0, 0.5, 1, 0.5, 0],
              [0, 0, 0, 0.5, 1],
          ]),
      ),
      dict(
          testcase_name="list_with_gap",
          n_times=7,
          knots_param=[0, 1, 6],
          is_national=False,
          expected_n_knots=3,
          expected_knot_locations=[0, 1, 6],
          expected_weights=np.array([
              [1, 0, 0, 0, 0, 0, 0],
              [0, 1, 0.8, 0.6, 0.4, 0.2, 0],
              [0, 0, 0.2, 0.4, 0.6, 0.8, 1],
          ]),
      ),
      dict(
          testcase_name="int",
          n_times=6,
          knots_param=3,
          is_national=False,
          expected_n_knots=3,
          expected_knot_locations=[0, 2, 5],
          expected_weights=np.array([
              [1.0, 0.5, 0.0, 0.0, 0.0, 0.0],
              [0.0, 0.5, 1.0, 0.6666667, 0.33333334, 0.0],
              [0.0, 0.0, 0.0, 0.33333334, 0.6666667, 1.0],
          ]),
      ),
      dict(
          testcase_name="int_same_as_n_times",
          n_times=6,
          knots_param=6,
          is_national=False,
          expected_n_knots=6,
          expected_knot_locations=[0, 1, 2, 3, 4, 5],
          expected_weights=np.array([
              [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
              [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
              [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
              [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
          ]),
      ),
      dict(
          testcase_name="none",
          n_times=4,
          knots_param=None,
          is_national=False,
          expected_n_knots=4,
          expected_knot_locations=[0, 1, 2, 3],
          expected_weights=np.array([
              [1.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 0.0],
              [0.0, 0.0, 1.0, 0.0],
              [0.0, 0.0, 0.0, 1.0],
          ]),
      ),
      dict(
          testcase_name="none_and_national",
          n_times=6,
          knots_param=None,
          is_national=True,
          expected_n_knots=1,
          expected_knot_locations=[0],
          expected_weights=np.array([
              [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          ]),
      ),
      dict(
          testcase_name="empty_collection",
          n_times=4,
          knots_param=[],
          is_national=False,
          expected_n_knots=4,
          expected_knot_locations=[0, 1, 2, 3],
          expected_weights=np.array([
              [1.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 0.0],
              [0.0, 0.0, 1.0, 0.0],
              [0.0, 0.0, 0.0, 1.0],
          ]),
      ),
      dict(
          testcase_name="empty_collection_and_national",
          n_times=6,
          knots_param=[],
          is_national=True,
          expected_n_knots=1,
          expected_knot_locations=[0],
          expected_weights=np.array([
              [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          ]),
      ),
  )
  def test_sample_list_of_knots(
      self,
      n_times,
      knots_param,
      is_national,
      expected_n_knots,
      expected_knot_locations,
      expected_weights,
  ):
    match knots.get_knot_info(
        n_times=n_times, knots=knots_param, is_national=is_national
    ):
      case knots.KnotInfo(n_knots, knot_locations, weights):
        self.assertEqual(n_knots, expected_n_knots)
        self.assertTrue((knot_locations == expected_knot_locations).all())
        self.assertTrue(np.allclose(weights, expected_weights))
      case _:
        self.fail("Unexpected return type.")

  @parameterized.named_parameters(
      dict(
          testcase_name="too_many",
          knots_arg=201,
          is_national=False,
          msg=(
              "The number of knots (201) cannot be greater than the number of"
              " time periods in the kpi (200)."
          ),
      ),
      dict(
          testcase_name="less_than_one",
          knots_arg=0,
          is_national=False,
          msg="If knots is an integer, it must be at least 1.",
      ),
      dict(
          testcase_name="same_as_n_times_national",
          knots_arg=200,
          is_national=True,
          msg=(
              "Number of knots (200) must be less than number of time periods"
              " (200) in a nationally aggregated model."
          ),
      ),
      dict(
          testcase_name="negative",
          knots_arg=[-2, 17],
          is_national=False,
          msg="Knots must be all non-negative.",
      ),
      dict(
          testcase_name="too_large",
          knots_arg=[3, 202],
          is_national=False,
          msg="Knots must all be less than the number of time periods.",
      ),
  )
  def test_wrong_knots_fails(
      self,
      knots_arg: int | Collection[int] | None,
      is_national: bool,
      msg: str,
  ):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        msg,
    ):
      knots.get_knot_info(n_times=200, knots=knots_arg, is_national=is_national)

  @parameterized.named_parameters(
      dict(
          testcase_name="geo",
          is_national=False,
          n_times=5,
      ),
      dict(
          testcase_name="national",
          is_national=True,
          n_times=5,
      ),
  )
  def test_get_knot_info_aks_returns_single_knot_uses_it(
      self,
      is_national,
      n_times,
  ):
    """Tests that a single knot from AKS is used as a common intercept."""
    mock_result = mock.create_autospec(knots.AKSResult, instance=True)
    mock_result.knots = np.array([0], dtype=int)
    mock_aks = self.enter_context(
        mock.patch.object(
            knots.AKS, "automatic_knot_selection", autospec=True, spec_set=True
        )
    )
    mock_aks.return_value = mock_result

    info = knots.get_knot_info(
        n_times=n_times,
        knots=None,
        enable_aks=True,
        data=mock.create_autospec(
            input_data.InputData, instance=True, spec_set=True
        ),
        is_national=is_national,
    )

    self.assertEqual(info.n_knots, 1)
    np.testing.assert_array_equal(info.knot_locations, [0])
    np.testing.assert_array_equal(info.weights, np.ones((1, n_times)))

  def test_get_knot_info_aks_returns_knots_uses_them(self):
    mock_result = mock.create_autospec(
        knots.AKSResult,
        instance=True,
    )
    mock_result.knots = np.array([2, 4], dtype=int)
    mock_aks = self.enter_context(
        mock.patch.object(
            knots.AKS,
            "automatic_knot_selection",
            autospec=True,
            spec_set=True,
        )
    )
    mock_aks.return_value = mock_result

    info = knots.get_knot_info(
        n_times=10,
        knots=None,
        enable_aks=True,
        data=mock.create_autospec(
            input_data.InputData, instance=True, spec_set=True
        ),
    )

    self.assertEqual(info.n_knots, 2)
    np.testing.assert_array_equal(info.knot_locations, [2, 4])


class AKSTest(parameterized.TestCase):
  """Tests for knots.AKS class."""

  @parameterized.named_parameters(
      dict(
          testcase_name="when_min_gt_initial_knots",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=1,
                  n_times=2,
                  n_media_times=10,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_error=(
              "The minimum number of internal knots cannot be greater than the"
              " total number of initial knots."
          ),
      ),
      dict(
          testcase_name="when_max_lt_min_media",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=2,
                  n_times=10,
                  n_media_times=10,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_error=(
              "The maximum number of internal knots cannot be less than the"
              " minimum number of internal knots."
          ),
      ),
      dict(
          testcase_name="when_max_lt_min_rf",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=2,
                  n_times=10,
                  n_media_times=10,
                  n_controls=2,
                  n_rf_channels=4,
                  n_media_channels=1,
              ),
              "non_revenue",
          ),
          expected_error=(
              "The maximum number of internal knots cannot be less than the"
              " minimum number of internal knots."
          ),
      ),
      dict(
          testcase_name="when_max_lt_min_organic_media",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=2,
                  n_times=10,
                  n_media_times=10,
                  n_controls=2,
                  n_organic_media_channels=4,
                  n_media_channels=1,
              ),
              "non_revenue",
          ),
          expected_error=(
              "The maximum number of internal knots cannot be less than the"
              " minimum number of internal knots."
          ),
      ),
      dict(
          testcase_name="when_max_lt_min_organic_rf",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=2,
                  n_times=10,
                  n_media_times=10,
                  n_controls=2,
                  n_organic_rf_channels=4,
                  n_media_channels=1,
              ),
              "non_revenue",
          ),
          expected_error=(
              "The maximum number of internal knots cannot be less than the"
              " minimum number of internal knots."
          ),
      ),
      dict(
          testcase_name="when_max_lt_min_non_media",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=2,
                  n_times=10,
                  n_media_times=10,
                  n_controls=2,
                  n_non_media_channels=4,
                  n_media_channels=1,
              ),
              "non_revenue",
          ),
          expected_error=(
              "The maximum number of internal knots cannot be less than the"
              " minimum number of internal knots."
          ),
      ),
  )
  def test_aks_internal_knots_guardrail_raises(self, data, expected_error):
    aks_obj = knots.AKS(data)

    with self.assertRaisesWithLiteralMatch(ValueError, expected_error):
      aks_obj.automatic_knot_selection()

  @parameterized.named_parameters(
      dict(
          testcase_name="20_geos",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=20,
                  n_times=117,
                  n_media_times=117,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_knots=[
              0,
              11,
              14,
              38,
              39,
              41,
              43,
              45,
              48,
              50,
              55,
              87,
              89,
              90,
              116,
          ],
      ),
      dict(
          testcase_name="national_geos",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=1,
                  n_times=117,
                  n_media_times=117,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_knots=[
              0,
              1,
              2,
              3,
              5,
              6,
              15,
              16,
              20,
              21,
              27,
              28,
              30,
              38,
              39,
              42,
              43,
              44,
              53,
              54,
              64,
              65,
              66,
              67,
              68,
              81,
              83,
              85,
              87,
              89,
              90,
              91,
              95,
              96,
              98,
              99,
              114,
              116,
          ],
      ),
      dict(
          testcase_name="5_geos",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=5,
                  n_times=117,
                  n_media_times=117,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_knots=[
              0,
              4,
              17,
              20,
              27,
              28,
              31,
              32,
              33,
              41,
              42,
              50,
              54,
              59,
              61,
              76,
              77,
              78,
              81,
              116,
          ],
      ),
      dict(
          testcase_name="50_geos",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=50,
                  n_times=117,
                  n_media_times=117,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_knots=[0, 2, 7, 24, 25, 38, 39, 49, 114, 116],
      ),
      dict(
          testcase_name="50_times",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=20,
                  n_times=50,
                  n_media_times=50,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_knots=[0, 1, 5, 13, 15, 16, 23, 27, 31, 32, 38, 42, 49],
      ),
      dict(
          testcase_name="200_times",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=20,
                  n_times=200,
                  n_media_times=200,
                  n_controls=2,
                  n_media_channels=5,
              ),
              "non_revenue",
          ),
          expected_knots=[
              0,
              4,
              10,
              12,
              19,
              20,
              22,
              29,
              30,
              33,
              34,
              35,
              42,
              43,
              48,
              49,
              57,
              58,
              61,
              63,
              65,
              66,
              73,
              77,
              78,
              83,
              84,
              105,
              106,
              107,
              111,
              121,
              134,
              135,
              138,
              143,
              151,
              157,
              159,
              160,
              166,
              173,
              175,
              179,
              195,
              196,
              197,
              199,
          ],
      ),
      dict(
          testcase_name="flat_kpi",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=1,
                  n_times=50,
                  n_media_times=50,
                  n_controls=2,
                  n_media_channels=5,
                  kpi_data_pattern="flat",
              ),
              "non_revenue",
          ),
          expected_knots=[0, 8, 17, 20, 24, 25, 27, 49],
      ),
      dict(
          testcase_name="seasonal",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=1,
                  n_times=50,
                  n_media_times=50,
                  n_controls=2,
                  n_media_channels=5,
                  kpi_data_pattern="seasonal",
              ),
              "non_revenue",
          ),
          expected_knots=[
              0,
              1,
              4,
              5,
              9,
              10,
              14,
              16,
              17,
              21,
              22,
              29,
              30,
              33,
              35,
              36,
              40,
              41,
              45,
              47,
              49,
          ],
      ),
      dict(
          testcase_name="peak",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=1,
                  n_times=50,
                  n_media_times=50,
                  n_controls=2,
                  n_media_channels=5,
                  kpi_data_pattern="peak",
              ),
              "non_revenue",
          ),
          expected_knots=[0, 24, 25, 26, 49],
      ),
      dict(
          testcase_name="minimal_initial_knots",
          data=test_utils.sample_input_data_from_dataset(
              test_utils.random_dataset(
                  n_geos=20,
                  n_times=15,
                  n_media_times=15,
                  n_controls=4,
                  n_media_channels=7,
              ),
              "non_revenue",
          ),
          expected_knots=[0, 3, 14],
      ),
  )
  def test_aks(self, data: input_data.InputData, expected_knots: list[int]):
    aks_obj = knots.AKS(data)
    aks_result = aks_obj.automatic_knot_selection()
    actual_knots, actual_model = aks_result.knots, aks_result.model
    self.assertListEqual(actual_knots.tolist(), expected_knots)
    self.assertIsNotNone(actual_model)

  def test_aks_no_input_data_raises(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "If enable_aks is true then input data must be provided.",
    ):
      knots.get_knot_info(n_times=200, knots=None, enable_aks=True)

  def test_aks_returns_correct_knot_info(self):
    data, expected_knot_info = (
        test_utils.sample_input_data_for_aks_with_expected_knot_info()
    )
    actual_knot_info = knots.get_knot_info(
        n_times=117, knots=None, enable_aks=True, data=data
    )
    self.assertEqual(actual_knot_info.n_knots, expected_knot_info.n_knots)
    np.testing.assert_equal(
        actual_knot_info.knot_locations, expected_knot_info.knot_locations
    )
    np.testing.assert_equal(
        actual_knot_info.weights, expected_knot_info.weights
    )

  def test_aks_no_internal_knots_selected_returns_single_knot(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=3,
            n_times=50,
            n_media_times=50,
            n_controls=2,
            n_media_channels=2,
        ),
        "non_revenue",
    )
    # A large base penalty forces all internal knots to be dropped.
    huge_penalty = np.array([1e6, 1e7, 1e8])
    aks_obj = knots.AKS(data)
    result = aks_obj.automatic_knot_selection(base_penalty=huge_penalty)
    np.testing.assert_array_equal(result.knots, [0])

  def test_aks_explicit_zero_min_and_max_internal_knots(self):
    # With n_times=10 and 7 features, len(knots)=7 so default max_internal_knots
    # would be 0 (< 1) and raise, whereas explicit (0, 0) allows the 0-knot
    # fallback used by callers.
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=2,
            n_times=10,
            n_media_times=10,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    result = aks_obj.automatic_knot_selection(
        base_penalty=np.array([1e6, 1e7, 1e8]),
        min_internal_knots=0,
        max_internal_knots=0,
    )
    np.testing.assert_array_equal(result.knots, [0])

  def test_aks_explicit_max_zero_less_than_min_raises(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=3,
            n_times=50,
            n_media_times=50,
            n_controls=2,
            n_media_channels=2,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    with self.assertRaisesRegex(
        ValueError,
        "The maximum number of internal knots cannot be less than the minimum"
        " number of internal knots.",
    ):
      aks_obj.automatic_knot_selection(
          min_internal_knots=1,
          max_internal_knots=0,
      )

  def test_aspline(self):
    x = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    y = np.array([10, 2, 3, 4, 50, 6, 30, 4, 5, 6, 3, 4, 5, 6, 6])
    input_knots = np.array([1.0, 3, 15])
    dummy_data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=2,
            n_times=10,
            n_media_times=10,
            n_controls=2,
            n_media_channels=1,
        ),
        "non_revenue",
    )
    result = knots.AKS(dummy_data).aspline(
        x, y, input_knots, np.array([-10, 50, 0])
    )
    np.testing.assert_allclose(
        result[constants.SELECTION_COEFS],
        [
            np.array([5.17673881e-11, 1.00000000e00, 1.26217745e-19]),
            np.array([1.41647864e-12, 1.00000000e00, 3.15544362e-20]),
            np.array([1.0, 1.0, 1.0]),
        ],
        rtol=1e-5,
        atol=1e-10,
    )
    self.assertLen(result[constants.KNOTS_SELECTED], 3)
    np.testing.assert_allclose(
        result[constants.KNOTS_SELECTED][0], np.array([3.0])
    )
    np.testing.assert_allclose(
        result[constants.KNOTS_SELECTED][1], np.array([3.0])
    )
    np.testing.assert_allclose(
        result[constants.KNOTS_SELECTED][2], np.array([1.0, 3.0, 15.0])
    )
    np.testing.assert_allclose(
        result[constants.REGRESSION_COEFS],
        [
            np.array([0.0, 2.68338214, 0.0, 18.35816252, 2.3545022]),
            np.array([0.0, 2.68338214, 0.0, 18.35816252, 2.3545022]),
            np.array([10.0, -1.35407537, 20.77037686, 0.04119194, 0.0]),
        ],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        result[constants.SELECTED_MATRIX],
        np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
    )
    np.testing.assert_allclose(
        result[constants.AIC],
        np.array([17.88544385, 17.88544385, 21.0]),
    )
    np.testing.assert_allclose(
        result[constants.BIC],
        np.array([20.00959446, 20.00959446, 24.54025101]),
    )
    np.testing.assert_allclose(
        result[constants.EBIC],
        np.array([24.61476471, 24.61476471, 24.54025101]),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="x_2d",
          x=np.array([[1], [2]]),
          y=np.array([10, 2, 3, 4, 50, 6, 30, 4, 5, 6, 3, 4, 5, 6, 6]),
          expected_error=(
              "Provided x and y args for aspline must both be 1 dimensional!"
          ),
      ),
      dict(
          testcase_name="y_2d",
          x=np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
          y=np.array([[10], [11]]),
          expected_error=(
              "Provided x and y args for aspline must both be 1 dimensional!"
          ),
      ),
  )
  def test_aspline_invalid_args(self, x, y, expected_error):
    dummy_data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=2,
            n_times=10,
            n_media_times=10,
            n_controls=2,
            n_media_channels=1,
        ),
        "non_revenue",
    )
    with self.assertRaisesRegex(ValueError, expected_error):
      knots.AKS(dummy_data).aspline(
          x, y, np.array([1.0, 3, 15]), np.array([-10, 50, 0])
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_penalties_converged",
          penalty=np.array([0.1, 1.0, 10.0]),
          max_iterations=0,
          expected_regex=(
              r"Automatic Knot Selection \(AKS\) did not converge across all 3"
              r" penalty values within a shared budget of 0 iterations \(0/3"
              r" converged\)\. Disable AKS \(`enable_aks=False`\) and specify"
              r" `knots` manually\."
          ),
      ),
      dict(
          testcase_name="insufficient_iterations",
          penalty=np.logspace(-1, 2, 20),
          max_iterations=15,
          expected_regex=(
              r"Automatic Knot Selection \(AKS\) did not converge across all 20"
              r" penalty values within a shared budget of 15 iterations"
              r" \(\d+/20 converged\)\. Disable AKS \(`enable_aks=False`\) and"
              r" specify `knots` manually\."
          ),
      ),
  )
  def test_aspline_non_convergence_raises(
      self, penalty, max_iterations, expected_regex
  ):
    x = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    y = np.array([10, 2, 3, 4, 50, 6, 30, 4, 5, 6, 3, 4, 5, 6, 6])
    input_knots = np.array([1.0, 3, 15])
    dummy_data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=2,
            n_times=10,
            n_media_times=10,
            n_controls=2,
            n_media_channels=1,
        ),
        "non_revenue",
    )
    with self.assertRaisesRegex(ValueError, expected_regex):
      knots.AKS(dummy_data).aspline(
          x, y, input_knots, penalty, max_iterations=max_iterations
      )

  def test_aks_non_convergence_raises(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=1,
            n_times=10,
            n_media_times=10,
            n_controls=1,
            n_media_channels=1,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    # More penalty values than aspline's default max_iterations (1000) cannot
    # all converge within the shared iteration budget.
    base_penalty = np.logspace(-1, 2, 1001)
    with self.assertRaisesRegex(
        ValueError,
        r"Automatic Knot Selection \(AKS\) did not converge across all 1001"
        r" penalty values within a shared budget of 1000 iterations"
        r" \(\d+/1001 converged\)\. Disable AKS \(`enable_aks=False`\) and"
        r" specify `knots` manually\.",
    ):
      aks_obj.automatic_knot_selection(base_penalty=base_penalty)

  def test_user_provided_base_penalty(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    base_penalty = np.array([0.5] * 100)
    aks_result = aks_obj.automatic_knot_selection(base_penalty=base_penalty)
    actual_knots, _ = aks_result.knots, aks_result.model
    self.assertListEqual(
        actual_knots.tolist(),
        [
            0,
            2,
            7,
            8,
            10,
            11,
            14,
            15,
            16,
            17,
            21,
            22,
            24,
            25,
            26,
            30,
            31,
            34,
            35,
            36,
            38,
            39,
            40,
            42,
            43,
            45,
            49,
            52,
            54,
            57,
            60,
            61,
            64,
            67,
            68,
            69,
            72,
            73,
            74,
            79,
            81,
            83,
            84,
            85,
            86,
            89,
            93,
            94,
            95,
            98,
            101,
            102,
            103,
            104,
            105,
            107,
            109,
            110,
            113,
            114,
            116,
        ],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="min_equals_max_zero",
          min_internal_knots=0,
          max_internal_knots=0,
          expected_knots=[0],
      ),
      dict(
          testcase_name="min_equals_max",
          min_internal_knots=8,
          max_internal_knots=8,
          expected_knots=[0, 2, 7, 24, 25, 38, 39, 49, 114, 116],
      ),
      dict(
          testcase_name="min_lt_max_",
          min_internal_knots=2,
          max_internal_knots=15,
          expected_knots=[0, 2, 7, 24, 25, 38, 39, 49, 114, 116],
      ),
  )
  def test_aks_user_provided_min_max_internal_knots(
      self, min_internal_knots, max_internal_knots, expected_knots
  ):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    aks_result = aks_obj.automatic_knot_selection(
        min_internal_knots=min_internal_knots,
        max_internal_knots=max_internal_knots,
    )
    actual_knots, _ = aks_result.knots, aks_result.model
    self.assertListEqual(actual_knots.tolist(), expected_knots)

  def test_aks_user_provided_min_max_internal_knots_raises(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The range [10, 10] does not contain any of the available knot lengths:"
        " [0, 1, 4, 6, 8, 22, 39, 44, 48, 51, 55, 60, 62, 69, 70, 79, 80, 84,"
        " 87, 89]",
    ):
      aks_obj.automatic_knot_selection(
          min_internal_knots=10,
          max_internal_knots=10,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="standard",
          excluded_knots=[10, 50, 100],
      ),
      dict(
          testcase_name="single_knot",
          excluded_knots=[50],
      ),
      dict(
          testcase_name="many_knots",
          excluded_knots=[10, 20, 30, 40, 50, 60],
      ),
      dict(
          testcase_name="near_end",
          excluded_knots=[113, 114],
      ),
      dict(
          testcase_name="unsorted",
          excluded_knots=[100, 10, 50],
      ),
  )
  def test_aks_user_provided_excluded_knots(self, excluded_knots):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    aks_result = aks_obj.automatic_knot_selection(
        excluded_knots=excluded_knots,
    )
    actual_knots = aks_result.knots
    for knot in excluded_knots:
      self.assertNotIn(knot, actual_knots)

  def test_calculate_initial_knots_keeps_last_knot(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=1,
            n_times=10,
            n_media_times=10,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    n_times = len(data.time)
    x = np.repeat([range(n_times)], 1, axis=0).flatten()

    # When excluded_knots is None, the second to last time point is excluded
    initial_knots_none = aks_obj._calculate_initial_knots(
        x, excluded_knots=None
    )
    self.assertNotIn(8, initial_knots_none)

    # When excluded_knots is provided (not None), the last knot (8) is included
    initial_knots_provided = aks_obj._calculate_initial_knots(
        x, excluded_knots=np.array([2])
    )
    self.assertIn(8, initial_knots_provided)
    self.assertNotIn(2, initial_knots_provided)

  def test_aks_user_provided_excluded_knots_invalid_not_in_initial(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    excluded_knots = [116]  # 116 is not a valid initial knot
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The excluded knots are not legitimate knot locations.",
    ):
      aks_obj.automatic_knot_selection(excluded_knots=excluded_knots)

  def test_aks_user_provided_excluded_knots_non_integer(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    excluded_knots = [1.5]  # 1.5 is a non-integer
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The excluded knots are not legitimate knot locations.",
    ):
      aks_obj.automatic_knot_selection(excluded_knots=excluded_knots)  # pyrefly: ignore[bad-argument-type]

  def test_aks_user_provided_excluded_knots_overlap_with_required(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    required_knots = [10, 50, 100]
    excluded_knots = [10]
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The same knot cannot be both required and excluded.",
    ):
      aks_obj.automatic_knot_selection(
          required_knots=required_knots,
          excluded_knots=excluded_knots,
      )

  def test_aks_user_provided_required_knots(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    required_knots = [10, 50, 100]
    aks_result = aks_obj.automatic_knot_selection(
        required_knots=required_knots,
    )
    actual_knots = aks_result.knots
    for knot in required_knots:
      self.assertIn(knot, actual_knots)

  @parameterized.named_parameters(
      dict(
          testcase_name="standard",
          required_knots=[10, 50, 100],
      ),
      dict(
          testcase_name="single_knot",
          required_knots=[50],
      ),
      dict(
          testcase_name="many_knots",
          required_knots=[10, 20, 30, 40, 50, 60],
      ),
      dict(
          testcase_name="near_end",
          required_knots=[113, 114],
      ),
      dict(
          testcase_name="unsorted",
          required_knots=[100, 10, 50],
      ),
  )
  def test_aks_user_provided_required_knots_restrict_to_right(
      self, required_knots
  ):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    aks_result = aks_obj.automatic_knot_selection(
        required_knots=required_knots,
        restrict_to_right_of_required_knots=True,
    )
    actual_knots = aks_result.knots
    max_req_knot = max(required_knots)
    for knot in required_knots:
      self.assertIn(knot, actual_knots)
    for knot in actual_knots:
      if knot not in required_knots and knot not in (0, 116):
        self.assertGreater(knot, max_req_knot)

  @parameterized.named_parameters(
      dict(
          testcase_name="none",
          required_knots=None,
      ),
      dict(
          testcase_name="empty",
          required_knots=[],
      ),
  )
  def test_aks_user_provided_required_knots_restrict_to_right_fails_with_no_knots(
      self, required_knots
  ):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "`restrict_to_right_of_required_knots` can only be True if"
        " `required_knots` are provided and not empty.",
    ):
      aks_obj.automatic_knot_selection(
          required_knots=required_knots,
          restrict_to_right_of_required_knots=True,
      )

  def test_aks_user_provided_required_knots_invalid_not_in_initial(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    required_knots = [116]  # 116 is not a valid initial knot
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The required knots are not legitimate knot locations.",
    ):
      aks_obj.automatic_knot_selection(required_knots=required_knots)

  def test_aks_user_provided_required_knots_non_integer(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    required_knots = [1.5]  # 1.5 is a non-integer
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "The required knots are not legitimate knot locations.",
    ):
      aks_obj.automatic_knot_selection(required_knots=required_knots)  # pyrefly: ignore[bad-argument-type]

  def test_aks_user_provided_required_knots_exceeds_max(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)
    with self.assertRaisesWithLiteralMatch(
        ValueError, "The number of required knots exceeds `max_internal_knots`."
    ):
      aks_obj.automatic_knot_selection(
          max_internal_knots=2,
          required_knots=[1, 2, 3],
      )

  _REQUIRED_KNOTS_FEW = [1, 2, 4, 6, 80, 100, 102, 104]
  _REQUIRED_KNOTS_MANY = [
      1,
      2,
      4,
      6,
      8,
      10,
      12,
      14,
      16,
      20,
      24,
      30,
      36,
      40,
      48,
      50,
      52,
      54,
      57,
      60,
      62,
      69,
      70,
      79,
      80,
      84,
      89,
      93,
      98,
      102,
      107,
  ]

  @parameterized.named_parameters(
      (
          "low_penalty_few_knots",
          np.array([1, 1.1], dtype=np.float64),
          _REQUIRED_KNOTS_FEW,
          True,
      ),
      (
          "low_penalty_many_knots",
          np.array([1, 1.1], dtype=np.float64),
          _REQUIRED_KNOTS_MANY,
          True,
      ),
      (
          "high_penalty_few_knots",
          np.array([999.9, 1000.0], dtype=np.float64),
          _REQUIRED_KNOTS_FEW,
          False,
      ),
      (
          "high_penalty_many_knots",
          np.array([999.9, 1000.0], dtype=np.float64),
          _REQUIRED_KNOTS_MANY,
          False,
      ),
  )
  def test_aks_hybrid_base_penalty_behavior(
      self, base_penalty, required_knots, adds_knots
  ):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)

    res = aks_obj.automatic_knot_selection(
        base_penalty=base_penalty, required_knots=required_knots
    ).knots

    if adds_knots:
      self.assertGreater(len(res), len(required_knots))
      for knot in required_knots:
        self.assertIn(knot, res)
    else:
      expected = np.unique(required_knots + [0, 116]).tolist()
      self.assertListEqual(res.tolist(), expected)

  def test_aks_hybrid_moderate_base_penalty_behavior(self):
    data = test_utils.sample_input_data_from_dataset(
        test_utils.random_dataset(
            n_geos=50,
            n_times=117,
            n_media_times=117,
            n_controls=2,
            n_media_channels=5,
        ),
        "non_revenue",
    )
    aks_obj = knots.AKS(data)

    required_knots_underfit = [10, 20]
    knot_locations_underfit = aks_obj.automatic_knot_selection(
        required_knots=required_knots_underfit
    ).knots
    for knot in required_knots_underfit:
      self.assertIn(knot, knot_locations_underfit)
    added_to_underfit = len(knot_locations_underfit) - len(
        required_knots_underfit
    )

    # A superset of the knots in the underfit case.
    required_knots_saturated = list(range(10, 32))
    knot_locations_saturated = aks_obj.automatic_knot_selection(
        required_knots=required_knots_saturated
    ).knots
    for knot in required_knots_saturated:
      self.assertIn(knot, knot_locations_saturated)
    added_to_saturated = len(knot_locations_saturated) - len(
        required_knots_saturated
    )

    # We expect at least as many knots to be added when there are few required
    # knots than when there are more required knots. This is because few knots
    # are likely to underfit the data, and thus more knots will be added to the
    # model.
    self.assertGreaterEqual(added_to_underfit, added_to_saturated)


class ComputeKnotRotationMatrixTest(parameterized.TestCase):
  """Tests for compute_knot_rotation_matrix and KnotInfo rotation properties."""

  def test_single_knot(self):
    weights = np.ones((1, 10), dtype=np.float32)
    q, norm_w = knots.compute_knot_rotation_matrix(weights)
    self.assertEqual(q.shape, (1, 1))
    self.assertEqual(q[0, 0], 1.0)
    self.assertAlmostEqual(norm_w, 10.0)

    # W^T b = norm_w * b_tilde_0
    b_tilde = np.array([2.5], dtype=np.float32)
    b = b_tilde @ q
    w = np.sum(weights, axis=-1)
    self.assertAlmostEqual(float(np.dot(w, b)), float(norm_w * b_tilde[0]))

  @parameterized.parameters(2, 3, 5, 10)
  def test_multiple_knots_orthonormality_and_decoupling(self, n_knots):
    n_times = 50
    knot_info = knots.get_knot_info(n_times=n_times, knots=n_knots)
    q = knot_info.rotation_matrix
    norm_w = knot_info.norm_w

    self.assertEqual(q.shape, (n_knots, n_knots))

    # Test Q is orthonormal: Q @ Q^T = I
    identity = np.eye(n_knots)
    np.testing.assert_allclose(q @ q.T, identity, atol=1e-5)

    # Test row 0 is unit vector u = W / ||W||_2
    w = np.sum(np.asarray(knot_info.weights), axis=-1)
    expected_norm_w = np.linalg.norm(w)
    self.assertAlmostEqual(norm_w, expected_norm_w, places=5)
    u = w / expected_norm_w
    np.testing.assert_allclose(q[0, :], u, atol=1e-5)

    # Test decoupling: W^T b = norm_w * b_tilde_0 for random b_tilde
    rng = np.random.default_rng(42)
    for _ in range(5):
      b_tilde = rng.standard_normal(size=(n_knots,))
      b = b_tilde @ q
      np.testing.assert_allclose(np.dot(w, b), norm_w * b_tilde[0], atol=1e-5)

  def test_individual_knots_can_be_negative_while_aggregate_positive(self):
    n_knots = 4
    n_times = 20
    knot_info = knots.get_knot_info(n_times=n_times, knots=n_knots)
    q = knot_info.rotation_matrix
    norm_w = knot_info.norm_w

    # Choose b_tilde_0 positive, but large fluctuations in other components
    b_tilde = np.array([1.0, -5.0, 3.0, -2.0], dtype=np.float64)
    b = b_tilde @ q

    # Total W^T b is positive because b_tilde_0 > 0
    w = np.sum(np.asarray(knot_info.weights), axis=-1)
    aggregate_baseline = np.dot(w, b)
    self.assertAlmostEqual(aggregate_baseline, norm_w * b_tilde[0], places=4)
    self.assertGreater(aggregate_baseline, 0.0)

    # But at least one knot is negative (capturing time effect dips)
    self.assertTrue(np.any(b < 0.0))

  def test_aligned_with_first_basis_vector_returns_identity(self):
    weights = np.eye(4, dtype=np.float32)
    time_weights = np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q, norm_w = knots.compute_knot_rotation_matrix(weights, time_weights)
    np.testing.assert_allclose(q, np.eye(4, dtype=np.float32))
    self.assertAlmostEqual(norm_w, 4.0)

  @parameterized.named_parameters(
      dict(
          testcase_name="all_zero_time_weights",
          time_weights=np.array([0.0, 0.0, 0.0], dtype=np.float32),
      ),
      dict(
          testcase_name="negative_time_weights",
          time_weights=np.array([1.0, -2.0, 1.0], dtype=np.float32),
      ),
  )
  def test_invalid_knot_weights_raises_value_error(self, time_weights):
    weights = np.eye(3, dtype=np.float32)
    with self.assertRaisesRegex(
        ValueError,
        "Weighted knot sums must be non-negative with a strictly positive L2"
        " norm",
    ):
      knots.compute_knot_rotation_matrix(weights, time_weights)


if __name__ == "__main__":
  absltest.main()
