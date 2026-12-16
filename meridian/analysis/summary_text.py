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

"""Defines text string constants used in the model outputs."""

import immutabledict
from meridian import constants as c

# Model results text.
MODEL_RESULTS_TITLE = 'Marketing Mix Modeling Report'

MODEL_FIT_CARD_ID = 'model-fit'
MODEL_FIT_CARD_TITLE = 'Model fit'
MODEL_FIT_INSIGHTS_FORMAT = """Model fit is a measure of how well your MMM fits
the data used to train the model. The best model for causal inference may differ
from the best fitting model, because causal inference models must also estimate
the unobserved baseline."""

EXPECTED_ACTUAL_OUTCOME_CHART_ID = 'expected-actual-outcome-chart'
EXPECTED_ACTUAL_OUTCOME_CHART_TITLE = 'Expected {outcome} vs. actual {outcome}'
EXPECTED_ACTUAL_OUTCOME_CHART_DESCRIPTION_FORMAT = """Note: The baseline represents the
expected {outcome} without any media execution. The shaded blue area represents
the 90% credible interval. Drag the chart to pan, scroll to zoom, and
double-click to reset the view."""

PREDICTIVE_ACCURACY_TABLE_ID = 'model-fit-statistics-table-chart'
PREDICTIVE_ACCURACY_TABLE_TITLE = 'Model fit metrics'
PREDICTIVE_ACCURACY_TABLE_DESCRIPTION = """Note: R-squared measures the amount
of variation in the data that is explained by the model. The closer it is to 1,
the better the model fit. MAPE measures the mean absolute percentage difference
between the expected and the actual. The closer it is to 0, the better the
model fit. wMAPE is MAPE weighted by the actual {outcome}."""

CHANNEL_CONTRIB_CARD_ID = 'channel-contrib'
CHANNEL_CONTRIB_CARD_TITLE = 'Channel contribution'
CHANNEL_CONTRIB_INSIGHTS_FORMAT = """Your channel contributions help you
understand what drove your {outcome}. {lead_channels} drove the most overall
{outcome}."""

CHANNEL_CONTRIB_BY_TIME_CHART_ID = 'channel-contrib-by-time-chart'
CHANNEL_CONTRIB_BY_TIME_CHART_TITLE = (
    'Contribution over time by baseline and marketing channels'
)
CHANNEL_CONTRIB_BY_TIME_CHART_DESCRIPTION = """Note: This chart shows the
estimated incremental {outcome} attributed to each channel and the baseline over
the selected time period. It helps visualize how contributions have changed.
Drag the chart to pan and scroll to zoom along the time axis, and double-click
to reset the view. Click a legend entry to hide or show that variable."""

CHANNEL_CONTRIB_RANK_CHART_ID = 'channel-contrib-rank-chart'
CHANNEL_CONTRIB_RANK_CHART_TITLE = (
    'Contribution rank over time by baseline and marketing channels'
)
CHANNEL_CONTRIB_RANK_CHART_DESCRIPTION = """Note: This chart shows the relative
rank of each channel's contribution, including the baseline, based on
incremental {outcome} at the end of each quarter. Rank 1 represents the highest
contribution."""
ZERO_CONTRIBUTION_LEGEND_LABEL = 'Zero contribution'

CHANNEL_DRIVERS_CHART_ID = 'channel-drivers-chart'
CHANNEL_DRIVERS_CHART_TITLE = 'Contribution by baseline and marketing channels'
CHANNEL_DRIVERS_CHART_DESCRIPTION = """Note: This graphic encompasses all of
your {outcome} drivers, but breaks down your marketing {outcome} by the baseline
and all channels."""

SPEND_OUTCOME_CHART_ID = 'spend-outcome-chart'
SPEND_OUTCOME_CHART_TITLE = (
    'Spend and {outcome} contribution by marketing channel'
)
SPEND_OUTCOME_CHART_DESCRIPTION = """Note: Return on investment is calculated by
dividing the {outcome} attributed to a channel by marketing costs."""

OUTCOME_CONTRIBUTION_CHART_ID = 'outcome-contribution-chart'
CONTRIBUTION_CHART_TITLE = 'Contribution by baseline and marketing channels'
OUTCOME_CONTRIBUTION_CHART_DESCRIPTION = """Note: This is a percentage breakdown
of all your {outcome}."""

PERFORMANCE_BREAKDOWN_CARD_ID = 'performance-breakdown'
PERFORMANCE_BREAKDOWN_CARD_TITLE = 'Return on investment'
PERFORMANCE_BREAKDOWN_INSIGHTS_FORMAT = """Your return on investment (ROI) helps
you understand how your marketing activities impacted your business objectives.
{lead_roi_channel} drove the highest ROI at {lead_roi_ratio:.1f}. For every {currency}1
you spent on {lead_roi_channel}, you saw {currency}{lead_roi_ratio:.2f} in revenue.
{lead_effectiveness_channel} had the highest effectiveness, which is your
incremental outcome per media unit. {lead_mroi_channel} had the highest marginal
ROI at {lead_mroi_channel_value:.2f}. {lead_cpik_channel} drove the lowest CPIK
at {currency}{lead_cpik_ratio:.2f}. For every KPI unit, you spent {currency}{lead_cpik_ratio:.2f}.
"""

ROI_EFFECTIVENESS_CHART_ID = 'roi-effectiveness-chart'
ROI_EFFECTIVENESS_CHART_TITLE = 'ROI vs. effectiveness'
ROI_EFFECTIVENESS_CHART_DESCRIPTION = """Note: Effectiveness measures the
incremental outcome generated per impression. A low ROI does not necessarily
imply low media effectiveness; it may result from high media cost, as positioned
in the upper-left corner of the chart. Conversely, a high ROI can coexist with
low media effectiveness and low media costs, as indicated in the bottom-right
corner of the chart. The diagonal section of the chart suggests that the ROI is
primarily influenced by media effectiveness. The size of the bubbles represents
the scale of the media spend."""

ROI_MARGINAL_CHART_ID = 'roi-marginal-chart'
ROI_MARGINAL_CHART_TITLE = 'ROI vs. marginal ROI'
ROI_MARGINAL_CHART_DESCRIPTION = """Note: Marginal ROI measures the additional
return generated for every additional dollar spent. It's an indicator of
efficiency of additional spend. Channels with a high ROI but a low marginal ROI
are likely in the saturation phase, where the initial investments have paid off,
but additional investment does not bring in as much return. Conversely, channels
that have a high ROI and a high marginal ROI perform well and continue to yield
high returns with additional spending. The size of the bubbles represents the
scale of the media spend."""

ROI_CHANNEL_CHART_ID = 'roi-channel-chart'
ROI_CHANNEL_CHART_TITLE_FORMAT = 'ROI by channel {ci}'

CPIK_CHANNEL_CHART_ID = 'cpik-channel-chart'
CPIK_CHANNEL_CHART_TITLE_FORMAT = 'CPIK by channel {ci}'
CPIK_CHANNEL_CHART_DESCRIPTION = """Note: CPIK (cost per incremental KPI) point
estimate is determined by the posterior median, whereas ROI point estimate is
determined by the posterior mean."""

ROI_OVER_TIME_CHART_ID = 'roi-over-time-chart'
ROI_OVER_TIME_CHART_TITLE_FORMAT = (
    'ROI by changepoint-defined time interval {ci}'
)
# The note of the ROI over time chart. `selected_times_note` is
# `ROI_OVER_TIME_SELECTED_TIMES_NOTE` when the 2-pager covers only some time
# periods, and empty otherwise.
ROI_OVER_TIME_CHART_DESCRIPTION_FORMAT = """Note: {selected_times_note}Only
channels with changepoints are shown. A channel's changepoints partition the
training period into time intervals; each flat step shows the time interval's
ROI and shaded credible interval, with vertical lines connecting consecutive
steps at changepoints. The ROI of an interval is the incremental outcome over
all geos in the interval's time periods, divided by the spend over the same
geos and time periods. Intervals without spend have no ROI and are left
blank."""
ROI_OVER_TIME_SELECTED_TIMES_NOTE = """This chart covers all time periods of the
training data, even when the rest of this card covers only the selected time
periods. """

RESPONSE_CURVES_CARD_ID = 'response-curves'
RESPONSE_CURVES_CARD_TITLE = 'Response curves'
RESPONSE_CURVES_INSIGHTS_FORMAT = """Your response curves depict the
relationship between marketing spend and the resulting incremental {outcome}."""
OPTIMAL_FREQUENCY_INSIGHTS_FORMAT = """Your optimal weekly frequency for
{rf_channel} is {opt_freq} to maximize ROI."""

RESPONSE_CURVES_CHART_ID = 'response-curves-chart'
RESPONSE_CURVES_CHART_TITLE = (
    'Response curves by marketing channel {top_channels}'
)
RESPONSE_CURVES_CHART_DESCRIPTION_FORMAT = """Note: The response curves are
constructed based on the historical flighting pattern and present the cumulative
incremental {outcome} from the total media spend over the selected time
period."""

OPTIMAL_FREQUENCY_CHART_ID = 'optimal-frequency-chart'
OPTIMAL_FREQUENCY_CHART_TITLE = '{metric} by weekly average frequency'
OPTIMAL_FREQ_CHART_DESCRIPTION = """Note: Optimal frequency is the recommended
average weekly impressions per user (# impressions / # reached users) that
maximizes ROI. When multiple channels have reach and frequency data, only the
channel with the highest spend will be displayed. The same chart can be viewed
for all other channels as described in "Optimize frequency" in the User
Guide."""


# Budget optimization texts.
OPTIMIZATION_TITLE = 'MMM Optimization Report'

SCENARIO_PLAN_CARD_ID = 'scenario-plan'
SCENARIO_PLAN_CARD_TITLE = 'Optimization scenario'
SCENARIO_PLAN_INSIGHTS_UNIFORM_SPEND_BOUNDS = """These are the estimated results
from a {scenario_type} budget scenario with a channel-level spend constraint of
-{lower_bound}% to +{upper_bound}% of the non-optimized spend."""
SCENARIO_PLAN_INSIGHTS_VARIED_SPEND_BOUNDS = """These are the estimated results
from a {scenario_type} budget scenario based on channel-level spend constraints
of the non-optimized spend."""
SCENARIO_PLAN_INSIGHTS_HISTORICAL_BUDGET = """The non-optimized spend for each
channel is equal to the historical spend during the period from {start_date} to
{end_date}."""
SCENARIO_PLAN_INSIGHTS_NEW_BUDGET = """The non-optimized spend for each channel
equals the total budget allocated based on the proportion of historical spend
for each channel during the period from {start_date} to {end_date}."""


NON_OPTIMIZED_BUDGET_LABEL = 'Non-optimized budget'
OPTIMIZED_BUDGET_LABEL = 'Optimized budget'
FIXED_BUDGET_LABEL = 'Fixed'
FLEXIBLE_BUDGET_LABEL = 'Flexible'
NON_OPTIMIZED_ROI_LABEL = 'Non-optimized ROI'
OPTIMIZED_ROI_LABEL = 'Optimized ROI'
NON_OPTIMIZED_CPIK_LABEL = 'Non-optimized CPIK'
OPTIMIZED_CPIK_LABEL = 'Optimized CPIK'
NON_OPTIMIZED_INC_OUTCOME_LABEL = 'Non-optimized incremental {outcome}'
OPTIMIZED_INC_OUTCOME_LABEL = 'Optimized incremental {outcome}'

BUDGET_ALLOCATION_CARD_ID = 'budget-allocation'
BUDGET_ALLOCATION_CARD_TITLE = 'Recommended budget allocation'
BUDGET_ALLOCATION_INSIGHTS = """You can see the channel-level budget shifts and
the performance lift after optimization."""

SPEND_DELTA_CHART_ID = 'spend-delta-chart'
SPEND_DELTA_CHART_TITLE = 'Change in optimized spend for each channel'
SPEND_DELTA_CHART_INSIGHTS = """Note: Each bar represents the change in
optimized spend for a channel. Negative values indicate a decrease in spend
while positive values indicate an increase from your non-optimized spend."""

SPEND_ALLOCATION_CHART_ID = 'spend-allocation-chart'
SPEND_ALLOCATION_CHART_TITLE = 'Optimized budget allocation'

OUTCOME_DELTA_CHART_ID = 'outcome-delta-chart'
OUTCOME_DELTA_CHART_TITLE = (
    'Optimized incremental {outcome} across all channels'
)
OUTCOME_DELTA_CHART_INSIGHTS_FORMAT = """Note: The "non_optimized" bar presents the
incremental {outcome} before optimization, and the subsequent bars represent the
change in incremental {outcome} for each channel based on the optimal spend
level. The final bar labeled "optimized" shows the total incremental {outcome}
after optimization."""

SPEND_ALLOCATION_TABLE_ID = 'spend-allocation-table'

OPTIMIZED_RESPONSE_CURVES_CARD_ID = 'optimized-response-curves'
OPTIMIZED_RESPONSE_CURVES_CARD_TITLE = 'Response curves with optimized spend'
OPTIMIZED_RESPONSE_CURVES_INSIGHTS_FORMAT = """These response curves depict the
relationship between marketing spend and the resulting incremental {outcome} and
show the optimal spend amount for each channel that maximizes the total
incremental {outcome} while staying within the channel-level spend
constraints."""

OPTIMIZED_RESPONSE_CURVES_CHART_ID = 'optimized-response-curves-chart'
OPTIMIZED_RESPONSE_CURVES_CHART_TITLE = 'Optimized response curves'

# Model health card texts.
MODEL_HEALTH_CARD_ID = 'model-health-summary-card'
MODEL_HEALTH_CARD_TITLE = 'Model health summary card'

# Visualizer-only plot titles.
PRIOR_POSTERIOR_DIST_CHART_TITLE = 'Prior vs Posterior Distributions'
RHAT_BOXPLOT_TITLE = 'R-hat Convergence Diagnostic'
ADSTOCK_DECAY_CHART_TITLE = 'Adstock Decay of Effectiveness Over Time'
HILL_SATURATION_CHART_TITLE = 'Hill Saturation Curves'


# Plot labels.
CHANNEL_LABEL = 'Channel'
CI_LOW_LABEL = 'CI Low'
CI_HIGH_LABEL = 'CI High'
SPEND_LABEL = 'Spend'
ROI_LABEL = 'ROI'
CPIK_LABEL = 'CPIK'
KPI_LABEL = 'KPI'
REVENUE_LABEL = 'Revenue'
KNOT_LOCATIONS_LABEL = 'Knot locations'
INC_REVENUE_LABEL = 'Incremental revenue'
INC_OUTCOME_LABEL = 'Incremental outcome'
INC_KPI_LABEL = 'Incremental KPI'
OPTIMIZED_SPEND_LABEL = 'Optimized spend'
NONOPTIMIZED_SPEND_LABEL = 'Non-optimized spend'
CURRENT_SPEND_LABEL = 'Current spend'
RESPONSE_CURVES_LABEL = 'Response curves'
HILL_SHADED_REGION_RF_LABEL = 'Relative Distribution of Average Frequency'
HILL_SHADED_REGION_MEDIA_LABEL = (
    'Relative Distribution of Media Units per Capita'
)
HILL_X_AXIS_MEDIA_LABEL = 'Media Units per Capita'
HILL_X_AXIS_RF_LABEL = 'Average Frequency'
HILL_Y_AXIS_LABEL = 'Hill Saturation Level'
EXPECTED_ROI_LABEL = 'Expected ROI'
OPTIMAL_FREQ_LABEL = 'Optimal Frequency'
TIME_PERIOD_LABEL = 'Time period'
EXPECTED_LABEL = 'Expected'
ACTUAL_LABEL = 'Actual'
BASELINE_LABEL = 'Baseline'

# Table contents.
DATASET_LABEL = 'Dataset'
R_SQUARED_LABEL = 'R-squared'
MAPE_LABEL = 'MAPE'
WMAPE_LABEL = 'wMAPE'
TRAINING_DATA_LABEL = 'Training Data'
TESTING_DATA_LABEL = 'Testing Data'
ALL_DATA_LABEL = 'All Data'

# Summary metrics table columns.
PCT_IMPRESSIONS_COL = '% impressions'
PCT_SPEND_COL = '% spend'
PCT_CONTRIBUTION_COL = '% contribution'
INC_OUTCOME_COL = 'incremental outcome'
INC_KPI_COL = 'incremental KPI'

# Labels of the columns of metrics and charts, keyed by column name
# (e.g. `constants.PCT_OF_SPEND`).
COLUMN_LABELS = immutabledict.immutabledict({
    c.TIME: TIME_PERIOD_LABEL,
    c.CHANNEL: CHANNEL_LABEL,
    c.SPEND: SPEND_LABEL,
    c.PCT_OF_IMPRESSIONS: PCT_IMPRESSIONS_COL,
    c.PCT_OF_SPEND: PCT_SPEND_COL,
    c.PCT_OF_CONTRIBUTION: PCT_CONTRIBUTION_COL,
    c.ROI: ROI_LABEL,
    c.CPIK: CPIK_LABEL,
    c.CI_LO: CI_LOW_LABEL,
    c.CI_HI: CI_HIGH_LABEL,
    c.EXPECTED: EXPECTED_LABEL,
    c.ACTUAL: ACTUAL_LABEL,
    c.BASELINE: BASELINE_LABEL,
})
