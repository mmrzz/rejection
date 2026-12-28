# Milestone 1 — Ride Outcome Prediction Plan

I reviewed [target.md](target.md), [data_dictionary.csv](datasets/data_dictionary.csv), and the available training, testing, and historical datasets.

My recommendation is to approach this as a **feature-engineering-driven multiclass classification problem, using CatBoost as the primary model, temporal cross-validation, and explicit Macro F1 optimization.**

I expect the biggest improvements to come from extracting behavioral information from the historical datasets and optimizing the final classification decisions.

## 1. Understanding the dataset

### Available data

| File | Records | Purpose |
|---|---:|---|
| `train.csv` | 218,400 | Labeled rides |
| `test.csv` | 33,600 | Unlabeled rides |
| `driver_daily.csv` | 7,812,000 | Driver behavioral history |
| `passenger_daily.csv` | 7,812,000 | Passenger behavioral history |
| `sample_submission.csv` | 33,600 | Submission template |
| `data_dictionary.csv` | 36 definitions | Feature descriptions |

The historical datasets contain exactly enough records for 31 observations per ride across training and testing combined. We should verify individual ride coverage during data validation.

### Target distribution

I checked the actual training labels.

| Target | Count | Percentage |
|---|---:|---:|
| `FINISHED` | 174,980 | 80.12% |
| `PASSENGER_CANCELED` | 22,003 | 10.07% |
| `DRIVER_CANCELED` | 21,417 | 9.81% |

This is a significantly imbalanced classification problem.

A model that always predicts `FINISHED` would achieve approximately:

- **Accuracy:** 80.12%
- **Macro F1:** 0.297

Because Macro F1 gives equal importance to every class, correctly identifying the two cancellation classes will be particularly important.

### Temporal structure

| Dataset | Start | End | Duration |
|---|---|---|---:|
| Training | August 29, 2026 | November 27, 2026 | 91 days |
| Testing | November 28, 2026 | December 11, 2026 | 14 days |

The test set represents the immediately following two weeks. Our validation strategy should reproduce this structure.

The data also covers eight cities, with Tehran accounting for approximately 54.8% of all rides.

---

## 2. Research and testable predictions

**Maximize Macro F1 on future rides.** Use research to choose experiments. Keep features based on their performance across time periods. These sources cover different markets and do not establish which features improve our score.

- DiDi identifies long pickup distances and long estimated waits as common issues after assignment. Test whether pickup effort matters more for short or low-priced trips. [DiDi dispatch study](https://tonyzqin.wordpress.com/wp-content/uploads/2020/11/inte.2020.1047.pdf)
- A study using DiDi data models cancellations in terms of competing transportation options. Our related hypothesis is that a quick assignment may encourage a passenger to try again for a closer driver. [Customer cancellation study](https://www.sciencedirect.com/science/article/pii/S2352146519300535)
- Grab reported reductions of up to two percentage points in cancellations from communication experiments. Chat occurs after assignment. Test whether forward dispatch, area familiarity and pickup distance help predict coordination difficulties using information available at assignment. [Grab experiments](https://engineering.grab.com/experiment-chat-booking-cancellations)
- Uber documents how a driver can cancel after a passenger fails to appear. Our dictionary explicitly includes no-shows in the driver class. Test both parties’ after-arrival histories. [Uber waiting policy](https://help.uber.com/driving-and-delivering/article/calculating-wait-time-fees?nodeId=7f41997f-a853-46ae-8001-8ab9dee504b0) · [Data dictionary](datasets/data_dictionary.csv)

| Passenger cancellation hypotheses | Driver cancellation hypotheses |
|---|---|
| Long pickup ETA | Long pickup distance |
| Quick assignment followed by long pickup ETA | Unattractive trip characteristics |
| Better alternatives nearby | Unfamiliar pickup area |
| Passenger cancellation history | Driver cancellation history |
| Forward dispatch delays | Low historical offer acceptance |
| Worse service than usual | Unusual trip distance |
| Passenger impatience | Passenger no-show risk |

These are hypotheses to validate through exploratory analysis.

### Assignment wait and pickup ETA

**Keep these features separate. Never sum them, including their percentile ranks.** Assignment wait has already elapsed. Pickup ETA estimates the time the passenger still faces. A quick match may suggest that replacing the driver is easy.

For example, with a seven-minute pickup ETA, a passenger matched in 30 seconds may be more willing to cancel than one who waited eight minutes. These times illustrate the hypothesis. The dataset provides standardized values.

Test this with a grid of within-city assignment-wait and pickup-ETA percentiles. Show ride counts and passenger cancellation rates in every cell. Within comparable ETA bands, compare short and long assignment waits, then check whether the pattern holds across cities, hours and passenger cancellation histories. Allow either direction in the model.

---

## 3. Feature engineering strategy

This is where I would invest most of the experimentation effort.

### 3.1. Ride-level features

Exclude `ride_id` and `previous_request_outcome` from all current model inputs. Section 4 defines when a previous cancellation would qualify.

Develop additional features in the following groups.

| Group | Proposed features |
|---|---|
| Temporal | Hour, weekday, weekend, rush hour, time of day |
| Geographical | Origin, destination, origin-destination pair, same-cell indicator |
| Dispatch | Forward dispatch, repeated offers, response time interactions |
| Passenger | Account age and historical behavior |
| Driver | Tenure, origin familiarity |
| Trip | Distance, duration, destination count, relative price |
| Pickup | Pickup distance, pickup ETA, assignment wait interactions |

The H3 locations also provide opportunities to derive:

- Geographic distance between origin and destination cell centers.
- Parent H3 cells at lower resolutions.
- Neighborhood-level popularity.
- Route frequency.
- Historical cancellation rates by area and route.

Target-derived geographical aggregates must use historical training labels only, with appropriate smoothing and leakage prevention.

### 3.2. Understanding standardized numerical features

The dictionary states that several features are standardized independently per city, including price, distance, duration and pickup ETA.

This affects which mathematical operations are meaningful.

For example, directly dividing standardized price by standardized trip distance would produce an unreliable price-per-kilometer feature. Values can be negative or close to zero.

I would prioritize:

- Within-city percentiles.
- Deviations from historical averages on matching scales.
- Relative rankings.
- Interactions between standardized features.
- Expected price residuals given trip characteristics.

These can capture unusual ride conditions without assuming access to the original physical units.

---

### 3.3. Alternatives and trip attractiveness

| Hypothesis | Feature experiment |
|---|---|
| A closer driver may be available | Compare pickup ETA and assignment wait separately with typical values for the origin and hour. Test a fast match paired with an unusually slow pickup. |
| Pickup effort is high for the trip | Compare pickup distance and trip distance percentiles, then pickup ETA and trip duration percentiles. |
| The fare is unusual | Subtract the fare predicted from city, route, time, duration and distance from the observed standardized fare. |
| The destination offers few follow-up rides | Measure historical pickup frequency near the destination by hour. Treat sampled activity as an imperfect proxy for opportunity. |
| The driver hesitated | Combine repeated offers to the accepting driver with response time relative to that driver’s average and historical acceptance rate. |

Build local statistics and fare predictions from earlier rides only. Use broader areas or city averages for sparse cells and handle `OTHER` separately. Apply the same rules to training rows and future predictions.

## 4. Historical behavior — the most promising feature group

### Full history and the immediate retry rule

Use all 31 available windows for each passenger and driver. They summarize approximately 60 days and cannot recover individual trip sequences or lifetime histories.

Use the last request separately only when it ended in passenger or driver cancellation and the next request followed within 15 minutes. Compare 10- and 15-minute cutoffs if precise timestamps become available. Measure from cancellation to the new request, before assignment.

The current data gives only a same-day outcome, hourly assignment time and random ride IDs. It cannot verify this interval. Omit the previous outcome and all derived retry indicators from current experiments. Retain the supplied aggregate histories.

### After-arrival cancellations

Test passenger and driver after-arrival rates separately and together. They may capture no-shows and other pickup failures. Count cases where the after-arrival rate exceeds the overall driver cancellation rate, as seen in the first driver record. Check rounding and denominator consistency before deriving a before-arrival rate. Use the supplied rates separately if discrepancies remain unexplained.

The two historical datasets are particularly interesting.

Each ride has 31 observations, where each observation describes a rolling 30-day window.

| `days_before` | Approximate observation period |
|---:|---|
| 0 | Last 30 days until assignment |
| 1 | 31 days ago until 1 day ago |
| 7 | 37 days ago until 7 days ago |
| 14 | 44 days ago until 14 days ago |
| 30 | 60 days ago until 30 days ago |

This effectively provides information spanning approximately **60 days of behavioral history**.

Adjacent observations overlap by 29 days, so they are highly dependent. A change between consecutive observations reflects activity entering and leaving the rolling window.

I recommend developing four groups of historical features.

### Group A — Current behavioral profile

Extract all available values at `days_before = 0`.

For passengers:

- Passenger cancellation rate.
- Driver cancellation rate experienced by the passenger.
- Driver cancellation after arrival rate.
- Average pickup ETA.
- Average assignment wait.

For drivers:

- Passenger cancellation rate.
- Driver cancellation rate.
- Cancellation after arrival rate.
- Average pickup ETA.
- Average trip distance.
- Average response time.
- Offer acceptance rate.

These should form the first historical baseline.

### Group B — Behavioral trends

Calculate changes in behavioral metrics over time.

- Current value minus value 1 day ago.
- Current value minus value 3 days ago.
- Current value minus value 7 days ago.
- Current value minus value 14 days ago.
- Current value minus value 30 days ago.
- Trend slope across the observation windows.

For example, consider two drivers with the same current cancellation rate.

| Driver | 30 days ago | 14 days ago | Today |
|---|---:|---:|---:|
| A | 5% | 12% | 20% |
| B | 35% | 27% | 20% |

Their current cancellation rates are identical, but their behavioral trajectories are quite different.

The model may benefit from learning that distinction.

### Group C — Behavioral stability and activity

For each historical metric, calculate:

- Mean and median.
- Standard deviation.
- Minimum and maximum.
- Range.
- Number of distinct values.
- Number of changes.
- Mean absolute change.
- Number of missing observations.
- Time since the last observed change.
- Length of consecutive missing or unchanged windows.

Missing values deserve special attention because the dictionary gives them behavioral meaning.

For example, a missing cancellation rate indicates no rides in that observation window. A zero cancellation rate indicates rides occurred without cancellations.

We should preserve this distinction.

The historical values are also rounded to steps of 0.01. Changes in these values may provide approximate information about activity levels and the reliability of rates, which should be investigated experimentally.

### Group D — Current ride versus historical expectations

**This is one of my highest-priority feature groups.**

The dictionary explicitly confirms that several historical averages share the same scale as their corresponding ride features.

This allows us to measure how unusual the current ride is for the assigned driver and passenger.

| Proposed feature | Calculation |
|---|---|
| Passenger pickup ETA deviation | Current pickup ETA − passenger average ETA |
| Passenger wait deviation | Current assignment wait − passenger average wait |
| Driver pickup ETA deviation | Current pickup ETA − driver average ETA |
| Driver trip distance deviation | Current trip distance − driver average distance |
| Driver response deviation | Current response time − driver average response time |
| Pickup expectation difference | Passenger average ETA − driver average ETA |

A pickup ETA might be normal for one passenger and unusually high for another. These features allow the model to capture that personalized context.

---

## 5. Passenger-driver interaction features

The prediction concerns a specific pairing of a passenger and a driver.

I would explicitly investigate interactions between their historical behaviors.

Examples include:

- Passenger cancellation rate × driver's experienced passenger cancellation rate.
- Driver cancellation rate × passenger's experienced driver cancellation rate.
- Passenger after-arrival cancellation rate × driver after-arrival cancellation rate.
- Forward dispatch × passenger pickup ETA deviation.
- Driver familiarity × pickup distance.
- Driver offer acceptance rate × trip distance deviation.
- Passenger historical cancellation rate × current assignment wait.
- Passenger account age × passenger history availability.

Tree-based models can discover many interactions automatically. We should retain manually constructed interactions when validation demonstrates a consistent improvement.

---

## 6. Validation strategy

**Use expanding-window temporal cross-validation.**

A random train-validation split could give an optimistic assessment because the actual test set comes from a future period.

I recommend the following structure.

| Fold | Training period | Validation period |
|---|---|---|
| 1 | Aug 29 – Oct 2 | Oct 3 – Oct 16 |
| 2 | Aug 29 – Oct 16 | Oct 17 – Oct 30 |
| 3 | Aug 29 – Oct 30 | Oct 31 – Nov 13 |
| Final holdout | Aug 29 – Nov 13 | Nov 14 – Nov 27 |
| Final training | Aug 29 – Nov 27 | Test predictions |

Every validation period covers 14 days, matching the test horizon and weekday composition.

Use the first three folds for experimentation and preserve the final holdout for an independent assessment of the selected approach.

For every experiment, record:

- Macro F1.
- F1 for each class.
- Precision and recall for each class.
- Confusion matrix.
- Predicted class distribution.
- Performance by city.
- Performance variation across folds.
- Multiclass log loss as a secondary probability-quality metric.

### Leakage prevention

We should enforce the following rules throughout development:

- Use `ride_id` exclusively for joining and tracking records.
- Aggregate historical data into one feature row per ride.
- Fit learned preprocessing using the training portion of each fold.
- Compute target-based aggregates using strictly earlier available labels.
- Respect the hourly timestamp resolution when calculating historical aggregates.
- Keep the final holdout isolated from feature and threshold selection.

The supplied `days_before = 0` data is appropriate to use because the dictionary defines it as information available until assignment.

---

## 7. Model selection

I would approach modeling in the following order.

| Priority | Model | Purpose |
|---|---|---|
| 1 | CatBoost | Primary model for mixed categorical and numerical data |
| 2 | LightGBM | Complementary gradient boosting model |
| 3 | XGBoost | Additional model diversity |
| 4 | Two-stage CatBoost | Alternative classification structure |
| 5 | Temporal neural network | Experimental use of historical sequences |

### Primary model — CatBoost

CatBoost is my preferred starting point because the dataset contains:

- Mixed numerical and categorical features.
- High-cardinality geographical categories.
- Meaningful missing values.
- Complex nonlinear interactions.
- A moderate number of training examples.

I would begin with a standard multiclass objective and compare unweighted, moderately weighted and automatically balanced training.

### Alternative model — Two-stage classification

An interesting alternative is to decompose the problem into two binary classification tasks.

```mermaid
flowchart TD
    A[Assigned ride] --> B[Model 1: Will the ride be canceled?]
    B --> C[FINISHED]
    B --> D[Cancellation]
    D --> E[Model 2: Who cancels?]
    E --> F[PASSENGER_CANCELED]
    E --> G[DRIVER_CANCELED]
```

The first model learns general cancellation risk.

The second model specializes in distinguishing passenger and driver cancellations, using an almost balanced subset of approximately 43,420 canceled rides.

We should combine their probabilities into three outcome probabilities before making the final decision. This avoids forcing an irreversible decision at the first stage.

I would evaluate this approach alongside the direct multiclass model and consider combining them.

### One-versus-rest classifiers

Train one binary model per outcome. Compare their scores alone and blended with multiclass predictions. Learn blend weights and decision multipliers on development predictions only, then freeze them before the holdout.

### Neural networks

The 31 historical observations make temporal models worth exploring eventually, including:

- One-dimensional CNNs.
- GRUs.
- Small temporal transformers.

However, the extensive overlap between historical windows makes engineered statistical features a strong starting point. I would prioritize neural networks only after establishing a competitive boosting baseline.

---

## 8. Macro F1 optimization

This deserves a dedicated development stage.

A multiclass model typically returns three probabilities and selects the largest one. That decision rule can favor the majority class excessively for this metric.

Consider an illustrative prediction.

| Outcome | Predicted probability |
|---|---:|
| FINISHED | 0.55 |
| PASSENGER_CANCELED | 0.35 |
| DRIVER_CANCELED | 0.10 |

The default prediction is `FINISHED`.

However, a decision rule optimized for Macro F1 might favor `PASSENGER_CANCELED` in this situation.

I recommend learning class-specific probability multipliers from out-of-fold predictions:

\[
\hat{y} = \arg\max_k \left(w_k P(y=k \mid x)\right)
\]

Fix the `FINISHED` multiplier at 1 and optimize the remaining two multipliers.

We should compare four configurations:

1. Standard multiclass training with default decisions.
2. Class-weighted training with default decisions.
3. Standard training with optimized probability multipliers.
4. Class-weighted training with optimized probability multipliers.

Tune these decisions using development folds and evaluate the frozen configuration on the final holdout.

This could produce a meaningful improvement without changing the underlying model.

---

## 9. Experiment roadmap

Each experiment should introduce a measurable change so we can identify where performance comes from.

| Experiment | Description |
|---|---|
| E0 | Majority-class baseline |
| E1 | CatBoost using eligible ride features from section 3.1 |
| E2 | Add temporal and geographical features |
| E3 | Add current passenger history |
| E4 | Add current driver history |
| E5 | Add historical trends and stability |
| E6 | Add current ride versus historical deviations |
| E6a | Test the incremental value of both parties’ after-arrival features by removing them together and individually |
| E6b | Add local assignment and pickup deviations and test the quick-match, long-ETA interaction |
| E6c | Test relative pickup effort, fare residuals and destination activity one group at a time |
| E6d | Test driver hesitation and pickup coordination interactions |
| E7 | Add passenger-driver interactions |
| E8 | Add leakage-safe geographical aggregates |
| E9 | Compare class weighting and decision optimization |
| E10 | Hyperparameter optimization |
| E11 | Compare LightGBM, two-stage classification and one-versus-rest models separately |
| E12 | Probability ensemble and final decision optimization |
| E13 | Independent temporal holdout evaluation |

We should also perform feature-group ablation after building the strongest candidate to identify redundant or harmful feature groups.

---

## 10. Recommended technology stack

| Component | Technology |
|---|---|
| Data processing | Polars |
| Intermediate storage | Parquet |
| Numerical operations | NumPy |
| Primary modeling | CatBoost |
| Secondary modeling | LightGBM, XGBoost |
| Evaluation | Scikit-learn |
| Hyperparameter optimization | Optuna |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn |

Polars and Parquet should make processing the combined 15.6 million historical records efficient and reproducible.

The final modeling table should contain 252,000 rows, with one row per ride, divided into training and testing subsets.

---

## 11. Project milestones

| Milestone | Deliverable |
|---|---|
| **1. Problem understanding and planning** | **Current milestone** |
| 2. Data auditing and EDA | Data quality report, distributions, behavioral analysis, temporal drift |
| 3. Validation and baseline | Reproducible temporal evaluation and baseline scores |
| 4. Feature engineering | Reusable ride, historical and interaction feature pipeline |
| 5. Model development | Comparative experiment results and selected models |
| 6. Macro F1 optimization | Optimized classification decisions and ensemble |
| 7. Final evaluation | Independent holdout results and error analysis |
| 8. Submission | Validated UTF-8 CSV containing exactly 33,600 predictions |

---

## 12. What I would investigate first in Milestone 2

Before training any model, I would prioritize answering these questions:

1. Does every ride have exactly 31 unique historical observations for both parties?
2. How much does cancellation probability vary by city, hour and weekday?
3. At similar pickup ETAs, do passengers who matched quickly cancel more often? Does this vary with historical behavior?
4. How strongly do historical cancellation rates correlate with current outcomes?
5. How frequently are historical values missing, and what are the corresponding outcome distributions?
6. Do changes in historical behavior provide additional predictive information?
7. Are there systematic distribution shifts between training and testing?
8. How often do origin, destination and route categories appear exclusively in testing?
9. How much predictive information comes from personalized pickup ETA and assignment wait deviations?
10. Are there suspiciously predictive features or unexpected data-generation artifacts?

## Final recommendation

My initial priority ranking for potential improvements would be:

| Priority | Area | Expected potential |
|---|---|---|
| 1 | Passenger and driver behavioral history | Very high |
| 2 | Macro F1 decision optimization | Very high |
| 3 | Personalized ride deviations | High |
| 4 | Historical behavioral trends | High |
| 5 | Local alternatives, driver hesitation and relative pickup effort | High |
| 6 | Geographical and temporal features | Medium–high |
| 7 | Model ensembling | Medium |
| 8 | Hyperparameter tuning | Medium |
| 9 | Deep learning | Experimental |

These rankings are hypotheses based on the dataset structure. Establishing their actual value requires controlled validation experiments.

**The proposed primary solution is CatBoost with engineered behavioral features, expanding-window temporal validation, and out-of-fold Macro F1 decision optimization.**

I would establish that solution first, then investigate more sophisticated models based on the remaining classification errors.

Milestone 1 is complete. The next milestone is data auditing and exploratory analysis.
