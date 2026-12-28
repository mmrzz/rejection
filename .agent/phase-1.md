# Phase 1 — First Kaggle baseline for ride outcomes

## 1. What the first run must tell us

Predict the outcome at driver assignment. Optimize **Macro F1**, the average of three class F1 scores with equal weight. The first run should answer five questions.

1. How well can ride information alone predict each outcome?
2. What do the latest passenger and driver profiles, their longer histories and personalized comparisons each add?
3. How much does changing the final decision rule help, with the underlying model held fixed?
4. Which errors cost us the most, how often do they occur, and do they recur in later weeks?
5. When pickup ETA is similar, are passengers who matched quickly more likely to cancel? Does the model capture that pattern?

**Build one self-contained notebook named `phase_1_baseline.ipynb` in the subsequent implementation task.** The owner will upload and run it on Kaggle. This document specifies that future work. The broader [project roadmap](../plan.md) lists later experiments. The [prediction objective](../target.md) and [data dictionary](../datasets/data_dictionary.csv) define the data contract.

Deliver a reproducible development benchmark, a small feedback archive for discussion, reusable prediction files, and one upload-ready submission. A low score is a valid result. No score threshold or earlier guess is an acceptance criterion.

### What the owner does on Kaggle

1. Attach the six CSVs in section 3, or attach the original training ZIP and the other three CSVs. Preserve filenames. Folder names can vary.
2. Open the notebook, choose CPU, leave internet disabled and run all cells from a fresh session. The default must perform the complete run without manual steps between cells.
3. Check the last cell for **COMPLETE**. Save the executed notebook version and its outputs. Download `phase1_feedback.zip` and send that file back for the improvement review. If upload is inconvenient, paste `report.md` first.
4. Keep `phase1_reuse.zip` for later experiments. Only `submission.csv` goes to the competition. Submission is manual.
5. On failure, return the failing cell name and `phase1_failure.txt` or the displayed error if the notebook cannot write a file.

### Scope decisions

Use CPU CatBoost, fixed settings, five nested feature sets and one deterministic decision search. Reserve **November 14–27** for a future independent evaluation after development. Phase 1 reports development scores only. The submission fit can use all labeled rides after decisions are frozen. Section 8 explains how to preserve the holdout for future evaluation.

Defer class-weight experiments, auxiliary fare models, geographical target statistics, manual interaction searches, full ablations, alternative learners and ensembles. They need a stable comparison point first.

## 2. Notebook layout and execution contract

Use numbered Markdown headings followed by cells that perform exactly one stage. Each heading should explain the question, expected output and meaning of failure in plain language. Keep configuration in one place. Share the same feature construction, prediction, scoring and decision routines across all folds and the final fit.

| Cell group | Responsibility | Required visible output |
|---|---|---|
| 01 | Environment, settings and input discovery | Versions, CPU count, seed, resolved paths and run ID |
| 02 | Load ride tables and validate keys | Counts, date ranges and integrity status |
| 03 | Audit and reduce passenger history, then driver history | Coverage, missingness and anomaly counts |
| 04 | Build feature sets, verify joins and contracts | Ordered feature counts, examples of checked calculations |
| 05 | Define time splits and descriptive diagnostics | Fold sizes, development class mix and wait/ETA grid |
| 06 | Train the fixed experiment matrix | One progress row per fit, elapsed time and saved checkpoint |
| 07 | Tune decisions forward in time and select a configuration | Comparison table, chosen settings and selection reason |
| 08 | Diagnose development errors and freeze specification | Confusion tables, recurring weaknesses and frozen manifest |
| 09 | Refit once and predict test rides | Final fit size, duration and predicted class shares |
| 10 | Verify submission, package results and summarize | Completion status, file paths and next experiment |

- Use Python, Polars for CSV reduction, NumPy for arrays, pandas for the compact CatBoost input if needed, CatBoost, scikit-learn and Matplotlib. Use the standard library for paths, timing, checksums and packaging. Detect missing dependencies together before reading large files. Show exact missing package names. Avoid network installation, external APIs, credentials and imports from the local repository.
- Set seed 42 for all random operations. Use at most four available CPU threads per fit. Train sequentially. Record Python and package versions, settings, UTC start time, durations, peak process memory when available and all input file SHA-256 digests. Hash CSV contents, including decompressed archive members.
- Read from `/kaggle/input` by default. Allow an optional explicit path per input in the settings cell. Use `/kaggle/working/phase1/<run_id>/` for this run, with a unique UTC timestamp and a settings fingerprint. Print the absolute output directory. Never pick up outputs from another run implicitly.
- Save each completed stage atomically via a temporary file followed by rename. Record stage, experiment, fold, elapsed time and status in `progress.csv`. On failure write the stage, input or fit involved, expected and actual values, exception and traceback to `phase1_failure.txt`, then raise the error. A failed run must never display COMPLETE or publish a partial submission.
- Allow explicit resume from a prior checkpoint directory. Default to a fresh run. Reuse a completed fit only when input digests, notebook implementation revision, package versions, model settings, feature definitions and order, class order, fold dates and ID lists match. Verify file checksums and probability checks again. Recompute missing or invalid fits and all downstream summaries. Document how to attach saved checkpoints as a Kaggle input and set the resume path. Never resume from notebook variables alone.

## 3. Input discovery and hard checks

Search recursively by exact basename. Prefer a single loose CSV over its archived equivalent. If a training file is absent, read that member from `wss_training_data.zip`. Its three members are at the archive root. Read only the named members and stage them in a run-specific scratch directory if needed. Avoid reading both copies. On ambiguous loose matches or multiple candidate archives, list the matching paths and require the corresponding override. Exclude the resume directory from discovery.

| Input | Data rows | Required structure |
|---|---:|---|
| `train.csv` | 218,400 | 20 columns including target, Aug 29–Nov 27, 2026 |
| `test.csv` | 33,600 | Same 19 predictor and metadata columns, Nov 28–Dec 11, 2026 |
| `sample_submission.csv` | 33,600 | Exactly ride_id and target in that order |
| `passenger_daily.csv` | 7,812,000 | ride_id, days_before and five metrics |
| `driver_daily.csv` | 7,812,000 | ride_id, days_before and seven metrics |
| `data_dictionary.csv` | 36 | table, column, type and description |

Use the dictionary to validate names by table, including the train-only target. Reject duplicate headers, missing or extra fields, malformed CSV records and failed type conversions. Read the dictionary with quoted-field support. Treat the sample target column as formatting material only. Never use it to fit, score or supply missing predictions.

### Mandatory checks before fitting

- Read IDs and H3 values as strings, preserving leading zeros. Require unique, nonempty IDs in each ride table and sample. Train and test IDs must be disjoint, their union must have 252,000 IDs, and sample and test sets must match exactly. Preserve sample row position separately.
- Parse assignment time as local Tehran wall time. Check exact date endpoints, all expected calendar days and zero minutes and seconds. Use calendar dates, never file order, to split rides. Use chronological order then ride ID for deterministic ordering within each split.
- Require the three exact training labels with no blanks. For this release verify totals of 174,980 FINISHED, 22,003 PASSENGER_CANCELED and 21,417 DRIVER_CANCELED. This global integrity check is the only use of reserved labels before the final fit. Never derive decision weights or class priors from these counts.
- Parse explicit True and False values as 1 and 0. Reject unexpected nonempty Boolean tokens. Require positive integral destination and offer counts when present. Reject infinite numbers. Preserve empty numerical fields as missing. Log missingness before any replacement.
- For each history table separately, reject unknown or missing ride IDs, noninteger offsets, offsets outside 0–30 and duplicate ID/offset pairs. Require exactly 31 distinct offsets for **every** ride across both splits. Check both directions of ID coverage. A correct total alone cannot establish this.
- On violations report the offending counts and up to five examples. Never fix broken keys by dropping rows, averaging duplicates or filling absent windows.

### Warnings to quantify and retain

Report missing fields, unseen categories, negative standardized values, rare destinations and any cancellation rates outside 0–1. Flag suspicious rates for review, preserve supplied finite values and never clip them silently. The driver offer acceptance metric is standardized and can legitimately be negative.

For each history table count rows with both driver cancellation metrics observed, rows where after-arrival exceeds total, affected rides, maximum excess and counts by offset. Separate excess up to 0.01 from larger discrepancies, allowing numerical tolerance of 0.000001. The supplied driver example at ID `000053ae02123831`, offset 0, has total 0.00 and after-arrival 0.01. Keep both fields. Avoid deriving a before-arrival rate or assigning a no-show label.

## 4. Build one row per ride

### Memory and missing data

Process passenger and driver sources sequentially. Assign each ride an internal integer row position for efficient aggregation. After key validation, map history IDs to positions and order by position and numeric offset. Process one metric at a time as 31 ordered values per ride or use equivalent grouped operations. Avoid loops over individual rides. Release each raw history table before loading the next. Save its compact summary as scratch Parquet. Joining the two raw histories by ride ID would multiply every ride into 961 rows.

Join each summary one-to-one by ride ID. Assert unchanged IDs, row count, original split membership and complete summary-key coverage after each join. Missing observations inside a valid summary are allowed. Keep numeric missing values as NaN for CatBoost. Replace missing categorical values with a reserved string `__MISSING__` after verifying it does not collide with real values. Keep `OTHER` as a distinct destination category. Use integer counts and flags, float32 for compact continuous model inputs and float64 for reductions, probabilities and scoring.

### Prediction-time rules

- Use only the positive feature list below. Store ride ID, raw datetime, sample order, split, fold, target and audit columns separately.
- Exclude `previous_request_outcome` and every derived retry flag. Only a canceled request followed by a new request within 15 minutes qualifies, with a 10-minute sensitivity check if future timestamps allow it. The supplied data cannot measure that interval.
- Keep elapsed assignment wait and offered pickup ETA separate. Never add them or their ranks. Estimate each deviation using its own matching historical measure.
- Treat offset 0 as the latest information available at assignment under the dictionary. The 31 observations are overlapping 30-day summaries spanning approximately 60 days. They cannot establish exact ride counts or individual daily events.
- Use only row-local transformations and supplied per-ride history for Phase 1 model inputs. Calculate diagnostic cutoffs from the relevant training prefix only. Test and validation distributions must never determine model features, category encodings, training settings or decision weights.

### Experiment matrix

Use these local experiment names throughout the notebook and files. Each row adds exactly one block to the preceding row. The counts include categorical columns.

| Name | Added block | Added columns | Total |
|---|---|---:|---:|
| Majority | Predict the most common label in that training prefix | 0 | 0 |
| Ride | Eligible ride, location and time fields | 19 | 19 |
| Passenger | Latest passenger profile | 5 | 24 |
| Driver | Latest driver profile | 7 | 31 |
| History | Longer history for all 12 metrics | 72 | 103 |
| Personal | Matched-scale deviations | 6 | 109 |

**Ride.** Use eight categorical strings in this order, then eleven numeric fields.

- Categories are `city`, `origin_h3`, `destination_h3`, `passenger_account_age`, `driver_tenure`, `driver_origin_area_share`, local hour (00–23) and local weekday (Monday 0 through Sunday 6).
- Numbers are `destination_count`, `price`, `trip_distance`, `trip_duration`, `pickup_eta`, `pickup_distance`, `driver_response_time`, `assignment_wait`, `offers_before_accept`, `is_forward_dispatch` and `same_cell`. Set same_cell to 1 for matching known cells, 0 for different known cells and missing for an unknown cell or destination OTHER.

**Passenger and Driver.** For each party use the following metrics at offset 0 in listed order. Keep the two parties’ measurements separate even when names match.

| Party | Metrics |
|---|---|
| Both, in order | canceled_by_passenger_rate, canceled_by_driver_rate, canceled_by_driver_after_arrival_rate, avg_pickup_eta |
| Passenger, appended | avg_assignment_wait |
| Driver, appended | avg_trip_distance, avg_response_time, offer_acceptance_rate |

**History.** Process passenger first, then driver, in the same metric order. For every metric add the following six outputs in order. Name all history fields using party, original metric and suffix separated by double underscores. Use suffix `d0` for the latest profile.

| Suffix | Exact calculation |
|---|---|
| valid_count | Number of observed offsets among 0–30, including genuine zeros |
| mean | Arithmetic mean of observed window values, missing if none |
| std | Population standard deviation of observed values, missing if fewer than two |
| delta_7 | Offset 0 minus offset 7 |
| delta_30 | Offset 0 minus offset 30 |
| mean_abs_step | Mean absolute difference over adjacent offset pairs with both endpoints observed, missing if no valid pair |

All differences require both endpoints. Never bridge gaps, substitute a nearby offset or fill missing rates with zero. A positive delta means the current value is higher. The mean describes the supplied windows, not a pooled 60-day ride rate.

**Personal.** Use these six named numeric columns in order. Historical operands always use offset 0. Propagate missing values.

| Name | First operand minus second operand |
|---|---|
| passenger_eta_gap | pickup_eta minus passenger avg_pickup_eta |
| passenger_wait_gap | assignment_wait minus passenger avg_assignment_wait |
| driver_eta_gap | pickup_eta minus driver avg_pickup_eta |
| driver_distance_gap | trip_distance minus driver avg_trip_distance |
| driver_response_gap | driver_response_time minus driver avg_response_time |
| profile_eta_gap | passenger avg_pickup_eta minus driver avg_pickup_eta |

### Required checks on the implementation

- Verify every ordered column count, unique name, party prefix, type, categorical list, absence of prohibited fields and identical train/prediction schemas. Record the full ordered feature catalog with source, formula, first experiment and missing-value policy.
- Check a constant zero history gives 31 valid values and zero changes. All missing gives count 0 with all other summaries missing. One observed value gives its own mean and missing spread. A gap between two observations cannot create an adjacent step.
- For a synthetic sequence whose offset 0 is 0.30 and offset 7 is 0.10, verify delta_7 is +0.20. Verify an unknown destination yields missing same_cell. Shuffling input history rows must preserve the summaries.
- Independently recompute all summaries and gaps directly from source rows for 20 seeded ride IDs per split. Compare values within 0.00001 and require identical missing masks. Confirm leading-zero IDs survive every join. Stop on any mismatch.

## 5. Time splits and model training

All dates are inclusive, local and in 2026. Each training prefix starts August 29. Assume the historical labels through the preceding day are available when each model is fit. Actual completion timestamps are unavailable, so record this assumption.

| Stage | Train through | Predict | Use |
|---|---|---|---|
| D1 | Oct 2 | Oct 3–16 | First independent probabilities and initial decision tuning data |
| D2 | Oct 16 | Oct 17–30 | First forward comparison |
| D3 | Oct 30 | Oct 31–Nov 13 | Second forward comparison |
| Reserved | Nov 13 | Nov 14–27 | Leave unscored during Phase 1 |
| Submission | Nov 27 | Nov 28–Dec 11 | One full refit and test predictions |

Assert each development validation period contains all 14 dates, each training prefix ends strictly before its validation period, and all three classes occur in every prefix and validation period. Require disjoint validation IDs, exactly one prediction per experiment per validation ride, and complete validation coverage of Oct 3–Nov 13. Earlier validation rides may enter later training prefixes. Save actual counts from the files. Never infer split sizes from average rides per day.

**Fit schedule.** For D1, D2 and D3 in order, compute Majority, then fit Ride through Personal in matrix order. Each fit starts from scratch. This gives 15 development fits and one final fit. Save predictions immediately per fit. Keep only the current model in memory. Report timing after the first fit and refresh the estimated remaining time after each fold. Never silently shorten the experiment list.

| CatBoost setting | Phase 1 choice |
|---|---|
| Objective and training metric | MultiClass log loss |
| Trees, depth, learning rate | 450 trees, depth 7, learning rate 0.08 |
| L2 leaf regularization | 3 |
| Device and seed | CPU, seed 42, thread limit from section 2 |
| Boosting and category combinations | Plain boosting, maximum categorical combination complexity 1 |
| Sampling and weights | No resampling of classes, no class weights, standard CatBoost bootstrap defaults |
| Categorical input | Supply the eight named categorical columns directly |
| Stopping | Exactly 450 trees, no early stopping or best-iteration selection |
| Diagnostics | Record resolved parameters, training loss and development validation loss every 50 trees including the final tree |

Use the installed version's defaults for unspecified parameters and record them. Keep validation labels out of the fit. Obtain validation loss at the checkpoints from staged predictions after training. Record train loss on the same checkpoints from training logs. Skip validation monitoring for the final fit. The fixed budget makes feature comparisons interpretable. Learning curves will inform a later training-budget experiment.

**Class mapping.** Use FINISHED, PASSENGER_CANCELED, DRIVER_CANCELED in that exact order everywhere. Resolve the model's actual probability column order from its fitted class labels and reorder explicitly. Verify each probability is finite, within 0–1 and row sums are within 0.000001 of one. Reject duplicates, missing predictions and class mismatches. Resolve tied scores in the stated class order. Check that permuting model output columns together with their labels preserves predictions.

## 6. Measure the model and the decision rule separately

**Out-of-fold predictions** are predictions for rides excluded from that fit's training set. Save all three raw probabilities for every learned experiment. Treat them as the reusable evidence for later comparisons.

### Metrics

For every class count true positives, false positives and false negatives. Precision is the fraction of predictions of that class that are correct. Recall is the fraction of actual examples of that class recovered. Compute F1 as twice the true positives divided by twice the true positives plus false positives plus false negatives. Use zero for a zero denominator. Macro F1 is the unweighted mean over the three fixed classes, including missing classes in small slices.

Report actual and predicted counts and shares, precision, recall and F1 per class, Macro F1, and multiclass log loss on unmodified probabilities. Compute log loss as the mean negative natural logarithm of the true-class probability with a floor of 0.000000000000001. Skip log loss for Majority. Use full precision for selection and display scores to four decimals and changes with signs. Verify a perfect three-class example scores 1 and always predicting FINISHED on one example per class scores 1/6.

### Decision search

1. **Default** picks the class with the highest raw probability. Score this on D1, D2 and D3 for each model.
2. **Adjusted** multiplies the passenger and driver probabilities by separate positive factors before choosing the largest score. Keep the FINISHED factor at 1. Preserve raw probabilities for log loss, calibration and export. The multiplied values are decision scores.
3. For each cancellation factor test exactly 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10 and 12. Evaluate all 256 pairs. Score each pair by the arithmetic mean of Macro F1 across the eligible tuning folds, giving each period equal weight. Break ties within 0.000000000001 by smallest sum of absolute natural logs of the two factors, then smaller passenger factor, then smaller driver factor.
4. Tune separately for each model. D1 has no earlier predictions and receives default results only. For D2 learn factors on D1. For D3 learn them on D1 and D2. Save tuning folds, every candidate pair, tuning score, chosen pair and forward evaluation. No ride may help choose the factors used to evaluate that ride.
5. Check the pair (1, 1) reproduces the default labels exactly. Flag chosen factors at a grid boundary. Do not expand the grid after inspecting these results during this run.

### Select the submission configuration

- Rank the ten model and decision combinations by mean D2 and D3 Macro F1. Include the majority reference in reports only. Break ties within 0.000000000001 by higher worst-fold score, then fewer features, then default decisions. Record both fold scores and their absolute difference.
- Label the winning score **development selection score**. Selecting among alternatives introduces optimism. The reserved period remains the future independent check. Report concatenated D2+D3 metrics separately, since pooled Macro F1 can differ from the fold mean.
- For feature comparisons show each adjacent model minus its predecessor on the same dates using default decisions. Also show adjusted comparisons on D2 and D3 and adjusted minus default within each model. Flag changes that reverse sign. A sequential gain depends on the earlier blocks. It cannot establish the isolated value of every column.
- If the selected rule is adjusted, retune its submission factors once using D1, D2 and D3 out-of-fold predictions of the selected model. Otherwise use (1, 1). Do not report the resulting tuning score as a forward score. Freeze the feature list, model settings and final factors now.

## 7. Diagnose where to improve

Produce overall metrics, class metrics and confusion matrices for all experiments. Run the detailed error and slice analysis for the selected feature set under both decision rules on D2 and D3. Use the winning rule for the follow-up recommendations. Use the original forward predictions for each fold. All labeled exploratory analysis stops on Nov 13. Use raw counts alongside percentages. Never describe a predictive association as proof of why someone canceled.

### A. Errors and model behavior

- Save confusion matrices with true class on rows and predicted class on columns, counts and row percentages. Show D2, D3 and pooled D2+D3. Every row must sum to the class support. Show both cancellation classes mistaken for FINISHED and cancellation types mistaken for each other.
- For each of the six directed mistakes, calculate a diagnostic upper bound by moving only that error cell to the correct diagonal and rescoring. Record count and increase in Macro F1. Repeat independently starting from the original matrix each time. These gains overlap and assume perfect correction. Rank by pooled gain and show per-fold gains to identify which mistake deserves investigation.
- For each class group raw probabilities into ten equal-width bins from 0 to 1, including 1 in the last bin. Record support, mean predicted probability and observed fraction. Flag bins with fewer than 100 rides. Include predicted and true class shares before and after decision adjustment.
- Save CatBoost PredictionValuesChange importance per feature and fold, normalized to sum to 100 when nonzero, plus rank and feature block. For the selected model display the top 15 by mean importance across D1–D3. Use feature-block score changes for evidence of predictive gain. Correlated features can share importance.
- Compare loss at trees 350, 400 and 450. Flag continued improvement if validation loss falls at both intervals in at least two folds. Flag possible overfitting if training loss falls while validation loss rises at both intervals in at least two folds.

### B. Passenger replacement hypothesis

Use each fold's training rides to determine the 20th, 40th, 60th and 80th percentiles separately for assignment wait and pickup ETA within each city, using linear interpolation. Use the global training distribution for a new city or fewer than 100 observed values. Assign values equal to a boundary to the lower bin. Keep repeated boundaries, show empty cells and report missing inputs separately. Save cutoffs and fallback use. These bins are diagnostic only.

1. For each validation period build a 5 by 5 grid with assignment wait increasing down rows and pickup ETA increasing across columns. Include counts and observed passenger cancellation rates. Display a heatmap with each cell's rate and count.
2. For the selected model on D2 and D3 add mean raw passenger probability, predicted passenger share, passenger precision and recall, and observed rate minus mean probability for each cell.
3. Within each ETA bin report the shortest-wait group's observed passenger cancellation rate minus the longest-wait group's rate in percentage points. A positive gap supports the proposed direction. Show both group sizes and the corresponding difference in mean model probabilities.
4. Repeat the gap by city, by six-hour local time block and by current passenger cancellation history band separately. Use missing, zero, above zero through 0.10, and above 0.10. Flag out-of-range values separately. Mark comparisons with either group below 100 as sparse and omit them from rankings. Report whether the direction repeats on D2 and D3. Leave missing comparisons undefined.

### C. Error slices and drift

For each slice report support, share of rides, actual and predicted class counts, all three F1 scores, Macro F1, difference from the same fold's overall score, and the six directed error counts. Evaluate one dimension at a time. Combine D2 and D3 by pooling rows for the summary, retaining the two individual tables.

| Dimension | Groups |
|---|---|
| Time and market | City, local hour, weekday and calendar date separately |
| Dispatch | Forward dispatch, one versus multiple offers, driver origin familiarity |
| Geography | Destination OTHER, seen versus unseen origin, destination and origin-destination pair relative to training prefix |
| Profile coverage | Both present, passenger only, driver only, neither, using each party's offset-0 canceled_by_passenger_rate availability |
| Cancellation history | Passenger's own and driver's own offset-0 cancellation rates separately, using the bands in section 7B |
| After-arrival history | Passenger and driver separately, missing, zero, positive, invalid |
| Personalized experience | Passenger ETA gap, passenger wait gap and driver response gap separately, below zero, zero, above zero, missing |

Keep missing groups explicit. Flag slices below 300 rides or below 20 true examples of any class. For recurring weaknesses require adequate support and a negative Macro F1 difference in both folds. Rank by average of the two fold-specific products of ride share and absolute deficit. This ranking helps prioritize investigation and does not estimate an achievable score gain. Report at most five, with their dominant error direction by count. Overlapping slices cannot be added.

Compare each development validation set with its training prefix. After freezing the specification, compare test inputs with all training inputs. For numeric features record missing fraction, mean, standard deviation, 10th, 50th and 90th percentiles and absolute mean shift divided by training standard deviation. Leave the shift undefined for zero variance and flag a changed constant. For categoricals report missing fraction, unique count, unseen row share and total variation distance, half the sum of absolute frequency differences over the union of categories. Record route novelty separately. Highlight missingness changes of at least five percentage points, standardized shifts of at least 0.25 and unseen shares or total variation of at least 0.10. These are review thresholds, never automatic feature filters.

### D. Decide what to investigate next

End the report with up to three concrete follow-up experiments. Use the first applicable rows below, cite observed values from both periods and state the one change to compare against the frozen baseline. If evidence is weak, say so. No automatic retraining.

| Evidence | Next controlled experiment |
|---|---|
| Adjusted decisions lose on either period or the winning search hits a boundary | Compare a narrower search around stable factors or extend just the boundary in question |
| Largest potential correction in both folds is between cancellation types | Test the two-stage classifier using the same inputs and folds |
| Largest recurring correction is a cancellation predicted as FINISHED | Test class weighting while holding the feature list and decision evaluation fixed |
| In the longest ETA bin the observed quick-versus-slow gap exceeds the modeled gap by at least 2 percentage points in both well-supported folds | Add separate origin-and-hour deviations for assignment wait and pickup ETA |
| A recurring weak slice involves after-arrival history or absent profiles | Remove both after-arrival feature families as one ablation, or add explicit profile availability flags for absent profiles |
| A recurring weak slice involves new routes or cells | Test coarser geographic categories with the same model settings |
| Learning curves meet the repeated improvement or overfitting rule | Compare 650 or 300 trees respectively against 450 |
| A feature block loses on both forward folds | Remove that block from the richest applicable configuration and measure the paired change |

If no rule applies, propose one repeatability check with a second seed. For each proposed change report the primary comparison as the change in mean D2/D3 Macro F1, the change in each fold and the cancellation F1 trade-offs. Keep the reserved period closed during iteration.

## 8. Freeze, refit and export

1. Write `frozen_spec.json` before using reserved labels for training. Include selected experiment, ordered features and types, training settings, class mapping, decision rule and final factors, fold boundaries, selection scores, tie resolution and a digest of the development prediction files. Record that the reserved period has not been scored.
2. Fit a new selected model on exactly 218,400 labeled rides using the frozen specification. Apply it to 33,600 test rides. Save the raw probabilities and both default and final labels. Use only the selected final labels in the submission. Do not adjust factors to match sample labels, training proportions, test distribution or leaderboard feedback.
3. Join predictions to the sample **by ID** and restore sample order. Assert no duplicate, missing or extra IDs and no missing or invalid labels. Write a temporary UTF-8 CSV without an index. Read it back with string IDs. Verify exact header `ride_id,target`, 33,600 rows, identical ordered IDs to the sample, set equality to test IDs and identical labels to the keyed final predictions. Publish `submission.csv` only after all checks pass.
4. Save the fitted model in CatBoost native format. Reload it, predict a fixed sample of 100 test rides and check probabilities within 0.000001 and identical final labels. Retain the model for reproduction only. Future validation must train fresh models from the eligible prefix.
5. The final model has seen November 14–27 labels. Keep its artifacts separate from development. Never use its predictions, importances or training statistics to select changes. When the broader project reaches final evaluation, lock the improved specification, refit on Aug 29–Nov 13 only, and evaluate Nov 14–27 once. Rebuild the frozen Phase 1 baseline on that same prefix for a paired comparison. Do not inspect holdout results during feature development.

## 9. Output contract

Use UTF-8 for human-readable files. Keep machine-readable scores at full precision. Include explicit column names and one header row in every CSV. Label every score by experiment, decision rule and period. Distinguish tuning, forward evaluation, selection and unlabeled test output. Create the following files directly in the printed run directory.

| File | Who uses it |
|---|---|
| `report.md` | Owner, short first read and fallback for sharing |
| `phase1_feedback.zip` | Return this one file for the next discussion |
| `phase1_reuse.zip` | Owner keeps the reproducibility and prediction artifacts |
| `submission.csv` | Competition upload |
| `progress.csv` and `manifest.json` | Troubleshooting, integrity and resume |
| `phase1_failure.txt` | Failed runs only |

### First page of report.md

Write this after verification. Make it understandable without opening the notebook. Use plain language, actual results and compact tables. The last notebook cell should display the same headline results.

1. State the run ID, selected model, number of features, decision rule, **mean D2/D3 Macro F1**, individual scores and dates. Explain that 1 is perfect, each outcome counts equally, and the score is a development estimate. Explicitly label the reserved and test scores as unavailable.
2. Show Majority, Ride, Passenger, Driver, History and Personal with mean default and adjusted scores over identical D2/D3 dates, plus the paired gains. Use unavailable for Majority adjusted. Report the selected model's raw log loss, cancellation precision and recall, raw versus adjusted class F1 and pooled confusion matrix.
3. List the largest recurring error, the highest-priority supported weak slices, and what the wait/ETA comparison showed. Give denominators. Compare the selected model's decision factors on D2, D3 and final submission.
4. Summarize input warnings, test drift and test predicted counts by class. Give the top follow-up experiments and evidence from section 7D. State total runtime, output checks and what the owner should return.

### Contents of phase1_feedback.zip

Include aggregate results only. Keep the report readable even if plots cannot render. Package the following at predictable relative paths.

| Files | Required contents |
|---|---|
| `report.md`, `frozen_spec.json`, `run.json`, `progress.csv` | Summary, frozen decisions, revision, environment, settings, input digests, timing and warnings |
| `audit.csv`, `splits.csv`, `features.csv` | Check name, table, expected, actual, status and count, split dates and sizes, ordered feature catalog |
| `metrics.csv`, `class_metrics.csv`, `comparisons.csv` | Overall and per-class results, same-fold paired changes, pooled scores and selection table |
| `decisions.csv`, `search.csv` | Tuning periods, evaluation period, factor pairs, tuning scores, chosen pair, boundary flags |
| `confusion.csv`, `error_impact.csv`, `calibration.csv` | True/predicted cells, independent correction estimates and probability bins |
| `slices.csv`, `drift.csv` | Section 7C tables including support, sparse flags and comparison period |
| `wait_cutoffs.csv`, `wait_grid.csv`, `wait_gaps.csv` | Section 7B cutoffs, counts, outcome rates, predictions, city/time/history contrasts |
| `importance.csv`, `learning_curves.csv` | Per-fit importance and checkpoint losses |
| `test_summary.csv` | Predicted counts and shares by class and rule, submission checks |
| `plots/` | PNGs for fold scores by experiment, selected confusion matrices, wait/ETA heatmaps, calibration and loss curves |

Use descriptive titles, axes, legends and sample sizes. Show empty cells distinctly from zero. Avoid individual ride IDs, raw source tables, fitted models and per-ride predictions in the feedback archive.

### Contents of phase1_reuse.zip

- Copy `frozen_spec.json`, `run.json` and `features.csv`. Include a feature schema fingerprint and transformation revision. Save the notebook version separately on Kaggle.
- Under `development/` store one Parquet file per learned experiment and fold. Include ride_id, assignment date, experiment, fold, true label, three raw probabilities named by class, default label, forward-adjusted label and forward factors. D1 adjusted fields are missing. Include the corresponding fit metadata, learning curves and importance needed to resume without training. Retain checkpoints in the run directory as each fit finishes.
- Under `final/` store the selected native model, test probabilities with ride_id and both labels, and the verified submission. Keep final artifacts outside the resume search for development fits.
- Include a checksum index of archive members excluding the index itself. Raw input copies and intermediate history tables do not belong in either archive.

## 10. Acceptance checklist for the future implementer

Before reporting COMPLETE, verify the following and write each result to the audit or top-level manifest.

- [ ] A fresh Kaggle Run All needs only the supplied data and the notebook. No local paths, private utilities, manual edits between cells or external downloads are required for an unambiguous dataset.
- [ ] All six inputs passed structural checks. Both history tables cover exactly 252,000 rides with offsets 0–30. Summary checks, missing-value checks and one-to-one joins passed.
- [ ] Feature counts are 19, 24, 31, 103 and 109. Prohibited fields are absent. History order, separate waiting measures, class order and score sanity checks passed.
- [ ] Fifteen development fits and one full refit completed or were verified under the checkpoint contract. No development fit used its own evaluation labels for training or decision selection.
- [ ] Each learned experiment has three default fold results and two forward-adjusted results. Verify ten decision searches of 256 pairs each, plus one final search only if the adjusted rule wins.
- [ ] The ranked table has ten eligible combinations. Recompute the winning score from saved forward labels. Confirm agreement with the full-precision selection table within 0.00000001 and with the report after rounding to four decimals. Confirm D1 is excluded from selection scores.
- [ ] Every confusion matrix reconciles with class counts. Recomputed probability sums, decision labels, support counts and sample order checks pass. No reported metric uses reserved or test outcomes.
- [ ] The final report includes evidence for the next experiment, even if a more complex model loses. Every warning is visible. All plots and CSVs open and both archives pass integrity and member checks.
- [ ] Record artifact names, sizes and checksums in the external manifest, excluding its own checksum. Confirm that the top-level submission matches the archived copy. Mark the run COMPLETE last and print the absolute paths for the owner.

**Handoff for the next iteration.** Start by reading the returned report, comparisons, confusion and wait-grid tables. Agree on one change, preserve the original fold dates and score definitions, then compare the new predictions on the same rides. Keep this first run as the reference for every subsequent improvement.
