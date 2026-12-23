# Data dictionary

[Sources and terms](../README.md#data-attribution-and-reuse) · [Prediction and fitting](../python/README.md)

All seven videos use six dials in two rows of three. Screen order runs left to right on the top row, then the bottom row. Frequency order runs from 0.03 through 0.48 Hz. Do not equate screen position with bandwidth. Neither bandwidth nor the effort ranking enters the motion model.

## Replay inputs and outputs

Each `video-N.csv` contains 4,500 rows at 50 Hz from the 2018 display. The first row is time zero. Only the first 12 columns are sensor inputs. The remaining columns summarize predictions averaged across the operators who watched that video, each calibrated on other videos.

| Columns | Meaning |
| --- | --- |
| `angle_j` | Signed degrees from the threshold, positive clockwise, rounded to 1°. |
| `velocity_j` | Signed degrees per second from the preceding 100 ms of motion, rounded to 5°/s before the response delay. |
| `mean_bp_j` | Mean predicted probability of watching dial j, multiplied by 10,000. |
| `leave_bp_j` | Total predicted departures from j divided by the preceding probability mass at j, multiplied by 10,000. |
| `choice_i_j_pct` | Percentage of predicted departures from i going to j. A row of zeros indicates that departures were impossible. |

The choice columns exclude self-transitions. Rounding can affect sums. At a given instant, operators more likely to leave a dial contribute more to its destination distribution. The article shows the mean score components to help interpret that distribution. Applying the choice formula to a mean score generally differs from averaging the individual choices.

## Recorded gaze in the 2018 experiment

The seven `gaze-N.json` files contain 595 records. Each record has 4,500 samples at 50 Hz. The [JavaScript](../src/recordings.js) and [Python](../python/recordings.py) readers decode the same values. These records are pseudonymous. Trajectories may be matched to the source files.

| Field | Meaning |
| --- | --- |
| `code` | Recoded operator number, consistent across videos. A missing recording has no row. |
| `xy` | Filtered x and y in pixels on a 1920 × 1080 display, measured from the top left. Missing coordinates decode to NaN. |
| `exact` | Sparse corrections indexed in the interleaved coordinate vector to preserve the stored floating-point values. |
| `dial` | Scoring labels, 1–6 in screen order and 0 for no assignment. |
| `pace`, `centre`, `right`, `bottom` | Calibrated baseline log odds of leaving, total centre weight and two position contrasts. Only the operator’s other videos contributed to calibration. The Python loader converts the total centre coefficient into an adjustment to the shared fit. |

The marker stream uses a centred 201-sample median of 2,000 Hz gaze, sampled every 20 ms. Invalid positions, off-screen coordinates and blinks with a 50 ms margin on either side leave a gap. The dial assignments use 420 × 420 pixel areas centred at x = 326, 960 and 1595 and y = 211 and 869. A valid position between dials can remain unassigned. The study processing interpolated some short gaps in dial assignment. We display no marker for missing coordinates even if the corresponding label is available. The group percentage uses all assigned samples at each 20 ms instant. Neither observation stream enters prediction on the held-out video.

The two binary streams are base64 encoded. The coordinate stream stores alternating changes in x and y from zero in tenths of a pixel, with −1 as the missing coordinate in these units. Signed changes are zigzag encoded. Values of 255 or higher use an escape byte of 255 and a little-endian 16-bit value. Each little-endian 16-bit word in the dial stream gives a run start index in the upper 13 bits and the dial label in the lower three.

## Fixation-based glances

[glances.csv](glances.csv) has one row for each of the 595 recordings. The source is the [2018 supplementary dataset](https://doi.org/10.4121/uuid:63affb79-d408-4f5b-9b79-8238dd42fa76), file `original/Results_per_person.xlsx`. On sheet **Table 3**, the six blocks in M:S start at rows 3, 99, 195, 291, 387 and 483. Each spans 92 rows in the source workbook. The seven columns are in presentation order. We used B:H on **Video orders** to recover the video number, multiplied each valid rate by 90 s and checked that every result was an integer to rounding precision. The averages agree with **Table 4** by video and **Figure 6** by operator. We retained only recoded operator numbers and the six counts from each valid recording.

| Fields | Meaning |
| --- | --- |
| `video`, `code` | Video 1–7 and the same recoded operator as in the gaze files. |
| `n_*` | Observed glance counts in 90 s from the original fixation detector. The suffixes 003, 005, 012, 020, 032 and 048 denote increasing bandwidths in hundredths of a hertz. |
| `shared_pace`, `personal_pace` | Shared and individual pace fitted to glance counts in the other videos, in log odds. |
| `shared_*`, `pace_*`, `personal_*` | Held-out model predictions in glances per second for shared, personal pace only and full personal settings. |

The source study used a velocity threshold of 2,000 pixels/s and a minimum fixation duration of 40 ms. A second fixation on the same dial without an intervening fixation on another dial added no glance. The source counts are independent of our 50 Hz entry calculation. They contain no fixation times. The 50 Hz route analysis uses the gaze files separately and cannot match individual samples to the source fixations.

## Study summaries and figures

- The build adds `glanceMeans`, `glanceErrors` and per-video `glances` for Figures 2 and 3 from the separate glance table. The gaze replay uses the entry-based profile in each gaze file.
- `summary.json` contains the six bandwidths in `band`, full-study means in `overall`, a list of seven `videos` and two event series in `events`.
- `overall` and each video's `means` have six rows. The order is observed time and entry rate, shared time and entry rate, personalized time and entry rate. The seven columns give six bandwidths in increasing order and their total. Time is percent of the full 90 seconds. Rates are entries per second. Overall means give equal weight to operators after averaging their available recordings.
- In each video, `n` counts recordings. `bw` and `rotation` give bandwidths and threshold orientations in radians from vertical in screen order. `turns` lists zero-based near-miss frames on the 0.48 Hz dial. `meanPosition` gives the mean centre weight and the mean horizontal and vertical contrasts.
- `points` contains six time measures, six entry rates and the total rate. Each measure has one row per operator. The corresponding codes are given by `pointCodes` within the video. The build aligns the recording rows with these codes before rendering. Columns give the observation, shared prediction and personalized prediction. The correlation is Pearson’s r for the personalized prediction. Errors are mean absolute errors for shared and personalized predictions, respectively.
- The 51 rows of each event trace run from −500 to +500 ms. Columns give the observed share, shared prediction, personalized prediction and personalized prediction with the turn rule disabled, all in percent. We average events equally and exclude samples in the first half second. A local minimum in absolute angle within 10° qualifies as a crossing if the samples immediately on either side straddle the threshold. A near miss stays on one side for the entire second. Event labels are used only for analysis and navigation.

## Model comparisons

In these tables, `2018` means the seven 90-second videos and `full` or `2024_full` means full vision during their first minute in the second study. The `window` condition uses the same minute with a gaze-contingent aperture. Percentages use a scale of 0 to 100. Error in an estimated percentage is given in percentage points. Rate errors use Hz, and logarithmic loss uses natural logarithms. Blank cells indicate an undefined or inapplicable measure.

| File | Contents |
| --- | --- |
| `parsimony.csv` | Performance of two rank rules and four shared models. The rank rules choose the greatest absolute velocity or activity after the same 180 ms delay. They have no glance-duration mechanism. |
| `parsimony-folds.csv` | Shared weights from the six training videos for each held-out video. Hold is threshold weight, travel is distance cost. Omitted terms are zero. |
| `parsimony-scores-by-video.csv` | Accuracy and viewer-share errors for each held-out video. |
| `parsimony-intervals.csv` | Five coefficients minus the listed reference. The 95% intervals resample operators 5,000 times with all recordings together, holding fits and videos fixed. |
| `calibration_comparison.csv` | Shared, pace only, pace with row, both column contrasts, or horizontal and vertical axes, and all four personal settings. Time correlations are averaged over 42 video-and-dial cells or pooled after centering within cell. |
| `pace_gain.csv` | Reduction in total entry-rate MAE with all four personal settings. Errors are absolute per recording, averaged across recordings. To count operators improving, compare each operator’s mean errors on the same videos. The 95% percentile interval uses 5,000 paired operator resamples, in order of recoded operator number, with all available recordings retained (seed 81531). |
| `mechanisms.csv` | Held-out results with fixed coefficients. The four removals disable the turn multiplier, distance cost, velocity-change term or relative-motion term in departure. Event errors are measured 400 ms after each event. |
| `bandwidth.csv` | Equal-video means of time and rate by bandwidth, with video 0 indicating an aggregate. For 2024, observed values follow the source study's 2,000 Hz time and fixation-based glance definitions. Predictions use 50 Hz dial entries. |
| `early.csv` | Frequency of being on a different dial 180 ms after a sample from the first 100 ms of a visit, plus rates using the two counting conventions. |
| `comparison.csv` | Shared destination rules in each condition. The cell errors compare the means in each video and dial. |
| `choice-fit.csv` | Candidate risk weights or risk cutoffs and training losses. The selected row for each rule and held-out video has a 1 in the final column. |

The model with three fitted coefficients estimates motion sensitivity, threshold influence and pace. Adding a centre preference affects destination choice. Adding distance also imposes a fit constraint on the pooled training share of neighboring switches. The five-coefficient version includes both terms. The time conversion factor uses training observations only. The interval comparisons do not account for model selection.

A neighboring switch moves one row or column. We retain visits lasting at least 100 ms and merge adjacent repeats after filtering. Pair errors are total variation distances between distributions on the 30 directed switches, expressed in percentage points. The destination and within-distance variants condition on the observed starting dial and additionally on the split between neighboring and other moves, respectively.

## Conditional sampling benchmarks

The comparison adapts Senders' conditional sampling idea to destination choice. It keeps the departure process fixed. Given an angle x at the last inspection, elapsed time d and bandwidth W, set ρ to sin(2πWd)/(2πWd), with value 1 at zero and 0 after its first zero. For 0 ≤ ρ < 1, the probability of being on the other side of a central threshold is

    R = Φ(−ρ |x| / (50.1 √(1 − ρ²)))

Here Φ denotes the standard normal cumulative distribution function and 50.1° is the assumed signal standard deviation. An uninspected dial starts at 0.5. This endpoint probability misses crossings followed by returns.

The risk rule substitutes a fitted multiple of R for the motion term. The combined rule adds it. Both estimate W from the root mean square of measurable speeds multiplied by √3/(2π × 50.1). The adapted CSM-2 benchmark receives the true bandwidth. It considers dials reaching the fitted risk criterion, or the largest risk when none qualifies. Position and travel scores resolve competition. We selected coefficients on 2018 training data using 600 simulated paths and a half-count smoothing correction. Evaluation for history-dependent rules uses four batches of 4,098 paths per video. The article reports the benchmark summaries. The accompanying simulator implements the motion model.
