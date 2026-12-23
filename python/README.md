# Python reference model

This implementation predicts which of six visible dials an operator is watching every 20 ms. It integrates over possible gaze locations and glance durations. Every run starts with a uniform distribution. The predictions are conditional on looking at a dial.

Use Python 3.10 or later. Run the following commands in this directory.

```sh
python -m pip install "numpy>=1.24"
python -m unittest -v
```

The NumPy tests cover all seven published shared fits, probability conservation, the 180 ms response delay, pointer reversals, the definition of an area entry and several synthetic controls.

## Replay a published stimulus

```python
from dial_model import load_fold, load_stimulus, predict

angle, velocity = load_stimulus(5)
weights = load_fold(5)
result = predict(angle, weights, velocity=velocity)

print(result.probability[400])  # Probabilities across dials at 8.00 s
print(result.time_pct)          # Percentage of the entire video on each dial
print(result.glance_rate_hz)    # Entries per second for each dial
```

Columns are in screen order, left to right across the top row and then the bottom row. The publication's tables sort the dials by bandwidth. The test suite reorders the model output for this comparison.

Each row of `coefficients.csv` contains the population fit to six videos from [Eisma, Cabrall and de Winter (2018)](https://doi.org/10.1109/THMS.2018.2806200). For example, the row labelled 5 excludes video 5 from estimation. The five coefficients control motion, threshold proximity and timing, centre preference, pace, and travel distance. A separate column, `on_dial_pct`, estimates the percentage of time spent on any dial in the training recordings. It scales the time estimates only.

`load_stimulus` reads the first twelve columns of each public file. These are threshold-relative angles rounded to 1° and signed velocities rounded to 5°/s, both at the time of measurement. Supplying `velocity` tells the model to use these readings directly. The delay is applied once, inside `predict`.

## Replay a recorded operator

The 2018 loader returns coordinates, scored dial assignments and parameters calibrated on other videos in the same row order. Match by code across videos, since some operators have incomplete recordings. The coordinate stream is used for display only. Dial labels are reserved for evaluation on the excluded video.

```python
from dial_model import load_fold, load_stimulus, predict
from recordings import load_recordings

video = load_recordings(5)
angles, velocity = load_stimulus(5)
result = predict(angles, load_fold(5), video.profiles[0], velocity=velocity)
print(video.codes[0], video.xy[0, 400], video.labels[0, 400])
print(result.probability[400])
```

Running `python recordings.py` recomputes all 595 personalized predictions and scores individual and group accuracy. This is slower than replay because it integrates each operator’s distribution separately.

## Use your own display motion

For raw angles, omit the velocity argument. Provide a finite array with one row per sample at 50 Hz and six columns. Use continuous, unwrapped degrees relative to the threshold, positive clockwise. The two-row layout and spacing are fixed. The following example uses synthetic movement and an illustrative profile.

```python
import numpy as np
from dial_model import Operator, load_fold, predict

time = np.arange(500)[:, None] / 50
frequency = np.array([0.3, 0.1, 0.5, 0.45, 0.2, 0.15])
angles = 40 * np.sin(2 * np.pi * time * frequency)

example = Operator(pace=-0.4, centre=0.1, right=0.05, bottom=0.0)
prediction = predict(angles, load_fold(5), example)
print(prediction.switches.sum(axis=0))  # Expected number of moves for each ordered pair
```

Larger pace values make switches more likely. An operator's pace replaces the shared pace. The three position settings add to destination scores. Positive values favour the centre over the sides, the right over the left, and the bottom over the top, respectively. Omitting `Operator` uses the shared fit. For a group of calibrated operators, run the model separately and average the resulting probability arrays at each sample.

## Fit to other recordings

Optional fitting requires SciPy. Install it with `python -m pip install "scipy>=1.10"`. Keep personal recordings and fitted profiles outside a public repository. The fitting functions accept arrays in memory.

For each training video, supply a label matrix with one row per observer and the same number of columns as there are time samples. Labels 1–6 correspond to screen order. Zero indicates an unassigned sample. Separate all recordings of the test video before fitting or calibrating.

```python
from dial_model import predict
from fit import TrainingVideo, calibrate, fit_shared

def estimate(training_arrays, operator_rows, test_angles):
    training = [TrainingVideo(angles, labels) for angles, labels in training_arrays]
    weights = fit_shared(training)
    profile = calibrate(training, operator_rows, weights)
    return predict(test_angles, weights, profile)
```

- `fit_shared` requires equal-duration training videos. It minimizes pooled negative log likelihood over assigned samples, subject to matching the average total area entry rate and the fraction of switches to horizontal or vertical neighbors. To use the supplied stimuli with synchronized labels, supply `TrainingVideo(angle, labels, velocity=velocity)`.
- `calibrate` takes three or more training videos with the same operator present. Supply that operator's zero-based row in each label matrix. For incomplete samples pass only the videos available for that person, keeping the shared fit fixed. The method matches total area entries by interpolation, then derives position contrasts from row and column shares relative to the group on those videos.
- The existing API name `glance_rate_hz` refers to expected dial arrivals per second. Its empirical interpretation depends on the pace calibration. In the main fit, the entry rate counts the first assigned label and every subsequent change of dial, skipping gaps. For the neighbor constraint, only uninterrupted visits of at least five samples qualify. After excluding gaps and brief visits, successive visits to the same dial are merged. To apply the same duration criterion to the model's expected switches, sum `result.switches[:-4]` over time. Modeled visits can fall short of 100 ms only when the recording ends.

The full-view calculation integrates over all possible paths. Restricted visibility requires a separate simulation along each path.

## Reproduce the gaze-contingent window comparison

Run the following command from this directory. It requires a C++17 compiler such as GCC, Clang or MSVC. On Windows, use the Visual Studio developer command prompt.

```sh
python window.py
```

The driver compiles `window.cpp` in a temporary directory, runs the first 60 seconds of each stimulus and prints model predictions by bandwidth alongside the largest differences from `data/bandwidth.csv`. The program uses the shared full-view coefficients. It reproduces the motion model for the [Eisma, Bakay and de Winter (2024)](https://doi.org/10.1177/00187208231176148) window condition. Separate uncertainty benchmarks and the calculation of accuracy against participant recordings are outside its scope.

Each simulated operator sees only the currently inspected dial. This approximates the moving window as a single visible dial. During a visit, hidden dials retain half the average of their last 25 measurable activity readings, initially zero. After switching dials, measuring velocity requires 100 ms of uninterrupted visibility. The earliest response follows 180 ms later. A change in velocity or a turn is detectable only once both velocity windows are available. At video onset the first reading extends backward, as in the full-view model.

A run uses four batches of 4,098 trajectories per video. The base seeds are 8161, 12889, 16033 and 24691. The seed of each path adds the zero-based video index and 1,000,003 times the zero-based path index within its batch. Starting positions are balanced over the six dials. The first glance counts as an entry. We average predicted time and glance rates across the seven videos, grouping dials by bandwidth only after simulation.

Fixed seeds make comparisons repeatable. A new random stream or a smaller number of paths will change the estimates, especially at individual time steps. The test suite checks six short paths and a reduced simulation of 600 paths per video. Its tolerances are numerical regression checks, with no interpretation as confidence intervals. Window tests are skipped if the compiler is unavailable.

## Score the shared models

To check the full-view results in [parsimony.csv](../data/parsimony.csv), use seven label matrices in stimulus order. The included loader supplies the 2018 labels. The 2024 labels require the separate source data. Each matrix has 4,500 columns for 2018 or 3,000 for 2024. The number of rows can differ across videos. Zero denotes unassigned gaze and 1 through 6 denote the six screen positions.

```python
from recordings import load_labels
from score import score_shared

def compare(label_matrices):
    for rule in ("3_base", "4_centre", "4_distance", "5_both"):
        print(rule, score_shared(label_matrices, rule))

compare(load_labels())
```

The scorer reads each training fit from [parsimony-folds.csv](../data/parsimony-folds.csv). To estimate a reduced model on your own data, set `centre=False` or `distance=False` or both when calling `fit_shared`. A model without travel cost also drops the constraint on neighboring switches. Compare the estimates on a different video from those used for training.

## Additional analyses

Run from the Python directory. These scripts require NumPy and the bundled 2018 files. The default glance check uses saved predictions. Its optional refit also requires SciPy.

```sh
python shared_limits.py
python fly_throughs.py
python routes.py
python glance_check.py
python visit_accuracy.py
python sensitivity.py
python reversal.py
```

- `glance_check.py` compares the original fixation-based counts with predictions and the operator’s mean in the remaining videos for each bandwidth. The two errors concern the sum of rates and the mean of absolute differences across six dials. The paired intervals use 5,000 operator resamples with all their recordings. Add `--refit` to repeat calibration for the seven held-out videos. The procedure varies the pace intercept on a 65-point grid from −5 to 3, inverts the increasing portion of the average predicted rate by monotone cubic interpolation, and restores the original position contrasts for the personalized prediction. The shared target is the mean over training recordings. The shared prediction averages the six training videos equally when fitting pace. Individual targets and curves use only that person’s other recordings. No test video contributes to its own calibration.
- `routes.py` counts middle-dial hits during rapid outer-to-outer movements, including misses in each denominator. It reports the same-row versus diagonal contrast, the single-sample count in the highest-effort layout and matched comparisons by operator, video, origin and elapsed time. The 100 ms endpoint and 140 ms transfer rules define an exploratory comparison of assignments. The program also varies both thresholds.
- `shared_limits.py` computes the fixed highest-bandwidth rule, the first-minute accuracy and two empirical reference scores using contemporaneous observations. It matches Figure 3’s total rates to the operator codes within each video and checks the rates against the decoded assignments. The bootstrap resamples operators, retaining all their videos and dividing the total gain by the number of resampled recordings. Rounding in the Figure 3 data can affect the final decimal places.
- `fly_throughs.py` counts uninterrupted runs of dial assignments. At 50 Hz a run under 100 ms contains 1–4 samples. The nearest preceding and following assigned runs determine the outer columns. The stricter movement check requires valid coordinates throughout, monotonic horizontal motion, and at most 100 ms between the last sample on one outer dial and the first on the other. The 40 ms displacement uses the coordinates one sample before and after the midpoint (earlier middle sample for even-length runs). These checks cannot identify individual fixations.
- `visit_accuracy.py` scores the first assigned sample following a change of dial and the part of the same visit from 500 ms to less than 1,000 ms after that change. Gaps are skipped for labels and included in elapsed time. The separate choice test provides the previous dial and the switch time. The modal rule uses the most frequent destination from that screen position on the other six videos. For the 100 ms variant both training and evaluation omit short runs and merge adjacent repeats. Add `--choices-only` for the faster conditional test.
- `sensitivity.py` varies the visual delay, projection time and angular scale separately with each video’s original coefficients. The delay between velocity measurements and the minimum switching time stay fixed.
- `reversal.py` evaluates eleven retained fractions using the likelihood of all assigned training samples in each fold. The other coefficients stay fixed at the fit obtained with a factor of 0.5. This is an exploratory sensitivity analysis. Figure 4 continues to show the personalized model with the fixed factor of 0.5. The 40% crossing times interpolate between successive samples of the mean curve and depend on the selected threshold.
