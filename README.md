# Predicting gaze across six dials

**Joost C. F. de Winter & Yke Bauke Eisma**  
Interactive working paper · 23 December 2026

Corresponding author · Joost C. F. de Winter ([j.c.f.dewinter@tudelft.nl](mailto:j.c.f.dewinter@tudelft.nl))

Open the [working paper](https://joostdewinter.github.io/six-dial-gaze/) and select **Jump to replay**. The same page ([index.html](index.html)) also runs offline. It makes no external requests during replay.

- **Group** overlays one blue dot per valid gaze position. Orange arcs show predicted shares across the six dials.
- **Individual** follows a recorded operator across the available videos. The blue dot shows recorded gaze and the orange ring identifies the most probable dial. Figure 3 highlights the same operator.
- **Personalize** switches between shared and calibrated predictions without changing the observation. The simulated operator is an optional illustration with adjustable parameters.

## Research question

Models of visual sampling have been validated on how often and how long operators view each instrument. Eisma et al. (2018) related the percentage of operators looking at each dial to the pointer signal at each video frame. We examine whether a model can predict an operator’s dial every 20 ms throughout a video excluded from fitting. We compare its accuracy with the maximum for a single prediction shared by all operators, and we distinguish instantaneous prediction from prediction of each operator’s sampling rate.

The first experiment contributed 595 recordings from 86 operators watching seven 90-second videos. In the second, 33 other operators saw the first minute of the same stimuli with full or restricted vision.

In full view, the model assumes coarse motion is visible across the display and a detailed angle is available on the inspected dial. It updates a distribution over locations and glance durations using delayed visual readings. Recorded gaze on the test video is reserved for observation and scoring. The six probabilities are conditional on looking at a dial. They leave the exact gaze coordinates unspecified.

## What the data support

| Held-out 2018 prediction | Individual accuracy | Group accuracy | Total entry rate MAE |
| --- | ---: | ---: | ---: |
| Fastest pointer, delayed | 32.21% | 50.51% | — |
| Four shared coefficients with centre | 39.22% | 73.43% | 0.310 entries/s |
| Four shared coefficients with distance | 39.16% | 73.44% | 0.310 entries/s |
| Five shared coefficients | 39.15% | 73.35% | 0.309 entries/s |
| Five shared plus personal pace | 39.19% | 73.18% | 0.158 entries/s |
| Five shared plus personal pace and position | 39.47% | 73.20% | 0.157 entries/s |

Individual accuracy scores each assigned gaze sample. On these recordings a single choice for everyone can achieve at most **41.99%**. That retrospective maximum selects the most viewed dial at each instant using all recorded gaze. Using the simultaneous gaze of the other operators yields 40.39%. Neither comparison limits personalized predictions.

At the first sample after a switch, the personalized model and the fastest pointer both scored 26.1%. During the part of a visit 500 to less than 1,000 ms after a switch, the respective scores were 57.8% and 38.5%. Only sustained visits contribute at these times.

In Figure 1, select **Inspect a 20 ms fly-through** to step through a movement from the upper left to the upper right via the middle dial. Among 11,349 uninterrupted runs shorter than 100 ms, 9,298 involved a middle dial between opposite outer columns. Figure 6 compares two routes taken by the same operator. Among rapid transfers between outer columns, 75.9% on the same row and 29.0% on a diagonal included a middle-area sample. The direction held for every operator. Single samples in these transfers accounted for 36.3% of entries on the 0.03 Hz dial in the highest-effort layout.

The default in Figures 2 and 3 uses the [original fixation-based glance counts](data/glances.csv). Select **Area entries** for the 50 Hz measure. To predict glances we recalibrated only the pace coefficient on training glance counts. All gaze, time and area-entry scores use the original entry calibration. The two rate measures use the same held-out recordings.

| Glance-rate prediction | Total MAE (glances/s) | Per-dial MAE (glances/s) |
| --- | ---: | ---: |
| Shared | 0.276 | 0.075 |
| Operator’s own mean on other videos by bandwidth | 0.133 | 0.081 |
| Personal pace | 0.131 | 0.062 |
| Personal pace and position | 0.130 | 0.059 |

Compared with the operator’s mean by bandwidth, personal pace and position reduced per-dial MAE for 78 of 86 operators. The total rate advantage was small and uncertain. This distinction separates the predictability of overall pace from the allocation of glances to individual dials.

Group accuracy scores the most watched dial at each instant. A correct group prediction can coexist with many individual misses. MAE means mean absolute error. Dial entries count the first assigned dial and subsequent changes, skipping gaps. The original studies applied fixation criteria to measure glance rates.

We held out an entire video for every operator during each fit. Four shared coefficients perform about as well as five on accuracy. The fifth helps balance per-dial entry rates and the tendency to switch to neighboring dials. Fixed timing, sensing and decision rules also contribute complexity. The training proportion of time on any dial is a separate scale factor. The [model comparisons](data/parsimony.csv) include two simple selection rules and four refitted models.

Personal calibration uses three to six *other* recordings of the same operator, possibly recorded later. Pace accounts for almost all the improvement in total entry rate. Three position contrasts improve the allocation of time across the screen. Mean absolute error in total entry rate decreased for 70 of 86 operators. The paired comparison groups recordings by operator code. The mean reduction was 0.152 entries/s (95% operator bootstrap interval 0.117 to 0.192).

These are exploratory results. The model design drew on the available data. The second study tests transfer to different operators under related conditions. A prospective test on new pointer sequences and layouts remains open.

## Rebuild and verify

The checked-in page is also the entry point for GitHub Pages when serving the repository root. Edit the sources under [src](src), then run the following commands from the root. Building uses only the Python 3.10+ standard library. The numerical tests use NumPy, the JavaScript checks use Node.js 20+ and the window experiment requires a C++17 compiler.

```sh
python build.py
node tests/check.js
python -m pip install "numpy>=1.24"
python -m unittest discover -s python -v
python python/recordings.py
python python/glance_check.py
python python/routes.py
python python/window.py
```

- [Browser model](src/model.js) implements the 50 Hz probability update and the simulated operator. [Figures](src/figures.js) and [replay](src/replay.js) present the results.
- [Analysis scripts](python/README.md#additional-analyses) reproduce the shared benchmarks, visit duration and switch diagnostics, short runs, and sensitivity to fixed assumptions.
- [Python reference](python/README.md) covers prediction, fitting with SciPy, calibration, scoring and the restricted-vision simulation.
- [Data dictionary](data/README.md) documents the derived stimuli, gaze coordinates, calibration values, units and aggregate results.

Each video’s frames and coded gaze samples are embedded separately. The browser parses a video the first time it is selected. It computes individual predictions from the stimulus and the selected profile. It uses precomputed means for personalized group playback. The [Python recording loader](python/recordings.py) reads all 595 coded trials and reproduces the personalized accuracy figures. The 2018 labels also support shared scoring and refitting. Matching the first 60 seconds gives 38.83% shared individual accuracy in 2018 and 36.24% under full vision in the second experiment. The second experiment is included in aggregate form. Recomputing its observed accuracy requires the source recordings. The alternative risk rules are documented as comparison results only.

## Data, attribution and reuse

1. J. W. Senders (1964). [The human operator as a monitor and controller of multidegree of freedom systems](https://doi.org/10.1109/THFE.1964.231647). Background for the bandwidth effect.
2. J. W. Senders (1983). [Visual sampling processes](https://research.tilburguniversity.edu/en/publications/visual-sampling-processes/). Tilburg University. Background for conditional sampling.
3. Y. B. Eisma, P. A. Hancock & J. C. F. de Winter (2023). [On Senders’s models of visual sampling behavior](https://doi.org/10.1177/0018720820959956). Background for the comparison rules.
4. Y. B. Eisma, C. D. D. Cabrall & J. C. F. de Winter (2018). [Visual sampling processes revisited](https://doi.org/10.1109/THMS.2018.2806200). [Supplementary data](https://doi.org/10.4121/uuid:63affb79-d408-4f5b-9b79-8238dd42fa76), 4TU.ResearchData. The derived 50 Hz display signals, layout, recoded gaze positions and dial assignments come from this experiment. See the [4TU General Terms of Use](https://doi.org/10.4121/resource:terms_of_use).
5. Y. B. Eisma, A. Bakay & J. de Winter (2024). [Expectancy or salience?](https://doi.org/10.1177/00187208231176148). [Supplementary data, version 2](https://doi.org/10.4121/01e73f2d-0f91-4a20-829c-8c678d3f8663.v2), Yke Bauke Eisma, Ahmed Bakay & Joost de Winter (2025), 4TU.ResearchData, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We derived pooled full-view and window summaries and compared them with new predictions.

The distribution includes individual behavioural records and fitted profiles under new numeric codes that link recordings across videos. It omits participant names, source identifiers, demographic fields and the correspondence between codes and identifiers. Matching trajectories to the original dataset may still be possible. The codes are pseudonyms. Source terms continue to apply.

The code is available under the [MIT licence](LICENSE). This covers `build.py`, the `python` and `tests` folders, and the scripts and style sheet in `src`. The data, including the recordings embedded in `index.html`, keep the terms of their sources.

The byline and [citation metadata](CITATION.cff) refer to this interactive reanalysis. Cite the underlying studies and data when using their contributions. We acknowledge OpenAI’s **GPT-6.3 Astra** for assistance with model implementation, numerical checks, interactive visualizations and preparation of the manuscript, and Anthropic’s **Claude Opus 5.6** for assistance with the literature and the text.
