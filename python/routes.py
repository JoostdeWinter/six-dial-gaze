"""Middle-dial hits during rapid transitions between outer columns.

Run with Python and NumPy alongside recordings.py. The denominator is all
eligible outer-to-outer transitions, including those with no middle hit.
The main analysis uses five-sample endpoint runs and a maximum 140 ms
between the last origin sample and first destination sample (seven steps).
The endpoints are area assignments, not fixation or saccade detections.
"""
from typing import NamedTuple

import numpy as np

from dial_model import SAMPLE_HZ
from recordings import load_recordings


STEP = 1000 // SAMPLE_HZ


class Route(NamedTuple):
    video: int
    operator: int
    start: int
    origin: int
    destination: int
    cross_row: bool
    elapsed: int
    complete: bool
    hit: bool
    hit_samples: int
    origin_row: bool
    destination_row: bool
    first_hit: int
    monotone: bool


def routes(video, operator, labels, xy, minimum=5):
    """Yield adjacent sustained runs on opposite outer columns.

    Duration is measured in consecutive samples with the same nonzero
    assignment. Unassigned samples break runs. Repeated sustained runs on
    one dial are skipped as a pair, so the last run before a change supplies
    the departure. A middle run that also meets the duration threshold
    becomes a separate endpoint, so these results concern rapid transfers
    without a sustained middle visit. The route outcome is at least one
    intermediate label on either middle dial.
    """
    starts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
    ends = np.r_[starts[1:], len(labels)]
    keep = (ends - starts >= minimum) & (labels[starts] > 0)
    starts, ends = starts[keep], ends[keep]
    dials = labels[starts].astype(int) - 1
    opp = np.abs(np.diff(dials % 3)) == 2
    for i in np.flatnonzero(opp):
        t, u = ends[i] - 1, starts[i + 1]
        a, b = dials[i], dials[i + 1]
        between = labels[t + 1:u]
        # Labels 2 and 5 are the upper and lower middle dials.
        indices = np.flatnonzero((between == 2) | (between == 5))
        via = between[indices]
        path = xy[t:u + 1]
        complete = np.isfinite(path).all()
        monotone = complete and np.all(np.diff(path[:, 0]) * np.sign(b % 3 - a % 3) > 0)
        yield Route(
            video, operator, t, a + 1, b + 1, a // 3 != b // 3,
            (u - t) * STEP, complete, bool(len(via)), len(via),
            np.any(via == 2 + 3 * (a // 3)), np.any(via == 2 + 3 * (b // 3)),
            (indices[0] + 1) * STEP if len(indices) else -1, monotone,
        )


def records():
    """Calculate all three endpoint definitions in one pass over the trials."""
    samples = {m: [] for m in (3, 5, 7)}
    for video in range(1, 8):
        trial = load_recordings(video)
        for operator, labels, xy in zip(trial.codes, trial.labels, trial.xy):
            for m, result in samples.items():
                result.extend(routes(video, operator, labels, xy, m))
    return {m: np.rec.fromrecords(result, names=Route._fields) for m, result in samples.items()}


def totals(data):
    for diagonal in (False, True):
        group = data[data.cross_row == diagonal]
        print("diagonal" if diagonal else "same row",
              f"{group.hit.sum()}/{len(group)} = {100 * group.hit.mean():.2f}%")


def effort_seven(data):
    """Count unambiguous single-sample middle assignments on the slowest dial."""
    last = data[(data.video == 7) & (data.hit_samples == 1)]
    # The upper row is coded 1–3. With one middle sample, flags for
    # either endpoint in the upper row identify a hit on dial 2.
    top = ((last.origin <= 3) & last.origin_row) | (
        (last.destination <= 3) & last.destination_row
    )
    recordings = load_recordings(7)
    entries = np.zeros(7, dtype=int)
    for labels in recordings.labels:
        assigned = labels[labels > 0]
        first = np.r_[True, np.diff(assigned) != 0]
        entries += np.bincount(assigned[first], minlength=7)
    seconds = recordings.labels.shape[0] * recordings.labels.shape[1] / SAMPLE_HZ
    print("Effort 7, upper middle 0.03 Hz and lower right 0.48 Hz")
    print("Entries", entries[[2, 6]], "rates", entries[[2, 6]] / seconds)
    print("Upper middle single samples in rapid transfers", top.sum(),
          "percentage of upper middle entries", 100 * top.sum() / entries[2])


def diagnostic(data):
    for diagonal in (False, True):
        g = data[data.cross_row == diagonal]
        z = g[g.hit]
        print("diagonal" if diagonal else "same row")
        if diagonal:
            print("origin-row only", (z.origin_row & ~z.destination_row).sum(),
                  "destination-row only", (z.destination_row & ~z.origin_row).sum(),
                  "both", (z.origin_row & z.destination_row).sum())
        else:
            print("middle on same row", z.origin_row.sum(), "of", len(z))
        print("monotone paths", g.monotone.sum(), "of", len(g))
        print("single middle sample", (z.hit_samples == 1).sum(), "of", len(z))
        print("elapsed ms (quartiles)", np.percentile(g.elapsed, [25, 50, 75]))
        print("first hit ms (quartiles)", np.percentile(z.first_hit, [25, 50, 75]))
        for ms in np.unique(g.elapsed):
            h = g[g.elapsed == ms]
            print(ms, h.hit.sum(), len(h), round(100 * h.hit.mean(), 2))


def paired(data, fields):
    """Equal-weight strata containing at least one route of each type.

    Compute both rates separately in each stratum before averaging. A
    participant can contribute multiple strata when matching by video.
    """
    _, index = np.unique(data[list(fields)], return_inverse=True)
    index = index.ravel()
    total, hits = [], []
    for diagonal in (False, True):
        subset = data.cross_row == diagonal
        total.append(np.bincount(index[subset], minlength=index.max() + 1))
        hits.append(np.bincount(index[subset], data.hit[subset], minlength=index.max() + 1))
    use = np.min(total, axis=0) > 0
    p, q = 100 * np.array(hits)[:, use] / np.array(total)[:, use]
    print(fields, "strata", len(p), "same, diagonal, difference in pp",
          p.mean(), q.mean(), (p-q).mean(), "greater / equal / lower",
          (p>q).sum(), (p==q).sum(), (p<q).sum())


if __name__ == "__main__":
    samples = records()
    for m in (5, 3, 7):
        sample = samples[m]
        for cap in ([140, 80, 100, 200] if m == 5 else [140]):
            selected = sample[sample.elapsed <= cap]
            print("minimum endpoint ms", m * STEP, "maximum interval ms", cap)
            for name, mask in [("complete", selected.complete), ("all", slice(None))]:
                print(name)
                totals(selected[mask])
    focus = samples[5]
    focus = focus[focus.complete & (focus.elapsed <= 140)]
    diagnostic(focus)
    effort_seven(focus)
    print("restricting to monotone horizontal displacement")
    totals(focus[focus.monotone])
    for fields in (
        ("operator",),
        ("operator", "video"),
        ("operator", "video", "elapsed"),
        ("operator", "video", "origin", "elapsed"),
    ):
        paired(focus, fields)
    print("by video")
    for video in range(1, 8):
        print(video)
        totals(focus[focus.video == video])
