"""Describe short runs of recorded dial labels without inferring fixations.

A run ends when the dial label changes or becomes unassigned. For each
middle-column run, find the preceding and following assigned runs, skipping
gaps. All cross-display paths require opposite outer columns.
"""

from collections import Counter

import numpy as np

from recordings import load_recordings


def describe():
    totals = Counter()
    single_displacements = []
    distances = [[], [], []]
    for video in range(1, 8):
        records = load_recordings(video)
        for labels, xy in zip(records.labels, records.xy):
            edges = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
            valid = labels[edges[:-1]] > 0
            start, end = edges[:-1][valid], edges[1:][valid]
            dial = labels[start].astype(int) - 1
            totals["runs"] += len(start)
            totals["assigned_samples"] += int(np.sum(end - start))
            # Compare the same 40 ms interval centred on each run. When
            # two samples share the midpoint, use the earlier of the two.
            centre = (start + end - 1) // 2
            usable = (centre > 0) & (centre + 1 < len(labels))
            frames = centre[usable]
            finite = np.isfinite(xy).all(axis=1)
            good = finite[frames - 1] & finite[frames] & finite[frames + 1]
            displacement = np.linalg.norm(xy[frames + 1] - xy[frames - 1], axis=1)
            group = np.digitize((end - start)[usable], [5, 10])
            for index in range(3):
                distances[index].extend(displacement[(group == index) & good])
            for k in np.flatnonzero(end - start < 5):
                i, j = start[k], end[k]
                totals["short"] += 1
                totals["short_samples"] += int(j - i)
                if j - i == 1:
                    totals["one_sample"] += 1
                    if 0 < i < len(labels) - 1 and np.isfinite(xy[i-1:i+2]).all():
                        single_displacements.append(np.linalg.norm(xy[i+1] - xy[i-1]))
                if dial[k] % 3 != 1:
                    continue
                totals["middle_column"] += 1
                if k == 0 or k + 1 == len(dial):
                    continue
                before, middle, after = dial[k-1:k+2]
                if {before % 3, after % 3} != {0, 2}:
                    continue
                totals["opposite_outer_columns"] += 1
                first, last = end[k - 1] - 1, start[k + 1]
                trajectory = xy[first:last + 1]
                steps = np.diff(trajectory[:, 0])
                if np.isfinite(trajectory).all() and (np.all(steps > 0) or np.all(steps < 0)):
                    totals["monotonic_x"] += 1
                    if last - first <= 5:
                        totals["monotonic_within_100_ms"] += 1
                if before // 3 != after // 3:
                    totals["diagonal"] += 1
                elif before // 3 == middle // 3:
                    totals["same_row"] += 1
                    if 0 < i and j < len(labels) and np.isfinite(xy[i-1:j+1]).all():
                        dx, dy = xy[j] - xy[i-1]
                        totals["same_row_complete"] += 1
                        if dx * np.sign(after - before) > 420 and abs(dy) < 420:
                            totals["same_row_over_one_area_width"] += 1
    totals["one_sample_complete"] = len(single_displacements)
    summary = [(len(values), float(np.median(values))) for values in distances]
    return dict(totals), float(np.median(single_displacements)), summary


if __name__ == "__main__":
    counts, median, summary = describe()
    for name, count in counts.items():
        print(name, count)
    print(f"Median displacement across a single-sample run (40 ms) {median:.1f} pixels")
    for interval, (n, med) in zip(("under 100", "100 to <200", "200 or more"), summary):
        print(f"Runs of {interval} ms, {n} usable, median 40 ms displacement {med:.1f} pixels")
