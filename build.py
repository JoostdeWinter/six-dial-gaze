"""Build the single-file article from the sources and coded recordings."""
from pathlib import Path
import csv
import json
from collections import defaultdict
from statistics import correlation, fmean

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA = ROOT / "data"


def read_text(path):
    return path.read_text(encoding="utf-8")


def table(filename):
    with filename.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def add_glances(article):
    """Match source counts and held-out predictions in the scatter plots' order."""
    bands = ("003", "005", "012", "020", "032", "048")
    counts = table(DATA / "glances.csv")
    lookup = {(int(r["video"]), int(r["code"])): r for r in counts}
    assert len(lookup) == len(counts) == 595
    totals = [[], [], []]
    by_person = defaultdict(list)

    def column_means(matrix):
        return list(map(fmean, zip(*matrix)))

    for i, video in enumerate(article["videos"], 1):
        observations = []
        for code in video["pointCodes"]:
            r = lookup.pop((i, code))
            observed = [int(r["n_" + band]) / 90 for band in bands]
            predictions = [
                [float(r[setting + "_" + band]) for band in bands]
                for setting in ("shared", "pace", "personal")
            ]
            for errors, prediction in zip(totals, predictions):
                errors.append(abs(sum(observed) - sum(prediction)))
            values = [observed, predictions[0], predictions[2]]
            record = [row + [sum(row)] for row in values]
            observations.append(record)
            by_person[code].append(record)
        video["glanceMeans"] = [column_means(group) for group in zip(*observations)]
        video["glances"] = []
        for band in range(7):
            rows = [[series[band] for series in record] for record in observations]
            observed, _, personal = zip(*rows)
            video["glances"].append({
                "rows": [[round(value, 9) for value in row] for row in rows],
                "r": correlation(observed, personal),
                "errors": [fmean(abs(row[0] - row[j]) for row in rows) for j in (1, 2)],
            })
    assert not lookup and len(by_person) == 86
    article["glanceErrors"] = list(map(fmean, totals))
    # Average within each operator first, then weight the 86 operators equally.
    article["glanceMeans"] = [
        column_means([column_means([record[k] for record in records])
                      for records in by_person.values()]) for k in range(3)
    ]


def load_article():
    article = json.loads(read_text(DATA / "summary.json"))
    weights = table(ROOT / "python" / "coefficients.csv")
    assert len(article["videos"]) == len(weights) == 7
    for i, video in enumerate(article["videos"], 1):
        coefficients = weights[i - 1]
        assert int(coefficients.pop("held_out_video")) == i
        video["weights"] = {k: float(v) for k, v in coefficients.items()}
        with (DATA / f"video-{i}.csv").open(encoding="utf-8") as stream:
            rows = csv.reader(stream)
            next(rows)
            frames = [list(map(int, row)) for row in rows]
        assert len(frames) == 4500 and all(len(row) == 54 for row in frames)
        video["frames"] = frames
        records = json.loads(read_text(DATA / f"gaze-{i}.json"))
        allowed = {"code", "xy", "dial", "exact", "pace", "centre", "right", "bottom"}
        assert all(set(r) == allowed for r in records)
        assert len({r["code"] for r in records}) == len(records) == video["n"]
        # Align the operator picker and all scatter plots by code.
        by_code = {row["code"]: row for row in records}
        codes = video["pointCodes"]
        assert len(codes) == video["n"] and set(codes) == set(by_code)
        video["records"] = [by_code[code] for code in codes]
    article["intervals"] = table(DATA / "parsimony-intervals.csv")
    article["check"] = table(DATA / "parsimony.csv")
    article["calibration"] = table(DATA / "calibration_comparison.csv")
    article["transfer"] = table(DATA / "comparison.csv")
    article["window"] = table(DATA / "bandwidth.csv")
    add_glances(article)
    return article


def render():
    article = load_article()
    replays = []
    for i, video in enumerate(article["videos"], 1):
        playback = {key: video.pop(key) for key in ("frames", "records")}
        payload = json.dumps(playback, allow_nan=False, separators=(",", ":"))
        assert "<" not in payload
        replays.append(f'<script id="replay-{i}" type="application/json">{payload}</script>')
    data = json.dumps(article, allow_nan=False, separators=(",", ":"))
    template = read_text(SRC / "article.html")
    for slot, content in {
        "STYLE": read_text(SRC / "style.css"),
        "RECORDINGS": read_text(SRC / "recordings.js"),
        "MODEL": read_text(SRC / "model.js"),
        "FIGURES": read_text(SRC / "figures.js"),
        "REPLAY": read_text(SRC / "replay.js"),
        "REPLAYS": "\n".join(replays),
        "DATA": data.replace("<", r"\u003c"),
    }.items():
        marker = "{{" + slot + "}}"
        assert template.count(marker) == 1
        template = template.replace(marker, content)
    return template


if __name__ == "__main__":
    (ROOT / "index.html").write_text(render(), encoding="utf-8", newline="\n")
