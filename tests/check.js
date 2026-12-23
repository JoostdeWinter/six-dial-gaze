/** Run with Node.js. The tests read the same self-contained article as the browser. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const model = require('../src/model.js');
const recordings = require('../src/recordings.js');
const read = (file) => fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
const page = read('index.html');
const match = page.match(/<script id="articleData" type="application\/json">([\s\S]+?)<\/script>/);
assert.ok(match);
const data = JSON.parse(match[1]);
assert.equal(data.videos.length, 7);
const blocks = [
  ...page.matchAll(/<script id="replay-(\d)" type="application\/json">([\s\S]+?)<\/script>/g),
];
assert.equal(blocks.length, 7);
let totalGlances = 0;
for (const [, number, payload] of blocks) {
  const v = data.videos[Number(number) - 1];
  assert.ok(!v.frames && !v.records);
  Object.assign(v, JSON.parse(payload));
  assert.deepEqual(
    v.pointCodes,
    v.records.map((r) => r.code)
  );
  assert.equal(v.glances.length, 7);
  for (const [i, row] of v.glances[6].rows.entries()) {
    totalGlances += Math.round(row[0] * 90);
    for (const j of [0, 1, 2]) {
      const sum = v.glances.slice(0, 6).reduce((s, dial) => s + dial.rows[i][j], 0);
      assert.ok(Math.abs(sum - row[j]) < 1e-7);
    }
  }
}
assert.equal(totalGlances, 105412);
assert.deepEqual(
  data.glanceErrors.map((x) => x.toFixed(3)),
  ['0.276', '0.131', '0.130']
);
assert.equal(data.videos[6].glanceMeans[0][0].toFixed(3), '0.252');
assert.equal(data.videos[6].glanceMeans[0][5].toFixed(3), '0.429');
assert.equal(
  data.videos.reduce((n, v) => n + v.n, 0),
  595
);
for (const name of ['model.js', 'recordings.js', 'figures.js', 'replay.js', 'style.css']) {
  assert.ok(page.includes(read('src/' + name)), 'Rebuild the article before testing.');
}
assert.ok(page.includes("default-src 'none'"));
assert.doesNotMatch(page, /<(?:script|img|iframe|link)\b[^>]*\b(?:src|href)\s*=/i);
const rows = data.calibration.filter(
  (r) => r.study === '2018' && ['shared', 'pace', 'personal'].includes(r.model)
);
assert.deepEqual(
  rows.map((r) => r.model),
  ['shared', 'pace', 'personal']
);
for (const study of ['2018', '2024_full']) {
  assert.deepEqual(
    data.check.filter((r) => r.study === study && r.rule !== 'highest_activity').map((r) => r.rule),
    ['fastest_pointer', '3_base', '4_centre', '4_distance', '5_both']
  );
}
function close(actual, expected, tolerance) {
  assert.ok(Math.abs(actual - expected) < tolerance, actual + ' versus ' + expected);
}

// The study uses 420 × 420 pixel areas centred on the six dial faces.
function assignedDial(x, y) {
  const column = [326, 960, 1595].findIndex((centre) => x > centre - 210 && x <= centre + 210);
  const row = [211, 869].findIndex((centre) => y >= centre - 210 && y < centre + 210);
  return row < 0 || column < 0 ? 0 : 1 + 3 * row + column;
}

const codes = new Set();
const gains = new Map();
let decoded = 0,
  visible = 0,
  assigned = 0,
  bridged = 0;
let referenceHits = 0,
  referenceSamples = 0;
for (const v of data.videos) {
  const { frames, weights } = v;
  assert.equal(frames.length, 4500);
  assert.deepEqual(
    [...v.bw].sort((a, b) => a - b),
    data.band
  );
  assert.equal(v.points.length, 13);
  for (const plot of v.points) {
    assert.equal(plot.rows.length, v.n);
    assert.ok(plot.rows.every((row) => row.length === 3 && row.every(Number.isFinite)));
  }
  const { subjects, shares } = recordings.decode(v.records);
  assert.equal(subjects.length, v.n);
  assert.deepEqual(
    subjects.map((s) => s.code),
    v.pointCodes
  );
  v.points[12].rows.forEach(([observed, shared, personal], i) => {
    const { code, dial } = subjects[i];
    let entries = 0,
      last = 0;
    for (const sample of dial) {
      if (sample && sample !== last) {
        entries++;
        last = sample;
      }
    }
    close(observed, entries / 90, 1e-6);
    const gain = Math.abs(observed - shared) - Math.abs(observed - personal);
    gains.set(code, (gains.get(code) || 0) + gain);
  });
  assert.equal(new Set(subjects.map((s) => s.code)).size, v.n);
  decoded += subjects.length;
  for (const subject of subjects) {
    codes.add(subject.code);
    assert.equal(subject.xy.length, 9000);
    assert.equal(subject.dial.length, 4500);
    assert.ok(Object.values(subject.profile).every(Number.isFinite));
  }
  assert.equal(shares.length, frames.length);
  for (const [t, share] of shares.entries()) {
    const counts = Array(6).fill(0);
    let onDial = 0;
    for (const { xy, dial } of subjects) {
      const x = xy[2 * t],
        y = xy[2 * t + 1],
        label = dial[t];
      assert.ok(label <= 6);
      if (label) {
        counts[label - 1]++;
        onDial++;
      }
      if (Number.isNaN(x)) {
        // Original dial assignments sometimes bridge gaps in the coordinate stream.
        assert.ok(Number.isNaN(y));
        if (label) bridged++;
      } else {
        assert.ok(x >= 0 && x < 1920 && y >= 0 && y < 1080);
        assert.equal(assignedDial(x, y), label);
        visible++;
      }
    }
    assigned += onDial;
    assert.deepEqual(
      share,
      counts.map((n) => (onDial ? n / onDial : null))
    );
  }
  // Withhold all saved group summaries and recompute from the stimulus alone.
  const inputs = frames.map((row) => row.slice(0, 12));
  const result = model.predict(inputs, weights);
  // One reference operator per video. The browser's full rows and the twelve
  // stimulus columns alone must give identical personalized predictions.
  // Removing the recorded trajectory after calibration cannot change them.
  // The maximum fitted pace selects the same trial as the Python test,
  // independent of the order in which the operators were coded.
  const reference = subjects.reduce((a, b) => (a.profile.pace > b.profile.pace ? a : b));
  const personalized = { ...weights, ...reference.profile };
  const expected = model.predict(inputs, personalized);
  for (const [t, p] of expected.occupancy.entries()) {
    const label = reference.dial[t];
    if (!label) continue;
    const cutoff = Math.max(...p) - 1e-12;
    if (p[label - 1] >= cutoff) referenceHits += 1 / p.filter((value) => value >= cutoff).length;
    referenceSamples++;
  }
  reference.xy.fill(NaN);
  reference.dial.fill(0);
  assert.deepEqual(model.predict(frames, { ...weights, ...reference.profile }), expected);
  const mean = Array(6).fill(0);
  for (const [t, p] of result.occupancy.entries()) {
    assert.ok(p.every((x) => x >= 0 && x <= 1));
    close(
      p.reduce((a, b) => a + b),
      1,
      1e-11
    );
    if (t < 9) assert.ok(result.leave[t].every((q) => q === 0));
    p.forEach((value, j) => {
      mean[j] += value / 4500;
    });
    const row = frames[t];
    assert.equal(row.length, 54);
    close(
      row.slice(12, 18).reduce((a, b) => a + b),
      10000,
      3.01
    );
    for (let j = 0; j < 6; j++) {
      const first = 24 + j * 5;
      const sum = row.slice(first, first + 5).reduce((a, b) => a + b);
      close(sum, t < 9 ? 0 : 100, 2.01);
    }
  }
  close(result.rate, v.means[3][6], 5.1e-8);
  v.bw.forEach((b, j) =>
    close(mean[j] * weights.on_dial_pct, v.means[2][data.band.indexOf(b)], 5.1e-8)
  );
  // Altering the stimulus at frame 40 cannot influence predictions before frame 49.
  const changed = inputs.slice(0, 60).map((row) => row.slice());
  changed[40][6] += 350;
  const second = model.predict(changed, weights);
  assert.deepEqual(second.occupancy.slice(0, 49), result.occupancy.slice(0, 49));
  assert.notDeepEqual(second.occupancy[49], result.occupancy[49]);
}
assert.equal(referenceSamples, 29_163);
close(referenceHits, 11_362, 1e-7);
assert.equal(decoded, 595);
assert.equal(codes.size, 86);
assert.equal([...gains.values()].filter((gain) => gain > 0).length, 70);
assert.equal(visible, 2_629_579);
assert.equal(assigned, 2_511_366);
assert.equal(bridged, 32_353);
console.log(
  'Verified 595 recordings, 31,500 frames, replay geometry, prediction delay and shared means.'
);

// Every local citation and link must resolve within the standalone article.
const ids = [...page.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
const anchors = [...page.matchAll(/href="#([^"]+)"/g)].map((match) => match[1]);
for (const name of anchors) assert.ok(ids.includes(name), 'Broken link to ' + name);
for (const name of ids.filter((id) => /^ref\d+$/.test(id))) {
  assert.ok(anchors.includes(name), 'Uncited reference ' + name);
}
