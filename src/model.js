/**
 * Autonomous gaze model for the full display. Each update represents 20 ms.
 * The only experimental inputs here are quantized pointer angle and velocity.
 * Group observations and recorded gaze never enter the update.
 */
const DialModel = (() => {
  const count = 6;
  const delay = 9;
  const columns = [326, 960, 1595];
  const dials = [0, 1, 2, 3, 4, 5];
  const separation = dials.map((i) =>
    dials.map((j) => {
      const dx = columns[i % 3] - columns[j % 3];
      const dy = (Math.floor(i / 3) - Math.floor(j / 3)) * 658;
      return Math.hypot(dx, dy) / 634.5 - 1;
    })
  );

  function readPointers(frames, t) {
    const u = Math.max(0, t - delay);
    const previous = u >= delay ? frames[u - delay] : frames[u];
    return dials.map((j) => {
      const angle = frames[u][j];
      const velocity = frames[u][count + j];
      const past = previous[count + j];
      const change = Math.abs(velocity - past);
      const speed = Math.abs(velocity);
      const activity = Math.log1p((speed + change / 2) / 20);
      const projected = angle + 0.27 * velocity;
      const arrival = speed ? -projected / velocity : Infinity;
      const proximity = Math.exp(-Math.abs(projected) / 40);
      const timing = (speed / (20 + speed)) * Math.exp(-0.5 * ((arrival - 0.4) / 0.4) ** 2);
      const turn = velocity * past < 0 && angle * velocity > 0;
      const hold = (proximity + timing) * (turn ? 0.25 : 0.5);
      return { angle, velocity, past, change, activity, proximity, timing, turn, hold };
    });
  }

  function position(weights, j) {
    return (
      (j % 3 === 1 ? weights.centre : 0) +
      ((j % 3) - 1) * (weights.right || 0) +
      (j < 3 ? -1 : 1) * (weights.bottom || 0)
    );
  }

  /** Conditional on departing from source, normalize over five alternatives. */
  function alternatives(cues, weights, source) {
    const price = weights.distance * Math.exp(-cues[source].activity);
    let total = 0;
    const rows = dials.map((j) => {
      const motion = weights.motion * cues[j].activity;
      const location = position(weights, j);
      const travel = price * separation[source][j];
      const score = motion + location - travel;
      const weight = j === source ? 0 : Math.exp(score);
      total += weight;
      return { motion, location, travel, score, weight };
    });
    for (const row of rows) row.probability = row.weight / total;
    return rows;
  }

  function contrast(cues, weights, j) {
    const mean = cues.reduce((sum, cue) => sum + cue.activity, 0) / count;
    return (weights.motion * (cues[j].activity - mean)) / 2;
  }

  function switchRate(cues, weights, j) {
    const logOdds = weights.threshold * cues[j].hold + contrast(cues, weights, j) - weights.pace;
    return 1 / (1 + Math.exp(logOdds));
  }

  // At update t the previous state's age is one frame less than the elapsed age.
  // Age 12 is an open-ended bin. All longer glances have identical readiness.
  const readiness = Array.from({ length: 13 }, (_, a) => Math.min(1, Math.max(0, (a - 7) / 5)));

  function predict(frames, weights) {
    const occupancy = [];
    const leave = [];
    let mass = new Float64Array(13 * count);
    let next = new Float64Array(mass.length);
    mass.fill(1 / count, 0, count);
    occupancy.push(dials.map(() => 1 / count));
    leave.push(dials.map(() => 0));
    let expectedEntries = 1;

    for (let t = 1; t < frames.length; t++) {
      const cues = readPointers(frames, t);
      const departing = [];
      next.fill(0);
      for (const j of dials) {
        const rate = t >= delay ? switchRate(cues, weights, j) : 0;
        let exits = 0;
        for (let age = 0; age < readiness.length; age++) {
          const prob = mass[count * age + j];
          const moved = prob * readiness[age] * rate;
          exits += moved;
          next[count * Math.min(age + 1, 12) + j] += prob - moved;
        }
        departing[j] = exits / occupancy[t - 1][j];
        if (!exits) continue;
        expectedEntries += exits;
        const rows = alternatives(cues, weights, j);
        for (const k of dials) next[k] += exits * rows[k].probability;
      }
      const totals = [0, 0, 0, 0, 0, 0];
      for (let i = 0; i < next.length; i++) totals[i % count] += next[i];
      occupancy.push(totals);
      leave.push(departing);
      [mass, next] = [next, mass];
    }
    return { occupancy, leave, rate: (50 * expectedEntries) / frames.length };
  }

  /** One repeatable illustrative path, sampled separately from the probabilities. */
  function simulate(frames, weights, seed) {
    let state = seed;
    function draw() {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 4294967296;
    }
    let here = Math.floor(draw() * count);
    let entered = 0;
    const path = [here];
    for (let t = 1; t < frames.length; t++) {
      const age = Math.min(12, t - entered - 1);
      const cues = readPointers(frames, t);
      if (draw() < readiness[age] * switchRate(cues, weights, here)) {
        const rows = alternatives(cues, weights, here);
        let sample = draw();
        for (const j of dials) {
          sample -= rows[j].probability;
          if (sample < 0) {
            here = j;
            entered = t;
            break;
          }
        }
      }
      path.push(here);
    }
    return path;
  }

  return { predict, simulate, readPointers, alternatives, contrast };
})();
if (typeof module !== 'undefined') module.exports = DialModel;
