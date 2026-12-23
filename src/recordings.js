/**
 * Decode the 2018 eye-tracker samples for replay. These are comparison data.
 * The probability model operates on display readings and fitted weights only.
 */
const Recordings = (() => {
  const samples = 4500;
  function bytes(text) {
    const binary = atob(text);
    const decoded = new Uint8Array(binary.length);
    for (let k = 0; k < binary.length; k++) decoded[k] = binary.charCodeAt(k);
    return decoded;
  }

  // Alternating x and y differences in tenths of a pixel. Each byte holds
  // a signed difference in zigzag form. A 255 introduces two wider bytes.
  function coordinates(record) {
    const data = bytes(record.xy);
    const out = new Float32Array(samples * 2);
    const position = [0, 0];
    let cursor = 0;
    for (let k = 0; k < out.length; k++) {
      let word = data[cursor++];
      if (word === 255) word = data[cursor++] | (data[cursor++] << 8);
      position[k % 2] += word % 2 ? -(word + 1) / 2 : word / 2;
      const coordinate = position[k % 2];
      out[k] = coordinate < 0 ? NaN : coordinate / 10;
    }
    if (cursor !== data.length) throw Error('Invalid gaze coordinate stream.');
    for (const [k, exact] of record.exact) out[k] = exact;
    return out;
  }

  // Each pair of bytes gives the first frame and dial of a constant run.
  // Zero means no dial was assigned, even if a point is visible between dials.
  function assignments(record) {
    const data = bytes(record.dial);
    const words = new DataView(data.buffer);
    const labels = new Uint8Array(samples);
    for (let k = 0; k < data.length; k += 2) {
      const current = words.getUint16(k, true);
      const end = k + 2 < data.length ? words.getUint16(k + 2, true) >> 3 : samples;
      labels.fill(current & 7, current >> 3, end);
    }
    return labels;
  }

  function decode(records) {
    const counts = Array.from({ length: samples }, () => new Uint8Array(7));
    const subjects = records.map((record) => {
      const { code, pace, centre, right, bottom } = record;
      const xy = coordinates(record);
      const dial = assignments(record);
      for (let t = 0; t < samples; t++) counts[t][dial[t]]++;
      return { code, xy, dial, profile: { pace, centre, right, bottom } };
    });
    const shares = counts.map((row) => {
      const n = records.length - row[0];
      return Array.from(row.slice(1), (number) => (n ? number / n : null));
    });
    return { subjects, shares };
  }
  return { decode };
})();
if (typeof module !== 'undefined') module.exports = Recordings;
