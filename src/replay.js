/** All interactions run locally. Nothing is stored or sent when a control changes. */
(() => {
  const dials = [0, 1, 2, 3, 4, 5];
  const positions = [
    'Top left',
    'Top centre',
    'Top right',
    'Bottom left',
    'Bottom centre',
    'Bottom right',
  ];
  const settings = [
    ['pace', 'Switching pace', 0.4, 1.2],
    ['right', 'Right vs left', 0.2, 0.6],
    ['centre', 'Centre vs sides', 0.1, 0.6],
    ['bottom', 'Lower vs upper row', -0.15, 0.6],
  ];
  const plot = element('timeline');
  const percent = (p) => Math.round(100 * p) + '%';
  const display = (id, value) => {
    element(id).textContent = value;
  };
  const decimal = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace('-', '−');
  const limit = (frame) => Math.max(0, Math.min(4499, Math.round(frame)));
  const rate = () => Number(element('speed').value);
  let frame = 400;
  let selected = 0;
  const markerCanvas = element('markers');
  const markerContext = markerCanvas.getContext('2d');
  const centreX = [326, 960, 1595];
  const centreY = [211, 869];
  const operatorMenu = element('operator');
  let video, weights, output, path, group, personalized, recordings, individual, subject;
  let running = false,
    firstFrame,
    startTime,
    stopAt,
    request;
  let nextEvent = 0;

  function dialFace(j) {
    const button = document.createElement('button');
    button.className = 'dial';
    button.onclick = () => select(j);
    button.style.setProperty('--x', (centreX[j % 3] * 100) / 1920 + '%');
    button.style.setProperty('--y', (centreY[Math.floor(j / 3)] * 100) / 1080 + '%');
    const ticks = Array.from(
      { length: 36 },
      (_, k) =>
        '<path transform="rotate(' +
        k * 10 +
        ')" stroke="#aaa" stroke-width="' +
        (k % 3 ? 1 : 1.8) +
        '" d="M0 -51 V' +
        (k % 3 ? -48 : -44) +
        '"/>'
    ).join('');
    button.innerHTML =
      '<svg viewBox="-70 -70 140 140" aria-hidden="true">' +
      '<circle class="winner" r="65" stroke="#b2460c" stroke-width="2.8" fill="none"/>' +
      '<circle r="53" stroke="#888" fill="white"/>' +
      ticks +
      '<circle class="predictRing" r="58" stroke="#b2460c" stroke-width="4.3" fill="none" transform="rotate(-90)"/>' +
      '<path class="line" stroke="#555" stroke-width="2.6" stroke-dasharray="6 4" d="M0 0V-51"/>' +
      '<path class="pointer" d="M-2.8 2L0 -47L2.8 2Z" fill="#000"/>' +
      '<circle r="4.3" fill="#000"/></svg>' +
      '<span class="label"><span class="scale"></span><span class="blue"></span><span class="orange"></span></span>';
    element('dials').append(button);
    const parts = { button };
    for (const name of ['predictRing', 'line', 'pointer', 'blue', 'orange', 'scale']) {
      parts[name] = button.querySelector('.' + name);
    }
    return parts;
  }

  const faces = dials.map(dialFace);
  const gauges = ['Proximity', 'Timing', 'Combined cue'].map((name) => {
    const row = document.createElement('div');
    row.className = 'cue';
    row.innerHTML = '<span>' + name + '</span><span class="track"><i></i></span><b></b>';
    element('cueBars').append(row);
    return row;
  });
  const targets = dials.slice(1).map(() => {
    const row = element('options').insertRow();
    return dials.map(() => row.insertCell());
  });

  function select(index) {
    selected = index;
    faces.forEach((face, j) => face.button.setAttribute('aria-pressed', String(index === j)));
    display('focus', video.bw[index].toFixed(2) + ' Hz dial');
    display('slot', positions[index]);
    render();
  }

  function buildSliders() {
    for (const [key, name, initial, max] of settings) {
      const label = document.createElement('label');
      label.innerHTML =
        '<output id="' +
        key +
        'Value"></output>' +
        name +
        '<input type="range" id="' +
        key +
        '" min="-' +
        max +
        '" max="' +
        max +
        '" value="' +
        initial +
        '" step="0.05">';
      element('sliders').append(label);
      element(key).onchange = refresh;
      element(key).oninput = () => display(key + 'Value', decimal(Number(element(key).value)));
    }
    element('reset').onclick = () => {
      for (const [key, , initial] of settings) element(key).value = initial;
      refresh();
    };
  }

  function operatorLabel(code) {
    return 'Operator ' + String(code).padStart(2, '0');
  }

  function loadRecordingSet() {
    const previous = operatorMenu.value;
    recordings = Recordings.decode(video.records);
    operatorMenu.replaceChildren(
      ...recordings.subjects.map((person) => new Option(operatorLabel(person.code), person.code))
    );
    if (recordings.subjects.some((person) => String(person.code) === previous)) {
      operatorMenu.value = previous;
    }
  }

  function refresh() {
    element('sampleWalk').hidden = true;
    pause();
    const id = Number(element('video').value);
    const band = video ? video.bw[selected] : 0.48;
    const different = video !== article.videos[id];
    video = article.videos[id];
    if (different) {
      // Parse the large 50 Hz payload on first selection of this video.
      if (!video.frames) {
        const data = element('replay-' + (id + 1));
        Object.assign(video, JSON.parse(data.textContent));
      }
      nextEvent = 0;
      loadRecordingSet();
    }
    const mode = element('view').value;
    group = mode === 'group';
    individual = mode === 'individual';
    personalized = element('personal').checked;
    operatorMenu.hidden = !individual;
    subject = individual ? recordings.subjects[operatorMenu.selectedIndex] : null;
    // Keep an operator selected across stimuli. Unrecorded videos are disabled.
    for (const [i, option] of Array.from(element('video').options).entries()) {
      option.disabled = individual && !article.videos[i].pointCodes.includes(subject.code);
    }
    element('personalResults').checked = personalized;
    element('adjust').hidden = mode !== 'example' || !personalized;
    element('stripKey').hidden = group;
    weights = { ...video.weights };
    path = null;
    if (group && personalized) {
      // Mean displayed scores and departure-weighted choices are distinct.
      [weights.centre, weights.right, weights.bottom] = video.meanPosition;
      output = {
        occupancy: video.frames.map((row) => row.slice(12, 18).map((x) => x / 10000)),
        leave: video.frames.map((row) => row.slice(18, 24).map((x) => x / 10000)),
      };
    } else {
      if (personalized && individual) {
        // These four values were calibrated using only other recordings.
        Object.assign(weights, subject.profile);
      }
      if (personalized && mode === 'example') {
        for (const [key] of settings) {
          const value = Number(element(key).value);
          weights[key] = (weights[key] || 0) + value;
          display(key + 'Value', decimal(value));
        }
      }
      output = DialModel.predict(video.frames, weights);
      if (mode === 'example') {
        path = DialModel.simulate(video.frames, weights, 8194 + id);
        display(
          'entryRate',
          'Expected rate ' +
            output.rate.toFixed(2) +
            ' entries/s. Zero uses the shared setting. Positive values favour faster switching or the first position in each pair.'
        );
      }
    }
    display('observedKey', path ? 'Simulated dial' : 'Recorded gaze');
    display('firstLabel', path ? 'Simulated' : 'Observed');
    display('predictionKey', group ? 'Predicted share' : 'Predicted dial');
    markerCanvas.setAttribute('aria-label', path ? 'Simulated dial centre' : 'Recorded eye positions');
    let note;
    if (group) {
      note =
        'Each blue dot marks one recorded gaze position. Observed percentages use all gaze samples assigned to dials at that instant. Orange arcs show ' +
        (personalized ? 'the mean of the individual predictions.' : 'the shared prediction.');
    } else if (individual) {
      note =
        'The blue dot marks the recorded position. The strip shows the assigned dial, including interpolated samples. The orange ring marks the most probable dial. ' +
        (personalized
          ? 'Calibration uses this operator’s other videos.'
          : 'The model uses the shared coefficients.');
    } else {
      note =
        'The blue dot marks the centre of a simulated dial. The orange ring identifies the most probable dial. Results below always use the study recordings.';
    }
    display('replayNote', note);
    display(
      'scoreNote',
      group && personalized
        ? 'Scores are averages. Choice is the share of predicted moves from the current dial to each destination.'
        : 'A higher score makes a dial more likely to be chosen. Nearby dials have an advantage when the current pointer moves slowly.'
    );
    const w = video.weights;
    display('fit', 'Shared coefficients for video ' + (id + 1));
    for (const key of ['motion', 'threshold', 'pace', 'centre', 'distance']) {
      display('weight-' + key, decimal(w[key]));
    }
    display('shareScale', w.on_dial_pct.toFixed(2) + '%');
    faces.forEach((face, j) => {
      face.scale.textContent = video.bw[j].toFixed(2) + ' Hz';
      face.button.setAttribute('aria-label', positions[j] + ' dial, ' + face.scale.textContent);
      face.line.setAttribute('transform', 'rotate(' + (video.rotation[j] * 180) / Math.PI + ')');
    });
    if (different) element('chartVideo').value = id;
    Figures.profiles();
    Figures.trends();
    select(video.bw.indexOf(band));
  }

  function observed(t, j) {
    if (group) return recordings.shares[t][j];
    if (individual) {
      const dial = subject.dial[t];
      return dial === 0 ? null : Number(dial === j + 1);
    }
    return Number(path[t] === j);
  }

  function drawMarkers() {
    const ctx = markerContext;
    ctx.clearRect(0, 0, 1920, 1080);
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = group ? 3.2 : 7;
    ctx.fillStyle = group ? 'rgba(0, 94, 195, .65)' : '#0061ca';
    const radius = group ? 13 : 25;
    let visible = 0;
    function dot(x, y) {
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
      visible++;
    }
    function plotRecord(person) {
      dot(person.xy[2 * frame], person.xy[2 * frame + 1]);
    }
    if (group) {
      for (const person of recordings.subjects) plotRecord(person);
      display('coverage', visible + ' of ' + video.n + ' gaze points visible');
    } else if (individual) {
      plotRecord(subject);
      display('coverage', visible ? 'Recorded gaze' : 'Gaze position unavailable');
    } else {
      dot(centreX[path[frame] % 3], centreY[Math.floor(path[frame] / 3)]);
      display('coverage', 'Simulated path');
    }
  }

  function ring(circle, value) {
    const length = 2 * Math.PI * Number(circle.getAttribute('r'));
    circle.setAttribute('stroke-dasharray', length * (value || 0) + ' ' + length);
  }

  function describe(cue) {
    const actual = observed(frame, selected);
    display('actual', actual == null ? '—' : group ? percent(actual) : actual ? 'Here' : 'Away');
    display('predicted', percent(output.occupancy[frame][selected]));
    // Describe the same delayed observation as the equation. The animated
    // dial faces show the present frame. Event labels are for navigation only.
    const { angle, velocity: v } = cue;
    let heading, detail;
    if (frame < 9) {
      heading = 'At the start';
      detail = 'Each dial has a one-in-six chance until the first delayed reading arrives.';
    } else if (cue.turn) {
      heading = 'Turn away detected';
      detail = 'The pointer reversed and is moving away. The model halves the combined cue.';
    } else if (Math.abs(angle) < 2) {
      heading = 'Near the threshold';
      detail =
        'A reading close to the line can prolong a glance. A crossing can occur in either direction.';
    } else if (v === 0) {
      heading = 'No measured motion';
      detail = 'When leaving a quiet dial, the model gives nearby destinations a larger advantage.';
    } else if (angle * v < 0) {
      heading = 'Approaching the line';
      detail = 'Motion attracts gaze. Reading the angle in detail requires a look at this dial.';
    } else {
      heading = 'Moving away';
      detail = 'Movement can still attract a glance while the pointer travels away from the threshold.';
    }
    display('state', frame < 9 ? heading : 'Model input · ' + heading);
    display('insight', detail);
  }

  function mechanism(cues) {
    const ready = frame >= 9;
    const cue = cues[selected];
    const hertz = video.bw[selected].toFixed(2) + ' Hz';
    display('liveHeading', 'If gaze is on the ' + hertz + ' dial');
    display(
      'stamp',
      'Input ' +
        (ready ? ((frame - 9) / 50).toFixed(2) + ' s' : '—') +
        ' · Now ' +
        (frame / 50).toFixed(2) +
        ' s'
    );
    display(
      'velocity',
      ready
        ? 'Angle from line ' + cue.angle + '° · Velocity ' + cue.velocity + '°/s'
        : 'Awaiting the first reading'
    );
    [cue.proximity, cue.timing, cue.hold].forEach((value, i) => {
      gauges[i].querySelector('i').style.transform = 'scaleX(' + (ready ? value : 0) + ')';
      gauges[i].lastChild.textContent = ready ? value.toFixed(3) : '—';
    });
    display(
      'release',
      !ready
        ? 'No visual response yet'
        : (cue.turn ? 'Turn · mean halved' : 'Mean of both cues') +
            ' · Motion contrast ' +
            decimal(DialModel.contrast(cues, weights, selected))
    );
    display('leave', (100 * output.leave[frame][selected]).toFixed(2) + '%');
    const choices = DialModel.alternatives(cues, weights, selected);
    const destinations = dials.filter((j) => j !== selected);
    destinations.forEach((j, k) => {
      const row = choices[j];
      const chance =
        group && personalized ? video.frames[frame][24 + 5 * selected + k] : 100 * row.probability;
      const values = [
        video.bw[j].toFixed(2) + ' Hz',
        decimal(row.motion),
        decimal(row.location),
        decimal(row.travel),
        decimal(row.score),
        Math.round(chance) + '%',
      ];
      targets[k].forEach((cell, col) => {
        cell.textContent = ready || col === 0 ? values[col] : '—';
      });
    });
  }

  // The graph uses a fixed six-second span. The playhead moves at both ends.
  function timeline() {
    const ctx = plot.getContext('2d');
    const width = plot.clientWidth,
      height = plot.clientHeight;
    const scale = Math.min(3, window.devicePixelRatio || 1);
    if (plot.width !== Math.round(width * scale) || plot.height !== Math.round(height * scale)) {
      plot.width = Math.round(width * scale);
      plot.height = Math.round(height * scale);
    }
    // Match the physical bitmap exactly, including fractional display scales.
    ctx.setTransform(plot.width / width, 0, 0, plot.height / height, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const start = Math.max(0, Math.min(4199, frame - 150));
    const x = (t) => 37 + ((width - 51) * (t - start)) / 300;
    const y = (p) => 12 + (height - (group ? 37 : 56)) * (1 - p);
    const line = (x1, y1, x2, y2, color) => {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    ctx.fillStyle = '#000';
    ctx.font = '11px Arial, "Liberation Sans", Helvetica, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;
    for (const p of [0, 0.5, 1]) {
      line(x(start), y(p), x(start + 300), y(p), '#ddd');
      ctx.fillText(percent(p), 32, y(p));
    }
    ctx.textAlign = 'center';
    for (let t = Math.ceil(start / 100) * 100; t <= start + 300; t += 100) {
      ctx.fillText(t / 50 + ' s', x(t), height - 10);
    }
    // The moving trace is solid. Restarting a dash pattern at the clipped
    // left edge would move its gaps relative to the underlying samples.
    // Observations are steps and predictions connect consecutive 20 ms samples.
    ctx.save();
    ctx.beginPath();
    ctx.rect(x(start), 0, x(start + 300) - x(start), height);
    ctx.clip();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.lineWidth = 2;
    // A ribbon avoids drawing spurious vertical excursions between 0 and 1.
    if (!group) {
      for (let t = start; t < start + 300; t++) {
        const state = observed(t, selected);
        ctx.fillStyle = state == null ? '#eee' : state ? '#175ea4' : '#bdd2e5';
        ctx.fillRect(x(t), y(0) + 7, x(t + 1) - x(t) + 0.4, 10);
      }
    }
    for (const prediction of group ? [false, true] : [true]) {
      ctx.beginPath();
      ctx.strokeStyle = prediction ? '#b2460c' : '#175ea4';
      let previous = null;
      for (let t = start; t <= start + 300; t++) {
        const value = prediction ? output.occupancy[t][selected] : observed(t, selected);
        if (!prediction && previous != null && previous !== value) {
          ctx.lineTo(x(t), y(previous));
        }
        if (value != null) {
          if (previous == null) ctx.moveTo(x(t), y(value));
          else if (prediction || value !== previous || t === start + 300) ctx.lineTo(x(t), y(value));
        }
        previous = value;
      }
      ctx.stroke();
    }
    ctx.restore();
    ctx.lineWidth = 1.4;
    line(x(frame), y(1) - 5, x(frame), y(0) + (group ? 3 : 18), '#000');
    for (const [val, color] of [
      [group ? observed(frame, selected) : null, '#175ea4'],
      [output.occupancy[frame][selected], '#b2460c'],
    ]) {
      if (val == null) continue;
      ctx.beginPath();
      ctx.arc(x(frame), y(val), 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = 'white';
      ctx.stroke();
    }
    plot.setAttribute('aria-valuenow', frame / 50);
    plot.setAttribute('aria-valuetext', (frame / 50).toFixed(2) + ' seconds');
    plot.onclick = (e) =>
      jump(start + ((e.clientX - plot.getBoundingClientRect().left - 37) * 300) / (width - 51));
  }

  function render() {
    const highest = Math.max(...output.occupancy[frame]);
    const tied = output.occupancy[frame].filter((p) => highest - p < 1e-12).length > 1;
    faces.forEach((face, j) => {
      const o = observed(frame, j);
      const p = output.occupancy[frame][j];
      const angle = (video.rotation[j] * 180) / Math.PI + video.frames[frame][j];
      face.pointer.setAttribute('transform', 'rotate(' + angle + ')');
      face.button.classList.toggle('best', !group && !tied && p === highest);
      ring(face.predictRing, p);
      face.blue.textContent = o == null ? '—' : group ? percent(o) : o ? '●' : '·';
      face.orange.textContent = percent(p);
    });
    drawMarkers();
    element('seek').value = frame;
    display('clock', (frame / 50).toFixed(2) + ' s');
    const cues = DialModel.readPointers(video.frames, frame);
    describe(cues[selected]);
    timeline();
    mechanism(cues);
    if (!element('sampleWalk').hidden) {
      const steps = element('sampleSteps').children;
      const start = Number(steps[0].dataset.frame);
      if (frame < start || frame >= start + steps.length) element('sampleWalk').hidden = true;
      for (const step of steps) {
        step.setAttribute('aria-pressed', String(Number(step.dataset.frame) === frame));
      }
    }
  }

  function jump(t) {
    pause();
    frame = limit(t);
    render();
  }

  function pause() {
    running = false;
    cancelAnimationFrame(request);
    display('play', 'Play');
  }

  function tick(now) {
    if (!running) return;
    const next = Math.min(
      stopAt,
      firstFrame + Math.floor((Math.max(0, now - startTime) * rate()) / 20)
    );
    if (next !== frame) {
      frame = next;
      render();
    }
    if (frame >= stopAt) pause();
    else request = requestAnimationFrame(tick);
  }

  function play(end = 4499) {
    element('sampleWalk').hidden = true;
    pause();
    if (frame >= end) jump(0);
    stopAt = end;
    running = true;
    firstFrame = frame;
    startTime = performance.now();
    display('play', 'Pause');
    request = requestAnimationFrame(tick);
  }

  buildSliders();
  article.videos.forEach((v, i) => element('video').add(new Option('Video ' + (i + 1), i)));
  element('video').value = 4;
  for (const control of ['view', 'video', 'personal', 'operator']) element(control).onchange = refresh;
  element('personalResults').onchange = () => {
    element('personal').checked = element('personalResults').checked;
    refresh();
  };
  // The examples use the actual operator, video and gaze labels. Stop at
  // the middle sample so the 20 ms interval remains visible for inspection.
  let sampleLink;
  function showTransit(link, code, start) {
    pause();
    sampleLink = link;
    element('view').value = 'individual';
    element('video').value = '4';
    if (video !== article.videos[4]) refresh();
    operatorMenu.value = String(code);
    frame = start + 1;
    refresh();

    const panel = element('sampleWalk');
    const steps = element('sampleSteps').children;
    const diagonal = subject.dial[start + 2] === 6;
    panel.querySelector('b').textContent = diagonal
      ? 'One diagonal movement'
      : 'One movement across the top row';
    panel.querySelector('span').textContent = diagonal
      ? 'The second gaze sample falls between the two middle dial areas.'
      : 'The centre dial receives one sample. The three samples are 20 ms apart.';
    for (let k = 0; k < steps.length; k++) {
      const t = start + k;
      const label = subject.dial[t];
      const location = label ? positions[label - 1] : 'Between dials';
      steps[k].dataset.frame = t;
      steps[k].textContent = (t / 50).toFixed(2) + ' s · ' + location;
    }
    panel.hidden = false;
    select(1);
    element('replayFigure').scrollIntoView({ block: 'start' });
    steps[1].focus({ preventScroll: true });
  }
  for (const [id, code, start] of [
    ['showTransit', 1, 892],
    ['showSameRow', 3, 1655],
    ['showDiagonal', 3, 1016],
  ]) {
    const link = element(id);
    if (link) link.onclick = () => showTransit(link, code, start);
  }
  for (const button of element('sampleSteps').children) {
    button.onclick = () => jump(Number(button.dataset.frame));
  }
  element('sampleClose').onclick = () => {
    element('sampleWalk').hidden = true;
    sampleLink.focus();
  };
  element('play').onclick = () => (running ? pause() : play());
  element('seek').oninput = (e) => jump(Number(e.target.value));
  element('speed').onchange = () => {
    if (running) play(stopAt);
  };
  element('replay').onclick = () => {
    const event = video.turns[nextEvent++ % video.turns.length];
    jump(event - 58);
    select(video.bw.indexOf(0.48));
    play(Math.min(4499, event + 33));
  };
  plot.onkeydown = (e) => {
    if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    jump(e.key === 'Home' ? 0 : e.key === 'End' ? 4499 : frame + (e.key === 'ArrowRight' ? 1 : -1));
  };
  // Keep the selected conditions when interactive controls are hidden in print.
  window.addEventListener('beforeprint', () => {
    pause();
    const label = (id) => element(id).selectedOptions[0].textContent;
    const viewer = individual ? label('operator') : label('view');
    display('printFrame', label('video') + ', ' + element('clock').textContent + ' · ' + viewer + '. ');
    display('printBand', 'Effort plots show the ' + label('band') + '. ');
    display('printVideo', label('chartVideo') + '. ');
  });
  window.addEventListener('resize', timeline);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pause();
  });
  refresh();
})();
