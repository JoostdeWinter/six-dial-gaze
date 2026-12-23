/** The article uses the same axis conventions and keyboard controls throughout. */
const Figures = (() => {
  const hz = (value) => value.toFixed(2) + ' Hz';
  const blue = '#175ea4';
  const orange = '#b2460c';
  const nice = (n) => Number(n.toFixed(3));
  const pct = (n) => Number(n).toFixed(2) + '%';
  const fixed = (n, digits) => Number(n).toFixed(digits);
  const text = (x, y, value, anchor = 'middle', size = 12) =>
    '<text x="' +
    x +
    '" y="' +
    y +
    '" font-size="' +
    size +
    '" text-anchor="' +
    anchor +
    '">' +
    value +
    '</text>';

  function range(values) {
    const low = Math.min(...values);
    const high = Math.max(...values);
    const scale = 10 ** Math.floor(Math.log10(Math.max(1e-6, high - low) / 4));
    const step = scale * [1, 2, 2.5, 5, 10].find((v) => v * scale >= (high - low) / 5);
    const start = Math.max(0, Math.floor(low / step - 0.06) * step);
    const length = Math.ceil((high - start) / step + 0.06) + 1;
    return Array.from({ length }, (_, i) => nice(start + i * step));
  }

  // Include header text with every value for the narrow, stacked view.
  function tableRow(id, label, values, active = false) {
    const headers = element(id).closest('table').tHead.rows[0].cells;
    return (
      '<tr class="' +
      (active ? 'current' : '') +
      '"><th scope="row">' +
      label +
      '</th>' +
      values
        .map((value, i) => {
          const measure = headers[i + 1].innerHTML.replace(/<br>/g, ' ');
          return '<td data-measure="' + measure + '">' + value + '</td>';
        })
        .join('') +
      '</tr>'
    );
  }

  function plot(id, { x, series, unit, xlabel, ylabel, ticks, initial, event = false, focus }) {
    const box = element(id);
    const yTicks = ticks || range(series.flat());
    const top = 14,
      bottom = 217,
      left = 51,
      right = 394;
    const minX = event ? -500 : x[0] === 0.03 ? 0 : x[0];
    const maxX = x[x.length - 1];
    const xPos = (v) => left + ((v - minX) * (right - left)) / (maxX - minX);
    const yPos = (v) => bottom - ((v - yTicks[0]) * (bottom - top)) / (yTicks.at(-1) - yTicks[0]);
    const format = (number) => number.toFixed(unit === '%' ? 1 : 3) + unit;
    const at = (i) => (event ? x[i] + ' ms' : x[0] === 0.03 ? hz(x[i]) : 'Level ' + x[i]);
    let svg = '';
    for (const tick of yTicks) {
      const y = yPos(tick);
      svg += '<path d="M' + left + ' ' + y + ' H' + right + '" class="grid"/>';
      svg += text(left - 8, y + 4, tick + (unit === '%' ? '%' : ''), 'end');
    }
    const marks = event ? [-500, -250, 0, 250, 500] : x;
    marks.forEach((v, i) => {
      const narrow = x[0] === 0.03 && i < 2;
      const label = event ? v : x[0] === 0.03 ? v.toFixed(2) : v;
      svg += text(xPos(v), bottom + 19, label, narrow ? (i ? 'start' : 'end') : 'middle');
    });
    svg += text((left + right) / 2, bottom + 43, xlabel, 'middle', 13);
    if (event) svg += '<path d="M' + xPos(0) + ' 8V217" stroke="#777" stroke-dasharray="3 4"/>';
    svg += '<path class="cursor" d="M0 5V219" stroke="#444" opacity=".45"/>';
    series.forEach((line, k) => {
      const points = line.map((value, i) => nice(xPos(x[i])) + ',' + nice(yPos(value))).join(' ');
      const style = ['reading', 'estimate', 'control'][k];
      svg += '<polyline class="trace ' + style + '" points="' + points + '" />';
      if (!event)
        line.forEach((v, i) => {
          const a = xPos(x[i]),
            b = yPos(v);
          svg += k
            ? '<path d="M' +
              a +
              ' ' +
              (b - 5) +
              ' l5 5 -5 5 -5 -5Z" fill="white" stroke="' +
              orange +
              '" stroke-width="2"/>'
            : '<circle cx="' + a + '" cy="' + b + '" r="4.3" fill="' + blue + '" stroke="white"/>';
        });
    });
    box.innerHTML =
      '<div class="subhead">' +
      ylabel +
      '</div><svg viewBox="0 0 420 268" tabindex="0" role="slider" aria-label="' +
      ylabel +
      ' by ' +
      xlabel +
      '" aria-valuemin="0" aria-valuemax="' +
      (x.length - 1) +
      '">' +
      svg +
      '</svg><output></output>';
    const graph = box.querySelector('svg');
    const cursor = box.querySelector('.cursor');
    const output = box.querySelector('output');
    let index = initial;
    function inspect(i) {
      index = Math.max(0, Math.min(x.length - 1, i));
      cursor.setAttribute('transform', 'translate(' + xPos(x[index]) + ',0)');
      const values = series.map((line) => format(line[index]));
      const labels = ['Observed', 'Predicted', 'No turn rule'];
      graph.setAttribute('aria-valuenow', index);
      graph.setAttribute(
        'aria-valuetext',
        at(index) + ', ' + values.map((n, k) => labels[k] + ' ' + n).join(', ')
      );
      output.innerHTML =
        at(index) +
        values
          .map(
            (value, k) =>
              '<span class="' +
              ['blue', 'orange', 'gray'][k] +
              '" title="' +
              labels[k] +
              '">' +
              value +
              '</span>'
          )
          .join('');
    }
    function nearest(e) {
      const rect = graph.getBoundingClientRect();
      const p = ((e.clientX - rect.left) * 420) / rect.width;
      const distances = x.map((n) => Math.abs(xPos(n) - p));
      return distances.indexOf(Math.min(...distances));
    }
    graph.onpointermove = (e) => inspect(nearest(e));
    graph.onpointerleave = () => inspect(initial);
    graph.onclick = (e) => {
      inspect(nearest(e));
      if (focus) focus(index);
    };
    graph.onkeydown = (e) => {
      if (e.key === 'Enter' && focus) focus(index);
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
      e.preventDefault();
      inspect(
        e.key === 'Home' ? 0 : e.key === 'End' ? x.length - 1 : index + (e.key === 'ArrowLeft' ? -1 : 1)
      );
    };
    inspect(index);
  }

  function events() {
    const omit = element('omit').checked;
    for (const [kind, id] of [
      ['near_miss', 'turnsPlot'],
      ['crossing', 'crossPlot'],
    ]) {
      const rows = article.events[kind].trace;
      plot(id, {
        x: rows.map((_, i) => (i - 25) * 20),
        series: (omit ? [0, 2, 3] : [0, 2]).map((k) => rows.map((row) => row[k])),
        unit: '%',
        xlabel: 'Time from event (ms)',
        ylabel: 'Share watching the 0.48 Hz dial',
        ticks: [0, 10, 20, 30, 40, 50, 60],
        initial: 45,
        event: true,
      });
    }
  }

  function trends() {
    const personal = element('personal').checked;
    const dial = Number(element('band').value);
    const video = Number(element('chartVideo').value);
    element('seriesKey').textContent = personal ? 'Personalized prediction' : 'Shared prediction';
    const rows = article.calibration.filter(
      (r) => r.study === '2018' && ['shared', 'pace', 'personal'].includes(r.model)
    );
    element('metrics').innerHTML = rows
      .map((row, i) =>
        tableRow(
          'metrics',
          ['Shared', 'Pace only', 'Pace + position'][i],
          [
            pct(row.individual),
            pct(row.group),
            fixed(row.time_mae, 2),
            fixed(row.total_rate_mae, 3),
            fixed(article.glanceErrors[i], 3),
          ],
          i === (personal ? 2 : 0)
        )
      )
      .join('');
    const changeBand = (index) => {
      element('band').value = index;
      trends();
    };
    for (const [k, suffix] of ['Time', 'Rate'].entries()) {
      const glances = k && element('measure').value === 'glances';
      const labels = {
        unit: k ? (glances ? ' glances/s' : ' entries/s') : '%',
        ylabel: k
          ? glances
            ? 'Glances per second'
            : 'Area entries per second'
          : 'Time on dial (% of 90 s)',
      };
      const columns = glances ? [0, personal ? 2 : 1] : [k, (personal ? 4 : 2) + k];
      const overall = glances ? article.glanceMeans : article.overall;
      plot('band' + suffix, {
        ...labels,
        x: article.band,
        xlabel: 'Bandwidth (Hz)',
        series: columns.map((col) => overall[col].slice(0, 6)),
        initial: dial,
        focus: changeBand,
      });
      plot('effort' + suffix, {
        ...labels,
        x: article.videos.map((_, i) => i + 1),
        xlabel: 'Effort level',
        series: columns.map((col) =>
          article.videos.map((v) => (glances ? v.glanceMeans : v.means)[col][dial])
        ),
        initial: video,
      });
    }
  }

  function profiles() {
    const personal = element('personal').checked;
    const band = Number(element('chartBand').value);
    const video = article.videos[Number(element('chartVideo').value)];
    const suffix = hz(article.band[band]);
    element('profileMode').textContent = personal
      ? 'Personalized predictions by operator'
      : 'Shared predictions by operator';
    const glances = element('measure').value === 'glances';
    const titles = [
      'Time on dial · ' + suffix,
      (glances ? 'Glance rate' : 'Entry rate') + ' · ' + suffix,
      glances ? 'Total glance rate' : 'Total entry rate',
    ];
    element('profiles').innerHTML = [band, band + 6, 12]
      .map((k, column) => {
        const { rows, r, errors } = column && glances ? video.glances[k - 6] : video.points[k];
        const index = personal ? 2 : 1;
        const ticks = range(rows.flatMap((row) => [row[0], row[index]]));
        const scale = (z) => (236 * (z - ticks[0])) / (ticks.at(-1) - ticks[0]);
        const unit = column ? (glances ? 'glances/s' : 'entries/s') : '%';
        const stat = personal ? 'r = ' + r.toFixed(2) : 'Constant prediction';
        const error = errors[index - 1].toFixed(column ? 3 : 2) + (column ? ' ' + unit : ' pp');
        let svg = '<path d="M52 248L288 12" stroke="#888" stroke-dasharray="5 5" stroke-width="1.5"/>';
        for (const tick of ticks) {
          const dx = 52 + scale(tick),
            dy = 248 - scale(tick);
          svg += '<path d="M52 ' + dy + 'H288 M' + dx + ' 12V248" class="grid" />';
          svg += text(dx, 266, tick) + text(44, dy + 4, tick, 'end');
        }
        const selected =
          element('view').value === 'individual' ? Number(element('operator').value) : null;
        let active = '';
        for (const [i, row] of rows.entries()) {
          const code = video.pointCodes[i];
          const digits = column ? 3 : 2;
          const label =
            'Operator ' +
            String(code).padStart(2, '0') +
            ' · Observed ' +
            fixed(row[0], digits) +
            ' ' +
            unit +
            ', predicted ' +
            fixed(row[index], digits) +
            ' ' +
            unit;
          const point = (radius, fill, opacity) =>
            '<circle cx="' +
            (52 + scale(row[0])) +
            '" cy="' +
            (248 - scale(row[index])) +
            '" r="' +
            radius +
            '" fill="' +
            fill +
            '" fill-opacity="' +
            opacity +
            '" stroke="white" stroke-width="0.8"><title>' +
            label +
            '</title></circle>';
          if (code === selected) active = point(6, '#005dc5', 1);
          else svg += point(3.9, '#444', 0.65);
        }
        svg += active;
        svg += text(170, 290, 'Observed (' + unit + ')', 'middle', 13);
        svg +=
          '<g transform="translate(11,130) rotate(-90)">' +
          text(0, 0, 'Predicted (' + unit + ')', 'middle', 13) +
          '</g>';
        return (
          '<figure aria-labelledby="profile' +
          column +
          '"><h3 id="profile' +
          column +
          '">' +
          titles[column] +
          '</h3><svg viewBox="0 0 310 300" role="img" aria-label="' +
          titles[column] +
          ' by operator. ' +
          stat +
          '">' +
          svg +
          '</svg><output>' +
          stat +
          ' · Mean absolute error ' +
          error +
          '</output></figure>'
        );
      })
      .join('');
  }

  function sizeComparison() {
    const cohort = element('cohort').value;
    const models = article.check.filter((r) => r.study === cohort && r.rule !== 'highest_activity');
    const names = [
      'Fastest pointer',
      '3 · Motion, threshold, pace',
      '4 · With centre',
      '4 · With distance',
      '5 · With both',
    ];
    element('sizes').innerHTML = models
      .map((r, i) =>
        tableRow(
          'sizes',
          names[i],
          [
            pct(r.individual_pct),
            pct(r.group_pct),
            i ? fixed(r.rate_mae_hz, 3) : '—',
            i ? pct(r.predicted_neighbour_pct) : '—',
            i ? fixed(r.neighbour_mae_pp, 2) : '—',
          ],
          i === 4
        )
      )
      .join('');
    const intervals = article.intervals.filter(
      (r) => r.study === cohort && r.metric === 'individual_pp'
    );
    const signed = (n) => (Number(n) < 0 ? '−' : '+') + Math.abs(Number(n)).toFixed(3);
    const difference = (reference) => {
      const row = intervals.find((r) => r.reference === reference);
      return (
        signed(row.difference) +
        ' pp (95% interval ' +
        signed(row.low) +
        ' to ' +
        signed(row.high) +
        ')'
      );
    };
    element('intervalNote').textContent =
      'In ' +
      cohort.slice(0, 4) +
      ', the change in individual accuracy for five coefficients compared with four was ' +
      difference('4_centre') +
      ' with centre preference alone and ' +
      difference('4_distance') +
      ' with distance alone.';
    element('neighborNote').textContent =
      'Observed switches to neighbours accounted for ' +
      pct(models[1].observed_neighbour_pct) +
      ' of all switches between visits lasting at least 100 ms. The distance coefficient was fitted to this proportion in the training videos.';
  }

  function windowResults() {
    for (const condition of ['full', 'window']) {
      const series = ['observed', 'predicted'].map((key) =>
        article.window
          .filter((row) => row.series === key + '_' + condition)
          .map((row) => Number(row.time_pct))
      );
      plot(condition + 'Plot', {
        x: article.band,
        series,
        ticks: [5, 10, 15, 20, 25, 30],
        unit: '%',
        xlabel: 'Bandwidth (Hz)',
        ylabel: 'Time on dial (% of 60 s)',
        initial: 5,
      });
    }
    const rules = { Motion: 'Motion', Combined: 'Motion + risk', Risk: 'Risk', CSM2: 'Adapted CSM-2' };
    element('transfer').innerHTML = Object.entries(rules)
      .map(([name, label]) => {
        const rows = article.transfer.filter((r) => r.rule === name);
        return tableRow(
          'transfer',
          label,
          rows.map((row) => pct(row.individual))
        );
      })
      .join('');
  }

  for (const select of ['band', 'chartBand']) {
    article.band.forEach((b, i) => element(select).add(new Option(hz(b) + ' dial', i)));
    element(select).value = 5;
  }
  article.videos.forEach((v, i) => element('chartVideo').add(new Option('Video ' + (i + 1), i)));
  element('chartVideo').value = 4;
  element('chartVideo').onchange = () => {
    profiles();
    trends();
  };
  for (const control of ['measure', 'profileMeasure']) {
    element(control).onchange = () => {
      element('measure').value = element('profileMeasure').value = element(control).value;
      trends();
      profiles();
    };
  }
  element('chartBand').onchange = profiles;
  element('band').onchange = trends;
  element('omit').onchange = events;
  element('cohort').onchange = sizeComparison;
  element('showChoices').onclick = () => {
    element('comparisons').open = true;
  };
  events();
  trends();
  profiles();
  sizeComparison();
  windowResults();
  return { profiles, trends };
})();
