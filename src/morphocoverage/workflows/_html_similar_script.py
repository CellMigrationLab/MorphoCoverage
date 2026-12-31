"""The script of the figures on how similar the conditions are, and of the heatmap of every
feature with its two orders (private; a part of ``_html_plotly_script``'s function, whose
helpers it uses).

Each figure is small on the page; "Enlarge" fills the window and draws it again with every name
and number. Without plotly.js the heatmap's static picture stays.
"""

SIMILAR_SCRIPT = r"""
  // One block that fills the window; draw(large) draws it again at the size asked.
  function resizable(block, draw) {
    var button = block.querySelector('button.full'), large = false;
    function again() { draw(large); }
    button.addEventListener('click', function () {
      large = !large;
      block.classList.toggle('full', large);
      document.body.classList.toggle('locked', large);
      button.textContent = large ? 'Close the large view' : 'Enlarge';
      again();
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && large) button.click();
    });
    again();
    redraws.push(again);
    return again;
  }
  function bare(o) {
    return merge({ showgrid: false, zeroline: false, showline: false, ticks: '' }, o);
  }
  function numbers(list) { return list.map(function (_, i) { return i; }); }
  function longestOf(names) {
    return Math.max.apply(null, names.map(function (s) { return s.length; }));
  }
  function lines(text) { return escape(text).replace(/\n/g, '<br>'); }
  // A tree's branches as two traces, those not to trust first; across: its leaves on x.
  function branchTraces(tree, across, xaxis, yaxis) {
    return [false, true].map(function (trusted) {
      var heights = [], places = [];
      tree.forEach(function (branch) {
        if (branch.s !== trusted) return;
        heights = heights.concat(branch.h, [null]);
        places = places.concat(branch.p, [null]);
      });
      return { type: 'scatter', mode: 'lines', x: across ? places : heights,
        y: across ? heights : places, xaxis: xaxis, yaxis: yaxis, hoverinfo: 'skip',
        line: { color: css(trusted ? '--link' : '--text-3'), width: trusted ? 2.4 : 1.2 } };
    });
  }
  function topOf(tree) {
    return Math.max.apply(null, tree.map(function (b) { return b.h[1]; })) || 1;
  }
  function largeConfig(large) {
    return merge(merge({}, config), { responsive: false, displayModeBar: large });
  }

  var similarStore = document.getElementById('similar-data');
  var similar = similarStore ? JSON.parse(similarStore.textContent) : null;
  // Every feature table together, then each one alone; the switch says which is drawn.
  var tablesAlike = similar ? [similar].concat(similar.others || []) : [], drawAlike = [];
  if (similar) document.querySelectorAll('.viz.sim').forEach(function (block) {
    var node = block.querySelector('.sim-plot'), key = block.dataset.panel;
    var far = key === 'distance';
    drawAlike.push(resizable(block, function (large) {
      var n = similar.names.length, t = theme(), panel = similar[key], at = numbers(similar.names);
      var names = similar.names.map(function (s) { return cutName(s, large ? 40 : 16); });
      var size = large ? 14 : 12, longest = longestOf(names);
      var room = Math.ceil(longest * size * 0.6) + 10;
      var tree = far ? (large ? 230 : 56) : 0;
      var left = tree + room;
      // The three figures in one row, unless their squares would be too small.
      var fit = (block.parentNode.clientWidth - 90 - 3 * (room + 8)) / 3;
      var cell = large ? Math.max(34, Math.min(74, Math.floor(620 / n))) :
        Math.max(9, Math.floor((fit < 120 ? 186 : Math.min(186, fit)) / n));
      var side = cell * n, width = left + side + 8, below = Math.ceil(longest * size * 0.42) + 20;
      var inner = width - 8;
      var most = Math.max.apply(null, panel.z.map(function (row) {
        return Math.max.apply(null, row.map(function (v) { return v === null ? 0 : v; }));
      }));
      // The numbers fit their squares, or only the squares without a test keep their sign.
      var widest = Math.max.apply(null, panel.text.map(longestOf));
      var letters = Math.min(large ? 13 : 11, (cell - 2) / (0.56 * widest));
      var numbered = letters >= 9 && (large || n <= 5);
      var texts = panel.text.map(function (row) {
        return row.map(function (s) { return numbered || s === '\u2013' ? s : ''; });
      });
      var traces = [{ type: 'heatmap', x: at, y: at, z: panel.z,
        customdata: similar.hover.map(function (row) { return row.map(lines); }),
        xaxis: 'x2', yaxis: 'y', xgap: large ? 4 : 2,
        ygap: large ? 4 : 2, showscale: false, hoverongaps: false,
        zmin: 0, zmax: far ? most || 1 : 1,
        colorscale: far ? [[0, 'rgb(31,95,168)'], [1, 'rgb(240,239,236)']] :
          GREENS.map(function (stop) { return stop.slice(); }),
        hovertemplate: '%{customdata}<extra></extra>' }];
      traces.push(merge(squareText(panel.z, texts, Math.max(letters, 9), traces[0].colorscale, 0,
        traces[0].zmax, t.text), { xaxis: 'x2', yaxis: 'y' }));
      if (far) traces = traces.concat(branchTraces(similar.tree, false, 'x', 'y'));
      // How often each branch comes back, on a ground that no line crosses.
      var support = (far && large ? similar.support : []).map(function (share, i) {
        var b = similar.tree[i];
        return { x: b.h[1], y: (b.p[0] + b.p[2]) / 2, xref: 'x', yref: 'y', text: share,
          showarrow: false, xanchor: 'right', yanchor: 'bottom', xshift: -2, yshift: 1,
          borderpad: 0, bgcolor: css('--bg'), font: { size: 12, color: t.muted } };
      });
      Plotly.react(node, traces, merge(base(t), {
        width: width, height: side + below + 8, margin: { l: 0, r: 8, t: 8, b: below },
        showlegend: false, dragmode: large ? 'zoom' : false, annotations: support,
        shapes: at.map(function (i) {
          return { type: 'rect', xref: 'x2', yref: 'y', x0: i - 0.46, x1: i + 0.46,
            y0: i - 0.46, y1: i + 0.46, fillcolor: 'rgba(128,128,128,.28)', line: { width: 0 } };
        }),
        xaxis: bare({ domain: [0, far ? tree / inner : 0.001], fixedrange: true, anchor: 'y',
          range: [topOf(similar.tree) * 1.12, 0], showticklabels: false }),
        xaxis2: bare({ domain: [left / inner, 1], range: [-0.5, n - 0.5], tickvals: at,
          ticktext: names.map(escape), tickangle: -38, tickfont: { size: size }, anchor: 'y' }),
        yaxis: bare({ range: [n - 0.5, -0.5], tickvals: at, ticktext: names.map(escape),
          tickfont: { size: size }, anchor: 'x2' })
      }), largeConfig(large));
    }));
  });
  document.querySelectorAll('.sim-choice').forEach(function (block) {
    block.addEventListener('choose', function (event) {
      similar = tablesAlike[event.detail];
      drawAlike.forEach(function (again) { again(); });
    });
  });

  document.querySelectorAll('.hm-viz').forEach(function (block) {
    var all = JSON.parse(block.querySelector('.hm-data').textContent);
    var node = block.querySelector('.hm-plot'), clustered = false;
    block.querySelector('.static').hidden = true;
    block.querySelector('.controls').hidden = false;
    // What is drawn: the rows and columns in the order asked; a null column is the control.
    // With the conditions as rows, a null row is the control (all.down: their first order).
    function rowsIn() { return clustered ? all.rows : all.down || numbers(all.features); }
    function drawnIn(field, empty) {
      var rows = rowsIn();
      var cols = clustered ? all.cols : all.best;
      return rows.map(function (r) {
        return cols.map(function (c) {
          return r === null || c === null ? empty : all[field][r][c];
        });
      });
    }
    var again = resizable(block, function (large) {
      var t = theme(), rows = rowsIn();
      var cols = clustered ? all.cols : all.best;
      var m = rows.length, n = cols.length, size = large ? 13 : m > 16 ? 10.5 : 12;
      var features = rows.map(function (r) {
        return cutName(r === null ? all.control : all.features[r], large ? 60 : 44);
      });
      var conditions = cols.map(function (c) {
        return cutName(c === null ? all.control : all.conditions[c],
          large || all.down ? 40 : 20);
      });
      var tree = clustered && all.tree.length ? (large ? 150 : 70) : 0;
      var above = clustered && all.above.length ? (large ? 90 : 46) : 6;
      var left = tree + Math.ceil(longestOf(features) * size * 0.57) + 10;
      var room = (block.clientWidth || 860) - left - 8;
      var wide = large ? Math.max(24, Math.min(76, room / n)) :
        Math.max(9, Math.min(m > 16 ? 42 : 56, room / n));
      var tall = large ? 25 : m > 16 ? 14 : 22;
      var full = (large || m <= 16) && wide >= 48;  // room for d and its mark
      var below = Math.ceil(longestOf(conditions) * size * 0.45) + 22;
      var width = left + wide * n + 8, height = above + tall * m + below;
      var inner = width - 8, high = height - below;
      var shapes = [];
      if (clustered) {
        all.cuts.forEach(function (r) {
          shapes.push({ type: 'line', xref: 'paper', yref: 'y', x0: tree / inner, x1: 1,
            y0: r - 0.5, y1: r - 0.5, line: { color: t.muted, width: 0.8 } });
        });
        (all.across || []).forEach(function (c) {
          shapes.push({ type: 'line', xref: 'x2', yref: 'y', x0: c - 0.5, x1: c - 0.5,
            y0: -0.5, y1: m - 0.5, line: { color: t.muted, width: 0.8 } });
        });
      }
      rows.forEach(function (r, i) {
        if (r === null) shapes.push({ type: 'rect', xref: 'x2', yref: 'y', x0: -0.5, x1: n - 0.5,
          y0: i - 0.47, y1: i + 0.47, fillcolor: 'rgba(128,128,128,.28)', line: { width: 0 } });
      });
      cols.forEach(function (c, i) {
        if (c === null) shapes.push({ type: 'rect', xref: 'x2', yref: 'y', x0: i - 0.47,
          x1: i + 0.47, y0: -0.5, y1: m - 0.5, fillcolor: 'rgba(128,128,128,.28)',
          line: { width: 0 } });
      });
      var traces = [{ type: 'heatmap', x: numbers(cols), y: numbers(rows),
        z: drawnIn('d', null), customdata: drawnIn('hover', '').map(function (row) {
          return row.map(escape);
        }),
        xaxis: 'x2', yaxis: 'y', xgap: 2, ygap: large ? 2 : 1, showscale: false,
        hoverongaps: false, zmin: -all.cap, zmax: all.cap,
        colorscale: DIVERGING.map(function (stop) { return stop.slice(); }),
        hovertemplate: '%{customdata}<extra></extra>' }];
      // Each square's number and mark: white on a strong colour, grey where there is no d.
      var said = { x: [], y: [], text: [], hover: [], ink: [] };
      rows.forEach(function (r, y) {
        cols.forEach(function (c, x) {
          if (r === null || c === null) return;
          var d = all.d[r][c];
          var mark = full ? all.text[r][c] : all.text[r][c].replace(/^[^●✓–]*/, '');
          // Plotly takes an empty text away and never draws in its place again.
          if (!mark) return;
          said.x.push(x); said.y.push(y); said.text.push(mark);
          said.hover.push(escape(all.hover[r][c]));
          said.ink.push(d === null ? t.muted : inkOn(DIVERGING, (d / all.cap + 1) / 2));
        });
      });
      traces.push({ type: 'scatter', mode: 'text', x: said.x, y: said.y, text: said.text,
        customdata: said.hover, textfont: { size: large ? 12 : full ? 11 : 10, color: said.ink },
        xaxis: 'x2', yaxis: 'y', hovertemplate: '%{customdata}<extra></extra>' });
      if (clustered) {
        if (tree) traces = traces.concat(branchTraces(all.tree, false, 'x', 'y'));
        if (all.above.length) traces = traces.concat(branchTraces(all.above, true, 'x2', 'y2'));
      }
      Plotly.react(node, traces, merge(base(t), {
        width: width, height: height, margin: { l: 0, r: 8, t: 0, b: below }, shapes: shapes,
        showlegend: false, dragmode: large ? 'zoom' : false,
        xaxis: bare({ domain: [0, tree ? tree / inner : 0.001], fixedrange: true, anchor: 'y',
          range: [(all.tree.length ? topOf(all.tree) : 1) * 1.04, 0], showticklabels: false }),
        xaxis2: bare({ domain: [left / inner, 1], range: [-0.5, n - 0.5],
          tickvals: numbers(cols), ticktext: conditions.map(escape), tickangle: -38,
          tickfont: { size: size + 1 }, anchor: 'y' }),
        yaxis: bare({ domain: [0, 1 - above / high], range: [m - 0.5, -0.5],
          tickvals: numbers(rows), ticktext: features.map(escape), tickfont: { size: size },
          anchor: 'x2' }),
        yaxis2: bare({ domain: [1 - above / high + 0.001, 1], fixedrange: true, anchor: 'x2',
          range: [0, (all.above.length ? topOf(all.above) : 1) * 1.08], showticklabels: false })
      }), largeConfig(large));
    });
    block.querySelectorAll('.seg button').forEach(function (button) {
      button.addEventListener('click', function () {
        clustered = button.dataset.value === 'clustered';
        block.querySelectorAll('.seg button').forEach(function (other) {
          other.setAttribute('aria-pressed', other === button ? 'true' : 'false');
        });
        again();
      });
    });
  });
"""
