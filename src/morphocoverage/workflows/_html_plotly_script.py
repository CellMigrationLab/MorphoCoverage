"""The HTML report's Plotly figures (private; ``html_report``): the script that draws, from
the page's data, every feature figure (its observations, each repeat's median and quartiles,
and the matrix of every pair of conditions under it), then how similar the conditions are and the
heatmap (``_html_similar_script``) and the maps (``_html_map_script``), in the same function: they
read the theme and the helpers here. It follows the page's light or dark
theme; without plotly.js (``_html_plotly.plotly_js``) the static figures stay."""

from __future__ import annotations

from ._html_map_merge import MERGE_SCRIPT
from ._html_map_pack import PACK_SCRIPT
from ._html_map_script import MAP_SCRIPT
from ._html_similar_script import SIMILAR_SCRIPT

_FIGURES = r"""
(async function () {
  if (typeof Plotly === 'undefined') return;
  var FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  // The matrices' colours: d diverging from the middle, p green when they pass.
  var DIVERGING = [[0, 'rgb(42,120,214)'], [0.5, 'rgb(240,239,236)'], [1, 'rgb(227,73,72)']];
  var GREENS = [[0, 'rgb(240,239,236)'], [1, 'rgb(46,125,50)']];
  // The technical repeats' shapes, by rank, as matplotlib's markers in the static figures.
  var SHAPES = ['circle', 'square', 'triangle-up', 'diamond', 'triangle-down', 'cross', 'x',
    'star'];
  // Black or white on a colour of a scale, by the rule of the static figures.
  function inkOn(stops, share) {
    share = Math.max(0, Math.min(1, share));
    var i = 1;
    while (i < stops.length - 1 && share > stops[i][0]) i += 1;
    var a = stops[i - 1], b = stops[i], far = (share - a[0]) / (b[0] - a[0]), sum = 0;
    var low = a[1].match(/\d+/g), high = b[1].match(/\d+/g);
    low.forEach(function (v, k) { sum += +v + far * (high[k] - v); });
    return sum / 765 < 0.55 ? '#fff' : '#0b0b0b';
  }
  // The text of a heatmap's squares, each in its ink: a heatmap has one colour for all.
  function squareText(z, texts, size, stops, low, high, none) {
    var out = { type: 'scatter', mode: 'text', x: [], y: [], text: [], hoverinfo: 'skip',
      showlegend: false, textfont: { size: size, color: [] } };
    texts.forEach(function (row, y) {
      row.forEach(function (s, x) {
        if (!s) return;
        out.x.push(x); out.y.push(y); out.text.push(s);
        out.textfont.color.push(z[y][x] === null ? none :
          inkOn(stops, (z[y][x] - low) / (high - low)));
      });
    });
    return out;
  }
  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }
  function theme() {
    return { text: css('--text'), muted: css('--text-3'), grid: css('--grid'),
      surface: css('--surface') };
  }
  function base(t) {
    return { font: { family: FONT, size: 14, color: t.text }, paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      // The buttons stand in the right margin, never over a name.
      modebar: { orientation: 'v', bgcolor: 'rgba(0,0,0,0)', color: t.muted,
        activecolor: t.text }, hoverlabel: { font: { family: FONT, size: 13 } } };
  }
  var config = { responsive: true, displaylogo: false,
    modeBarButtonsToRemove: ['autoScale2d', 'select2d'],
    toImageButtonOptions: { format: 'png', scale: 2 } };
  var redraws = [];
  window.mcRedraw = function () { redraws.forEach(function (f) { f(); }); };
  // Plotly reads its strings as HTML, so & < > are escaped; a quote is not (Plotly would
  // show &quot; as written), and no string here goes into an attribute.
  function escape(text) {
    return String(text).replace(/[&<>]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c];
    });
  }
  function merge(a, b) { for (var k in b) a[k] = b[k]; return a; }
  // Enlarge: a figure fills the window, its plots taller; Escape or the button closes it.
  function enlarger(block, nodes, heights) {
    var button = block.querySelector('button.full');
    if (!button) return;
    function size(on) {
      nodes.forEach(function (node, i) {
        if (!node || !node.data) return;
        var tall = on ? Math.max(heights[i], (innerHeight - 200) / (i === 0 ? 1 : 1.6)) :
          heights[i];
        Plotly.relayout(node, { height: tall });
      });
    }
    button.addEventListener('click', function () {
      var on = !block.classList.contains('full');
      block.classList.toggle('full', on);
      document.body.classList.toggle('locked', on);
      button.textContent = on ? 'Close the large view' : 'Enlarge';
      size(on);
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && block.classList.contains('full')) button.click();
    });
  }

  // Feature figures: the observations, each repeat's median and quartiles, every pair.
  var store = document.getElementById('feature-data');
  var specs = store ? JSON.parse(store.textContent) : [];
  specs.forEach(function (entry) {
    var block = document.querySelector('.feature[data-spec="' + entry.id + '"]');
    if (!block) return;
    var plot = block.querySelector('.pl-plot');
    var pairs = Array.prototype.slice.call(block.querySelectorAll('.pl-pair'));
    // The values shown (raw, or normalised to each repeat's control): the switch redraws the
    // points, the medians, the quartiles and the matrix's d from that view's numbers.
    var state = entry.current, height = 460;
    block.querySelectorAll('.seg button').forEach(function (button) {
      button.addEventListener('click', function () {
        state = button.dataset.value;
        block.querySelectorAll('.seg button').forEach(function (other) {
          other.setAttribute('aria-pressed', other === button ? 'true' : 'false');
        });
        draw();
      });
    });
    function draw() {
      var spec = entry.views[state], points = spec.points, many = spec.conditions.length > 5;
      // What belongs to one kind of values: the panels' label, the report's result.
      block.querySelectorAll('[data-view]').forEach(function (node) {
        node.hidden = node.dataset.view !== state;
      });
      block.querySelector('.sampled').textContent = points.shown < points.total ?
        points.shown.toLocaleString('en-US') + ' of ' +
        points.total.toLocaleString('en-US') + ' points are drawn, picked at random in each ' +
        'condition and repeat. The lines use all of them.' : '';
      var t = theme(), traces = [];
      spec.conditions.forEach(function (c, ci) {
        var x = [], y = [], text = [], symbol = [];
        points.cluster.forEach(function (k, i) {
          if (spec.clusters[k].condition !== ci) return;
          x.push(points.x[i]); y.push(points.y[i]); text.push(escape(points.label[i]));
          symbol.push(SHAPES[points.shape[i]] || 'circle-dot');
        });
        traces.push({ type: 'scatter', mode: 'markers', x: x, y: y, text: text,
          name: c.name, legendgroup: c.name,
          marker: { color: c.colour, size: spec.one_column ? 11 : 7,
            opacity: spec.one_column ? 0.85 : 0.55, symbol: symbol },
          hovertemplate: '<b>' + escape(c.name) + '</b> · %{text}<br>' + escape(spec.feature) +
            ' %{y}<extra></extra>' });
      });
      spec.conditions.forEach(function (c, ci) {
        var mine = spec.clusters.filter(function (k, i) {  // one value: the point says it all
          return k.condition === ci && k.median !== null && !spec.points.alone[i];
        });
        traces.push({ type: 'scatter', mode: 'markers', name: c.name, legendgroup: c.name,
          showlegend: false,
          x: mine.map(function (k) { return k.x; }),
          y: mine.map(function (k) { return k.median; }),
          customdata: mine.map(function (k) {
            return [k.biological_repeat ||
              (spec.one_column ? 'all repeats' : 'repeats pooled'), k.low, k.high];
          }),
          marker: { symbol: 'line-ew', size: 30, line: { width: 4, color: t.text } },
          error_y: { type: 'data', symmetric: false, thickness: 2.5, width: 0, color: t.text,
            array: mine.map(function (k) { return k.high === null ? 0 : k.high - k.median; }),
            arrayminus: mine.map(function (k) {
              return k.low === null ? 0 : k.median - k.low;
            }) },
          hovertemplate: '<b>' + escape(c.name) + '</b> · %{customdata[0]}<br>median %{y}' +
            '<br>middle half %{customdata[1]} to %{customdata[2]}<extra></extra>' });
      });
      var xs = spec.clusters.map(function (k) { return k.x; });
      var span = Math.max.apply(null, xs) - Math.min.apply(null, xs) + 1.4;
      // The repeats named above the plot: one for each cluster, or each point alone in its repeat.
      var alone = spec.named && spec.named.length, named = alone ? spec.named : spec.clusters;
      var repeats = distinct(named.map(function (k) { return k.biological_repeat || ''; }), 12, '');
      named.forEach(function (k, i) { k.name = repeats[i]; });
      var longest = longestOf(repeats);
      var room = (plot.clientWidth || 900) / span * (alone ? 0.6 / new Set(repeats).size : 1);
      // A repeat's line stays inside its column: Plotly draws it 1.4 times its size.
      var column = Math.min.apply(null, spec.clusters.map(function (k) { return k.width; }));
      var wide = ((plot.clientWidth || 900) - 120) / span * column;
      traces.slice(spec.conditions.length).forEach(function (trace) {
        trace.marker.size = Math.min(30, 0.8 * wide / 1.4);
      });
      var slant = room < 8 * longest + 6, upright = slant && room < 20;
      // The slanted condition names, cut at 30 characters, take this much room below.
      var names = Math.max.apply(null, spec.conditions.map(function (c) {
        return Math.min(c.name.length, 30);
      }));
      var layout = merge(base(t), {
        // Taller by the room the long names take, so the plot keeps its height.
        height: height + (many ? Math.max(0, 7 * names - 80) : 0),
        margin: { l: 70, r: slant ? 44 + 4 * longest : 44, t: slant ? 30 + 6 * longest : 34,
          b: many ? Math.max(110, 30 + 7 * names) : 70 },
        hovermode: 'closest', showlegend: false, dragmode: 'zoom',
        xaxis: { tickvals: spec.conditions.map(function (c) { return c.centre; }),
          ticktext: spec.conditions.map(function (c) { return escape(cutName(c.name, 30)); }),
          tickangle: many ? -30 : 0, tickfont: { size: 15 }, showgrid: false, zeroline: false,
          automargin: true,
          range: [Math.min.apply(null, xs) - 0.7, Math.max.apply(null, xs) + 0.7] },
        yaxis: { title: { text: wrapName(spec.ylabel, 40).map(escape).join('<br>'),
          font: { size: 15 }, standoff: 12 }, gridcolor: t.grid, zeroline: false,
          automargin: true, rangemode: spec.from_zero ? 'tozero' : 'normal' },
        annotations: named.filter(function (k) {
          // 'single' is CellPatcher's word for no such level.
          return k.biological_repeat && k.biological_repeat !== 'single';
        }).map(function (k) {
          // Slanted when the slots are narrow, so neighbouring repeats' names never overlap.
          return { x: k.x, y: 1, yref: 'paper', yanchor: 'bottom', xanchor: slant && !upright ?
            'left' : 'center', showarrow: false, textangle: upright ? -90 : slant ? -40 : 0,
            text: escape(k.name), hovertext: escape(k.biological_repeat),
            font: { size: 12, color: t.muted } };
        })
      });
      Plotly.react(plot, traces, layout, config);
      if (spec.pairwise) {
        pairs.forEach(function (node) {
          matrix(node, spec.pairwise, spec.pairwise[node.dataset.panel], t);
        });
      }
    }
    draw();
    redraws.push(draw);
    enlarger(block, [plot], [height]);
  });

  // One heatmap (panel B, C or D): each pair once, its row against its column; every
  // condition is a row and a column.
  // A matrix writes a name of up to 24 characters in full; a longer one ends in an ellipsis,
  // the full name in the hover (as in the static figure). Functions, not variables: the
  // figures above are drawn before a variable here would be set.
  // Cut in the middle, as _wording.shortened: names of a series often differ at their end.
  function cutName(s, most) {
    if (s.length <= most) return s;
    var head = Math.floor((most - 1) * 3 / 5), tail = most - 1 - head;
    return s.slice(0, head).replace(/\s+$/, '') + '\u2026' +
      s.slice(s.length - tail).replace(/^\s+/, '');
  }
  function shortName(s) { return cutName(s, 24); }
  // Names without the words that all of them start or end with, when one is longer than
  // ``most``: what is left tells them apart (``mark``: in place of what is left out). The hover
  // and the legend have the whole names.
  function distinct(names, most, mark) {
    if (new Set(names).size < 2 || longestOf(names) <= most) return names;
    var parts = names.map(function (s) { return s.split(/(?<=[_\s])/); }), a = 0, b = 0;
    var least = Math.min.apply(null, parts.map(function (p) { return p.length; }));
    function same(at) {
      return parts.every(function (p) { return at(p) === at(parts[0]); });
    }
    while (a < least - 1 && same(function (p) { return p[a]; })) a += 1;
    while (b < least - a - 1 && same(function (p) { return p[p.length - 1 - b]; })) b += 1;
    return parts.map(function (p) {
      return (a ? mark : '') + p.slice(a, p.length - b).join('').replace(/_$/, '') +
        (b ? mark : '');
    });
  }
  function thousands(n) { return n.toLocaleString('en-US'); }
  function quantile(sorted, q) {
    if (!sorted.length) return 0;
    var i = Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))));
    return sorted[i];
  }
  function csvCell(value) {
    var text = value === null || value === undefined ? '' : String(value);
    return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
  }
  // A long name on several lines, broken after a "_" or a space.
  function wrapName(s, most) {
    if (s.length <= most) return [s];
    var at = Math.max(s.lastIndexOf('_', most - 1), s.lastIndexOf(' ', most - 1)) + 1 || most;
    return [s.slice(0, at)].concat(wrapName(s.slice(at), most));
  }
  function matrix(node, pw, panel, t) {
    var n = pw.names.length, longest = Math.max.apply(null, pw.names.map(function (s) {
      return shortName(s).length;
    }));
    // Plotly reads names and hovers as HTML: the conditions' names are escaped. The cells sit
    // at 0..n-1 so two names cut alike stay two rows.
    var names = pw.names.map(function (s) { return escape(shortName(s)); });
    var at = pw.names.map(function (_, i) { return i; });
    // Every condition is a row and a column; the square of one against itself is grey.
    var itself = at.map(function (i) {
      return { type: 'rect', x0: i - 0.46, x1: i + 0.46, y0: i - 0.46, y1: i + 0.46,
        fillcolor: 'rgba(128,128,128,.28)', line: { width: 0 } };
    });
    var hovers = panel.hover.map(function (row) { return row.map(escape); });
    var common = { type: 'heatmap', x: at, y: at, showscale: false, xgap: 4,
      ygap: 4, hoverongaps: false, customdata: hovers,
      hovertemplate: '%{customdata}<extra></extra>' };
    function scale(stops) { return stops.map(function (stop) { return stop.slice(); }); }
    var colours = panel.scale === 'd' ?
      { zmin: -pw.cap, zmax: pw.cap, colorscale: scale(DIVERGING) } :
      { zmin: 0, zmax: 1, colorscale: scale(GREENS) };
    var traces = [merge(merge(merge({}, common), colours),
      { z: panel.z })];
    // Each cell reads its row's condition against its column's: the axes say so.
    var cell = n > 8 ? 52 : n > 3 ? 44 : n > 2 ? 60 : 80;
    var left = Math.min(48 + 8.5 * longest, 250);
    // Smaller cells when all the panels then stand in one row (the gap between two: 22).
    var row = node.parentNode.parentNode, each = row.children.length;
    var fits = Math.floor(((row.clientWidth - 22 * (each - 1)) / each - left - 13) / n);
    if (fits >= 44) cell = Math.min(cell, fits);
    traces.push(squareText(panel.z, panel.text, cell < 56 ? 11 : 14, colours.colorscale,
      colours.zmin, colours.zmax, t.text));
    var side = cell * n, below = 54 + 8.5 * longest * 0.7;
    var title = { font: { size: 13 }, standoff: 10 };
    var layout = merge(base(t), {
      width: left + side + 12, height: side + 20 + below,
      margin: { l: left, r: 12, t: 20, b: below },
      xaxis: { tickangle: -35, showgrid: false, zeroline: false, tickfont: { size: 14 },
        constrain: 'domain', ticks: '', showline: false,
        tickvals: at, ticktext: names, range: [-0.5, n - 0.5],
        title: merge({ text: 'against' }, title) },
      shapes: itself,
      yaxis: { range: [n - 0.5, -0.5], showgrid: false, zeroline: false, tickfont: { size: 14 },
        scaleanchor: 'x', constrain: 'domain', ticks: '', showline: false, tickvals: at,
        ticktext: names,
        title: merge({ text: 'condition' }, title) }
    });
    // The panel is as wide as its matrix, so no column is cut; the row wraps when it must.
    node.parentNode.style.flexBasis = layout.width + 'px';
    Plotly.react(node, traces, layout, merge(merge({}, config),
      { responsive: false, displayModeBar: false }));
  }
"""

PLOTLY_SCRIPT = PACK_SCRIPT + _FIGURES + SIMILAR_SCRIPT + MERGE_SCRIPT + MAP_SCRIPT
