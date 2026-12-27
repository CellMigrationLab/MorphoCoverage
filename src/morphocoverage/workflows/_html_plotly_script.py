"""The HTML report's Plotly figures (private; ``html_report``): the script that draws, from
the page's data, every feature figure (its observations, each repeat's median and quartiles,
and the matrix of every pair of conditions under it) and the PCA and UMAP (with a lasso
that says which conditions the points drawn around come from). It follows the page's light
or dark theme; without plotly.js (``_html_plotly.plotly_js``) the static figures stay."""

PLOTLY_SCRIPT = r"""
(function () {
  if (typeof Plotly === 'undefined') return;
  var FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  // The matrices' colours: d diverging from the middle, p and q green when they pass.
  var DIVERGING = [[0, 'rgb(42,120,214)'], [0.5, 'rgb(240,239,236)'], [1, 'rgb(227,73,72)']];
  var GREENS = [[0, 'rgb(240,239,236)'], [1, 'rgb(46,125,50)']];
  // The technical repeats' shapes, by rank, as matplotlib's markers in the static figures.
  var SHAPES = ['circle', 'square', 'triangle-up', 'diamond', 'triangle-down', 'cross', 'x',
    'star'];
  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }
  function theme() {
    return { text: css('--text'), muted: css('--text-3'), grid: css('--grid'),
      surface: css('--surface') };
  }
  function base(t) {
    return { font: { family: FONT, size: 14, color: t.text }, paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)', hoverlabel: { font: { family: FONT, size: 13 } } };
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
      block.querySelector('.caption').textContent = spec.caption;
      // What belongs to one kind of values: the panels' label, the report's result.
      block.querySelectorAll('[data-view]').forEach(function (node) {
        node.hidden = node.dataset.view !== state;
      });
      block.querySelector('.sampled').textContent = points.shown < points.total ?
        points.shown + ' of ' + points.total + ' observations drawn (a seeded sample of ' +
        'each cluster); the medians, quartiles and tests use every one.' : '';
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
          marker: { color: c.colour, size: 7, opacity: 0.55, symbol: symbol },
          hovertemplate: '<b>' + escape(c.name) + '</b> · %{text}<br>' + escape(spec.feature) +
            ' %{y}<extra></extra>' });
      });
      spec.conditions.forEach(function (c, ci) {
        var mine = spec.clusters.filter(function (k) {
          return k.condition === ci && k.median !== null;
        });
        traces.push({ type: 'scatter', mode: 'markers', name: c.name, legendgroup: c.name,
          showlegend: false,
          x: mine.map(function (k) { return k.x; }),
          y: mine.map(function (k) { return k.median; }),
          customdata: mine.map(function (k) {
            return [k.biological_repeat || 'repeats pooled', k.low, k.high];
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
      var longest = Math.max.apply(null, spec.clusters.map(function (k) {
        return (k.biological_repeat || '').length;
      }));
      var slant = (plot.clientWidth || 900) / span < 8 * longest + 6;
      // The slanted condition names, cut at 30 characters, take this much room below.
      var names = Math.max.apply(null, spec.conditions.map(function (c) {
        return Math.min(c.name.length, 30);
      }));
      var layout = merge(base(t), {
        // Taller by the room the long names take, so the plot keeps its height.
        height: height + (many ? Math.max(0, 7 * names - 80) : 0),
        margin: { l: 70, r: 16, t: slant ? 30 + 6 * longest : 34,
          b: many ? Math.max(110, 30 + 7 * names) : 70 },
        hovermode: 'closest', showlegend: false, dragmode: 'zoom',
        xaxis: { tickvals: spec.conditions.map(function (c) { return c.centre; }),
          ticktext: spec.conditions.map(function (c) { return escape(cutName(c.name, 30)); }),
          tickangle: many ? -30 : 0, tickfont: { size: 15 }, showgrid: false, zeroline: false,
          automargin: true,
          range: [Math.min.apply(null, xs) - 0.7, Math.max.apply(null, xs) + 0.7] },
        yaxis: { title: { text: escape(spec.ylabel), font: { size: 15 } }, gridcolor: t.grid,
          zeroline: false },
        annotations: spec.clusters.filter(function (k) {
          // 'single' is CellPatcher's word for no such level.
          return k.biological_repeat && k.biological_repeat !== 'single';
        }).map(function (k) {
          // Slanted when the slots are narrow, so neighbouring repeats' names never overlap.
          return { x: k.x, y: 1, yref: 'paper', yanchor: 'bottom', xanchor: slant ? 'left' :
            'center', showarrow: false, textangle: slant ? -40 : 0,
            text: escape(k.biological_repeat),
            font: { size: 12, color: t.muted } };
        })
      });
      Plotly.react(plot, traces, layout, config);
      if (spec.pairwise) {
        pairs.forEach(function (node, k) {
          matrix(node, spec.pairwise, spec.pairwise[node.dataset.panel], t, k === 0 ||
            node.parentNode.offsetTop !== pairs[0].parentNode.offsetTop);
        });
      }
    }
    draw();
    redraws.push(draw);
    enlarger(block, [plot], [height]);
  });

  // A matrix of every pair (panel B or C): its lower-left and upper-right triangles drawn as
  // two heatmaps with their own colours, the text and the hover of every cell.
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
  function matrix(node, pw, panel, t, labels) {
    var n = pw.names.length, longest = Math.max.apply(null, pw.names.map(function (s) {
      return shortName(s).length;
    }));
    function half(below) {
      return panel.text.map(function (row, i) {
        return row.map(function (v, j) { return (below ? i > j : i < j) ? v : ''; });
      });
    }
    // Plotly reads names and hovers as HTML: the conditions' names are escaped. The cells sit
    // at 0..n-1 so two names cut alike stay two rows.
    var names = pw.names.map(function (s) { return escape(shortName(s)); });
    var at = pw.names.map(function (_, i) { return i; });
    var hovers = panel.hover.map(function (row) { return row.map(escape); });
    var common = { type: 'heatmap', x: at, y: at, showscale: false, xgap: 4,
      ygap: 4, hoverongaps: false, customdata: hovers, texttemplate: '%{text}',
      textfont: { size: n > 8 ? 12 : 14 }, hovertemplate: '%{customdata}<extra></extra>' };
    function scale(stops) { return stops.map(function (stop) { return stop.slice(); }); }
    var lowerScale = panel.lower_scale === 'd' ?
      { zmin: -pw.cap, zmax: pw.cap, colorscale: scale(DIVERGING) } :
      { zmin: 0, zmax: 1, colorscale: scale(GREENS) };
    var traces = [
      merge(merge(merge({}, common), lowerScale), { z: panel.lower, text: half(true) }),
      merge(merge({}, common), { z: panel.upper, text: half(false), zmin: 0, zmax: 1,
        colorscale: scale(GREENS) })
    ];
    // Each cell reads its row's condition against its column's: the axes say so.
    var cell = n > 8 ? 58 : 80, left = labels ? Math.min(48 + 8.5 * longest, 250) : 20;
    var side = cell * n, below = 54 + 8.5 * longest * 0.7;
    var title = { font: { size: 13 }, standoff: 10 };
    var layout = merge(base(t), {
      width: left + side + 20, height: side + 20 + below,
      margin: { l: left, r: 20, t: 20, b: below },
      xaxis: { tickangle: -35, showgrid: false, zeroline: false, tickfont: { size: 14 },
        constrain: 'domain', ticks: '', showline: false, tickvals: at, ticktext: names,
        title: merge({ text: 'against' }, title) },
      yaxis: { autorange: 'reversed', showgrid: false, zeroline: false, tickfont: { size: 14 },
        scaleanchor: 'x', constrain: 'domain', ticks: '', showline: false, tickvals: at,
        ticktext: names,
        showticklabels: labels, title: merge({ text: labels ? 'condition' : '' }, title) }
    });
    Plotly.react(node, traces, layout, merge(merge({}, config), { responsive: false }));
  }

  // The PCA and UMAP: coloured by condition, population or a feature; the populations and
  // the labelled cells ringed; the lasso says which conditions, populations and features the
  // points drawn around come from.
  var source = document.getElementById('embedding-data');
  var data = source ? JSON.parse(source.textContent) : null;
  var RINGS = ['#111111', '#7a1fa2', '#b8860b', '#00695c', '#ad1457', '#37474f'];
  var GROUPS = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d'];
  function ringColour(k) { return RINGS[k % RINGS.length]; }
  function quantile(sorted, q) {
    if (!sorted.length) return 0;
    var i = Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))));
    return sorted[i];
  }
  function popName(k) {
    var p = data.populations[k];
    // On two lines where it is long: the legend does not wrap.
    return escape(p.name + (p.kind === 'group' ? ', a group to validate' : '') + ' (' +
      Math.round(p.share * 1000) / 10 + '%' + (p.defined ? ': ' +
      p.defined.split(' (d')[0] : '') + ')').replace('; no rule', ';<br>no rule');
  }
  document.querySelectorAll('.viz[data-viz]').forEach(function (viz) {
    if (!data) return;
    // With other feature tables, a map per table, the combined one first (data.tables).
    var state = { method: data.methods[0], values: data.values[0], colour: 'condition',
      pick: null, table: data.tables ? data.tables[0] : null };
    var drawn = null;  // the points drawn around, none after a redraw
    var node = viz.querySelector('.pl-embed'), panel = viz.querySelector('.selection');
    var menu = viz.querySelector('select.colour-by'), find = viz.querySelector('input.find');
    // Past 12 conditions most are grey: the legend names the coloured ones, and the search
    // highlights the condition picked.
    var many = data.colours.indexOf(data.grey) >= 0;
    var height = 600;
    // An other table's normalised map is its raw one (never divided by a control).
    function setOf(values, table) {
      var sets = data.sets[values];
      if (!data.tables) return sets;
      return sets[table] || (values === 'normalised' ? data.sets.raw[table] : undefined);
    }
    function current() {
      return setOf(state.values, state.table)[state.method];
    }
    function hiddenConditions() {
      var hidden = {};
      if (state.colour !== 'condition') return hidden;
      (node.data || []).forEach(function (trace) {
        if (trace.meta && trace.meta.condition !== undefined && trace.visible === 'legendonly')
          hidden[trace.meta.condition] = true;
      });
      return hidden;
    }
    function describe(selected) {
      if (!selected) {
        panel.innerHTML = '<p class="note">Draw around points with the mouse (or a finger) ' +
          'to see which conditions and populations they come from; double-click the plot ' +
          'to clear.</p>';
        return;
      }
      var set = current(), hidden = hiddenConditions(), seen = {}, picked = [];
      selected.forEach(function (p) {
        var i = p.customdata;
        // A ring stays when its condition is hidden: such a point is not among those shown.
        if (i === undefined || seen[i] || hidden[set.cond[i]]) return;
        seen[i] = true; picked.push(i);
      });
      var total = {}, shown = 0, mine = {}, fields = {};
      set.cond.forEach(function (c) {
        if (!hidden[c]) { total[c] = (total[c] || 0) + 1; shown++; }
      });
      picked.forEach(function (i) {
        mine[set.cond[i]] = (mine[set.cond[i]] || 0) + 1;
        fields[set.fov[i]] = true;
      });
      var n = picked.length, nf = Object.keys(fields).length;
      var rows = data.conditions.map(function (name, c) {
        if (!total[c]) return '';
        var k = mine[c] || 0, share = n ? k / n : 0, chance = total[c] / shown;
        if (many && !k) return '';
        return '<tr><td><span class="swatch" style="background:' + data.colours[c] +
          '"></span> ' + escape(name) + '</td><td class="num">' + k + '</td><td>' +
          '<span class="bar" style="width:' + (share * 100).toFixed(1) + '%;background:' +
          data.colours[c] + '"></span> ' + Math.round(share * 100) + '%</td><td class="num">' +
          Math.round(chance * 100) + '%</td><td class="num">' +
          (k ? '×' + (share / chance).toFixed(1) : '–') + '</td></tr>';
      }).join('');
      var pops = '';
      if (set.pop && data.populations.length) {
        var count = {};
        picked.forEach(function (i) { count[set.pop[i]] = (count[set.pop[i]] || 0) + 1; });
        pops = '<p>Populations: ' + data.populations.map(function (p, k) {
          return count[k] ? escape(p.name) + ' ' + Math.round(count[k] / n * 100) + '%' : '';
        }).filter(Boolean).concat(count[-1] ? ['between them ' +
          Math.round(count[-1] / n * 100) + '%'] : []).join(' · ') + '.</p>';
      }
      panel.innerHTML = '<p><strong>' + n + ' point' + (n === 1 ? '' : 's') +
        '</strong> drawn around, from ' + nf + ' field' + (nf === 1 ? '' : 's') + '.</p>' +
        '<div class="table-wrap"><table><thead><tr><th>condition</th><th>points</th>' +
        '<th>share</th><th>by chance</th><th>ratio</th></tr></thead><tbody>' + rows +
        '</tbody></table></div>' + pops + '<p class="note">' +
        'Share: of the points drawn around. By chance: the condition\'s share of every point ' +
        'shown. A ratio above 1: the condition is more common here than in the whole plot. ' +
        'A pattern to read with the tests, not a test.</p>' +
        '<p><button type="button" class="dl save-points">Save these points (CSV)</button></p>' +
        '<p class="note">Only the points drawn around, among those this map shows; not every ' +
        'matching one of the whole dataset.</p>';
      var button = panel.querySelector('.save-points');
      button.disabled = !n;
      button.addEventListener('click', function () { save(set, picked); });
    }
    // The points drawn around as a CSV, one row each: which map, which observation and field
    // (every column that names the field, and one key that keeps 1 and "1" apart), and where
    // it is drawn (#398).
    function save(set, picked) {
      var map = [state.table || '', state.method, state.values];
      var head = ['feature_table', 'map', 'values', 'observation', 'label_id'].concat(
        set.field_cols, ['field_key', 'map_x', 'map_y']);
      var lines = [head].concat(picked.slice().sort(function (a, b) { return a - b; }).map(
        function (i) {
          return map.concat([set.obs[i], set.lid ? set.lid[i] : ''], set.fields[set.fov[i]],
            [set.x[i], set.y[i]]);
        }));
      var text = lines.map(function (line) { return line.map(cell).join(','); }).join('\n');
      var url = URL.createObjectURL(new Blob([text + '\n'], { type: 'text/csv' }));
      var link = document.createElement('a');
      link.href = url;
      link.download = ['selected', state.table, state.method, state.values].filter(Boolean)
        .join('_').replace(/[^A-Za-z0-9_-]+/g, '-') + '.csv';
      document.body.appendChild(link); link.click(); link.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    }
    function cell(value) {
      var text = value === null || value === undefined ? '' : String(value);
      return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
    }
    function points(index) {
      var set = current();
      return { x: index.map(function (i) { return set.x[i]; }),
        y: index.map(function (i) { return set.y[i]; }),
        text: index.map(function (i) { return escape(set.labels[i]) + where(set, i); }),
        customdata: index };
    }
    // The point's line naming its row in the observation table, and its label_id (#74).
    function where(set, i) {
      if (!set.obs) return '';
      var lid = set.lid && set.lid[i] !== null ? ' · label_id ' + set.lid[i] : '';
      return '<br>observation ' + escape(String(set.obs[i])) + escape(lid);
    }
    // The points not highlighted are dimmed (_html_map_highlight).
    var light = window.mcHighlight(viz, data, function () { draw(); });
    function scatter(name, index, marker, extra) {
      marker.opacity = light.opacity(current(), index,
        marker.opacity === undefined ? 1 : marker.opacity);
      return Object.assign({ type: 'scatter', mode: 'markers', name: name, marker: marker,
        selected: { marker: { opacity: 1 } }, unselected: { marker: { opacity: 0.12 } },
        hovertemplate: '<b>' + name + '</b><br>%{text}<extra></extra>' }, points(index),
        extra || {});
    }
    function rings(set) {
      var traces = [];
      // In population colours the populations are the colours: no rings over them.
      if (set.pop && state.colour !== '@population') {
        data.populations.forEach(function (p, k) {
          var index = [];
          set.pop.forEach(function (v, i) { if (v === k) index.push(i); });
          if (!index.length) return;
          traces.push(scatter(popName(k), index, { symbol: 'circle-open',
            size: 10, color: ringColour(k), line: { width: 1.6 } },
            { visible: p.share < 0.5 ? true : 'legendonly' }));
        });
      }
      if (set.lab && data.label) {
        var marked = [];
        set.lab.forEach(function (v, i) { if (v) marked.push(i); });
        if (marked.length) traces.push(scatter('labelled ' + escape(data.label), marked,
          { symbol: 'x-thin-open', size: 8, color: '#000000', line: { width: 1.2 } }));
      }
      return traces;
    }
    function base_traces(set) {
      if (state.colour === '@population' && set.pop) {
        var groups = data.populations.map(function (p, k) {
          var index = [];
          set.pop.forEach(function (v, i) { if (v === k) index.push(i); });
          return scatter(popName(k), index,
            { color: GROUPS[k % GROUPS.length], size: 7, opacity: 0.75 });
        });
        var between = [];
        set.pop.forEach(function (v, i) { if (v < 0) between.push(i); });
        return [scatter('between populations (' + between.length + ')', between,
          { color: '#9e9e9e', size: 6, opacity: 0.35 })].concat(groups);
      }
      if (state.colour !== 'condition' && set.z && set.z[state.colour]) {
        var all = set.x.map(function (_, i) { return i; }), z = set.z[state.colour];
        var sorted = z.filter(function (v) { return v !== null; }).sort(function (a, b) {
          return a - b;
        });
        return [scatter(escape(state.colour), all, { color: z, colorscale: 'Viridis',
          cmin: quantile(sorted, 0.02), cmax: quantile(sorted, 0.98), size: 7, opacity: 0.8,
          colorbar: { title: { text: escape(state.colour) + ' (SD)' }, thickness: 14 } },
          { showlegend: false, hovertemplate: '%{text}<br>' + escape(state.colour) +
            ' %{marker.color:.2f} SD<extra></extra>' })];
      }
      var greyed = data.colours.filter(function (c, k) {
        return c === data.grey && k !== state.pick;
      }).length;
      var first = true, picked = null, traces = [];
      data.conditions.forEach(function (name, c) {
        var index = [], grey = data.colours[c] === data.grey;
        set.cond.forEach(function (k, i) { if (k === c) index.push(i); });
        var marker = { color: data.colours[c], size: grey ? 6 : 7,
          opacity: state.pick === null ? (grey ? 0.45 : 0.7) : 0.2 };
        var extra = { meta: { condition: c } };
        // A long name is cut in the legend, whole in the hover.
        var label = escape(cutName(name, 40)) + ' (' + index.length + ')';
        extra.hovertemplate = '<b>' + escape(name) + '</b><br>%{text}<extra></extra>';
        if (c === state.pick) {
          // The condition picked: on top, in its colour (ink when grey), larger.
          picked = scatter(label, index,
            { color: grey ? theme().text : data.colours[c], size: 9, opacity: 1 }, extra);
          return;
        }
        if (grey) {
          extra.legendgroup = 'grey';
          extra.showlegend = first;
          first = false;
          traces.unshift(scatter('the other ' + greyed + ' conditions, grey', index, marker,
            extra));
          return;
        }
        traces.push(scatter(label, index, marker, extra));
      });
      return picked ? traces.concat([picked]) : traces;
    }
    function draw() {
      var t = theme(), set = current();
      var traces = base_traces(set).concat(rings(set));
      var annotations = [];
      (set.arrows || []).forEach(function (a) {
        annotations.push({ x: a[1], y: a[2], ax: 0, ay: 0, axref: 'x', ayref: 'y', text: '',
          showarrow: true, arrowhead: 2, arrowwidth: 1.8, arrowcolor: t.text });
        var name = cutName(a[0], 30);
        annotations.push({ x: a[1], y: a[2], text: '<b>' + escape(name) + '</b>',
          name: name, hovertext: escape(a[0]),
          showarrow: false, xanchor: a[1] >= 0 ? 'left' : 'right', yanchor: 'bottom',
          font: { size: 13, color: t.text }, bgcolor: t.surface, opacity: 0.9 });
      });
      var layout = merge(base(t), {
        height: viz.classList.contains('full') ? Math.max(height, innerHeight - 200) : height,
        margin: { l: 70, r: 16, t: 16, b: 60 }, dragmode: 'lasso', hovermode: 'closest',
        // Under the x axis's title, never over it.
        legend: { orientation: 'h', yanchor: 'top', y: -0.2, font: { size: 14 } },
        xaxis: { title: { text: escape(set.xlabel) }, gridcolor: t.grid, zeroline: false },
        yaxis: { title: { text: escape(set.ylabel) }, gridcolor: t.grid, zeroline: false },
        annotations: annotations
      });
      viz.querySelector('.caption').textContent = set.caption;
      light.describe(set);
      Plotly.react(node, traces, layout, config);
      // Raised labels can widen the axis, which draws the arrows closer: looked at again.
      for (var i = 0; i < 4 && spread(annotations); i += 1) {
        layout.annotations = annotations.map(function (a) { return merge({}, a); });
        Plotly.react(node, traces, layout, config);
      }
      drawn = null;
      describe(null);
    }
    // The labels of arrows that end close together are raised above one another, the lowest
    // staying, so each can be read; whether one was moved.
    function spread(annotations) {
      var axes = node._fullLayout, pen = document.createElement('canvas').getContext('2d');
      var tall = 20, placed = [], moved = false;
      pen.font = 'bold 13px ' + axes.font.family;
      annotations.filter(function (a) { return !a.showarrow; }).map(function (a) {
        var wide = pen.measureText(a.name).width + 4, x = axes.xaxis.l2p(a.x);
        var left = a.xanchor === 'left' ? x : x - wide;
        return { label: a, left: left, right: left + wide, y: axes.yaxis.l2p(a.y) };
      }).sort(function (a, b) { return b.y - a.y; }).forEach(function (box) {
        var y = box.y;
        function covers(other) {
          return box.left < other.right && other.left < box.right &&
            Math.abs(y - other.y) < tall - 0.5;
        }
        for (var under = placed.find(covers); under; under = placed.find(covers)) {
          y = under.y - tall;
        }
        placed.push({ left: box.left, right: box.right, y: y });
        moved = moved || Math.abs((box.label.yshift || 0) - (box.y - y)) > 1;
        box.label.yshift = box.y - y;
      });
      return moved;
    }
    // The values views: "raw" and the corrected ones (the methods of the dropdown, shown only
    // when the Normalised button is on and there is more than one); a view a table lacks (the
    // centred view of the explainable features) is off.
    var methods = data.values.filter(function (v) { return v !== 'raw'; });
    var methodMenu = viz.querySelector('select.values-menu');
    // A view the table has of its own: an other table's normalised map is its raw one, so
    // "divided by the control mean" is not offered for it.
    function ownSet(v) {
      return data.tables ? !!(data.sets[v] && data.sets[v][state.table]) : !!data.sets[v];
    }
    function sync() {
      var have = ownSet;
      // The reader's choice (Normalised or Raw) is kept across tables: a table without the
      // method shown moves to one it has, and back when the table does.
      if (state.wantCorrected === undefined) state.wantCorrected = state.values !== 'raw';
      var mine = methods.filter(have);
      if (state.wantCorrected && mine.length) {
        if (!have(state.values) || state.values === 'raw') state.values = mine[0];
      } else if (have('raw')) state.values = 'raw';
      else state.values = mine[0];
      var corrected = state.values !== 'raw';
      viz.querySelectorAll('.seg button[data-key="values"]').forEach(function (o) {
        var isRaw = o.dataset.value === 'raw';
        o.disabled = isRaw ? !have('raw') : !methods.some(have);
        o.setAttribute('aria-pressed', isRaw !== corrected ? 'true' : 'false');
      });
      if (methodMenu) {
        Array.prototype.forEach.call(methodMenu.options, function (o) {
          o.disabled = !have(o.value);
        });
        if (corrected) methodMenu.value = state.values;
        methodMenu.parentNode.hidden = !corrected;
      }
    }
    viz.querySelectorAll('.seg button').forEach(function (b) {
      b.addEventListener('click', function () {
        if (b.dataset.key === 'values') {
          var have = ownSet;
          state.wantCorrected = b.dataset.value !== 'raw';
          state.values = b.dataset.value === 'raw' ? 'raw'
            : (methodMenu && have(methodMenu.value) ? methodMenu.value : methods.filter(have)[0]);
        } else {
          state[b.dataset.key] = b.dataset.value;
          viz.querySelectorAll('.seg button[data-key="' + b.dataset.key + '"]').forEach(
            function (o) { o.setAttribute('aria-pressed', o === b ? 'true' : 'false'); });
        }
        sync();
        draw();
      });
    });
    if (methodMenu) methodMenu.addEventListener('change', function () {
      state.values = methodMenu.value; sync(); draw();
    });
    sync();
    if (menu) menu.addEventListener('change', function () { state.colour = menu.value; draw(); });
    if (find) find.addEventListener('input', function () {
      var index = data.conditions.indexOf(find.value.trim());
      var pick = index >= 0 ? index : null;
      if (pick === state.pick) return;
      state.pick = pick;
      if (pick !== null && menu && state.colour !== 'condition') {
        state.colour = 'condition'; menu.value = 'condition';
      }
      draw();
    });
    draw();
    node.on('plotly_selected', function (event) {
      drawn = event && event.points && event.points.length ? event.points : null;
      describe(drawn);
    });
    node.on('plotly_deselect', function () { drawn = null; describe(null); });
    // A condition hidden or shown in the legend: the selection is counted again without it.
    node.on('plotly_restyle', function () { if (drawn) describe(drawn); });
    redraws.push(draw);
    enlarger(viz, [node], [height]);
  });
})();
"""
