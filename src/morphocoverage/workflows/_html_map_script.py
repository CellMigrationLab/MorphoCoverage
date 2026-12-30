"""The script of the report page's PCA and UMAP (private; the end of ``_html_plotly_script``'s
function, whose helpers it uses).

The points are coloured by condition, population or a feature; the populations and the labelled
observations are ringed. The panel beside the map always stands there: it says which conditions
and groups the points drawn around come from, and which named features differ most between them
and the other points shown (medians, in SD; every d is made in Python). Another map or other
values clear the selection; "Colour by" and "Highlight" keep it. The legend under the map is
written again at each draw.
"""

MAP_SCRIPT = r"""
  var source = document.getElementById('embedding-data');
  var data = source ? JSON.parse(source.textContent) : null;
  var RINGS = ['#111111', '#7a1fa2', '#b8860b', '#00695c', '#ad1457', '#37474f'];
  var GROUPS = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d'];
  function ringColour(k) { return RINGS[k % RINGS.length]; }
  function popName(k) {
    var p = data.populations[k];
    // What defines a group is in the card on groups.
    return escape(p.name + ' (' + Math.round(p.share * 1000) / 10 + '%)');
  }
  function ringName(k) { return 'ring: group ' + popName(k); }
  document.querySelectorAll('.viz[data-viz]').forEach(function (viz) {
    if (!data) return;
    // With other feature tables, a map per table, the combined one first (data.tables).
    var state = { method: data.methods[0], values: data.values[0], colour: 'condition',
      pick: null, table: data.tables ? data.tables[0] : null };
    // The points drawn around, and the map (table, method, values) they are on.
    var drawn = null, drawnOn = '';
    function onMap() { return [state.table, state.method, state.values].join('|'); }
    var node = viz.querySelector('.pl-embed'), panel = viz.querySelector('.selection');
    var caption = viz.closest('section').querySelector('.map-caption');
    var outside = viz.closest('section').querySelector('.map-outside');
    var along = viz.querySelector('.map-along');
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
    var PANELTITLE = '<p class="pt">Points drawn around</p>';
    function describe(selected) {
      if (!selected) {
        panel.innerHTML = PANELTITLE + '<p class="note">Draw around points with the mouse or a ' +
          'finger. You then see their conditions and groups. Double-click the plot to clear.</p>';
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
      // Percent of a part: one decimal below 10%, never "0%" for a part that is not empty.
      function pct(k, all) {
        var v = 100 * k / all;
        if (!k) return '0%';
        if (v < 0.1) return '<0.1%';
        if (v < 9.95) return v.toFixed(1) + '%';
        return k < all && v >= 99.5 ? '>99%' : Math.round(v) + '%';
      }
      function whole(v) { return (v > 0 && v < 0.005 ? '<1' : Math.round(v * 100)) + '%'; }
      // One row for each condition or group. The bar's full length is always the whole
      // selection; the line in it is the part expected.
      function table(title, names, colours, mine, total) {
        var heads = [title, 'share of your selection', 'how much of it is inside'];
        var body = names.map(function (name, c) {
          if (!total[c] || (names.length > 12 && !mine[c])) return '';
          var k = mine[c] || 0, share = n ? k / n : 0;
          return '<tr><td><span class="swatch" style="background:' + colours[c] + '"></span>' +
            escape(name) + '</td><td><b>' + escape(whole(share)) + '</b>' +
            '<span class="track"><span class="bar" style="width:' + (share * 100).toFixed(1) +
            '%;background:' + colours[c] + '"></span></span></td><td>' +
            escape(pct(k, total[c])) + '<br><span class="note">' + k + ' of ' + total[c] +
            '</span></td></tr>';
        }).join('');
        return '<table><thead><tr>' + heads.map(function (h) {
          return '<th>' + h + '</th>'; }).join('') + '</tr></thead><tbody>' + body +
          '</tbody></table>';
      }
      var pops = '';
      if (set.pop && data.populations.length) {
        var inGroup = {}, ofGroup = {}, none = data.populations.length;
        var at = function (g) { return g < 0 ? none : g; };
        set.pop.forEach(function (g, i) {
          if (!hidden[set.cond[i]]) ofGroup[at(g)] = (ofGroup[at(g)] || 0) + 1;
        });
        picked.forEach(function (i) {
          inGroup[at(set.pop[i])] = (inGroup[at(set.pop[i])] || 0) + 1;
        });
        pops = table('group',
          data.populations.map(function (p) { return p.name; }).concat(['in no group']),
          data.populations.map(function (p, k) {
            return state.colour === '@population' ? GROUPS[k % GROUPS.length] : ringColour(k);
          }).concat(['#9e9e9e']), inGroup, ofGroup);
      }
      var lit = light.chosen(set), head = '<p><strong>' + n + ' point' + (n === 1 ? '' : 's') +
        '</strong>, from ' + nf + ' field' + (nf === 1 ? '' : 's') + '.';
      if (lit) {
        var bright = picked.filter(function (i) { return lit[i]; }).length;
        head += ' ' + bright + ' of them ' + (bright === 1 ? 'is' : 'are') + ' highlighted.';
      }
      // The condition most over-represented, in one sentence.
      var most = null, times = 1.5;
      data.conditions.forEach(function (name, c) {
        var ratio = total[c] && n ? ((mine[c] || 0) / n) / (total[c] / shown) : 0;
        if ((mine[c] || 0) / n >= 0.1 && ratio >= times) { most = c; times = ratio; }
      });
      if (most !== null) head += ' <strong>More ' + escape(data.conditions[most]) +
        ' than elsewhere:</strong> ' + escape(whole(mine[most] / n)) + ' of your selection, but ' +
        escape(whole(total[most] / shown)) + ' of the whole map.';
      panel.innerHTML = PANELTITLE + head + '</p>' + (!n ?
        '<p class="note">No point is inside. Draw again.</p>' :
        table('condition', data.conditions, data.colours, mine, total) +
        namedFeatures(set, seen, hidden, n) + pops +
        '<p class="note">This describes the map. It is not a test.</p>' +
        '<p><button type="button" class="dl save-points">Save these points (CSV)</button></p>');
      if (!n) return;
      var button = panel.querySelector('.save-points');
      button.disabled = !n;
      button.addEventListener('click', function () { save(set, picked); });
    }
    // The median of a feature in the points picked, less that of the others shown: its values are
    // in SD already.
    function apart(values, inside, hidden, set) {
      var sides = [[], []];
      values.forEach(function (v, i) {
        if (v !== null && !hidden[set.cond[i]]) sides[inside[i] ? 0 : 1].push(v);
      });
      if (!sides[0].length || !sides[1].length) return null;
      var middle = sides.map(function (side) {
        return quantile(side.sort(function (a, b) { return a - b; }), 0.5);
      });
      return middle[0] - middle[1];
    }
    function namedFeatures(set, inside, hidden, n) {
      var say = data.drawn_words, own = data.other_tables.indexOf(state.table) < 0;
      if (!data.features.length) return '';
      var top = data.features.filter(function (f) { return set.z[f]; }).map(function (f) {
        return [f, apart(set.z[f], inside, hidden, set)];
      }).filter(function (e) { return e[1] !== null; }).sort(function (a, b) {
        return Math.abs(b[1]) - Math.abs(a[1]);
      }).slice(0, 5);
      if (!top.length) return '<p class="note">' + escape(say.none) + '</p>';
      var most = Math.max(1, Math.abs(top[0][1]));
      return '<table class="named"><thead><tr><th>' + escape(say.title) + '</th><th>' +
        escape(say.apart) + '</th></tr></thead><tbody>' + top.map(function (e) {
          var wide = 50 * Math.abs(e[1]) / most, up = e[1] > 0;
          return '<tr><td>' + escape(e[0]) + '</td><td><b>' + (up ? 'higher +' :
            'lower \u2212') + Math.abs(e[1]).toFixed(1) + '</b><span class="track"><span ' +
            'class="bar" style="left:' + (up ? 50 : 50 - wide).toFixed(1) + '%;width:' +
            wide.toFixed(1) + '%"></span></span></td></tr>';
        }).join('') + '</tbody></table><p class="note">' + escape(own ? say.own : say.other) +
        (n < 10 ? ' ' + escape(say.few) : '') + '</p>';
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
      var text = lines.map(function (line) { return line.map(csvCell).join(','); }).join('\n');
      var url = URL.createObjectURL(new Blob([text + '\n'], { type: 'text/csv' }));
      var link = document.createElement('a');
      link.href = url;
      link.download = ['selected', state.table, state.method, state.values].filter(Boolean)
        .join('_').replace(/[^A-Za-z0-9_-]+/g, '-') + '.csv';
      document.body.appendChild(link); link.click(); link.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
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
        hovertemplate: '<b>' + name + '</b><br>%{text}<extra></extra>' }, points(index),
        extra || {});
    }
    // The largest groups (their table's first rows) have a ring, off at first: it hides colours.
    var NAMED = 10;
    function rings(set) {
      var traces = [];
      // In population colours the populations are the colours: no rings over them.
      if (set.pop && state.colour !== '@population') {
        data.populations.forEach(function (p, k) {
          var index = [];
          set.pop.forEach(function (v, i) { if (v === k) index.push(i); });
          if (!index.length || k >= NAMED) return;
          traces.push(scatter(ringName(k), index, { symbol: 'circle-open',
            size: 10, color: ringColour(k), line: { width: 1.6 } },
            { visible: 'legendonly' }));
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
            { color: GROUPS[k % GROUPS.length], size: 7, opacity: 0.75 },
            { showlegend: k < NAMED });
        });
        var between = [];
        set.pop.forEach(function (v, i) { if (v < 0) between.push(i); });
        return [scatter('between groups (' + between.length + ')', between,
          { color: '#9e9e9e', size: 6, opacity: 0.35 })].concat(groups);
      }
      if (state.colour !== 'condition' && set.z && set.z[state.colour]) {
        var all = set.x.map(function (_, i) { return i; }), z = set.z[state.colour];
        var sorted = z.filter(function (v) { return v !== null; }).sort(function (a, b) {
          return a - b;
        });
        return [scatter(escape(state.colour), all, { color: z, colorscale: 'Viridis',
          cmin: quantile(sorted, 0.02), cmax: quantile(sorted, 0.98), size: 7, opacity: 0.8,
          colorbar: { title: { text: 'SD' }, thickness: 14, x: 1.02, xpad: 4 } },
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
        var label = escape(cutName(name, 40)) + ' (' + thousands(index.length) + ')';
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
    // The legend box: written again at each draw, from what is drawn.
    function svg(w, inner) {
      return '<svg width="' + w + '" height="14" viewBox="0 0 ' + w +
        ' 14" aria-hidden="true">' + inner + '</svg>';
    }
    function dot(c, o) {
      return svg(12, '<circle cx="6" cy="7" r="4.5" fill="' + c + '" opacity="' +
        (o || 1) + '"/>');
    }
    function ring(c) {
      return svg(12, '<circle cx="6" cy="7" r="4.5" fill="none" stroke="' + c +
        '" stroke-width="1.6"/>');
    }
    function line(sign, text) {
      return '<p class="vl"><span class="vs">' + sign + '</span> <span>' + text + '</span></p>';
    }
    // Names in a row: a real comma and space between them, so they stay apart when copied.
    function row(list) {
      var dots = list.slice(0, 4).map(function (e) { return dot(e[1]); }).join('');
      return line(dots, 'One dot is one ' + escape(data.unit) + '. Colours: ' +
        list.map(function (e) {
          return '<span class="names">' + dot(e[1]) + '\u00a0' + e[0] + '</span>';
        }).join(', ') + '.');
    }
    function colourLines(set, feature) {
      if (feature) {
        var scale = node._fullData[0].marker, end = function (v) {
          return (v > 0 ? '+' : v < 0 ? '\u2212' : '') + Math.abs(v).toFixed(1);
        };
        return line(svg(62, '<defs><linearGradient id="mc-scale">' +
          scale.colorscale.map(function (s) {
            return '<stop offset="' + s[0] + '" stop-color="' + s[1] + '"/>'; }).join('') +
          '</linearGradient></defs><rect x="1" y="2" width="60" height="10" ' +
          'fill="url(#mc-scale)"/>'), 'One dot is one ' + escape(data.unit) +
          '. Colour: its <strong>' + escape(state.colour) +
          '</strong>, from low (dark blue) to high (yellow).') +
          line('SD', 'The colour scale: 0 is the median of all ' + escape(data.units) +
          ', +1 is one SD higher. It goes from ' + end(scale.cmin) + ' to ' + end(scale.cmax) +
          '. Values beyond it have the colour of the end.');
      }
      if (state.colour === '@population' && set.pop) {
        return row(data.populations.map(function (p, k) {
          return [escape(p.name), GROUPS[k % GROUPS.length]];
        }).concat([['in no group', '#9e9e9e']]));
      }
      var shown = [];
      data.conditions.forEach(function (name, c) {
        var grey = data.colours[c] === data.grey;
        if (!grey || c === state.pick)
          shown.push([escape(name), grey ? theme().text : data.colours[c]]);
      });
      if (many) shown.push(['the other conditions', data.grey]);
      return row(shown) + (state.pick === null ? '' : line(dot(theme().text, 0.2),
        'Faded: every condition except the one that you searched.'));
    }
    function mapLegend(set) {
      var out = '', units = escape(data.units);
      var feature = state.colour !== 'condition' && state.colour !== '@population' &&
        set.z && set.z[state.colour];
      out += colourLines(set, feature);
      if (state.method === 'PCA') {
        out += line('', 'Close together: similar in these two directions, which show ' +
          [set.xlabel, set.ylabel].map(function (t) { return (/[\d.]+%/.exec(t) || [''])[0]; })
            .join(' and ') + ' of the differences between ' + units + '.');
      } else {
        out += line('', 'Close together: ' + units + ' with similar features.') +
          line('', 'Far apart: the distance has no meaning in a UMAP. Its axes have no units.');
      }
      if (set.along && set.along.length) out += line('', escape(data.along_how));
      if (set.arrows && set.arrows.length) {
        out += line(svg(30, '<path d="M1 7H24" stroke="currentColor" stroke-width="2"/>' +
          '<path d="M22 2.5 29 7 22 11.5z" fill="currentColor"/>'), 'One feature: it is ' +
          'higher in the direction of the arrow. A longer arrow weighs more. Drawn: ' +
          set.arrows.map(function (a) { return escape(a[0]); }).join(', ') + '.');
      }
      out += line('', thousands(set.x.length) + ' ' + units + ', ' +
        escape(set.about) + '. ' + escape(data.view_words[state.values]));
      if (set.pop && state.colour !== '@population' && data.populations.length) {
        var several = data.populations.length > NAMED;
        out += line(data.populations.slice(0, 4).map(function (p, k) {
          return ring(ringColour(k));
        }).join(''), 'Click a group under the map: its ' + units +
          ' get a ring.' + (several ? ' Only the first ' + NAMED + ' groups have rings.' : ''));
      }
      if (set.lab && data.label) out += line('×', 'Labelled: ' + escape(data.label) + '.');
      if (light.chosen(set)) {
        var by = viz.querySelector('.highlight-by'), c = feature ? '#808080' : data.colours[0];
        out += line(dot(c) + dot(c, 0.2), 'Full colour: the ' + units + ' that you chose in ' +
          '“Highlight” (' + escape(by.options[by.selectedIndex].text) + '). Faded: all others.');
      }
      viz.querySelector('.map-legend').innerHTML = out;
      viz.querySelector('.hide-tip').style.visibility = feature ? 'hidden' : 'visible';
    }
    // The room under the plot: the axis title and the names of the conditions or groups. The
    // same for every colouring, map and values, so the plot area never changes. Names stand in
    // columns as wide as the longest.
    function foot() {
      var pen = document.createElement('canvas').getContext('2d'), need = 0;
      pen.font = '14px ' + base(theme()).font.family;
      var greyed = data.colours.filter(function (c) { return c === data.grey; }).length;
      var names = data.conditions.filter(function (n, c) {
        return data.colours[c] !== data.grey || c === state.pick;
      }).map(function (n) { return cutName(n, 40) + ' (00000)'; });
      if (greyed) names.push('the other ' + greyed + ' conditions, grey');
      var groups = data.populations.slice(0, NAMED).map(function (p, k) { return ringName(k); });
      var wide = Math.max(200, node.clientWidth - 160);
      [names.concat(groups), groups.length ? groups.concat(['between groups (00000)']) : []
      ].forEach(function (list) {
        if (!list.length) return;
        var most = 0, tall = 1;
        list.forEach(function (n) {
          n.split('<br>').forEach(function (t, i) {
            most = Math.max(most, pen.measureText(t).width); tall = Math.max(tall, i + 1);
          });
        });
        var columns = Math.max(1, Math.floor(wide / (most + 50)));
        need = Math.max(need, Math.ceil(list.length / columns) * (tall * 19 + 2));
      });
      return 74 + need;
    }
    // Taller by what a long legend takes: the plot itself keeps its height.
    function tall() {
      return (viz.classList.contains('full') ? Math.max(height, innerHeight - 200) : height) +
        Math.max(0, foot() - 160);
    }
    function refit() {
      if (!node._fullLayout) return;
      Plotly.relayout(node, { width: node.clientWidth, 'margin.b': foot(), height: tall() });
    }
    // The part shown first: the middle 99% of the points on each axis (all, with fewer than
    // 200), so a few far points never squeeze the others; how many lie outside.
    function frameOf(set) {
      function ends(values) {
        var sorted = values.slice().sort(function (a, b) { return a - b; });
        var cut = sorted.length < 200 ? 0 : 0.005;
        var low = quantile(sorted, cut), high = quantile(sorted, 1 - cut);
        var pad = 0.15 * ((high - low) || 1);
        return [low - pad, high + pad];
      }
      var x = ends(set.x), y = ends(set.y);
      var out = set.x.filter(function (v, i) {
        return v < x[0] || v > x[1] || set.y[i] < y[0] || set.y[i] > y[1];
      }).length;
      return { x: x, y: y, out: out };
    }
    function draw() {
      var t = theme(), set = current(), shown = frameOf(set);
      // The arrows keep their directions and relative lengths, and end inside the frame.
      var fit = Infinity;
      (set.arrows || []).forEach(function (a) {
        [[a[1], shown.x], [a[2], shown.y]].forEach(function (e) {
          var room = e[0] > 0 ? e[1][1] : e[1][0];
          if (e[0] && room / e[0] > 0) fit = Math.min(fit, 0.8 * room / e[0]);
        });
      });
      if (!isFinite(fit)) fit = 1;
      var traces = base_traces(set).concat(rings(set));
      var annotations = [];
      var short = distinct((set.arrows || []).map(function (a) { return a[0]; }), 24, '\u2026');
      (set.arrows || []).forEach(function (a, k) {
        var x = a[1] * fit, y = a[2] * fit, lines = wrapName(short[k], 30);
        annotations.push({ x: x, y: y, ax: 0, ay: 0, axref: 'x', ayref: 'y', text: '',
          showarrow: true, arrowhead: 2, arrowwidth: 1.8, arrowcolor: t.text });
        annotations.push({ x: x, y: y, lines: lines,
          text: '<b>' + lines.map(escape).join('<br>') + '</b>',
          hovertext: escape(a[0]), showarrow: false, xanchor: x >= 0 ? 'left' : 'right',
          yanchor: 'bottom', font: { size: 13, color: t.text }, bgcolor: t.surface,
          opacity: 0.9 });
      });
      var layout = merge(base(t), {
        height: tall(),
        width: node.clientWidth, dragmode: 'lasso', hovermode: 'closest',
        margin: { l: 70, r: 90, t: 16, b: foot(), autoexpand: false },
        // Under the x axis's title, never over it.
        legend: { orientation: 'h', yref: 'container', yanchor: 'bottom', y: 0,
          font: { size: 14 } },
        xaxis: { range: shown.x, title: { text: escape(set.xlabel) },
          gridcolor: t.grid, zeroline: false },
        yaxis: { range: shown.y, title: { text: escape(set.ylabel) },
          gridcolor: t.grid, zeroline: false },
        annotations: annotations
      });
      var keep = drawn && drawnOn === onMap();
      if (keep) {
        var mine = {};
        drawn.forEach(function (p) { mine[p.customdata] = true; });
        traces.forEach(function (tr) {
          tr.selectedpoints = [];
          (tr.customdata || []).forEach(function (i, k) {
            if (mine[i]) tr.selectedpoints.push(k);
          });
        });
        layout.selections = ((node.layout || {}).selections || []).map(function (s) {
          return merge({}, s);
        });
      } else layout.selections = [];
      caption.textContent = set.caption;
      along.textContent = (set.along || []).join('\n');
      outside.textContent = !shown.out ? '' : thousands(shown.out) + ' of ' +
        thousands(set.x.length) + ' points ' + (shown.out === 1 ? 'is' : 'are') +
        ' outside this view. Zoom out (\u2212) to see ' + (shown.out === 1 ? 'it.' : 'them.');
      light.describe(set);
      Plotly.react(node, traces, layout, config);
      mapLegend(set);
      // Raised labels can widen the axis, which draws the arrows closer: looked at again.
      for (var i = 0; i < 4 && spread(annotations); i += 1) {
        layout.annotations = annotations.map(function (a) { return merge({}, a); });
        Plotly.react(node, traces, layout, config);
      }
      if (!keep) drawn = null;
      describe(drawn);
    }
    // The labels stay inside the plot, and those of arrows that end close together are raised
    // above one another, the lowest staying, so each can be read; whether one was moved.
    function spread(annotations) {
      var axes = node._fullLayout, pen = document.createElement('canvas').getContext('2d');
      var placed = [], moved = false;
      pen.font = 'bold 13px ' + axes.font.family;
      annotations.filter(function (a) { return !a.showarrow; }).map(function (a) {
        var wide = 4 + Math.max.apply(null, a.lines.map(function (s) {
          return pen.measureText(s).width;
        })), x = axes.xaxis.l2p(a.x);
        var left = a.xanchor === 'left' ? x : x - wide;
        // A name that would leave the plot is moved back inside it, beyond its arrow's tip.
        var into = Math.max(0, -left) || Math.min(0, axes.xaxis._length - left - wide);
        var at = axes.yaxis.l2p(a.y), beyond = into ? (a.y > 0 ? -16 : 16) : 0;
        moved = moved || Math.abs((a.xshift || 0) - into) > 1;
        a.xshift = into; left += into;
        return { label: a, left: left, right: left + wide, at: at, y: at + beyond,
          tall: 3 + 17 * a.lines.length };
      }).sort(function (a, b) { return b.y - a.y; }).forEach(function (box) {
        var y = box.y;
        function covers(other) {
          return box.left < other.right && other.left < box.right &&
            y - box.tall < other.y - 0.5 && other.y - other.tall < y - 0.5;
        }
        for (var under = placed.find(covers); under; under = placed.find(covers)) {
          y = under.y - under.tall;
        }
        placed.push({ left: box.left, right: box.right, y: y, tall: box.tall });
        moved = moved || Math.abs((box.label.yshift || 0) - (box.at - y)) > 1;
        box.label.yshift = box.at - y;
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
      drawn = event && event.points ? event.points : null;
      drawnOn = onMap();
      describe(drawn);
    });
    node.on('plotly_deselect', function () { drawn = null; describe(null); });
    // A condition hidden or shown in the legend: the selection is counted again without it.
    node.on('plotly_restyle', function () { if (drawn) describe(drawn); });
    redraws.push(draw);
    enlarger(viz, [node], [height]);
    var wait = null, full = viz.querySelector('button.full');
    if (full) full.addEventListener('click', function () { setTimeout(refit, 60); });
    window.addEventListener('resize', function () {
      clearTimeout(wait);
      wait = setTimeout(refit, 300);
    });
  });
})();
"""
