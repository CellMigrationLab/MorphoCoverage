"""The legend under the maps of the report page (private; inside ``_html_map_script``'s function,
whose names it uses): written again at each draw.
"""

MAP_LEGEND_SCRIPT = r"""    // The legend box: written again at each draw, from what is drawn.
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
    function oneDot() {
      return large(current()) ? data.merged_words.dot : 'One dot is one ' + escape(data.unit) + '.';
    }
    // Names in a row: a real comma and space between them, so they stay apart when copied.
    function row(list) {
      var dots = list.slice(0, 4).map(function (e) { return dot(e[1]); }).join('');
      return line(dots, oneDot() + ' Colours: ' +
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
          'fill="url(#mc-scale)"/>'), oneDot() + ' Colour: ' +
          (large(set) ? data.merged_words.colour : 'its') + ' <strong>' + escape(state.colour) +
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
      if (large(set)) {
        var middle = 6;
        out += line(svg(44, [1, 10, 100].map(function (n) {
          var r = 3.5 * wider(n), x = middle; middle += 15;
          return '<circle cx="' + x + '" cy="7" r="' + r + '" fill="currentColor"/>';
        }).join('')), data.merged_words.sizes);
      }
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
"""
