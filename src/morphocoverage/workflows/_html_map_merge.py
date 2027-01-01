"""The dots of a large map (private; part of ``_html_plotly_script``'s function).

The observations of one condition that fall within a dot's width of each other are drawn as one dot,
larger the more it holds (owner, 31 December 2026: PCA and UMAP on every observation, near dots
merged). The browser merges, at the zoom shown: zooming in separates them again. Those highlighted
and the others are never in one dot. Counts, selections and files read the observations, never the
dots: ``drawnAround`` looks at the position of each. Coloured by a feature, a dot has the median of
its observations.
"""

from __future__ import annotations

MERGE_SCRIPT = r"""
  // A dot's width in pixels, and how much larger ten times the observations make it.
  var DOT = 7, GROWS = 0.42;
  // ``index`` as dots: ``all`` the places in ``index`` of its observations, ``at`` the first,
  // which stands for it, ``x`` and ``y`` their mean. ``lit``: whether each observation of the map
  // is highlighted (null: none is chosen); those dots are drawn last, over the others.
  function mergeDots(set, index, frame, lit) {
    var wide = DOT * (frame.x[1] - frame.x[0]) / frame.across;
    var high = DOT * (frame.y[1] - frame.y[0]) / frame.down, dots = new Map();
    nearView(set, index, frame).forEach(function (place) {
      var i = index[place], key = [Math.floor((set.x[i] - frame.x[0]) / wide),
        Math.floor((set.y[i] - frame.y[0]) / high), set.cond[i], lit ? +lit[i] : 0].join();
      var dot = dots.get(key);
      if (!dot) dots.set(key, dot = { at: i, x: 0, y: 0, all: [], lit: lit ? +lit[i] : 0 });
      dot.x += set.x[i]; dot.y += set.y[i]; dot.all.push(place);
    });
    return Array.from(dots.values(), function (dot) {
      dot.x /= dot.all.length; dot.y /= dot.all.length;
      return dot;
    }).sort(function (a, b) { return a.lit - b.lit; });
  }
  // The places of ``index`` near the part of the map shown (half a view around it), which are all
  // that is drawn; one at least, or the legend would lose its name.
  function nearView(set, index, frame) {
    function beside(range, v) {
      var half = (range[1] - range[0]) / 2;
      return v >= range[0] - half && v <= range[1] + half;
    }
    var found = [];
    index.forEach(function (i, place) {
      if (beside(frame.x, set.x[i]) && beside(frame.y, set.y[i])) found.push(place);
    });
    return found.length || !index.length ? found : [0];
  }
  function medianOf(values) {
    var known = values.filter(function (v) { return v !== null; }).sort(function (a, b) {
      return a - b; }), half = known.length >> 1;
    if (!known.length) return null;
    return known.length % 2 ? known[half] : (known[half - 1] + known[half]) / 2;
  }
  // How many times as wide as one observation's a dot of ``n`` is.
  function wider(n) { return 1 + GROWS * Math.log10(n); }
  // A marker for the dots: larger with more; the median of a colour scale; one opacity, as the
  // observations of a dot are all highlighted or all not.
  function mergedMarker(marker, dots) {
    function each(values, act) {
      return Array.isArray(values) ? dots.map(function (dot) {
        return act(dot.all.map(function (place) { return values[place]; })); }) : values;
    }
    return Object.assign({ line: { width: 0 } }, marker, { color: each(marker.color, medianOf),
      opacity: each(marker.opacity, function (v) { return v[0]; }),
      size: dots.map(function (dot) { return marker.size * wider(dot.all.length); }) });
  }
  // The observations of a map inside the shapes drawn on it (Plotly's selections: a closed path,
  // or a rectangle). A path may have several parts; a hole is inside an even number of them.
  function drawnAround(set, shapes) {
    var areas = (shapes || []).map(function (shape) {
      if (shape.type !== 'path') return [[[shape.x0, shape.y0], [shape.x1, shape.y0],
        [shape.x1, shape.y1], [shape.x0, shape.y1]]];
      return shape.path.split('M').slice(1).map(function (part) {
        return part.replace(/Z/g, '').split('L').map(function (at) {
          return at.split(',').map(Number); });
      });
    }), found = [];
    function inside(parts, x, y) {
      var odd = false;
      parts.forEach(function (line) {
        for (var i = 0, j = line.length - 1; i < line.length; j = i, i += 1) {
          var a = line[i], b = line[j];
          if ((a[1] > y) !== (b[1] > y) &&
            x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) odd = !odd;
        }
      });
      return odd;
    }
    set.x.forEach(function (x, i) {
      if (areas.some(function (parts) { return inside(parts, x, set.y[i]); })) found.push(i);
    });
    return found;
  }
  // That a map (``set``) shows a part of its observations, in the page's ``words``; else empty.
  function partShown(set, words) {
    function said(n) { return n.toLocaleString('en-US'); }
    return !set.all ? '' : words.replace('{n}', said(set.x.length))
      .replace('{all}', said(set.all)).replace('{least}', said(set.least)) + ' ';
  }
  // What the reader hid or showed in the legend (``was``: the traces drawn before), kept.
  function keepVisible(traces, was) {
    function key(trace) {
      return trace.meta ? 'condition ' + trace.meta.condition : trace.name;
    }
    var held = {};
    (was || []).forEach(function (trace) { held[key(trace)] = trace.visible; });
    traces.forEach(function (trace) {
      if (held[key(trace)] !== undefined) trace.visible = held[key(trace)];
    });
  }
"""

__all__ = ["MERGE_SCRIPT"]
