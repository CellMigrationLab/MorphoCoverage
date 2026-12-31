"""The dots of a large map (private; part of ``_html_plotly_script``'s function).

The observations of one condition (or group) that fall within a dot's width of each other are drawn
as one dot, larger the more it holds (owner, 31 December 2026: PCA and UMAP on every observation,
near dots merged). The browser merges, at the zoom shown: zooming in separates them again. Counts,
selections and files always read the observations, never the dots. Coloured by a feature, a dot has
the median of its observations.
"""

from __future__ import annotations

MERGE_SCRIPT = r"""
  // A dot's width in pixels, and how much larger ten times the observations make it.
  var DOT = 7, GROWS = 0.42;
  // ``index`` as dots: ``all`` the places in ``index`` of its observations, ``at`` the first,
  // which stands for it, ``x`` and ``y`` their mean.
  function mergeDots(set, index, frame) {
    var wide = DOT * (frame.x[1] - frame.x[0]) / frame.across;
    var high = DOT * (frame.y[1] - frame.y[0]) / frame.down, dots = new Map();
    index.forEach(function (i, place) {
      var key = Math.floor((set.x[i] - frame.x[0]) / wide) * 1e6 +
        Math.floor((set.y[i] - frame.y[0]) / high);
      var dot = dots.get(key);
      if (!dot) dots.set(key, dot = { at: i, x: 0, y: 0, all: [] });
      dot.x += set.x[i]; dot.y += set.y[i]; dot.all.push(place);
    });
    return Array.from(dots.values(), function (dot) {
      dot.x /= dot.all.length; dot.y /= dot.all.length;
      return dot;
    });
  }
  function medianOf(values) {
    var known = values.filter(function (v) { return v !== null; }).sort(function (a, b) {
      return a - b; });
    return known.length ? quantile(known, 0.5) : null;
  }
  // A marker for the dots: larger with more, the median of a colour scale, as strong as the
  // strongest it holds.
  function mergedMarker(marker, dots) {
    function each(values, act) {
      return Array.isArray(values) ? dots.map(function (dot) {
        return act(dot.all.map(function (place) { return values[place]; })); }) : values;
    }
    return Object.assign({}, marker, { color: each(marker.color, medianOf),
      opacity: each(marker.opacity, function (v) { return v.reduce(function (a, b) {
        return Math.max(a, b); }); }),
      size: dots.map(function (dot) {
        return marker.size * (0.75 + GROWS * Math.log10(dot.all.length)); }) });
  }
"""

__all__ = ["MERGE_SCRIPT"]
