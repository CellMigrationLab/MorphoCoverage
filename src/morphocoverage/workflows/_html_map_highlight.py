"""The maps' "Highlight" control (private; ``_html_maps``): keep one or more biological repeats,
technical repeats, conditions or populations in view and dim the other points (#402).

It reads the identifiers the maps' points already carry, so the page holds no more data, and
changes only how strongly a point is drawn: no map, group or test is computed again. A technical
repeat is named with its condition and biological repeat, as its name alone does not identify it;
so is a biological repeat, with its condition, when no repeat is shared between conditions
(``repeats_shared``). The line under the control counts the points and, beside them, the fields
they come from.
"""

from __future__ import annotations

from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN
from .answers import overall

# The columns offered and, for each, the columns that name one of its values.
HIGHLIGHT_COLUMNS = {
    REPEAT_COLUMN: [REPEAT_COLUMN],
    TECHNICAL_REPEAT_COLUMN: [CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN],
    CONDITION_COLUMN: [CONDITION_COLUMN],
}

HIGHLIGHT_CONTROL = (
    '<div class="highlight" hidden><label class="colour-by-label">Highlight '
    '<select class="highlight-by"><option value="">nothing</option></select></label>'
    '<button type="button" class="dl highlight-clear" hidden>Clear</button>'
    f'<fieldset class="highlight-values" hidden><legend class="note">{overall.TEXT.highlight}'
    "</legend></fieldset>"
    '<p class="note highlight-count" aria-live="polite"></p></div>'
)


def highlight_columns(repeats_shared: bool) -> dict[str, list[str]]:
    """``HIGHLIGHT_COLUMNS``, a biological repeat named with its condition unless the
    conditions share their repeats."""
    named = dict(HIGHLIGHT_COLUMNS)
    if not repeats_shared:
        named[REPEAT_COLUMN] = [CONDITION_COLUMN, REPEAT_COLUMN]
    return named


# Defined before the maps' script, which asks it how strongly to draw each point.
HIGHLIGHT_SCRIPT = r"""
window.mcHighlight = function (viz, data, redraw) {
  var DIMMED = 0.06;
  var box = viz.querySelector('.highlight');
  var none = { opacity: function (set, index, full) { return full; }, describe: function () {},
    chosen: function () { return null; } };
  if (!box || !data.highlight) return none;
  var by = box.querySelector('.highlight-by'), list = box.querySelector('.highlight-values');
  var said = box.querySelector('.highlight-count'), clear = box.querySelector('.highlight-clear');
  var chosen = {}, choices = {}, sets = [];
  // Every map of the page: by values, by feature table with several, by method.
  Object.keys(data.sets).forEach(function (v) {
    (data.tables ? Object.keys(data.sets[v]).map(function (t) { return data.sets[v][t]; })
      : [data.sets[v]]).forEach(function (methods) {
      Object.keys(methods).forEach(function (m) { if (methods[m]) sets.push(methods[m]); });
    });
  });
  // The value of each field of a map: [key, words]; the key keeps the types (1 is not "1").
  function named(set, column) {
    var at = (data.highlight[column] || []).map(function (c) { return set.field_cols.indexOf(c); })
      .filter(function (i) { return i >= 0; });
    if (set.field_cols.indexOf(column) < 0) return null;
    return set.fields.map(function (field) {
      var parts = JSON.parse(field[field.length - 1]);
      return [JSON.stringify(at.map(function (i) { return parts[i]; })),
        at.map(function (i) { return field[i]; }).join(' \u00b7 ')];
    });
  }
  function valuesOf(set, column) {
    if (column === '@population') {
      return set.pop ? set.pop.map(function (k) { return String(k); }) : null;
    }
    var fields = named(set, column);
    return fields && set.fov.map(function (f) { return fields[f][0]; });
  }
  function choicesOf(column) {
    if (column === '@population') {
      return data.populations.map(function (p, k) { return [String(k), p.name]; });
    }
    var seen = {}, found = [];
    sets.forEach(function (set) {
      (named(set, column) || []).forEach(function (value) {
        if (!seen[value[0]]) { seen[value[0]] = true; found.push(value); }
      });
    });
    return found.sort(function (a, b) {
      return a[1].localeCompare(b[1], undefined, { numeric: true });
    });
  }
  Object.keys(data.highlight).concat(['@population']).forEach(function (column) {
    choices[column] = choicesOf(column);
    if (choices[column].length < (column === '@population' ? 1 : 2)) return;
    var option = document.createElement('option');
    option.value = column;
    option.textContent = column === '@population' ? 'population' : column.replace(/_/g, ' ');
    by.appendChild(option);
  });
  if (by.options.length < 2) return none;
  box.hidden = false;
  function any() { return by.value !== '' && Object.keys(chosen).length > 0; }
  function show() {
    chosen = {};
    list.querySelectorAll('label').forEach(function (label) { label.remove(); });
    (choices[by.value] || []).forEach(function (value) {
      var label = document.createElement('label'), tick = document.createElement('input');
      tick.type = 'checkbox';
      tick.addEventListener('change', function () {
        if (tick.checked) chosen[value[0]] = true; else delete chosen[value[0]];
        redraw();
      });
      label.appendChild(tick);
      label.appendChild(document.createTextNode(' ' + value[1]));
      list.appendChild(label);
    });
    list.hidden = by.value === '';
    redraw();
  }
  by.addEventListener('change', show);
  clear.addEventListener('click', function () { by.value = ''; show(); });
  return {
    // Whether each point of a map is highlighted; null when nothing is chosen.
    chosen: function (set) {
      var values = any() ? valuesOf(set, by.value) : null;
      return values && values.map(function (value) { return !!chosen[value]; });
    },
    // How strongly each point of ``index`` is drawn: as before, or dimmed when not chosen.
    opacity: function (set, index, full) {
      var values = any() ? valuesOf(set, by.value) : null;
      if (!values) return full;
      return index.map(function (i) { return chosen[values[i]] ? full : full * DIMMED; });
    },
    describe: function (set) {
      clear.hidden = !any();
      said.textContent = '';
      if (!any()) return;
      var values = valuesOf(set, by.value), fields = {}, points = 0;
      if (!values) { said.textContent = 'Not recorded on this map.'; return; }
      values.forEach(function (value, i) {
        if (chosen[value]) { points++; fields[set.fov[i]] = true; }
      });
      var n = Object.keys(fields).length;
      said.textContent = 'Highlighted: ' + points + ' of the ' + values.length +
        ' points of this map, from ' + n + ' field' + (n === 1 ? '' : 's') +
        '. A field without any point is not on a map.';
    }
  };
};
"""
