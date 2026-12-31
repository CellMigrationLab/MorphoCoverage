"""The HTML report's style sheet (private; ``html_report``): light and dark from the same
variables, the sidebar, the cards, the tables, the figures and their enlarged view, the
interactive embeddings and the glossary drawer."""

CSS = """
:root {
  color-scheme: light;
  --bg: #f6f6f4; --surface: #fcfcfb; --surface-2: #f0efec; --border: #dddcd7;
  --text: #0b0b0b; --text-2: #52514e; --text-3: #6f6e69; --link: #1c5cab;
  --ok: #0a7d0a; --ok-bg: #e3f3e3; --caution: #8a5a00; --caution-bg: #fdf1d6;
  --problem: #b02a2a; --problem-bg: #fbe3e3; --na: #52514e; --na-bg: #ebeae6;
  --grid: #e6e5e1;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --bg: #121211; --surface: #1a1a19; --surface-2: #232321; --border: #383835;
    --text: #ffffff; --text-2: #c3c2b7; --text-3: #9b9a92; --link: #86b6ef;
    --ok: #5fd35f; --ok-bg: #173117; --caution: #f5c04a; --caution-bg: #3a2e12;
    --problem: #f08a8a; --problem-bg: #3d1a1a; --na: #c3c2b7; --na-bg: #2b2b29;
    --grid: #2e2e2c;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #121211; --surface: #1a1a19; --surface-2: #232321; --border: #383835;
  --text: #ffffff; --text-2: #c3c2b7; --text-3: #9b9a92; --link: #86b6ef;
  --ok: #5fd35f; --ok-bg: #173117; --caution: #f5c04a; --caution-bg: #3a2e12;
  --problem: #f08a8a; --problem-bg: #3d1a1a; --na: #c3c2b7; --na-bg: #2b2b29;
  --grid: #2e2e2c;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
a { color: var(--link); }
.layout { display: grid; grid-template-columns: 270px minmax(0, 1fr); max-width: 2200px;
  margin: 0 auto; gap: 28px; padding: 24px 20px 64px; }
nav.toc { position: sticky; top: 16px; align-self: start; max-height: calc(100vh - 32px);
  overflow: auto; font-size: 13.5px; }
nav.toc h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em;
  color: var(--text-3); margin: 0 0 8px; }
nav.toc a { display: flex; gap: 8px; align-items: baseline; padding: 5px 8px;
  border-radius: 6px; color: var(--text); text-decoration: none; }
nav.toc a:hover { background: var(--surface-2); }
nav.toc .icon { width: 1.3em; flex: none; }
header.top { margin-bottom: 18px; }
header.top h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -.01em; }
header.top .sub { color: var(--text-2); margin: 0; }
header.top .meta { color: var(--text-3); font-size: 13px; margin-top: 6px; }
.theme-toggle { float: right; border: 1px solid var(--border); background: var(--surface);
  color: var(--text-2); border-radius: 8px; padding: 6px 10px; font: inherit; font-size: 13px;
  cursor: pointer; }
section.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 18px 22px; margin: 0 0 18px; scroll-margin-top: 16px; }
section.card > h2 { font-size: 18px; margin: 0 0 10px; display: flex; gap: 10px;
  align-items: center; flex-wrap: wrap; }
.chip { display: inline-flex; gap: 4px; align-items: center; font-size: 12px; font-weight: 600;
  padding: 2px 8px; border-radius: 999px; white-space: nowrap; }
.chip.ok { color: var(--ok); background: var(--ok-bg); }
.chip.caution { color: var(--caution); background: var(--caution-bg); }
.chip.problem { color: var(--problem); background: var(--problem-bg); }
.chip.na { color: var(--na); background: var(--na-bg); }
p { margin: 6px 0; }
p.item::before { content: "•"; color: var(--text-3); margin-right: .5em; }
p.assumptions { color: var(--text-3); font-size: 13.5px; }
p.status-line { padding-left: 1.6em; text-indent: -1.6em; }
p.status-line .mark { display: inline-block; width: 1.6em; text-indent: 0; }
.key { color: var(--text-3); font-size: 13px; margin: 0 0 8px; }
.table-wrap { overflow-x: auto; margin: 8px 0 12px; }
.cut::before { content: "Wider than the page: scroll sideways to see all of it →";
  display: block; position: sticky; left: 0; width: max-content; max-width: 100%;
  color: var(--link); font-size: 13px; padding: 2px 0 6px; }
table { border-collapse: collapse; font-size: 13.5px; min-width: 50%; }
th, td { text-align: left; padding: 5px 12px 5px 0; border-bottom: 1px solid var(--grid);
  vertical-align: top; white-space: nowrap; }
th { color: var(--text-2); font-weight: 600; cursor: pointer; user-select: none; }
th[aria-sort="ascending"]::after { content: " ▲"; font-size: 10px; }
th[aria-sort="descending"]::after { content: " ▼"; font-size: 10px; }
td.num { font-variant-numeric: tabular-nums; text-align: right; }
td:not(.num) { white-space: normal; overflow-wrap: anywhere; min-width: 8ch; }
td.words { overflow-wrap: normal; min-width: 14ch; }
.feature-head h4 { overflow-wrap: anywhere; }
pre { background: var(--surface-2); padding: 10px 12px; border-radius: 8px; overflow-x: auto;
  font-size: 12.5px; }
details { margin-top: 12px; border-top: 1px solid var(--grid); padding-top: 10px; }
details > summary { cursor: pointer; color: var(--link); font-weight: 600; font-size: 14px; }
.figures { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
  gap: 14px; margin-top: 10px; }
figure { margin: 0; background: #ffffff; border: 1px solid var(--border); border-radius: 10px;
  padding: 8px; }
figure img { width: 100%; height: auto; display: block; }
figcaption { font-size: 12.5px; color: #52514e; padding: 6px 4px 2px; }
figcaption a { color: #1c5cab; }
.viz { margin-top: 12px; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 8px 0; }
.seg { display: inline-flex; flex-wrap: wrap; max-width: 100%; box-sizing: border-box;
  border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.seg button { border: 0; background: var(--surface); color: var(--text-2); padding: 6px 12px;
  font: inherit; font-size: 13px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--surface-2); color: var(--text);
  font-weight: 600; }
select.colour-by { max-width: 22em; }
.find { font: inherit; font-size: 13px; padding: 4px 8px; border: 1px solid var(--border);
  border-radius: 8px; background: var(--surface); color: var(--text); width: 14em; }
div.highlight { margin: 6px 0; }
.highlight-values { max-height: 9em; overflow: auto; margin: 6px 0; padding: 6px 10px;
  border: 1px solid var(--border); border-radius: 8px; }
.highlight-values label { display: inline-block; margin-right: 14px; font-size: 14px; }
.swatch { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.note { color: var(--text-3); font-size: 13px; }
a.term { color: inherit; text-decoration: underline dotted var(--text-3);
  text-underline-offset: 3px; position: relative; }
a.term .tip { display: none; position: absolute; left: 0; top: 1.5em; z-index: 10;
  width: max-content; max-width: min(340px, 80vw); white-space: normal;
  background: var(--surface); color: var(--text);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px;
  font-weight: 400; line-height: 1.45; box-shadow: 0 4px 14px rgba(0,0,0,.18); text-align: left; }
a.term:hover .tip, a.term:focus .tip { display: block; }
p.answer { background: var(--surface-2); border-radius: 8px; padding: 8px 12px;
  margin: 8px 0 12px; }
.reading { border-left: 3px solid var(--link); padding: 2px 0 2px 12px; margin: 10px 0 14px; }
ul.checked { margin: 6px 0 4px; padding-left: 1.2em; }
ul.checked li { margin: 3px 0; }
.heatmap-scroll { overflow-x: auto; margin: 8px 0 12px; }
svg.heatmap { display: block; max-width: none; }
svg.heatmap text { font: 12px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
svg.heatmap .hm-col, svg.heatmap .hm-row { fill: var(--text); }
svg.heatmap .hm-axis { fill: var(--text-2); font-weight: 600; font-size: 13px; }
svg.heatmap .hm-cell { font-size: 11px; font-variant-numeric: tabular-nums; }
.hm-key { display: inline-block; width: 12px; height: 12px; border-radius: 3px;
  vertical-align: -1px; }
figure img, svg.heatmap { cursor: zoom-in; }
.lightbox { position: fixed; inset: 0; z-index: 60; background: rgba(0,0,0,.8);
  display: none; align-items: center; justify-content: center; padding: 3vh 3vw;
  cursor: zoom-out; }
.lightbox.open { display: flex; }
.lightbox .frame { background: #ffffff; border-radius: 10px; padding: 10px; max-width: 94vw;
  max-height: 94vh; overflow: auto; }
.lightbox .frame.vector { background: var(--surface); }
.lightbox img { display: block; max-width: calc(94vw - 20px); max-height: calc(94vh - 60px);
  width: auto; height: auto; }
.lightbox svg.heatmap { max-width: none; height: auto; cursor: zoom-out; }
.lightbox .cap { color: #52514e; font-size: 13px; margin: 6px 2px 0; }
.lightbox .frame.vector .cap { color: var(--text-3); }
.lightbox .close { position: fixed; top: 12px; right: 18px; font-size: 28px; line-height: 1;
  border: 0; background: none; color: #ffffff; cursor: pointer; }
.viz[data-viz] { container-type: inline-size; }
.sims { display: flex; flex-wrap: wrap; gap: 10px 14px; margin: 10px 0; }
.sim h4 { margin: 0; font-size: 14.5px; }
.sim .note { margin: 1px 0 4px; }
.hm-viz .controls button.full { margin-left: auto; }
.hm-plot { overflow-x: auto; }
[hidden] { display: none !important; }
.viz-body { display: flex; gap: 20px; align-items: flex-start; }
.map-side { flex: 1 1 0; min-width: 0; max-width: 820px; }
.viz-body .pl-embed { width: 100%; }
.map-side .hide-tip { margin: 2px 0 0 70px; }
.viz.full .map-side { max-width: none; }
.viz-body .selection { box-sizing: border-box; flex: 0 0 420px; font-size: 13px; }
@container (max-width: 979px) { .viz-body .selection { flex-basis: 340px; padding: 10px; } }
@container (max-width: 799px) {
  .viz-body { display: block; }
  .map-side { max-width: none; }
  .viz-body .selection { max-width: 520px; margin-top: 12px; }
}
.viz.full { position: fixed; inset: 0; z-index: 50; margin: 0; padding: 16px 24px;
  background: var(--bg); overflow: auto; }
body.locked { overflow: hidden; }
.glossary-tab { position: fixed; right: 0; top: 42%; z-index: 30; writing-mode: vertical-rl;
  transform: rotate(180deg); border: 1px solid var(--border); border-right: 0;
  border-radius: 0 8px 8px 0; background: var(--surface); color: var(--link); padding: 12px 7px;
  font: inherit; font-size: 13px; font-weight: 600; cursor: pointer;
  box-shadow: 0 2px 8px rgba(0,0,0,.12); }
.drawer { position: fixed; top: 0; right: 0; bottom: 0; width: min(460px, 92vw); z-index: 45;
  background: var(--surface); border-left: 1px solid var(--border);
  box-shadow: -8px 0 28px rgba(0,0,0,.2); transform: translateX(105%);
  transition: transform .2s ease; display: flex; flex-direction: column; visibility: hidden; }
.drawer.open { transform: none; visibility: visible; }
.drawer header { padding: 14px 18px 10px; border-bottom: 1px solid var(--grid); }
.drawer header h2 { font-size: 18px; margin: 0 0 8px; }
.drawer input[type="search"] { width: 100%; padding: 7px 10px; border-radius: 8px;
  border: 1px solid var(--border); background: var(--bg); color: var(--text); font: inherit;
  font-size: 14px; }
.drawer .close { float: right; font-size: 24px; line-height: 1; border: 0; background: none;
  color: var(--text-2); cursor: pointer; }
.drawer-body { overflow: auto; padding: 0 18px 28px; font-size: 14px; }
.drawer-body h3 { font-size: 13px; text-transform: uppercase; letter-spacing: .05em;
  color: var(--text-3); margin: 18px 0 4px; }
dl.glossary dt.hit { background: var(--caution-bg); border-radius: 4px; }
.card > p, .reading p, ul.checked li, .card > details > p { max-width: 130ch; }
.feature-grid { display: grid; gap: 18px; margin-top: 10px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 820px), 1fr)); }
.feature { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 12px 16px; min-width: 0; }
.feature-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.feature-head h4 { margin: 0; font-size: 16px; }
.feature-head .tools { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.pl-plot { width: 100%; min-height: 460px; }
table.imaged th, table.imaged td { vertical-align: top; }
.pair-row { display: flex; flex-wrap: wrap; gap: 8px 22px; align-items: stretch;
  margin-top: 4px; }
.pair-row .panel { flex: 1 1 220px; display: flex; flex-direction: column;
  justify-content: space-between; min-width: 0; max-width: 100%;
  overflow-x: auto; overflow-y: hidden; }
.panel-title { margin: 6px 0 0; color: var(--text-2); font-size: 14px; }
.panel-title b { font-size: 18px; color: var(--text); margin-right: 6px; }
.panel-title .panel-key { display: block; margin-top: 2px; font-size: 13px; }
.feature [data-view][hidden] { display: none; }
.beside { margin-top: 10px; max-width: 130ch; }
.figure-legend { color: var(--text-2); font-size: 13.5px; margin-top: 8px; max-width: 130ch;
  grid-column: 1 / -1; }
.figure-legend p { margin: 4px 0; }
.feature .tools { margin: 4px 0; }
.feature.full { position: fixed; inset: 0; z-index: 50; margin: 0; padding: 16px 28px;
  background: var(--bg); overflow: auto; border-radius: 0; border: 0; }
.pl-embed { flex: 3 1 620px; min-width: 0; min-height: 600px; }
dl.glossary dt:target { background: var(--caution-bg); border-radius: 4px; }
button.dl { border: 1px solid var(--border); background: var(--surface); color: var(--link);
  border-radius: 6px; padding: 1px 8px; font: inherit; font-size: 12px; cursor: pointer; }
figcaption button.dl { background: #ffffff; color: #1c5cab; border-color: #dddcd7; }
button.dl:hover { background: var(--surface-2); }
dl.glossary { margin: 6px 0 14px; }
.tabs { display: flex; flex-wrap: wrap; gap: 4px; margin: 14px 0 0; border-bottom: 1px solid
  var(--border); }
.tabs [role="tab"] { border: 1px solid var(--border); border-bottom: 0;
  background: var(--surface); color: var(--text-2); padding: 6px 12px;
  border-radius: 8px 8px 0 0; cursor: pointer; font: inherit; }
.tabs [role="tab"][aria-selected="true"] { background: var(--surface-2); color: var(--text);
  font-weight: 600; }
.tabs [role="tab"] .mark { margin-left: 6px; }
.tabs .tab-group { flex-basis: 100%; font-weight: 600; margin-top: 6px; }
.tab-panel { border: 1px solid var(--border); border-top: 0; border-radius: 0 0 8px 8px;
  padding: 10px 14px; }
.picker .pick { display: flex; flex-direction: column; gap: 6px; max-width: 520px;
  margin: 14px 0 0; }
.picker input[type="search"], .picker select { padding: 6px 10px; border-radius: 8px;
  border: 1px solid var(--border); background: var(--bg); color: var(--text); font: inherit;
  font-size: 14px; }
.picker .panel-name { margin: 2px 0 6px; font-size: 16px; }
.choose { margin: 4px 0 14px; }
.choose label { display: block; font-weight: 600; margin-bottom: 6px; }
.choose select { padding: 6px 10px; border-radius: 8px; max-width: 100%;
  border: 1px solid var(--border); background: var(--surface); color: var(--text); font: inherit; }
.choose .choice-panel { margin-top: 10px; }
.picker .tab-panel { border-top: 1px solid var(--border); border-radius: 8px; margin-top: 10px; }
.long-table.first-20:not(.open) tbody tr:nth-child(n+21),
.long-table.first-10:not(.open) tbody tr:nth-child(n+11) { display: none; }
.long-table button.show-all { border: 1px solid var(--border); background: var(--surface);
  color: var(--link); border-radius: 6px; padding: 3px 10px; font: inherit; font-size: 13px;
  cursor: pointer; margin: 6px 0; }
.colour-by-label, .values-label { font-size: 14px; color: var(--text-2); }
.colour-by-label select, .values-label select { margin-left: 4px; padding: 3px 8px;
  border-radius: 6px; font: inherit;
  border: 1px solid var(--border); background: var(--bg); color: var(--text); }
.next { border-left: 3px solid var(--ok); background: var(--surface-2); padding: 8px 14px;
  border-radius: 0 8px 8px 0; margin: 14px 0 4px; }
table.fields td, .tab-panel td:last-child, .compact td:last-child { white-space: normal; }
dl.tests-explained { margin: 4px 0 12px; max-width: 130ch; }
dl.tests-explained dt { font-weight: 600; margin-top: 8px; }
dl.tests-explained dd { margin: 2px 0 0 0; color: var(--text-2); }
.next h3 { margin: 2px 0 6px; font-size: 15px; }
.next pre { background: var(--surface); margin: 6px 0; }
.legend-box { border-left: 3px solid var(--link); background: var(--surface-2); padding: 10px 14px;
  border-radius: 6px; margin: 12px 0; }
dl.glossary dt { font-weight: 600; margin-top: 10px; }
dl.glossary dd { margin: 2px 0 0; }
dl.glossary .where, dl.glossary .refs { display: block; color: var(--text-3); font-size: 13px; }
section.card h3 { font-size: 15px; margin: 18px 0 6px; }
footer { color: var(--text-3); font-size: 13px; margin-top: 24px; }
.vignette { box-sizing: border-box; max-width: 100%; margin: 10px 0 14px; padding: 10px 14px;
  background: color-mix(in srgb, var(--link) 7%, var(--surface)); border: 1px solid
  var(--border); border-left: 4px solid var(--link); border-radius: 8px; color: var(--text);
  font-size: 13.5px; line-height: 1.45; overflow-wrap: anywhere; }
.vignette .vt { margin: 0 0 6px; font-weight: 700; font-size: 13.5px; letter-spacing: .02em;
  color: var(--link); }
.vignette .vl { display: flex; gap: 10px; align-items: baseline; margin: 3px 0; }
.vignette .vs { flex: 0 0 62px; display: flex; flex-wrap: wrap; gap: 3px;
  justify-content: center; align-items: center; align-self: flex-start;
  min-height: 1.45em; font-weight: 700; }
.vignette .vh { margin: 9px 0 3px; }
.vignette .vh:first-of-type { margin-top: 0; }
.vignette p.note, .vignette p.caption { margin: 3px 0; color: var(--text); font-size: 13.5px; }
.vignette p.paper { margin: 6px 0; user-select: all; }
.tools > span { margin-right: 14px; white-space: nowrap; }
.vignette p.note:empty { display: none; }
.vignette details { margin: 8px 0 0; }
.answer { white-space: pre-line; font-size: 16px; }
.card .table-wrap th { white-space: normal; vertical-align: bottom; min-width: 4.5em; }
.card .table-wrap td:nth-child(-n+2) { white-space: nowrap; overflow-wrap: normal; }
.card .table-wrap .findings td { white-space: normal; overflow-wrap: anywhere; min-width: 16ch; }
.vignette .vs svg { flex: none; }
.reps { display: flex; flex-wrap: wrap; gap: 12px 26px; margin: 8px 0; }
.rep { margin: 0; background: none; border: 0; padding: 0; flex: 1 1 250px; max-width: 320px; }
.card .table-wrap table.even { width: 100%; }
.card .table-wrap .even th:nth-child(n+2) { width: 27%; }
.card .table-wrap .even td:nth-child(2), .card .table-wrap .fields td:nth-child(2) {
  white-space: normal; }
.su { color: #d6453d; }
.sd { color: #3b7dd8; }
.s0 { color: var(--text-2); }
.add { font-weight: 600; color: var(--text); }
.card .table-wrap .answers td { white-space: normal; padding-left: 10px;
  min-width: 7.5em; overflow-wrap: normal; word-break: normal; }
.answers td.yes { background: rgba(46,125,50,.16); }
.rep figcaption { color: var(--text); }
.rep svg { width: 100%; height: auto; display: block; }
.rep text { fill: var(--text-2); font-size: 11.5px; }
.rep text.n { fill: var(--text); }
.panel-title .pq { color: var(--text); font-weight: 600; font-size: 15px; }
.panel-title .ptest { display: block; margin-top: 2px; font-size: 13px; }
.vs > strong, .vs { white-space: nowrap; }
.vignette .vh + .vh { margin-top: 5px; }
.names { white-space: nowrap; }
.names svg { vertical-align: -2px; }
.viz[data-viz] .controls { gap: 8px 12px; font-size: 13px; color: var(--text); }
.viz[data-viz] .ctl, .viz[data-viz] .colour-by-label { display: inline-flex; align-items:
  center; gap: 6px; font-size: 13px; color: var(--text); }
.viz[data-viz] .seg button, .viz[data-viz] .controls select, .viz[data-viz] button.dl {
  box-sizing: border-box; height: 32px; margin: 0; padding: 0 12px; font: inherit; font-size:
  13px; border-radius: 8px; }
.viz[data-viz] .seg button { border-radius: 0; height: 30px; }
.viz[data-viz] .controls select { width: 230px; padding: 0 8px; background: var(--surface); }
.viz[data-viz] .controls select.highlight-by { width: 145px; }
.viz[data-viz] button.dl.full { margin-left: auto; }
.viz[data-viz] .highlight:not([hidden]) { display: contents; }
.viz[data-viz] .highlight-clear[hidden] { display: none; }
.viz[data-viz] .highlight-values, .viz[data-viz] .highlight-count { order: 1; flex: 1 0 100%;
  box-sizing: border-box; margin: 0; }
.viz[data-viz] .highlight-count:empty { display: none; }
.viz[data-viz] .highlight-values label { font-size: 13px; }
.selection { min-width: 0; padding: 10px 14px; border: 1px solid var(--border); border-radius:
  8px; background: var(--surface); }
.selection p { margin: 6px 0; }
.selection .pt { margin-top: 0; font-weight: 700; }
.selection .note { font-size: 13px; }
.selection table { width: 100%; min-width: 0; table-layout: fixed; font-size: 13px;
  border-collapse: collapse; }
.selection th, .selection td { padding: 5px 0 5px 6px; text-align: right; vertical-align: top;
  white-space: normal; font-variant-numeric: tabular-nums; }
.selection th { vertical-align: bottom; font-size: 11.5px; line-height: 1.25; }
.selection th:first-child, .selection td:first-child { padding-left: 0; text-align: left;
  overflow-wrap: anywhere; }
.selection th:nth-child(1) { width: 38%; }
.selection td:nth-child(2) { min-width: 0; }
.selection .swatch { margin-right: 6px; }
.alikes { width: 100%; }
.alikes .swatch { margin-right: 6px; }
.alikes td:nth-child(2) { width: 55%; min-width: 180px; }
.alikes.methods td:nth-child(n+2) { width: auto; min-width: 110px; font-size: 12px; }
.alike { position: relative; display: block; height: 16px; background: var(--surface-2);
  border-radius: 3px; }
.alike .bar { position: absolute; left: 0; top: 0; height: 16px; max-width: none; min-width: 0;
  border-radius: 3px; opacity: .75; }
.alike i { position: absolute; top: 5px; width: 6px; height: 6px; margin-left: -3px;
  border-radius: 50%; background: var(--text); }
.alike .mark { position: absolute; top: -3px; width: 3px; height: 22px; margin-left: -1px;
  background: var(--text); }
.rank, .rank-key { --mean: #1c5cab; --each: #84b9f3; }
.ranks { display: flex; flex-wrap: wrap; gap: 14px 48px; margin: 14px 0 8px; }
.ranks > div { flex: 1 1 420px; max-width: 760px; }
.ranks h5 { margin: 0 0 6px; font-size: 14.5px; }
.rank { display: grid; grid-template-columns: max-content minmax(160px, 1fr) max-content;
  column-gap: 20px; align-items: center; }
.rank-name { font-size: 14px; }
.rank-score { font-weight: 600; font-size: 15px; font-variant-numeric: tabular-nums; }
.rank-track { position: relative; height: 34px; }
.rank-track b { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--grid); }
.rank-track > span { position: absolute; top: 16px; height: 2px; background: var(--each); }
.rank-track i { position: absolute; top: 5px; width: 24px; height: 24px; margin-left: -12px; }
.rank-track i::before { content: ""; position: absolute; inset: 7.5px; border-radius: 50%;
  background: var(--each); box-shadow: 0 0 0 2px var(--surface); }
.rank-track i.mean::before { inset: 5px; background: var(--mean); }
.rank-track i:hover { z-index: 2; }
.rank-track i:hover::before { box-shadow: 0 0 0 2px var(--text); }
.rank-track i:hover::after { content: attr(data-said); position: absolute; bottom: 26px; left: 50%;
  transform: translateX(-50%); white-space: nowrap; padding: 3px 8px; border-radius: 5px;
  font: 12.5px system-ui, sans-serif; color: var(--bg); background: var(--text); }
.rank-key { display: inline-block; width: 13px; height: 13px; border-radius: 50%;
  background: var(--mean); }
.rank-key.each { width: 9px; height: 9px; background: var(--each); }
.rank-axis { position: relative; height: 20px; font-size: 12px; color: var(--text-3);
  font-variant-numeric: tabular-nums; }
.rank-axis span { position: absolute; top: 2px; transform: translateX(-50%); }
.rank-title { font-size: 12.5px; color: var(--text-2); text-align: center; }
:root[data-theme="dark"] :is(.rank, .rank-key) { --mean: #86b6ef; --each: #2f6db5; }
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) :is(.rank, .rank-key) {
    --mean: #86b6ef; --each: #2f6db5; }
}
.selection .track { position: relative; display: block; width: 100%; max-width: 110px; height:
  8px; margin: 3px 0 0 auto; background: var(--surface-2); border-radius: 2px; }
.selection .named th:first-child { width: 62%; }
.selection .named .bar { background: var(--accent, #0072b2); }
.map-along { white-space: pre-line; }
.map-along:empty { display: none; }
.uses { display: inline-block; margin: 0 0 6px; padding: 1px 8px; border: 1px solid var(--border);
  border-radius: 10px; color: var(--text-2); font-size: 13px; }
.selection .track .bar { position: absolute; left: 0; top: 0; height: 8px; max-width: none;
  min-width: 0; border-radius: 2px; }
.card .table-wrap table.care td { white-space: normal; vertical-align: top; }
.care td:first-child { width: 42%; }
.care .note { display: block; }
pre.code { overflow-x: auto; padding: 10px 12px; border: 1px solid var(--border); border-radius:
  8px; background: color-mix(in srgb, var(--text) 4%, var(--surface)); font-size: 12.5px;
  line-height: 1.5; }
.short { margin: 0; padding-left: 16px; }
.part { border-top: 1px solid var(--border); margin-top: 18px; }
.general { color: var(--text-2); font-size: 14px; margin: 8px 0; max-width: 90ch; }
.each td:first-child { white-space: normal; }
.card .table-wrap .fields td:first-child { white-space: normal; overflow-wrap: anywhere;
  width: 45%; }
.answers th:first-child, .answers td:first-child { position: sticky; left: 0;
  background: var(--surface); }
.card .table-wrap .each td { white-space: normal; vertical-align: top; }
.assumes { color: var(--text-2); font-size: 14px; margin: 8px 0; }
@media (max-width: 900px) {
  .layout { grid-template-columns: minmax(0, 1fr); padding: 16px; gap: 12px; }
  nav.toc { position: static; max-height: none; }
  section.card { padding: 14px 16px; }
}
@media print {
  nav.toc, .theme-toggle, .controls, button.dl, #files, .glossary-tab, .drawer header input,
  .drawer .close, .lightbox { display: none; }
  .drawer { position: static; transform: none; visibility: visible; box-shadow: none;
    border: 0; width: auto; display: block; }
  .layout { display: block; }
  details { display: block; }
  details::details-content { content-visibility: visible; display: block; }
  section.card { break-inside: avoid-page; }
}
"""
