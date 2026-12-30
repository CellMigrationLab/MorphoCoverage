"""The sets of features of the report (named features, each image model, all of them together)
ordered by how well each separates the conditions: the second tab of "Do the conditions look
different overall?" (private; ``_html_maps``; owner, 30 December 2026). The numbers are
``_method_scores``'s; the first tab, the bars side by side, is ``_html_map_text``'s.
"""

from __future__ import annotations

import html
from pathlib import Path

from .._wording import count
from ..plots_overview import Rank, ranking_figure, score_ticks
from ._html_choice import choice
from ._html_data import write_csv
from ._html_map_text import Neighbours
from ._html_render import legend_box, legend_line
from ._html_static import legend_text, printed
from ._method_scores import MethodScores
from .answers import overall
from .answers.words import Words

TEXT = overall.TEXT.methods


def with_ranking(
    alike: Neighbours,
    scored: MethodScores | None,
    drawn: tuple[Words, dict[str, str]],
    folder: Path,
) -> Neighbours:
    """``alike`` with its figure in a tab beside the ranking of the sets of features; as it is
    without two sets scored. ``drawn``: the words and each condition's colour; the files in
    ``folder``."""
    if not alike.markup or scored is None:
        return alike
    ranking = _ranking(scored, drawn, folder)
    tabs = list(zip(TEXT["tabs"], (alike.markup, ranking), strict=True))
    return alike._replace(markup=choice(tabs, label=TEXT["tabs_label"]))


def _ranks(scored: MethodScores) -> list[Rank]:
    """Each set of features with its comparisons, the highest score first."""
    pairs = scored.pairs.assign(shown=scored.names)
    held = {name: own.set_index("shown")["score"] for name, own in pairs.groupby("method")}
    return [Rank(name, score, held[name].to_dict()) for name, score in scored.scores.items()]


def _ranking(scored: MethodScores, drawn: tuple[Words, dict[str, str]], folder: Path) -> str:
    """The figure, a bar for the mean and a dot for each comparison, with its legend and files."""
    words, _ = drawn
    ranks = _ranks(scored)
    legend = legend_line('<span class="rank-key"></span>', TEXT["mean"])
    legend += legend_line('<span class="rank-key each"></span>', TEXT["each"])
    few, most = int(scored.pairs["repeats"].min()), int(scored.pairs["repeats"].max())
    controls = set(scored.pairs["reference"])
    against = TEXT["against"].format(control=controls.pop()) if len(controls) == 1 else ""
    repeats = f"{few} to " * (few < most) + count(most, "biological repeat")
    paper = words(
        TEXT["paper"],
        against=against,
        n=count(len(ranks[0].each), "comparison"),
        k=scored.k,
        repeats=repeats,
    )
    paper += TEXT["left out"].format(n=scored.left_out) if scored.left_out else ""
    data = Path(write_csv(scored.pairs, folder, "method_scores.csv")).name
    files = printed({"method_ranking": (ranking_figure(ranks), "")}, folder, [(data, "Data (CSV)")])
    return (
        f'<p class="note">{html.escape(TEXT["ranking"].format(against=against))}</p>'
        f"{_graph(ranks)}{_numbers(ranks)}"
        f"{legend_box(('', legend), more=legend_text(html.escape(paper)))}{files}"
        f'<p class="note">{html.escape(TEXT["read"])}</p>'
    )


def _graph(ranks: list[Rank]) -> str:
    """The graph: a row for each set of features, from chance (0) to perfect (1)."""
    ticks = score_ticks(ranks)

    def at(score: float) -> str:
        return f"{100 * (score - ticks[0]) / (ticks[-1] - ticks[0]):.2f}%"

    def dot(score: float, said: str, kind: str = "") -> str:
        return f'<i{kind} style="left:{at(score)}" data-said="{html.escape(said)}"></i>'

    lines = "".join(f'<b style="left:{at(tick)}"></b>' for tick in ticks)
    rows = ""
    for rank in ranks:
        first, last = min(rank.each.values()), max(rank.each.values())
        each = "".join(dot(score, f"{score:.2f} {name}") for name, score in rank.each.items())
        mean = dot(rank.score, f"{rank.score:.2f} {TEXT['said']}", ' class="mean"')
        rows += (
            f'<div class="rank-name">{html.escape(rank.name)}</div><div class="rank-track">{lines}'
            f'<span style="left:{at(first)};right:calc(100% - {at(last)})"></span>{each}{mean}'
            f'</div><div class="rank-score">{rank.score:.2f}</div>'
        )
    axis = "".join(f'<span style="left:{at(tick)}">{tick:g}</span>' for tick in ticks)
    return (
        f'<div class="rank">{rows}<div></div><div class="rank-axis">{axis}</div><div></div>'
        f'<div></div><div class="rank-title">{html.escape(TEXT["axis"])}</div><div></div></div>'
    )


def _numbers(ranks: list[Rank]) -> str:
    """The score of each comparison for each set of features, folded."""
    names = list(ranks[0].each)
    head = "".join(f"<th>{html.escape(name)}</th>" for name in (TEXT["head"], *names))
    rows = "".join(
        f"<tr><td>{html.escape(rank.name)}</td>"
        + "".join(
            f"<td>{rank.each[name]:.2f}</td>" if name in rank.each else "<td>–</td>"
            for name in names
        )
        + "</tr>"
        for rank in ranks
    )
    return (
        f"<details><summary>{html.escape(TEXT['numbers'])}</summary>"
        f'<div class="scroll"><table><tr>{head}</tr>{rows}</table></div></details>'
    )


__all__ = ["with_ranking"]
