"""The switch between the feature tables, the same in every section of the page that can be read
from each of them (private; ``html_report``): all of them together first, then each one alone.

``choice`` makes the buttons and a panel for each; ``CHOICE_SCRIPT`` shows the panel chosen and
tells the block with a ``choose`` event, for a figure that a script draws.
"""

from __future__ import annotations

import html
from collections.abc import Sequence

from ..sampling_unit._text_bank import section

CHOICE_SCRIPT = r"""
(function () {
  document.querySelectorAll('.choice').forEach(function (block) {
    var buttons = block.querySelectorAll(':scope > .controls button');
    var panels = block.querySelectorAll(':scope > .choice-panel');
    buttons.forEach(function (button, chosen) {
      button.addEventListener('click', function () {
        buttons.forEach(function (other, i) {
          other.setAttribute('aria-pressed', i === chosen ? 'true' : 'false');
          panels[i].hidden = i !== chosen;
        });
        block.dispatchEvent(new CustomEvent('choose', { detail: chosen }));
      });
    });
  });
})();
"""


def choice(panels: Sequence[tuple[str, str]], name: str = "", label: str = "") -> str:
    """The switch between ``panels`` (what the button says, then its markup), the first one shown;
    ``name``: a class for the script that listens; ``label``: what is chosen, for a screen reader
    (by default the features). One panel alone stands without a switch."""
    if len(panels) < 2:
        return "".join(markup for _, markup in panels)
    buttons = "".join(
        f'<button type="button" aria-pressed="{str(i == 0).lower()}">{html.escape(label)}</button>'
        for i, (label, _) in enumerate(panels)
    )
    held = "".join(
        f'<div class="choice-panel"{" hidden" if i else ""}>{markup}</div>'
        for i, (_, markup) in enumerate(panels)
    )
    label = html.escape(label or section("sources").choice["label"])
    return (
        f'<div class="choice {name}"><div class="controls"><span class="seg" role="group" '
        f'aria-label="{label}">{buttons}</span></div>{held}</div>'
    )


__all__ = ["CHOICE_SCRIPT", "choice"]
