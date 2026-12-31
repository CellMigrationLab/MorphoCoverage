"""What the report says, section by section (private; owner, 28 December 2026).

Each module holds one section: its ``TITLE``, its ``GENERAL`` text (what is shown and how to read
it, the same for every data set), what it ``ASSUMES`` and its ``ANSWERS``, the closed list of what
it can say. Its functions are the rules: they pick an answer, the first rule that is true, and
never write a sentence of their own. The rules on the numbers are in ``sampling_unit.result_rules``.

``words.Words`` names what was measured (cells, nuclei, lanes) from what was registered: no text
here names it. ``compared`` is the one rule on whether a condition can be compared with its
control. The page (``html_report``) and the text files say these answers and no other.
"""
