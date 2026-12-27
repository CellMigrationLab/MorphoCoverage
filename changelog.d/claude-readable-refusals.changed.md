- A refusal on the command line is first printed as text: what is wrong, then how to fix it. The JSON object is
  unchanged and stays the last line on stderr, for scripts (Spec ADR 0007). Needs the preprocessing with `refusal_text`.
- `run` ends by naming the file to open first, on stderr: `report.html`.
- A `check` that finds errors in a table shows the data check once as text and once in the JSON on stderr; without
  a terminal it no longer writes the same check on stdout too.
- The data check gives the web address of the page that describes the format.
