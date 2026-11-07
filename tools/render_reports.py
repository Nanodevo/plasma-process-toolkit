"""Render the case-study notebooks into the report pages of the portfolio site.

    python tools/render_reports.py <output_dir> [name ...]

Each notebook (jupytext percent format, notebooks/<name>.py) is executed with
this repository on the path, exported without the Jupyter page chrome, and
wrapped in the site's study-page shell: site menu, link preview, analytics,
code hidden behind "Show the code", and a glossary of the terms the page uses.
"""
from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

import jupytext
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://nanodevo.github.io"
GOAT = ('<script data-goatcounter="https://nanodevo.goatcounter.com/count" '
        'async src="https://gc.zgo.at/count.js"></script>')

PAGES = {
    "eight_d_report": "An 8D report on a simulated PECVD incident: a deposition-rate drop after "
                      "maintenance, from the alarm through containment and root cause to a verified fix.",
    "root_cause_bad_pm": "Root-cause walkthrough on a simulated PECVD tool: which fault leaves the "
                         "fingerprint seen after a maintenance, tested by injecting each candidate.",
    "dmaic_capability_study": "A DMAIC study on a simulated PECVD recipe: a designed experiment finds the "
                              "process window, and film uniformity goes from not capable to capable.",
    "tool_matching_qual": "Releasing a second chamber on simulated tools: qualification, an equivalence "
                          "test against the reference chamber, a fix and a re-test.",
    "pfmea_pecvd": "A process FMEA for a simulated PECVD step, with the detection scores measured by "
                   "injecting each failure and counting the runs until the charts alarm.",
}

GLOSSARY = [
    ("SPC", r"\bSPC\b", "Statistical process control: watching a process on charts with limits taken from its own stable history."),
    ("Control chart", r"control chart|I-MR|individuals chart", "A run-by-run plot of a process value with a centre line and control limits three standard deviations away."),
    ("Control limits", r"control limit", "Where the process itself stops being normal (three standard deviations from the centre). Not the same as the specification."),
    ("Specification limit", r"\bUSL\b|\bLSL\b|spec limit|specification", "What the customer or the next step needs (USL upper, LSL lower). A process can be in control and still outside spec."),
    ("Run rules", r"Western Electric|run rule", "Patterns that signal a change before any point crosses a limit, for example four of five points beyond one standard deviation on the same side."),
    ("EWMA", r"\bEWMA\b", "Exponentially weighted moving average: a smoothed chart that remembers past runs, so small steady shifts add up and alarm."),
    ("Sigma", r"\bsigma\b", "Standard deviation, the usual size of run-to-run scatter."),
    ("Cpk", r"\bCpk\b|\bCp\b", "Process capability: distance from the process mean to the nearest spec limit, in units of three standard deviations. 1.33 is the common minimum; below 1, out-of-spec parts are routine."),
    ("PM", r"\bPM\b|preventive maintenance", "Preventive maintenance: the chamber is opened, cleaned and serviced on a schedule."),
    ("Seasoning", r"season", "Coating a freshly cleaned chamber with dummy depositions so the walls behave like they did before; skipped seasoning changes the plasma."),
    ("MFC", r"\bMFC\b", "Mass-flow controller: the valve and sensor that meters each process gas."),
    ("RF match", r"RF match", "The network that couples the RF generator to the plasma; a mistuned match delivers less power."),
    ("8D", r"\b8D\b", "Eight disciplines: a problem-solving report used in automotive and semiconductor supply chains, from team and containment to root cause, fix and prevention."),
    ("Containment", r"containment", "Immediate protection of the product (hold the tool, quarantine wafers) before the cause is known."),
    ("DMAIC", r"DMAIC", "Define, Measure, Analyze, Improve, Control: the Six Sigma structure for improving a stable process."),
    ("CTQ", r"\bCTQ", "Critical to quality: a property the product must meet."),
    ("DOE", r"\bDOE\b|designed experiment|central composite", "Design of experiments: a planned set of runs that varies several settings at once, so their effects and interactions can be fitted."),
    ("Response surface", r"response surface", "A fitted equation that predicts a result (rate, uniformity) from the settings, used to map the process window."),
    ("Process window", r"process window", "The range of settings where every requirement is met at once."),
    ("TOST", r"\bTOST\b|equivalence test", "Two one-sided tests: proves that a difference is smaller than an agreed margin, instead of only failing to find one."),
    ("Qualification", r"qualif", "Showing with data that a tool runs the recipe stably and to spec before production is released on it."),
    ("FMEA", r"FMEA", "Failure mode and effects analysis: a table of what can go wrong, scored for severity, occurrence and detection."),
    ("RPN", r"\bRPN\b", "Risk priority number: severity x occurrence x detection, each 1 to 10. Highest first."),
    ("Detection score", r"Detection|\bD rating", "How late a failure is noticed: 1 is caught at once, 10 is never caught."),
]

CSS = """
@font-face { font-family: "LiningDigits"; src: local("Charter"), local("Times New Roman"); unicode-range: U+0030-0039; }
:root { --ink: #1c1c1c; --muted: #555; --rule: #d8d8d8; --accent: #1b3a5b; --bg: #fff; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 17px/1.6 "LiningDigits", Georgia, "Times New Roman", serif; }
main { max-width: 980px; margin: 0 auto; padding: 40px 18px 80px; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 6px; }
h2 { font-size: 21px; margin: 36px 0 10px; border-bottom: 1px solid var(--rule); padding-bottom: 4px; }
h3 { font-size: 18px; margin: 24px 0 6px; }
p { margin: 10px 0; } a { color: var(--accent); } a.anchor-link { display: none; }
.byline { color: var(--muted); font-size: 15px; margin-bottom: 22px; }
.summary { background: #f7f8fa; border-left: 3px solid var(--accent); padding: 12px 18px; font-size: 16px; margin: 14px 0 22px; }
.summary p { margin: 6px 0; } .summary ul { margin: 6px 0; padding-left: 20px; }
.howto { font-size: 15.5px; color: #333; border-left: 3px solid #e3d3a4; background: #fffaf0; padding: 6px 12px; margin: 8px 0 14px; }
div.output_html { overflow-x: auto; }
div.text_cell_render table { display: block; overflow-x: auto; max-width: 100%; }
table { border-collapse: collapse; font-size: 15px; margin: 10px 0 16px; }
th, td { border: 1px solid var(--rule); padding: 5px 9px; text-align: left; vertical-align: top; }
th { background: #f4f4f4; font-weight: 600; }
td { font-variant-numeric: tabular-nums; }
.output_text pre, .output_area pre { background: #f6f7f9; border: 1px solid #e6e8ec; border-radius: 6px; padding: 9px 12px; font-size: 13.5px; line-height: 1.45; overflow-x: auto; white-space: pre-wrap; }
.output_subarea img, .output_area img { max-width: 100%; height: auto; display: block; margin: 8px 0; }
.prompt { display: none; }
.output_png { margin: 0; }
.codebox { margin: 4px 0 2px; }
.codebtn { font: 13px/1 -apple-system, "Segoe UI", sans-serif; color: var(--accent); background: none; border: 1px solid #c9d3e0; border-radius: 6px; padding: 4px 9px; cursor: pointer; }
.codebtn:hover { background: #eef3fa; }
.highlight pre { background: #f8f8f8; border: 1px solid #e8e8e8; border-radius: 6px; padding: 10px 12px; font-size: 13px; line-height: 1.45; overflow-x: auto; }
.allcode { display: block; margin: 0 0 6px auto; }
dl.gloss dt { font-weight: 600; margin-top: 8px; } dl.gloss dd { margin: 2px 0 6px 0; color: #333; font-size: 15.5px; }
.note { font-size: 14.5px; color: var(--muted); }
"""

JS = """
<script>
(function () {
  var cells = document.querySelectorAll('.code_cell .input');
  cells.forEach(function (w) {
    w.style.display = 'none';
    var box = document.createElement('div'); box.className = 'codebox';
    var b = document.createElement('button'); b.className = 'codebtn'; b.type = 'button'; b.textContent = 'Show the code';
    b.addEventListener('click', function () {
      var open = w.style.display !== 'none';
      w.style.display = open ? 'none' : ''; b.textContent = open ? 'Show the code' : 'Hide the code';
    });
    box.appendChild(b); w.parentNode.insertBefore(box, w);
  });
  var all = document.getElementById('allcode');
  if (all) all.addEventListener('click', function () {
    var show = all.textContent.indexOf('Show') === 0;
    document.querySelectorAll('.codebtn').forEach(function (b) {
      if ((b.textContent === 'Show the code') === show) b.click();
    });
    all.textContent = show ? 'Hide all code' : 'Show all code';
  });
})();
</script>
"""


def render(name: str, out_dir: Path) -> Path:
    nb = jupytext.read(ROOT / "notebooks" / f"{name}.py")
    env_path = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{ROOT}{os.pathsep}{env_path}" if env_path else str(ROOT)
    os.environ.pop("MPLBACKEND", None)
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(ROOT / "notebooks")}})

    exp = HTMLExporter(template_name="basic")
    exp.exclude_input_prompt = True
    exp.exclude_output_prompt = True
    body, _ = exp.from_notebook_node(nb)

    title = re.sub(r"<[^>]+>", "", re.search(r"<h1[^>]*>(.*?)</h1>", body, re.S).group(1))
    title = html.unescape(title).replace("¶", "").strip()
    desc = PAGES[name]
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    used = [(t, d) for t, pat, d in GLOSSARY if re.search(pat, text, re.I if t not in ("PM", "SPC", "CTQ", "RPN") else 0)]
    gloss = ""
    if used:
        gloss = ('<h2>Words used on this page</h2><dl class="gloss">'
                 + "".join(f"<dt>{html.escape(t)}</dt><dd>{html.escape(d)}</dd>" for t, d in used)
                 + "</dl>")
    pyg = HtmlFormatter(style="default").get_style_defs(".highlight")
    url = f"{SITE}/plasmafab-reports/{name}.html"
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(desc)}">
<meta property="og:type" content="article">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(desc)}">
<meta name="twitter:card" content="summary">
<link rel="canonical" href="{url}">
<style>{CSS}
{pyg}</style>
</head>
<body>
<script src="../reports/sitebar.js"></script>
<main>
<button id="allcode" class="codebtn allcode" type="button">Show all code</button>
{body}
{gloss}
<p class="note">Rendered from <a href="https://github.com/Nanodevo/plasma-process-toolkit/blob/main/notebooks/{name}.py">notebooks/{name}.py</a> in the open-source plasmafab toolkit. All data are simulated by its tool models.</p>
</main>
{JS}
{GOAT}
</body>
</html>
"""
    page = page.replace('alt="No description has been provided for this image"', 'alt="Figure"')
    out = out_dir / f"{name}.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]).resolve()
    names = sys.argv[2:] or list(PAGES)
    for n in names:
        p = render(n, out_dir)
        print(f"wrote {p} ({p.stat().st_size // 1024} kB)")
