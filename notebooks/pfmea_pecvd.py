# %% [markdown]
# # Process FMEA for the PECVD deposition step, with measured detection
#
# <div class="byline">A worked example on simulated data from the plasmafab toolkit: a failure mode and effects
# analysis (FMEA) for one deposition step, where the detection scores come from an experiment instead of a
# guess.</div>
#
# <div class="summary">
# <p><b>In one minute.</b> Four ways the deposition step can fail are scored for severity, occurrence and
# detection; the product of the three, the risk priority number (RPN), sorts the risks.</p>
# <ul>
# <li><b>Measured detection:</b> two failures were injected into the simulated tool. A bad maintenance is
# caught 7 runs later. A small flow-controller step takes 11 runs on the plain control chart, but 8 runs on a
# smoothed (EWMA) chart.</li>
# <li><b>Top risk:</b> the flow-controller step (RPN 168), because it is quiet.</li>
# <li><b>Actions:</b> add the EWMA chart, add a qualification gate after maintenance, lock recipes under change
# control.</li>
# <li><b>Result:</b> the total RPN of the four rows falls from 544 to 317; the largest single drop is the
# recipe row, 126 to 27.</li>
# </ul>
# <p class="note">All numbers on this page come from the toolkit's simulated tool. Severity and occurrence are
# engineering judgement, as on a real team.</p>
# </div>

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from plasmafab import fmea, report, simulate, spc

report.use()
resp = "dep_rate_nm_min"

# %% [markdown]
# ## Step 1: Measure how fast the current monitoring catches each failure
#
# Two failures the simulator can inject, each watched the way production would: a plain control chart with
# run rules, and a smoothed EWMA chart. Every run made before the alarm is product at risk.

# %%
bad_pm = simulate.production_history("pecvd", n_runs=300, pm_at=150, pm_quality=0.3, seed=6)
mfc = simulate.production_history("pecvd", n_runs=300, pm_at=None,
                                  mfc_step_at=150, mfc_step_sccm=-1.5, seed=6)
det_pm = fmea.runs_to_detection(bad_pm, resp, event_at=150)
det_mfc = fmea.runs_to_detection(mfc, resp, event_at=150)

x = mfc[resp]
ch = spc.imr_chart(x)
ew = spc.ewma_chart(x, lam=0.2)
i_alarm, e_alarm = 150 + det_mfc["imr_runs"], 150 + det_mfc["ewma_runs"]

fig, (a, b) = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True, gridspec_kw=dict(hspace=0.35))
w = x.loc[110:200]
a.plot(w.index, w.values, color=report.BLUE, marker="o", ms=2.5, lw=1)
report.limits(a, ch, 200.5)
report.event(a, 150, "flow controller\n1.5 sccm low", y=0.86)
a.axvline(i_alarm, color=report.INK, ls=":", lw=1)
a.text(i_alarm + 1, 0.06, f"plain chart alarms: run {i_alarm}", transform=a.get_xaxis_transform(), fontsize=9)
a.set_ylabel("rate (nm/min)"); a.set_title("(a) Plain control chart with run rules")

z = ew["z"].loc[110:200]
b.plot(z.index, z.values, color=report.VIOLET)
ucl = pd.Series(np.asarray(ew["ucl"]), index=x.index).loc[110:200]
lcl = pd.Series(np.asarray(ew["lcl"]), index=x.index).loc[110:200]
b.plot(z.index, ucl.values, color=report.RED, lw=1)
b.plot(z.index, lcl.values, color=report.RED, lw=1)
b.text(200.5, ucl.values[-1], "upper limit", va="bottom", fontsize=8.5, color=report.MUTED)
b.text(200.5, lcl.values[-1], "lower limit", va="bottom", fontsize=8.5, color=report.MUTED)
report.event(b, 150, "", y=0.97)
b.axvline(e_alarm, color=report.INK, ls=":", lw=1)
b.text(e_alarm + 1, 0.06, f"EWMA alarms: run {e_alarm}", transform=b.get_xaxis_transform(), fontsize=9)
b.set_xlim(110, 222); b.set_xlabel("run number"); b.set_ylabel("smoothed rate (nm/min)")
b.set_title("(b) Smoothed chart (EWMA): small steady shifts add up")
plt.show()

display(pd.DataFrame({"plain chart": [det_pm["imr_runs"], det_mfc["imr_runs"]],
                      "EWMA chart": [det_pm["ewma_runs"], det_mfc["ewma_runs"]]},
                     index=["bad maintenance", "flow-controller step"]).rename_axis("runs until alarm"))

# %% [markdown]
# <div class="howto"><b>How to read it.</b> The bad maintenance is loud: rate, uniformity and defects all move,
# and both charts catch it after 7 runs. The flow-controller step is quiet: the rate drops by about one
# standard deviation, so single points stay inside the limits. The smoothed chart adds the small shift up run
# after run and alarms three runs earlier.</div>
#
# Those run counts become detection scores on the usual 1 to 10 scale (up to 2 runs: 2, 3 to 5 runs: 3,
# 6 to 10 runs: 5, 11 to 25 runs: 7, more: 9, never: 10):

# %%
d_pm = fmea.detection_rating(det_pm["imr_runs"])
d_mfc_imr = fmea.detection_rating(det_mfc["imr_runs"])
d_mfc_ewma = fmea.detection_rating(det_mfc["ewma_runs"])
print(f"detection score: bad maintenance {d_pm}; flow-controller step {d_mfc_imr} "
      f"with the plain chart, {d_mfc_ewma} with EWMA added")

# %% [markdown]
# ## Step 2: The FMEA table
#
# Severity and occurrence are engineering judgement. Detection uses the measured scores where the simulator can
# inject the failure, and judgement where it cannot (a wrong recipe, a temperature error).

# %%
p = fmea.Pfmea("PECVD a-Si:H deposition")
p.add(process_step="release after maintenance", failure_mode="chamber not re-seasoned",
      effect="rate low, defects high; scrap risk", severity=8,
      cause="maintenance checklist does not require seasoning", occurrence=4,
      controls="plain chart with run rules", detection=d_pm)
p.add(process_step="gas delivery", failure_mode="small flow-controller step",
      effect="film off target; slow yield loss", severity=6,
      cause="flow-controller drift or calibration error", occurrence=4,
      controls="plain chart with run rules", detection=d_mfc_imr)
p.add(process_step="recipe management", failure_mode="wrong or edited recipe released",
      effect="whole lot off spec", severity=9,
      cause="manual recipe selection, no change control", occurrence=2,
      controls="operator double-check only", detection=7)
p.add(process_step="substrate heating", failure_mode="temperature setpoint error",
      effect="rate and film structure shift", severity=6,
      cause="thermocouple drift", occurrence=3,
      controls="rate chart (indirect)", detection=5)
before = p.to_frame()
display(before.set_index("failure mode")[["step", "S", "O", "D", "RPN"]])

# %% [markdown]
# <div class="howto"><b>How to read it.</b> S is how bad the effect is, O how often the cause occurs, D how late
# it is noticed (1 caught at once, 10 never). RPN = S x O x D. The table is sorted with the highest risk on
# top: that is the order of work.</div>
#
# ## Step 3: Act on the top risks, then score again
#
# 1. **Flow-controller step:** add the EWMA chart to the control plan. No new hardware; detection improves from
#    the measured plain-chart score to the measured EWMA score.
# 2. **Bad maintenance:** the qualification gate from the [8D report](eight_d_report.html) (seasoning runs, a
#    witness wafer, control-chart check before release) makes the failure less likely: occurrence drops.
# 3. **Recipe control:** locked production recipes under change control (see the
#    [DMAIC control plan](dmaic_capability_study.html)): occurrence and detection both improve.

# %%
p.items[1].controls += " + EWMA (measured)"
p.items[1].detection = d_mfc_ewma
p.items[1].actions = "EWMA added"
p.items[0].occurrence = 2
p.items[0].controls += " + qualification gate after maintenance"
p.items[0].actions = "gate from the 8D report"
p.items[2].occurrence, p.items[2].detection = 1, 3
p.items[2].controls = "locked recipes, change control"
p.items[2].actions = "change control"
after = p.to_frame()

order = ["chamber not re-seasoned", "small flow-controller step",
         "wrong or edited recipe released", "temperature setpoint error"]
rb = before.set_index("failure mode").loc[order, "RPN"]
ra = after.set_index("failure mode").loc[order, "RPN"]
fig, ax = plt.subplots(figsize=(10.5, 3.4))
yy = np.arange(len(order))[::-1]
ax.barh(yy + 0.18, rb.values, height=0.34, color=report.MUTED, label="before actions")
ax.barh(yy - 0.18, ra.values, height=0.34, color=report.AQUA, label="after actions")
for yv, v in zip(yy, rb.values):
    ax.text(v + 2, yv + 0.18, str(v), va="center", fontsize=8.5)
for yv, v in zip(yy, ra.values):
    ax.text(v + 2, yv - 0.18, str(v), va="center", fontsize=8.5)
ax.set_yticks(yy, order); ax.set_xlabel("risk priority number (S x O x D)")
ax.legend(loc="lower right"); ax.set_xlim(0, max(rb.values) * 1.15)
ax.set_title("Risk before and after the actions")
plt.show()
display(after.set_index("failure mode")[["step", "S", "O", "D", "RPN", "actions"]])
print(f"total RPN: {rb.sum()} before, {ra.sum()} after")

# %% [markdown]
# ## Result
#
# Every reduction in the second table traces either to a measured detection experiment (EWMA against the plain
# chart on the injected flow-controller step) or to a named control built in another study (the gate from the
# 8D report, the change control from the DMAIC study). The temperature row is unchanged: no action was taken
# there yet, so its score stays. That is the FMEA loop: risk table, action, evidence, new score.
#
# <p class="note">Scoring follows common AIAG practice with 1 to 10 scales for severity, occurrence and
# detection. The method is shown; no certification is implied.</p>
