# %% [markdown]
# # 8D report: deposition-rate drop after preventive maintenance
#
# <div class="byline">A worked example on simulated data from the plasmafab toolkit: a PECVD tool runs a fixed
# amorphous-silicon recipe, a maintenance at run 150 goes wrong, and the incident is written up in the
# eight-discipline (8D) format that quality departments ask for.</div>
#
# <div class="summary">
# <p><b>In one minute.</b> After a preventive maintenance at run 150, the deposition rate fell by about 4 %,
# while non-uniformity rose 3 % and the defect level 14 %.</p>
# <ul>
# <li><b>Alarm:</b> run 157, seven runs after the maintenance. A run rule fired (four of five points more than one
# standard deviation low) before any point crossed a control limit.</li>
# <li><b>Containment:</b> tool on hold, the 143 runs made from run 157 on quarantined.</li>
# <li><b>Root cause:</b> the chamber was not re-seasoned after the maintenance. Only that fault raises the defects
# together with the rate drop; a flow-controller or RF fault does not.</li>
# <li><b>Fix and proof:</b> re-season, then 40 verification runs, all inside the original control limits.</li>
# <li><b>Prevention:</b> a qualification gate after every maintenance before the tool goes back to production.</li>
# </ul>
# <p class="note">All numbers on this page come from the toolkit's simulated tool. The method is the point, not the data.</p>
# </div>

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from plasmafab import models, report, simulate, spc

report.use()
df = simulate.production_history("pecvd", n_runs=300,
                                 pm_at=150, pm_quality=0.3, seed=6)
x = df["dep_rate_nm_min"]

# %% [markdown]
# ## D1: Team
#
# On a real line this is a named team from process, equipment, quality and production engineering. Here the
# roles are played by parts of the toolkit: the analysis is the process engineer, the control-chart module is
# quality, and the simulated tool's hidden state is the equipment engineer who can open the chamber.
#
# ## D2: Problem description
#
# **What:** the deposition rate of the qualified recipe fell. **Where:** one PECVD chamber. **When:** right
# after the preventive maintenance at run 150. **What it is not:** a slow drift (the change is a step), or a
# recipe change (none was made).
#
# The chart below is the signal. The shaded band is one standard deviation around the centre line, taken from
# the first 60 runs when the tool was known good.

# %%
ch = spc.imr_chart(x)
we = spc.western_electric(x, ch["center"], ch["sigma"])
first = we.sort_values("index").iloc[0]
f = int(first["index"])

before, after = df.loc[100:149], df.loc[155:210]
signals = {"dep_rate_nm_min": "deposition rate", "nonuniformity_pct": "non-uniformity",
           "defect_density_au": "defect density"}
shift = {lab: (after[k].mean() / before[k].mean() - 1) * 100 for k, lab in signals.items()}

fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2),
                           gridspec_kw=dict(width_ratios=[2.2, 1], wspace=0.38))
w = x.loc[110:200]
a.axhspan(ch["center"] - ch["sigma"], ch["center"] + ch["sigma"], color=report.BAND, lw=0)
a.plot(w.index, w.values, color=report.BLUE, marker="o", ms=3)
report.limits(a, ch, 200.5)
report.event(a, 150, "maintenance\n(run 150)", y=0.88)
last5 = x.loc[f - 4:f]
low = last5[last5 < ch["center"] - ch["sigma"]]
a.scatter(low.index, low.values, s=60, facecolor="none", edgecolor=report.INK, lw=1.4, zorder=5)
a.annotate(f"run {f}: four of the last five points\nmore than one sigma low. Alarm.\nNo point has crossed a limit.",
           xy=(low.index[-1], low.values[-1]), xytext=(160, ch["ucl"] - 0.17), fontsize=9,
           arrowprops=dict(arrowstyle="-", color=report.MUTED, lw=0.8))
a.set_xlim(110, 222); a.set_xlabel("run number"); a.set_ylabel("deposition rate (nm/min)")
a.set_title("(a) The alarm: a run rule fires before any limit is crossed")

yy = np.arange(3)[::-1]
vals = list(shift.values())
b.barh(yy, vals, color=[report.BLUE if v < 0 else report.ORANGE for v in vals], height=0.5)
b.axvline(0, color=report.MUTED, lw=0.8)
for yv, v in zip(yy, vals):
    b.text(v + (0.6 if v >= 0 else -0.6), yv, f"{v:+.1f} %", va="center",
           ha="left" if v >= 0 else "right", fontsize=9)
b.set_yticks(yy, list(shift)); b.set_xlim(min(vals) - 8, max(vals) + 8)
b.set_xlabel("mean after vs before the maintenance")
b.set_title("(b) Three signals move together")
plt.show()
print(f"first alarm: run {f}, rule {int(first['rule'])} ({first['description']})")

# %% [markdown]
# <div class="howto"><b>How to read it.</b> A control limit is crossed only when a single run is far off. A
# small step that lasts is caught earlier by run rules, which look for patterns such as several points in a
# row on the same low side. Here that rule fired seven runs after the maintenance. Panel (b) compares the
# means of runs 100 to 149 with runs 155 to 210. All three film signals changed at the same moment.</div>
#
# ## D3: Interim containment
#
# Before anyone looks for the cause, the product is protected:
#
# 1. The tool goes on **engineering hold**: no more production on it.
# 2. Every run from the first alarm on is **quarantined** until it is dispositioned.
# 3. Lots already shipped from that window are flagged for the customer.
#
# Containment is fast and blunt on purpose. It buys time for the careful work in D4.

# %%
quarantined = df.loc[f:].index
print(f"quarantined: {len(quarantined)} runs (run {quarantined.min()} to {quarantined.max()})")

# %% [markdown]
# ## D4: Root cause
#
# The three signals form a fingerprint: rate down, non-uniformity and defects up, all as a step at the
# maintenance. Each suspected cause leaves its own fingerprint, so the candidates can be tested by injecting
# each one into the same simulated tool. The [root-cause walkthrough](root_cause_bad_pm.html) does that in
# full; the result is:
#
# | Candidate cause | Rate | Non-uniformity | Defects | Verdict |
# | --- | --- | --- | --- | --- |
# | Flow-controller (MFC) calibration step | down | unchanged | slightly down | rejected |
# | RF match lost a few percent of power | down | unchanged | down | rejected |
# | Chamber not re-seasoned after the maintenance | down | up | **up** | **confirmed** |
#
# The rising defect level is what only the last cause produces. Asking why until the answer is a procedure:
# the rate is low because the chamber walls were not conditioned; they were not conditioned because seasoning
# was skipped; it was skipped because the maintenance checklist does not require it; and nothing checks the
# tool before it goes back to production. The root cause is **procedural**, not a recipe fault.
#
# In a simulation the hidden chamber state can be read directly, which confirms it:

# %%
print("wall condition before and after the maintenance (1.0 = freshly seasoned):")
print(df["wall_factor"].loc[[148, 152]].round(3).to_string())

# %% [markdown]
# ## D5: Corrective action, and what was rejected
#
# **Chosen:** re-season the chamber with the seasoning recipe, re-tune the RF match, check it with a witness
# run, and release it only through a control-chart gate.
#
# **Rejected:** compensating the rate loss by raising the RF power through the run-to-run controller. That
# would bring the rate back to target and hide a degraded chamber, with the defects still high. Automatic
# compensation is for normal drift inside the qualified window, not for covering up a known cause.
#
# ## D6: Implement and verify
#
# The simulated tool is brought to the state it had at containment, re-seasoned properly, and run 40 times.
# The fix counts only if those runs sit inside the control limits frozen on the original good baseline.

# %%
rng = np.random.default_rng(6)
recipe = df.attrs["recipe"]
state = models.ToolState()
for i in range(160):
    if i == 150:
        state.preventive_maintenance(quality=0.3)       # the bad maintenance
    models.pecvd_run(**recipe, state=state, rng=rng)
    state.age(1, rng)
state.preventive_maintenance(quality=1.0)               # corrective re-season

verify = pd.Series([models.pecvd_run(**recipe, state=state, rng=rng)["dep_rate_nm_min"]
                    for _ in range(40)], index=range(1, 41))
inside = ((verify > ch["lcl"]) & (verify < ch["ucl"])).mean()

fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(verify.index, verify.values, color=report.AQUA, marker="o", ms=3)
report.limits(ax, ch, 40.6)
ax.set_xlim(0, 47); ax.set_xlabel("verification run after the fix")
ax.set_ylabel("deposition rate (nm/min)")
ax.set_title("D6: 40 runs after re-seasoning, against the original limits")
plt.show()
print(f"{len(verify)} runs, {inside:.0%} inside the original limits; "
      f"mean {verify.mean():.2f} nm/min against the baseline centre {ch['center']:.2f}")

# %% [markdown]
# <div class="howto"><b>How to read it.</b> The limits are the ones from the good baseline, not recalculated
# from the new runs. Recalculating would let a shifted process pass its own test.</div>
#
# ## D7: Prevent recurrence
#
# The fix repaired one chamber; D7 repairs the system that let it happen:
#
# 1. **Qualification gate after every maintenance:** seasoning runs, one witness wafer, and control-chart
#    runs inside the frozen limits before the tool is released.
# 2. **Maintenance checklist** updated so seasoning is a required step that is signed off.
# 3. **Process FMEA** updated: "chamber not re-seasoned" is now a listed failure mode with its control
#    (see the [process FMEA](pfmea_pecvd.html)).
#
# A smoothed chart (EWMA) would not have caught this incident earlier: on this data it also alarms at run
# 157. Its value shows on quieter faults; the FMEA measures that.
#
# ## D8: Close
#
# Contained (D3), explained (D4), fixed and verified (D6), and made harder to repeat (D7). On a real team the
# report closes with the customer's acceptance and a word of thanks to the team.
