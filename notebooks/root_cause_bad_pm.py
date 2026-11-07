# %% [markdown]
# # Root-cause walkthrough: the drop after a maintenance
#
# <div class="byline">A worked example on simulated data from the plasmafab toolkit. The same incident as the
# <a href="eight_d_report.html">8D report</a>, followed step by step: when did it start, what changed, which
# fault can produce that, and how to prove it.</div>
#
# <div class="summary">
# <p><b>In one minute.</b> A PECVD tool runs a fixed amorphous-silicon recipe. After a preventive maintenance
# at run 150 the control chart alarms at run 157.</p>
# <ul>
# <li><b>When:</b> a step at the maintenance, not a slow drift.</li>
# <li><b>What changed:</b> rate down about 4 %, non-uniformity up 3 %, defects up 14 %.</li>
# <li><b>Which fault:</b> each candidate was injected into the same simulated tool. A flow-controller step and an
# RF-match loss both lower the rate, but leave non-uniformity flat and lower the defects. Only a chamber that
# was not re-seasoned raises the defects.</li>
# <li><b>Proof:</b> the hidden wall condition of the simulated chamber dropped at the maintenance.</li>
# </ul>
# <p class="note">All numbers on this page come from the toolkit's simulated tool.</p>
# </div>
#
# The simulation contains a bad maintenance: the chamber was opened but not fully re-seasoned afterwards. The
# analysis below does not use that knowledge until the last step.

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
# ## Step 1: Is it real, and when did it start?
#
# The control limits are frozen on the first 60 runs, when the tool was known good. Recomputing them over all
# 300 runs would widen them with the shift itself and hide it.

# %%
ch = spc.imr_chart(x)
we = spc.western_electric(x, ch["center"], ch["sigma"])
first_by_rule = (we[we["index"] >= 150].groupby(["rule", "description"])["index"]
                 .min().reset_index().rename(columns={"index": "first run"}))

fig, ax = plt.subplots(figsize=(10.5, 3.6))
ax.plot(x.index, x.values, color=report.BLUE, lw=1)
report.limits(ax, ch, 301)
report.event(ax, 150, "maintenance (run 150)", y=0.88)
f = int(we["index"].min())
ax.axvline(f, color=report.INK, lw=1, ls=":")
ax.text(f + 2, 0.12, f"first alarm, run {f}", transform=ax.get_xaxis_transform(), fontsize=9)
ax.set_xlim(0, 345); ax.set_xlabel("run number"); ax.set_ylabel("deposition rate (nm/min)")
ax.set_title("300 production runs on one chamber")
plt.show()
display(first_by_rule)

# %% [markdown]
# <div class="howto"><b>How to read it.</b> The table lists each run rule and the first run where it fired after
# the maintenance. Rule 3 (four of five points more than one standard deviation low) fires first, at run 157.
# A single point outside the limits (rule 1) only appears at run 187, a month of production later on a real
# line. Watching only the limits would have cost thirty runs of product.</div>
#
# A smoothed chart (EWMA) is often faster on small shifts. Here it is not: it alarms at the same run.

# %%
ew = spc.ewma_chart(x, lam=0.2)
out = (ew["z"] > ew["ucl"]) | (ew["z"] < ew["lcl"])
print("EWMA first alarm: run", int(out[out].index[0]))

# %% [markdown]
# ## Step 2: What changed?
#
# A rate drop alone has many possible causes. Looking at every signal the tool reports narrows them down: did
# only the rate move, or the film uniformity and the defect level too?

# %%
signals = {"dep_rate_nm_min": "deposition rate", "nonuniformity_pct": "non-uniformity",
           "defect_density_au": "defect density"}


def fingerprint(d, at=150):
    """Mean of each signal after the event vs before it, in percent."""
    b, a = d.loc[at - 50:at - 1], d.loc[at + 5:at + 60]
    return {lab: (a[k].mean() / b[k].mean() - 1) * 100 for k, lab in signals.items()}


observed = fingerprint(df)
display(pd.DataFrame({"change after the maintenance (%)": observed}).round(1))

# %% [markdown]
# All three moved at the maintenance: rate down, non-uniformity and defects up.
#
# ## Step 3: Which fault leaves this fingerprint?
#
# Three faults are plausible after a maintenance. Instead of arguing about them, each one is injected into the
# same simulated tool, with the same random seed, and its fingerprint is measured the same way:
#
# 1. a **flow-controller (MFC) calibration step**: 1.5 sccm less silane,
# 2. an **RF match** that delivers 3.5 % less power,
# 3. the **chamber not re-seasoned** after the maintenance.

# %%
mfc = simulate.production_history("pecvd", n_runs=300, pm_at=None,
                                  mfc_step_at=150, mfc_step_sccm=-1.5, seed=6)

rng = np.random.default_rng(6)
state, rows = models.ToolState(), []
for i in range(300):
    if i == 150:
        state.rf_match -= 0.035                   # the RF fault
    rows.append(models.pecvd_run(**simulate.PECVD_RECIPE, state=state, rng=rng))
    state.age(1, rng)
rf = pd.DataFrame(rows)

cands = {"observed": observed,
         "MFC step": fingerprint(mfc),
         "RF match loss": fingerprint(rf),
         "chamber not re-seasoned": fingerprint(simulate.production_history(
             "pecvd", n_runs=300, pm_at=150, pm_quality=0.3, seed=7))}
table = pd.DataFrame(cands).T.round(1)

fig, ax = plt.subplots(figsize=(10.5, 3.8))
colors = {"deposition rate": report.BLUE, "non-uniformity": report.YELLOW, "defect density": report.ORANGE}
names = list(cands)
width = 0.25
for j, sig in enumerate(signals.values()):
    xs = np.arange(len(names)) + (j - 1) * width
    ax.bar(xs, table[sig], width=width * 0.92, color=colors[sig], label=sig)
ax.axhline(0, color=report.MUTED, lw=0.8)
ax.set_xticks(np.arange(len(names)), ["observed\non this tool"] + [f"injected:\n{n}" for n in names[1:]])
ax.set_ylabel("change after the event (%)")
ax.legend(ncol=3, loc="upper left")
ax.set_ylim(min(table.min()) - 3, max(table.max()) + 5)
ax.set_title("Each fault leaves its own fingerprint")
plt.show()
display(table)

# %% [markdown]
# <div class="howto"><b>How to read it.</b> Each group of bars is one fault. The flow-controller step and the
# RF loss both lower the rate, like the real event, but they leave the non-uniformity flat and the defects
# slightly lower (less power, less ion damage). Only the unseasoned chamber raises the defects and the
# non-uniformity together with the rate drop. That match is the evidence; the rejected faults are rejected by
# a measurement, not by opinion. The fourth group uses a different random seed from the observed one, so the
# match is not a copy of the same data.</div>
#
# ## Step 4: Confirm on the tool
#
# On a real tool this step is a seasoning run and a witness wafer. In the simulation the hidden chamber state
# can be read directly:

# %%
fig, ax = plt.subplots(figsize=(10.5, 3.2))
ax.plot(df.index, df["wall_factor"], color=report.VIOLET, label="wall condition")
ax.plot(df.index, df["rf_match"], color=report.AQUA, label="RF match")
report.event(ax, 150, "maintenance", y=0.35)
ax.set_xlim(0, 300); ax.set_xlabel("run number"); ax.set_ylabel("relative to new (1.0)")
ax.legend(loc="lower left"); ax.set_title("The simulated chamber's hidden state")
plt.show()
print(df[["wall_factor", "rf_match"]].loc[[148, 152]].round(3).to_string())

# %% [markdown]
# Both hidden values came back lower after the maintenance: the wall condition by 2 %, the RF match by about
# 1.3 %. The RF part alone would lower the rate and the defects (step 3). The rise in defects and
# non-uniformity belongs to the walls, so the chamber was not re-seasoned, and the RF match was not re-tuned
# either. The fix is procedural: season the chamber, re-tune the match, check with a witness run, and add a
# qualification gate after every maintenance before the tool is released.
#
# ## Takeaway
#
# The chart says **when**. The fingerprint across all signals says **what**. Injecting each candidate fault
# and comparing fingerprints says **which**, with evidence. The gate after maintenance makes sure it does not
# happen silently again. The same loop applies to a device: in my thesis, the comparison of samples pointed to
# the deposition conditions as the limit of the devices.
