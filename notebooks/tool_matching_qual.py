# %% [markdown]
# # Qualification and matching of a second PECVD chamber
#
# <div class="byline">A worked example on simulated data from the plasmafab toolkit: a second PECVD chamber has
# to prove that it makes the same film as the reference chamber before production may run on both.</div>
#
# <div class="summary">
# <p><b>In one minute.</b> Chamber B runs the reference recipe 60 times. Its deposition rate must match the
# reference chamber within ±2 %.</p>
# <ul>
# <li><b>First test:</b> chamber B runs 2.6 % low. The equivalence test cannot prove a match (p = 0.94), so the
# chamber stays on hold.</li>
# <li><b>Cause and fix:</b> a mis-calibrated RF match; it is re-calibrated.</li>
# <li><b>Re-test:</b> 60 new runs, 0.3 % high, inside the margin with p = 0.0001. Chamber B is released.</li>
# <li><b>Afterwards:</b> both chambers run on one control chart, so any drift apart shows up.</li>
# </ul>
# <p class="note">All numbers on this page come from the toolkit's simulated tool. Installation qualification
# (hook-up, facilities, safety) is hardware work and not part of a simulation.</p>
# </div>
#
# The question in matching is not "is there a difference?" but "is the difference provably smaller than what
# the process can tolerate?". The two-one-sided-tests (TOST) method answers exactly that.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import stats
from statsmodels.stats.weightstats import ttost_ind

from plasmafab import models, report, spc

report.use()
rng = np.random.default_rng(21)
RECIPE = dict(rf_power_w=60.0, pressure_mtorr=550.0, sih4_sccm=35.0, temperature_c=250.0)
RESP = "dep_rate_nm_min"


def block(state, n, rng):
    return pd.DataFrame(models.pecvd_run(**RECIPE, state=state, rng=rng) for _ in range(n))


def diff_ci(a, b, level=0.90):
    """Difference of means (b - a) with its two-sided confidence interval (pooled variance).
    A 90 % interval inside the margin is the same decision as TOST at 5 %."""
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    se = sp * np.sqrt(1 / na + 1 / nb)
    t = stats.t.ppf(0.5 + level / 2, na + nb - 2)
    d = b.mean() - a.mean()
    return d, d - t * se, d + t * se

# %% [markdown]
# ## Step 1: Reference baseline and matching margin
#
# The margin is a process decision, not a statistical one: how much chamber-to-chamber offset can the film
# specification absorb? Here it is ±2 % of the reference chamber's mean rate.

# %%
ref = block(models.ToolState(), 60, rng)
ref_mean = ref[RESP].mean()
delta = 0.02 * ref_mean
print(f"reference chamber: mean {ref_mean:.3f} nm/min, matching margin ±{delta:.3f} nm/min")

# %% [markdown]
# ## Step 2: Qualification run on chamber B
#
# Chamber B arrives with a slightly mis-calibrated RF match: a small installation fault that a plain "does it
# run?" check would miss.

# %%
chb_state = models.ToolState()
chb_state.rf_match = 0.965                  # the hidden installation fault
chb = block(chb_state, 60, rng)
p1, *_ = ttost_ind(ref[RESP], chb[RESP], -delta, +delta)

# %% [markdown]
# ## Step 3: Fix and re-qualify
#
# The offset points at RF delivery: the rate is low while uniformity and defects are unremarkable, the RF
# fingerprint from the [root-cause analysis](root_cause_bad_pm.html). After the match is re-calibrated, the
# whole qualification is repeated. A failed qualification gets a re-test, never a waiver.

# %%
chb_state.rf_match = 1.0                    # corrective re-calibration
chb2 = block(chb_state, 60, rng)
p2, *_ = ttost_ind(ref[RESP], chb2[RESP], -delta, +delta)

fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.32))
groups = [("reference", ref[RESP], report.MUTED), ("chamber B\nbefore fix", chb[RESP], report.ORANGE),
          ("chamber B\nafter fix", chb2[RESP], report.AQUA)]
jit = np.random.default_rng(0)
a.axhspan(ref_mean - delta, ref_mean + delta, color=report.BAND, lw=0)
a.axhline(ref_mean, color=report.MUTED, lw=1, ls="--")
a.text(2.45, ref_mean + delta, "margin for the\nchamber mean:\n±2 % of the\nreference mean", va="top", fontsize=8.5, color=report.MUTED)
for i, (lab, v, c) in enumerate(groups):
    a.scatter(i + jit.uniform(-0.18, 0.18, len(v)), v, s=12, color=c, alpha=0.8)
    a.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=report.INK, lw=2)
a.set_xticks(range(3), [g[0] for g in groups]); a.set_xlim(-0.5, 3.1)
a.set_ylabel("deposition rate (nm/min)")
a.set_title("(a) 60 runs per chamber, black bar = mean")

rows = []
for k, (lab, v) in enumerate([("before fix", chb[RESP]), ("after fix", chb2[RESP])]):
    d, lo, hi = diff_ci(ref[RESP], v)
    rows.append((lab, d, lo, hi))
    color = report.ORANGE if k == 0 else report.AQUA
    b.plot([lo, hi], [1 - k] * 2, color=color, lw=6, solid_capstyle="butt")
    b.plot(d, 1 - k, "o", color=report.INK, ms=5)
b.axvspan(-delta, delta, color=report.BAND, lw=0)
for xv in (-delta, delta):
    b.axvline(xv, color=report.MUTED, lw=1, ls="--")
b.axvline(0, color=report.MUTED, lw=0.6)
b.set_yticks([1, 0], ["before fix", "after fix"]); b.set_ylim(-0.7, 1.7)
b.set_xlabel("chamber B minus reference (nm/min)")
b.text(0, 1.55, "matching margin", ha="center", fontsize=8.5, color=report.MUTED)
b.set_title("(b) The equivalence test as a picture")
plt.show()

display(pd.DataFrame({
    "mean (nm/min)": [ref_mean, chb[RESP].mean(), chb2[RESP].mean()],
    "vs reference (%)": [0.0, (chb[RESP].mean() / ref_mean - 1) * 100, (chb2[RESP].mean() / ref_mean - 1) * 100],
    "equivalence p-value": ["", f"{p1:.2f}", f"{p2:.4f}"],
    "decision": ["reference", "not matched: hold", "matched: release"]},
    index=["reference chamber", "chamber B before fix", "chamber B after fix"]).round(2))

# %% [markdown]
# <div class="howto"><b>How to read it.</b> In (b), each bar is the 90 % confidence interval of the difference
# between chamber B and the reference. The chambers count as matched only if the whole bar lies inside the
# shaded margin. Before the fix most of the bar lies outside the margin, so a match cannot be proven; after the fix it lies well inside. Single runs scatter more widely than the margin in (a); the margin applies to the chamber's mean, which is what decides the film a lot receives. A small p-value in
# the table means "proven equivalent". An ordinary t-test would ask the opposite question and could pass a
# chamber just because the data were too noisy to show the offset.</div>
#
# ## Step 4: Release into one control chart for the fleet
#
# Matched is not forever: chambers age apart. Both run on the same chart with the same frozen limits from the
# reference baseline, so one chamber walking away from the other shows up, and periodic re-matching is part of
# the control plan.

# %%
ch = spc.imr_chart(ref[RESP], baseline_n=60)
for name, frame in (("reference", ref), ("chamber B", chb2)):
    inside = ((frame[RESP] > ch["lcl"]) & (frame[RESP] < ch["ucl"])).mean()
    print(f"{name}: {inside:.0%} of its qualification runs inside the shared limits")

# %% [markdown]
# ## Conclusion
#
# The second chamber is qualified, tested for equivalence with the reference, fixed and re-tested when the test
# fails, and then kept on one control chart with the fleet. The same procedure applies to a tool returning from
# repair or a process moving to a second site.
