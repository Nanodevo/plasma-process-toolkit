# %% [markdown]
# # DMAIC study: bringing a PECVD film to capability
#
# <div class="byline">A worked example on simulated data from the plasmafab toolkit: a recipe that runs stably
# but misses its uniformity specification too often is moved, by a designed experiment, into the middle of its
# process window.</div>
#
# <div class="summary">
# <p><b>In one minute.</b> The amorphous-silicon recipe was stable, but both film properties sat too close to
# their limits: thickness non-uniformity near its 2 % maximum (capability Cpk 0.65) and the deposition rate on its
# 5.5 nm/min floor (Cpk 0.16). 1.33 is the usual minimum.</p>
# <ul>
# <li><b>Analyze:</b> a designed experiment of 20 runs over RF power, pressure and silane flow showed that
# pressure sets the uniformity, with a sweet spot.</li>
# <li><b>Improve:</b> the map of where every requirement is met (the process window) put the old recipe at the
# edge; the new setpoint sits in its middle.</li>
# <li><b>Result:</b> 60 confirmation runs at the new setpoint: uniformity Cpk 0.65 to 3.15, rate Cpk 0.16 to
# 2.31.</li>
# <li><b>Control:</b> locked recipe, control charts on both properties, and a reaction plan.</li>
# </ul>
# <p class="note">All numbers on this page come from the toolkit's simulated tool.</p>
# </div>
#
# DMAIC stands for Define, Measure, Analyze, Improve, Control. Where the [8D report](eight_d_report.html)
# reacts to an incident, DMAIC improves a process that is stable but not good enough.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from plasmafab import doe, models, report, spc

report.use()
rng = np.random.default_rng(11)

# %% [markdown]
# ## Define
#
# | Property | Requirement | Why |
# | --- | --- | --- |
# | thickness non-uniformity | at most **2.0 %** (upper specification limit) | device yield across the wafer |
# | deposition rate | at least **5.5 nm/min** (lower specification limit) | throughput |
#
# **Goal:** Cpk of at least 1.33 on both properties. **Scope:** one tool, three recipe settings (RF power, pressure, silane flow), temperature fixed.

# %%
CURRENT = dict(rf_power_w=75.0, pressure_mtorr=250.0, sih4_sccm=35.0, temperature_c=250.0)
NONUNI_USL = 2.0
RATE_LSL = 5.5

# %% [markdown]
# ## Measure
#
# Sixty runs at the current recipe on a freshly maintained tool. Capability numbers mean something only on a
# stable process, so incidents like the 8D one are kept out of this study.

# %%
def run_block(recipe, n, rng):
    state = models.ToolState()
    return pd.DataFrame([models.pecvd_run(**recipe, state=state, rng=rng) for _ in range(n)])


base = run_block(CURRENT, 60, rng)
cap_uni0 = spc.capability(base["nonuniformity_pct"], None, NONUNI_USL)
cap_rate0 = spc.capability(base["dep_rate_nm_min"], RATE_LSL, None)
display(pd.DataFrame({
    "mean": [cap_uni0["mean"], cap_rate0["mean"]],
    "standard deviation": [cap_uni0["sigma"], cap_rate0["sigma"]],
    "Cpk": [cap_uni0["cpk"], cap_rate0["cpk"]]},
    index=["non-uniformity (%)", "deposition rate (nm/min)"]).round(2))

# %% [markdown]
# <div class="howto"><b>How to read it.</b> Cpk is the distance from the mean to the nearest specification
# limit, counted in units of three standard deviations. At 1.0 the scatter just touches the limit; below 1.0,
# out-of-spec wafers are routine. Both properties fail: the uniformity is close to its maximum, and the rate sits
# almost on its floor.</div>
#
# The process is stable but not capable. That means the recipe sits in the wrong place, and finding the right
# place is what a designed experiment is for.
#
# ## Analyze
#
# A face-centred central composite design varies the three settings together at three levels each, with six
# repeats at the centre to measure the noise. A quadratic equation is fitted to each property.

# %%
FACTORS = {"rf_power_w": (40.0, 90.0), "pressure_mtorr": (200.0, 800.0), "sih4_sccm": (20.0, 50.0)}
NAMES = list(FACTORS)
design = doe.face_centered_ccd(FACTORS, center_points=6)


def pecvd_at_temp(**kw):
    return models.pecvd_run(temperature_c=250.0, **kw)


runs = doe.run_design(design, pecvd_at_temp, FACTORS,
                      ["dep_rate_nm_min", "nonuniformity_pct"], rng=rng)
fit_uni = doe.fit_response(runs, "nonuniformity_pct", NAMES, quadratic=True)
fit_rate = doe.fit_response(runs, "dep_rate_nm_min", NAMES, quadratic=True)
print(f"{len(runs)} runs; fit quality R squared: non-uniformity {fit_uni.rsquared:.3f}, "
      f"rate {fit_rate.rsquared:.3f}")
eff = doe.effects_table(fit_uni).head(5)
display(eff.rename(columns={"coef": "effect on non-uniformity (%)", "p_value": "p-value"}).round(3))

# %% [markdown]
# <div class="howto"><b>How to read it.</b> Each row is one term of the fitted equation, in coded units (the
# low setting is -1, the high +1). A large effect with a small p-value matters. A squared term such as
# I(pressure_mtorr ** 2) means curvature: the uniformity has a best pressure in the middle, not at an end.</div>
#
# ## Improve
#
# The two fitted equations are drawn over the RF power and pressure plane, at the current silane flow. Green is
# where both requirements are met at once: the process window.

# %%
def real(c, name):
    lo, hi = FACTORS[name]
    return lo + (c + 1) / 2 * (hi - lo)


def coded(v, name):
    lo, hi = FACTORS[name]
    return 2 * (v - lo) / (hi - lo) - 1


g1, g2, ok = doe.process_window(
    {"nonuniformity_pct": fit_uni, "dep_rate_nm_min": fit_rate}, NAMES,
    "rf_power_w", "pressure_mtorr",
    specs={"nonuniformity_pct": (None, NONUNI_USL), "dep_rate_nm_min": (RATE_LSL, None)},
    fixed={"sih4_sccm": coded(35.0, "sih4_sccm")}, n=121)
_, _, z_uni = doe.response_surface(fit_uni, NAMES, "rf_power_w", "pressure_mtorr",
                                   {"sih4_sccm": coded(35.0, "sih4_sccm")}, n=121)
_, _, z_rate = doe.response_surface(fit_rate, NAMES, "rf_power_w", "pressure_mtorr",
                                    {"sih4_sccm": coded(35.0, "sih4_sccm")}, n=121)
P, Q = real(g1, "rf_power_w"), real(g2, "pressure_mtorr")

NEW = dict(rf_power_w=real(0.2, "rf_power_w"), pressure_mtorr=real(0.2, "pressure_mtorr"),
           sih4_sccm=35.0, temperature_c=250.0)

conf = run_block(NEW, 60, rng)
cap_uni1 = spc.capability(conf["nonuniformity_pct"], None, NONUNI_USL)
cap_rate1 = spc.capability(conf["dep_rate_nm_min"], RATE_LSL, None)

fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.3))
a.contourf(P, Q, ok.astype(int), levels=[0.5, 1.5], colors=[report.WINDOW])
cs = a.contour(P, Q, z_uni, levels=[1.4, 1.7, 2.0, 2.5, 3.0], colors=[report.MUTED], linewidths=0.8)
a.clabel(cs, fmt="%.1f %%", fontsize=8)
a.contour(P, Q, z_uni, levels=[NONUNI_USL], colors=[report.ORANGE], linewidths=2)
a.contour(P, Q, z_rate, levels=[RATE_LSL], colors=[report.BLUE], linewidths=2)
a.plot(CURRENT["rf_power_w"], CURRENT["pressure_mtorr"], "o", ms=9, color=report.INK)
a.annotate("current recipe", (CURRENT["rf_power_w"], CURRENT["pressure_mtorr"]),
           xytext=(8, -4), textcoords="offset points", fontsize=9)
a.plot(NEW["rf_power_w"], NEW["pressure_mtorr"], "*", ms=15, color=report.AQUA, mec=report.INK)
a.annotate("new setpoint", (NEW["rf_power_w"], NEW["pressure_mtorr"]),
           xytext=(9, 4), textcoords="offset points", fontsize=9)
a.text(0.02, 0.98, "green: both requirements met\norange: non-uniformity = 2.0 %\n"
       "blue: rate = 5.5 nm/min\ngrey: non-uniformity contours",
       transform=a.transAxes, va="top", fontsize=8.5,
       bbox=dict(facecolor="white", edgecolor="#dddddd", alpha=0.9))
a.set_xlabel("RF power (W)"); a.set_ylabel("pressure (mTorr)")
a.set_title("(a) The process window at 35 sccm silane")

bins = np.linspace(0.8, 2.6, 37)
b.hist(base["nonuniformity_pct"], bins=bins, color=report.MUTED, alpha=0.55, label="current recipe")
b.hist(conf["nonuniformity_pct"], bins=bins, color=report.AQUA, alpha=0.85, label="new setpoint")
b.axvline(NONUNI_USL, color=report.RED, lw=1.5)
b.text(NONUNI_USL, 0.98, " limit 2.0 %", transform=b.get_xaxis_transform(), va="top", fontsize=9, color=report.RED)
b.set_xlabel("thickness non-uniformity (%)"); b.set_ylabel("runs")
b.yaxis.set_major_locator(plt.MaxNLocator(integer=True)); b.set_xlim(0.9, 2.4)
b.legend(loc="upper left")
b.set_title(f"(b) 60 runs each: Cpk {cap_uni0['cpk']:.2f} to {cap_uni1['cpk']:.2f}")
plt.show()

display(pd.DataFrame({
    "current recipe": [CURRENT["rf_power_w"], CURRENT["pressure_mtorr"], cap_uni0["mean"], cap_uni0["cpk"], cap_rate0["mean"], cap_rate0["cpk"]],
    "new setpoint": [NEW["rf_power_w"], NEW["pressure_mtorr"], cap_uni1["mean"], cap_uni1["cpk"], cap_rate1["mean"], cap_rate1["cpk"]]},
    index=["RF power (W)", "pressure (mTorr)", "non-uniformity mean (%)", "non-uniformity Cpk",
           "rate mean (nm/min)", "rate Cpk"]).round(2))

# %% [markdown]
# <div class="howto"><b>How to read it.</b> In (a), the old recipe sits in the corner of the window, on the blue
# line where the rate reaches its floor and near the orange line where uniformity reaches its limit. The new setpoint lies well inside the green region, so normal drift
# in power or pressure does not push the film out of spec. The new setpoint is checked by 60 real runs on the
# simulated tool, not taken from the fitted equation: (b) shows the uniformity before and after, against the
# limit.</div>
#
# ## Control
#
# An improvement without a control plan fades. The plan that ships with the new setpoint:
#
# 1. **Locked recipe:** changes only through change control with re-qualification.
# 2. **Control charts** on both properties, with limits frozen on the 60 confirmation runs.
# 3. **Run-to-run control** may trim RF power only inside the green window mapped above.
# 4. **Reaction plan:** an alarm starts the 8D path, beginning with containment.

# %%
ch = spc.imr_chart(conf["nonuniformity_pct"], baseline_n=60)
print(f"control chart for non-uniformity: centre {ch['center']:.2f} %, upper control limit "
      f"{ch['ucl']:.2f} %, specification limit {NONUNI_USL} %")

# %% [markdown]
# <div class="howto"><b>How to read it.</b> The upper control limit lies below the specification limit, so the
# chart alarms on a change in the process before a wafer is out of spec.</div>
