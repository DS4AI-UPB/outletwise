"""A quick tour of outletwise.

Part 1 reproduces the toy example of the paper, where the two estimands point in opposite directions.
Part 2 runs the full workflow on simulated clusters with the shape of a typical study: many clusters in one
group, a few more dispersed ones in the other, and cluster sizes spanning orders of magnitude. The clusters here
are news outlets and the units articles; they could as well be hospitals and patients, or schools and students.
Part 3 writes the same analysis up as an audit page.
"""

import numpy as np
import pandas as pd

import outletwise as ow

# Part 1. The estimands can disagree in sign ---------------------------------------------------------------
toy = pd.DataFrame(
    {
        "outlet": ["a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4", "b5"],
        "group": ["A"] * 5 + ["B"] * 5,
        "n": [10_000, 500, 500, 500, 500, 1_000, 1_000, 1_000, 1_000, 1_000],
        "k": [2_000, 250, 250, 250, 250, 350, 350, 350, 350, 350],
    }
)
c = ow.OutletCounts.from_frame(toy, group_b="B")
print(f"pooled difference:          {c.pooled_difference():+.3f}")  # +0.100: B's content covers the topic more
print(f"cluster-average difference: {c.mean_difference():+.3f}")  # -0.090: B's average outlet covers it less

# Part 2. A full outlet-level analysis -------------------------------------------------------------------
rng = np.random.default_rng(7)
groups = ["established"] * 21 + ["listed"] * 10
n = np.round(np.exp(rng.normal(7, 1.5, 31))).astype(int) + 20  # volumes over ~3 orders of magnitude
p = np.r_[rng.beta(20, 60, 21), rng.beta(2, 5, 10)]  # listed outlets: same scale, far more dispersed
df = pd.DataFrame({"outlet": [f"o{i}" for i in range(31)], "group": groups, "n": n, "k": rng.binomial(n, p)})
c = ow.OutletCounts.from_frame(df, group_b="listed")

# The primary test of the outlet-average difference, and the interval that inverts it
res = ow.studentized_permutation_test(c, statistic="mean")
lo, hi = ow.shift_interval(c, studentized=True)
print(f"\ncluster-average difference {res['diff']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}], p = {res['p']:.3f}")

# Does each candidate test hold its level under *this* design? And the calibrated p of the primary test
candidates = ow.candidate_tests(
    n_perm=999, wild_reps=999, names=("permutation_pooled", "permutation_mean", "studentized_mean")
)
check = ow.rejection_rates(c, candidates, sims=1000, observed={"studentized_mean": res["p"]})
for name in candidates:
    print(f"Type I error at .05, {name:<19} {check[f'size_{name}']:.3f}")
print(f"calibrated p = {check['pcal_studentized_mean']:.3f}")

# What a non-significant result rules out
mde = ow.group_mde(c, candidates["studentized_mean"])
print(f"minimum detectable difference (80% power): {mde['mde']:.2f}")

# How much of the variation between clusters the grouping accounts for
vp = ow.variance_partition(c)
print(
    f"share of the variation between clusters that the grouping accounts for: {vp['group_share']:.2f} "
    f"[{vp['group_share_low']:.2f}, {vp['group_share_high']:.2f}]"
)

# Part 3. The audit: the same analysis, its checks and charts on one HTML page -----------------------------
path = c.audit("quickstart_audit.html", cluster="outlet", unit="article")
print(f"\naudit written to {path}")
