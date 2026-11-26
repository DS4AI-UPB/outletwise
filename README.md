<div align="center">

<img src="docs/img/logo.svg" width="512" alt="outletwise">

### Cluster-Level Inference for Comparing Two Groups of Clusters

Ana-Maria Luisa Mocanu, Ciprian-Octavian Truică, Elena-Simona Apostol

[![CI](https://github.com/DS4AI-UPB/outletwise/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DS4AI-UPB/outletwise/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Where it applies](#where-it-applies) • [Installation](#installation) • [Quick start](#quick-start) •
[Audit and figures](#audit-and-figures) • [What to use when](#what-to-use-when) • [API](#api) • [Citation](#citation)

</div>

## Overview

Many studies compare two groups whose members are **clusters of units**: teaching and community hospitals and
their patients, schools in and out of a programme and their students, treated and control plots and their
seedlings, exposed and unexposed litters and their pups, reliable and unreliable news outlets and their articles.
The group varies only **between clusters**, so a dozen clusters with thousands of units each carry little more
information than a dozen clusters do. Pooling the units and testing them as if they were independent overstates
the evidence, often by orders of magnitude.

**outletwise** makes three choices that such comparisons usually leave implicit, and checks them:

1. **The estimand.** The *pooled* difference describes what each group produces, weighting clusters by size; the
   *cluster-average* difference asks whether the typical cluster differs. The two can point in opposite directions
   when large clusters are atypical.
2. **The test.** With few clusters of unequal size and spread, common tests (including the plain permutation test
   with the cluster as the unit) reject true null hypotheses far more often than they claim. Studentized tests
   restore control, and outletwise checks any test **by simulation under your own design**.
3. **What null results rule out.** Minimum detectable effects, equivalence tests, and the share of the variation
   between clusters that the grouping accounts for.

It then writes an **audit**: one HTML page (and figures for papers) that reports the comparison, the checks, and
what to watch out for in plain language.

Everything runs from **cluster-level counts**, one row per cluster, so you can check a study without sharing
individual records: no patient files, student records or article texts. The methods are those of
cluster-randomized trials (cluster-average vs. individual-average estimands) and randomization inference (the
Behrens–Fisher problem). The package was first written for news outlets, hence its name, and the paper below
applies it to them; nothing in it is specific to news.

## Where it applies

Any comparison of two groups of clusters, where each cluster has `n` units and `k` of them have a property:

| Field | Cluster | Unit | Property (`k` of `n`) | Two groups |
|---|---|---|---|---|
| Health services research | hospital, ward, practice | patient | readmitted within 30 days | teaching vs. community |
| Cluster-randomized trials | clinic, village, school | participant | reached the outcome | intervention vs. control |
| Epidemiology, public health | district, care home | resident | vaccinated, infected | policy vs. no policy |
| Education | school, class | student | passed the exam | programme vs. comparison |
| Ecology, agriculture | plot, site, pond | seedling, animal | survived | treated vs. control |
| Toxicology, animal studies | litter, cage | pup, animal | malformed, responded | dose vs. vehicle |
| Laboratory science | well, plate, animal, donor | cell | marker positive | knockout vs. wild type |
| Sociology, political science | neighbourhood, region, interviewer | respondent | agrees | urban vs. rural |
| Media and misinformation | news outlet, account, website | article, post | covers a topic, negative tone | listed vs. established |

For a continuous measure per cluster (a mean blood pressure per clinic, a mean score per school) use
`studentized_permutation_values(x, is_b)`; for several measures at once, `outletwise.multivariate`.

## Installation

```bash
pip install git+https://github.com/DS4AI-UPB/outletwise
pip install "outletwise[plot] @ git+https://github.com/DS4AI-UPB/outletwise"   # with PDF/PNG figures
```

or, to work on the code:

```bash
git clone https://github.com/DS4AI-UPB/outletwise
cd outletwise
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

Every push to `main` and every pull request runs the same checks in [CI](.github/workflows/ci.yml): ruff and the
version check; the test suite on Linux and Windows with Python 3.11 to 3.14, and on Python 3.11 with the oldest
dependency versions that `pyproject.toml` allows; and a build of the package, installed without the plot extra and
tested from the sdist.

outletwise needs Python 3.11 or later and depends only on NumPy, pandas, SciPy, and scikit-learn. Figures need
matplotlib.

## Quick start

Give outletwise one row per cluster: its group, its number of units `n`, and how many of them have the property
`k`. `ClusterCounts` and `OutletCounts` are the same class.

```python
import pandas as pd
import outletwise as ow

df = pd.read_csv("hospitals.csv")                  # columns: hospital, type, patients, readmitted
c = ow.ClusterCounts.from_frame(df, group_b="teaching", cluster="hospital", group="type",
                                n="patients", k="readmitted")

c.pooled_difference()                              # what the groups produce (weighted by patients)
c.mean_difference()                                # how their typical hospitals differ
```

**The estimands can disagree in sign.** In the toy example of the paper, group B as a whole has the property more
often, while its average cluster has it less often:

```text
pooled difference:          +0.100
cluster-average difference: -0.090
```

**A full cluster-level analysis** tests the cluster-average difference, checks the candidate tests under the
observed design, and reports what a null result rules out:

```python
# The primary test and the interval that inverts it
res = ow.studentized_permutation_test(c, statistic="mean")
lo, hi = ow.shift_interval(c, studentized=True)

# Does each test hold its level under *this* design? (and the calibrated p of the primary test)
candidates = ow.candidate_tests(n_perm=999, wild_reps=999,
                                names=("permutation_pooled", "permutation_mean", "studentized_mean"))
check = ow.rejection_rates(c, candidates, sims=1000, observed={"studentized_mean": res["p"]})

# What a non-significant result rules out, and how much the grouping accounts for
mde = ow.group_mde(c, candidates["studentized_mean"])
vp = ow.variance_partition(c)
```

On 31 simulated clusters shaped like a typical study (21 in one group, 10 more dispersed in the other, sizes
spanning three orders of magnitude), [`examples/quickstart.py`](examples/quickstart.py) prints:

```text
cluster-average difference +0.030, 95% CI [-0.075, +0.140], p = 0.593
Type I error at .05, permutation_pooled  0.200
Type I error at .05, permutation_mean    0.162
Type I error at .05, studentized_mean    0.069
calibrated p = 0.577
minimum detectable difference (80% power): 0.17
share of the variation between clusters that the grouping accounts for: 0.00 [0.00, 0.31]

audit written to quickstart_audit.html
```

The plain permutation tests, although they keep the cluster as the unit, reject a true null in 16% to 20% of
datasets under this design; the studentized test stays close to 5%.

## Audit and figures

`analyze` runs the whole workflow once; `audit` turns it into a single self-contained HTML page (no external
files; white by default, `theme="dark"` for a dark page) with the headline numbers, **findings in plain
language**, charts and tables. Every chart has buttons that download it as a PNG or SVG image. Name your
clusters and units, and the page speaks your field's language:

```python
c.audit("audit.html", cluster="hospital", unit="patient")    # or a = c.analyze(...); ow.audit.write_audit(a, path)
```

<p align="center"><img src="docs/img/demo.gif" width="800" alt="The quick start running in a terminal, then the audit page it writes"></p>

The findings flag what usually goes unreported: estimands that disagree in sign, a single cluster that dominates
its group's units, unequal spread between the groups, tests that do not hold their level under your design (and
the calibrated p), a p value within Monte Carlo error of α, single clusters whose removal reverses the sign or
the conclusion, outlying clusters, and how many independent units the data are worth (the design effect).

For papers, `figures` writes every figure that applies into a folder, as **PDF by default** (vector, text kept as
text so it stays editable), or PNG and SVG:

```python
c.figures("figures", cluster="hospital", unit="patient")       # shares.pdf, volume.pdf, sizes.pdf, influence.pdf, power.pdf
c.figures("figures", format=["pdf", "png"], dpi=300)
```

<p align="center"><img src="docs/img/shares.png" width="620" alt="Each hospital's share by group, sized by its number of patients, with the cluster-average and pooled shares"></p>

Each figure is also a function of `outletwise.plot` (`shares`, `volume`, `sizes`, `influence`, `power`) that
returns matplotlib axes and takes `save="fig.pdf"`. Colours: `colors=["#264653", (231, 111, 81)]` on any call,
or `ow.set_colors(...)` once (group A first, then group B).

The analysis options (`statistic`, `alpha`, `n_perm`, `exact`, `sims`, `tests`, `power`, `sesoi` for an
equivalence margin, `seed`, ...) are the fields of `ow.Settings`; the same keywords work on `analyze`, `audit` and
`figures`.

## What to use when

| Question | Use | Why |
|---|---|---|
| Does the typical cluster differ between the groups? | `studentized_permutation_test(c, statistic="mean")` or `cr2_test(c, "mean")` (Welch) | Valid for equal means when the groups differ in size and spread |
| The same, with no Monte Carlo error near a threshold | `studentized_permutation_test(c, statistic="mean", exact=True)` | Enumerates all C(m, m_b) label assignments (44,352,165 for 21 and 10 clusters, a few seconds); falls back to random permutations above `max_exact` |
| What does each group produce as a whole? | `c.pooled_difference()`, reported as a description | Cluster-level tests of the pooled difference are liberal once cluster sizes are unequal |
| Does my test hold its level here? | `rejection_rates(c, candidate_tests(...))` | Simulates null datasets with your clusters' sizes and each group's own spread |
| No test holds its level | the calibrated p, `observed={...}` in `rejection_rates` | Valid to the extent that the beta-binomial model describes your clusters |
| My result is not significant | `group_mde`, `equivalence` | With ten clusters, only large differences are detectable |
| Does the grouping organize the clusters? | `variance_partition(c)` | The share of between-cluster variation the grouping accounts for, with its interval |
| Everything above, written up | `c.audit("audit.html")`, `c.figures("figures")` | One page with findings; figures for the paper |

In the simulation study of the paper (144 designs), the studentized permutation test of the cluster-average
difference rejected 2.7% to 7.3% of true nulls whenever one group's between-cluster variance was at most four
times the other's, and up to 10.2% at sixteen times. **Rank tests and mixed models answer other questions**:
Mann–Whitney compares distributions of cluster shares, and a mixed model with one random-intercept variance
estimates a conditional odds ratio, so neither tests the cluster-average difference.

> **Caveat.** Where one or two clusters of a group lie far above the rest, the studentized test and its
> alternatives can exceed their level, and the calibrated p, which assumes beta-distributed cluster shares, does
> not fully fix it. The audit flags such clusters; report those comparisons descriptively.

## API

| Task | Functions |
|---|---|
| Data | `ClusterCounts.from_frame(df, group_b, cluster=, group=, n=, k=)` (alias `OutletCounts`), `.from_arrays(k, n, is_b)`; `.pooled_difference()`, `.mean_difference()`, `.without(cluster)`, `.at_least(n)`, `.to_frame()` |
| Tests | `studentized_permutation_test` (with `exact=True`), `studentized_permutation_values`, `exact_studentized_p`, `permutation_test`, `cr2_test`, `wild_cluster_test`, `mann_whitney_shares`, `betabinomial_test`, `outletwise.betabinomial.betabinomial_bootstrap_test`, `outletwise.glmm.binomial_glmm` |
| Intervals | `shift_interval(c, studentized=True)`, `bootstrap_interval` |
| Checks under the observed design | `candidate_tests`, `rejection_rates`, `group_mde` |
| Null results | `minimum_detectable_effect`, `equivalence` |
| How much the grouping accounts for | `variance_partition`, `icc_binary`, `design_effect`, `effective_number`, `diagnostics` |
| Multiple testing | `holm`, `benjamini_hochberg` |
| Continuous cluster measures | `studentized_permutation_values(x, is_b)` |
| Many measures at once | `outletwise.multivariate`: `permanova`, `welch_wd`, `permdisp`, `mantel`, `clusterings` |
| Reports and figures | `analyze` / `.analyze()`; `.audit(path, cluster=, unit=, title=, colors=, theme="light")`; `.figures(outdir, format="pdf")`; `outletwise.plot`: `shares`, `volume`, `sizes`, `influence`, `power` |
| Simulation study | `outletwise.simstudy` |

Every difference is *group B minus group A*, where group B is the one named by `group_b`. Shares are proportions
between 0 and 1. Errors are subclasses of `ow.OutletwiseError` (and of `ValueError`, `KeyError` or `ImportError`).

## Reproducing the paper

The analyses of the article, which applies outletwise to Romanian news outlets (the corpus, the measurement with
language models, and the classifiers), are in [more-than-meets-the-label](https://github.com/DS4AI-UPB/more-than-meets-the-label), which
installs a pinned version of outletwise.

## Citation

If you use outletwise, please cite the article (GitHub's *Cite this repository* button gives the software
citation from [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{mocanu2026label,
  author = {Mocanu, Ana-Maria Luisa and
            Truic{\u{a}}, Ciprian-Octavian and
            Apostol, Elena-Simona},
  title  = {More Than Meets the Label: An Outlet-Level Framework for Estimands, Inference, and Evaluation in
            Source-Labeled News},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

outletwise is released under the [MIT License](LICENSE).