<div align="center">

<a href="https://ronlp-clarin.upb.ro/outletwise/outletwise.html"><img src="https://ronlp-clarin.upb.ro/outletwise/img/logo.svg" width="360" alt="outletwise"></a>

### Cluster-level inference for comparing two groups of clusters

Ana-Maria Luisa Mocanu, Ciprian-Octavian Truică, Elena-Simona Apostol

[![PyPI](https://img.shields.io/pypi/v/outletwise?label=PyPI)](https://pypi.org/project/outletwise/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/outletwise/)
[![CI](https://github.com/DS4AI-UPB/outletwise/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DS4AI-UPB/outletwise/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-usage%20guide-blue)](https://ronlp-clarin.upb.ro/outletwise/outletwise.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/DS4AI-UPB/outletwise/blob/main/LICENSE)

**[Documentation](https://ronlp-clarin.upb.ro/outletwise/outletwise.html)** •
[PyPI](https://pypi.org/project/outletwise/) •
[Paper](https://ronlp-clarin.upb.ro/outletwise/paper.html) •
[Example audit page](https://ronlp-clarin.upb.ro/outletwise/examples/hospitals_audit.html) •
[Quick start](#quick-start) • [What is inside](#what-is-inside) • [Citation](#citation) •
[Source](https://github.com/DS4AI-UPB/outletwise)

</div>

<p align="center"><img src="https://github.com/DS4AI-UPB/outletwise/raw/main/docs/img/demo.gif" width="760" alt="The quick-start script running in a terminal, then the audit page it writes"></p>

<p align="center">From the terminal to the audit page, with the <a href="https://github.com/DS4AI-UPB/outletwise/blob/main/examples/quickstart.py">quick-start script</a> of the repository.</p>

Many studies compare two groups whose members are **clusters of units**: teaching and community hospitals and
their patients, schools in and out of a programme and their students, treated and control plots and their
seedlings, reliable and unreliable news outlets and their articles. The group varies only **between clusters**,
so a dozen clusters with thousands of units each carry little more information than a dozen clusters do. Pooling
the units and testing them as if they were independent overstates the evidence, often by orders of magnitude.

**outletwise** runs the comparison where the evidence is, at the level of the cluster. From one row of counts
per cluster it gives:

- **Two estimands**, the pooled and the cluster-average difference, which can point in opposite directions.
- **A test built for few clusters of unequal size and spread**, the studentized permutation test, and a check of
  *any* test by simulation under your own design.
- **What a null result rules out**: minimum detectable effects, equivalence tests, and how much of the variation
  between clusters the grouping accounts for.
- **An audit**: one HTML page, and figures for papers, that report the comparison, the checks, and what to watch
  out for in plain language.

No individual records are needed (no patient files, student records or article texts), so a study can be checked
from a table of counts.

## Install

```bash
pip install outletwise
pip install "outletwise[plot]"     # with matplotlib, for PDF, PNG and SVG figures
```

outletwise needs Python 3.11 or later and depends only on NumPy, pandas, SciPy and scikit-learn.

## Quick start

Give outletwise one row per cluster: its group, its number of units `n`, and how many of them have the
property, `k`.

### The two estimands can disagree in sign

```python
import pandas as pd
import outletwise as ow

toy = pd.DataFrame({
    "cluster": ["a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4", "b5"],
    "group":   ["A"] * 5 + ["B"] * 5,
    "n":       [10_000, 500, 500, 500, 500] + [1_000] * 5,   # units per cluster
    "k":       [2_000, 250, 250, 250, 250] + [350] * 5,      # units with the property
})
c = ow.ClusterCounts.from_frame(toy, group_b="B", cluster="cluster")

print(f"pooled difference:          {c.pooled_difference():+.3f}")
print(f"cluster-average difference: {c.mean_difference():+.3f}")
```

```text
pooled difference:          +0.100
cluster-average difference: -0.090
```

Group B as a whole has the property more often, while its typical cluster has it less often: the one large
cluster of group A is unlike its other four. The *pooled* difference describes what each group produces; the
*cluster-average* difference asks whether the typical cluster differs.

### A full analysis in one call

[`hospitals.csv`](https://ronlp-clarin.upb.ro/outletwise/examples/hospitals.csv) holds 24 simulated hospitals,
16 community and 8 teaching, with their patients and how many were readmitted within 30 days. `analyze` tests the
cluster-average difference, checks the candidate tests under this design, and reports what a null result rules
out. It takes a few seconds.

```python
df = pd.read_csv("https://ronlp-clarin.upb.ro/outletwise/examples/hospitals.csv")
c = ow.ClusterCounts.from_frame(df, group_b="teaching", cluster="hospital",
                                group="type", n="patients", k="readmitted")

a = c.analyze(cluster="hospital", unit="patient")

lo, hi = a.interval
print(f"cluster-average difference {a.estimate:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
print(f"p = {a.p:.3f}, calibrated p = {a.calibrated_p:.3f}")
for test in a.settings.tests:
    print(f"type I error at .05, {test:<19} {a.size(test)[0]:.3f}")
print(f"minimum detectable difference (80% power): {a.mde['mde']:.2f}")
```

```text
cluster-average difference -0.012, 95% CI [-0.065, +0.044]
p = 0.677, calibrated p = 0.678
type I error at .05, studentized_mean    0.076
type I error at .05, permutation_pooled  0.260
type I error at .05, permutation_mean    0.162
type I error at .05, cr2_mean            0.064
type I error at .05, mann_whitney        0.124
minimum detectable difference (80% power): 0.10
```

The plain permutation tests keep the hospital as the unit, yet under this design they reject a true null in 16%
to 26% of simulated datasets, and Mann–Whitney in 12%. The studentized test (7.6%) and Welch's test (6.4%) are
far closer to the nominal 5%, and the calibrated p accounts for what remains. With 8 teaching hospitals, only a
difference of about ten percentage points would be detected with 80% power.

Each step is also a function of its own: see [What is inside](#what-is-inside).

## The audit page

```python
c.audit("audit.html", cluster="hospital", unit="patient",
        title="Readmissions: teaching vs community")
```

`audit` writes the same analysis as one self-contained HTML page: the headline numbers, **findings in plain
language**, charts with buttons that download them as PNG or SVG, and tables. Name your clusters and units, and
the page speaks your field's language. Below is the top of the page for the hospitals;
[open the whole page](https://ronlp-clarin.upb.ro/outletwise/examples/hospitals_audit.html).

<p align="center"><a href="https://ronlp-clarin.upb.ro/outletwise/examples/hospitals_audit.html"><img src="https://ronlp-clarin.upb.ro/outletwise/examples/audit.png" width="760" alt="The top of the audit page for the hospitals: six headline numbers, then findings in plain language, with notes in blue and checks in amber"></a></p>

The findings flag what usually goes unreported: estimands that disagree in sign, a single cluster that dominates
its group's units, unequal spread between the groups, tests that do not hold their level under your design, a
p value within Monte Carlo error of α, single clusters whose removal reverses the sign or the conclusion,
outlying clusters, and how many independent units the data are worth (the design effect).

## Figures for papers

```python
# shares, volume, sizes, influence and power, one file each
c.figures("figures", cluster="hospital", unit="patient")
```

`figures` writes every figure that applies into a folder, as PDF by default (vector, with the text kept as text,
so it stays editable), or as PNG and SVG. Each figure is also a function of `outletwise.plot` that returns
matplotlib axes. Figures need the `plot` extra.

<p align="center"><img src="https://ronlp-clarin.upb.ro/outletwise/examples/sizes.png" width="640" alt="Bar chart of the type I error of five tests under the hospitals' design: the plain permutation tests and Mann–Whitney are far above the 5% line"></p>

<p align="center"><img src="https://ronlp-clarin.upb.ro/outletwise/examples/shares.png" width="640" alt="Each hospital's share of readmitted patients by group, sized by its number of patients, with the cluster-average and pooled shares of each group"></p>

## What is inside

| Topic | What it gives you | Guide |
|---|---|---|
| Estimands | The pooled and the cluster-average difference: `c.pooled_difference()`, `c.mean_difference()` | [First comparison](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#start) |
| Tests | `studentized_permutation_test`, the primary test (`exact=True` enumerates every assignment of the labels, 735,471 for the hospitals); `cr2_test` (Welch's test with the CR2 cluster-robust variance), `permutation_test`, `wild_cluster_test`, `mann_whitney_shares`, `betabinomial_test`, `outletwise.glmm.binomial_glmm` | [Tests](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#tests) |
| Intervals | `shift_interval`, which inverts the permutation test; `bootstrap_interval`, which resamples the clusters | [Intervals](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#intervals) |
| Checks under your design | `candidate_tests`, `rejection_rates`: the type I error of each test in null datasets simulated with your clusters' sizes and each group's own spread, and the calibrated p | [Checks](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#checks) |
| Null results | `group_mde`, `minimum_detectable_effect`, `equivalence` | [Null results](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#null) |
| What the grouping accounts for | `variance_partition`, `icc_binary`, `design_effect`, `diagnostics` | [Grouping](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#grouping) |
| Other kinds of data | One continuous measure per cluster: `studentized_permutation_values(x, is_b)`. Several measures at once: `outletwise.multivariate` (`permanova`, `welch_wd`, `permdisp`, `mantel`). Several outcomes: `holm`, `benjamini_hochberg` | [Continuous measures](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#values), [many measures](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#multivariate), [multiple testing](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#effects) |
| Workflow and reports | `analyze`, `Settings`, `.audit()`, `.figures()`, `outletwise.plot` | [Workflow](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#analysis), [audit](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#audit), [figures](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#figures) |
| Simulation study | `outletwise.simstudy`: the designs and scenarios of the paper | [Simulation study](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#simstudy) |

[What to use when](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#when) maps questions to functions, and
[API at a glance](https://ronlp-clarin.upb.ro/outletwise/outletwise.html#api) lists everything. Every difference
is *group B minus group A*, where group B is the one named by `group_b`; shares are proportions between 0 and 1.

### How far the tests hold

In the simulation study of the paper (144 designs), the studentized permutation test of the cluster-average
difference rejected 2.7% to 7.3% of true nulls whenever one group's between-cluster variance was at most four
times the other's, and up to 10.2% at sixteen times. **Rank tests and mixed models answer other questions**:
Mann–Whitney compares distributions of cluster shares, and a mixed model with one random-intercept variance
estimates a conditional odds ratio, so neither tests the cluster-average difference.

> **Caveat.** Where one or two clusters of a group lie far above the rest, the studentized test and its
> alternatives can exceed their level, and the calibrated p, which assumes beta-distributed cluster shares, does
> not fully fix it. The audit flags such clusters; report those comparisons descriptively.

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

The methods are those of cluster-randomized trials (cluster-average vs. individual-average estimands) and of
randomization inference (the Behrens–Fisher problem). The package was first written for news outlets, hence its
name, and the paper below applies it to them; nothing in it is specific to news.

## Documentation

- **[Usage guide](https://ronlp-clarin.upb.ro/outletwise/outletwise.html)**: every function of the package with
  an example and the output it produces, one topic per page, with a search box over all of them.
- **Example files**: [`hospitals.csv`](https://ronlp-clarin.upb.ro/outletwise/examples/hospitals.csv) and
  [the audit page written from it](https://ronlp-clarin.upb.ro/outletwise/examples/hospitals_audit.html).
- **Reproducing the paper**: the analyses of the article, which applies outletwise to Romanian news outlets, are
  in [more-than-meets-the-label](https://github.com/DS4AI-UPB/more-than-meets-the-label), which installs a pinned
  version of outletwise.
- **Questions and bugs**: the [issue tracker](https://github.com/DS4AI-UPB/outletwise/issues).

## Citation

If you use outletwise, please cite the article. The software citation is in
[`CITATION.cff`](https://github.com/DS4AI-UPB/outletwise/blob/main/CITATION.cff).

```bibtex
@article{mocanu2026label,
  author = {Mocanu, Ana-Maria Luisa and
            Truic{\u{a}}, Ciprian-Octavian and
            Apostol, Elena-Simona},
  title  = {More Than Meets the Label: An Outlet-Level Framework for Estimands,
            Inference, and Evaluation in Source-Labeled News},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## Contributing and license

Contributions are welcome:
[CONTRIBUTING.md](https://github.com/DS4AI-UPB/outletwise/blob/main/CONTRIBUTING.md) has the development
install and the guidelines for pull requests. outletwise is released under the
[MIT License](https://github.com/DS4AI-UPB/outletwise/blob/main/LICENSE).
