"""The public API: estimands, the primary test and the check under the observed design."""

import numpy as np
import pandas as pd
import pytest

import outletwise as ow


@pytest.fixture
def toy():
    """The toy example of the paper (Section 3.1): the two estimands disagree in sign."""
    return pd.DataFrame(
        {
            "outlet": [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)],
            "group": ["A"] * 5 + ["B"] * 5,
            "n": [10_000, 500, 500, 500, 500] + [1_000] * 5,
            "k": [2_000, 250, 250, 250, 250] + [350] * 5,
        }
    )


def test_estimands_can_disagree_in_sign(toy):
    c = ow.OutletCounts.from_frame(toy, group_b="B")
    assert c.pooled_difference() == pytest.approx(0.10)
    assert c.mean_difference() == pytest.approx(-0.09)


def test_group_b_names_the_second_group(toy):
    c = ow.OutletCounts.from_frame(toy, group_b="A")
    assert c.mean_difference() == pytest.approx(0.09)
    with pytest.raises(TypeError):
        ow.OutletCounts.from_frame(toy)


def test_primary_test_and_check_under_the_design():
    rng = np.random.default_rng(7)
    n = np.round(np.exp(rng.normal(7, 1.5, 31))).astype(int) + 20
    p = np.r_[rng.beta(20, 60, 21), rng.beta(2, 5, 10)]
    c = ow.OutletCounts.from_arrays(rng.binomial(n, p), n, np.r_[np.zeros(21), np.ones(10)].astype(bool))
    res = ow.studentized_permutation_test(c, n_perm=999, statistic="mean")
    assert 0 < res["p"] <= 1
    lo, hi = ow.shift_interval(c, n_perm=999, studentized=True)
    assert lo < res["diff"] < hi
    which = ow.candidate_tests(n_perm=199, wild_reps=199, names=("studentized_mean",))
    check = ow.rejection_rates(c, which, sims=50, observed={"studentized_mean": res["p"]})
    assert 0 <= check["size_studentized_mean"] <= 1
    assert 0 < check["pcal_studentized_mean"] <= 1
