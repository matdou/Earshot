"""Command line (earshot.cli): time parsing, the lattice around a claim, the claim verdict."""
import numpy as np

from earshot.cli import aircraft_line, claim_lattice, judge_claim, parse_time


def test_parse_time_accepts_unix_and_iso():
    assert parse_time("1752606305.5") == 1752606305.5
    assert parse_time("2025-07-15T19:05:05Z") == 1752606305.0
    assert parse_time("2025-07-15 19:05:05") == 1752606305.0  # no offset: UTC
    assert parse_time("2025-07-15T21:05:05+02:00") == 1752606305.0


def test_claim_lattice_contains_the_claim_and_counts_hypotheses():
    assert claim_lattice() == [(0.0, 0.0, 0.0)]
    lat = claim_lattice(250.0, 5.0)
    assert (0.0, 0.0, 0.0) in lat and len(lat) == 21 * 5
    assert max(np.hypot(x, y) for x, y, _ in lat) <= 250.0 and max(abs(d) for _, _, d in lat) <= 5.0


def test_judge_claim_three_outcomes_and_the_price_of_tolerance():
    assert judge_claim(lambda dx, dy, d: (4.0, {}))["verdict"] == "supported"      # p = exp(-4) = 0.018
    assert judge_claim(lambda dx, dy, d: (1.0, {}))["verdict"] == "undetermined"
    assert judge_claim(lambda dx, dy, d: (-4.0, {}))["verdict"] == "contradicted"
    j = judge_claim(lambda dx, dy, d: (4.0, {}), 250.0, 5.0)  # 105 hypotheses: 4.0 is no longer enough
    assert j["verdict"] == "undetermined" and j["n_hypotheses"] == 105 and j["p_value"] == 1.0
    j = judge_claim(lambda dx, dy, d: (12.0 - abs(dx) / 50.0, {"k": dx}), 250.0, 5.0)
    assert j["verdict"] == "supported" and j["offset"][0] == 0.0 and j["details"] == {"k": 0.0}


def test_aircraft_line_reads_the_score_details():
    line = aircraft_line(dict(found=["C172:a3f348@1742m z8.2+0s", ":a1@600m z5.0+2s"], missed=1, jets="2.0/5"))
    assert "heard where predicted: 2" in line and "C172 at 1.7 km" in line and "unknown type at 0.6 km" in line
    assert "not heard: 1" in line and "2 (of 5 jets passing)" in line


def test_rank_pvalue_counts_wrong_times_and_places():
    from earshot.cli import rank_pvalue
    # a claim that nothing wrong matches: the smallest p the pool allows
    r = rank_pvalue(lambda dx, dy, dt: 0.0, 5.0, k=40)
    assert r["p"] == 1 / 41 and r["p_time"] == r["p_place"] == 1 / 41
    # wrong places fit as well (an aircraft heard from everywhere nearby): the place pool decides
    r = rank_pvalue(lambda dx, dy, dt: 6.0 if dt == 0.0 else 0.0, 5.0, k=40)
    assert r["p_time"] == 1 / 41 and r["p_place"] == 1.0 and r["p"] == 1.0
    # unrelated recording: the claim is one more draw, p is uniform (about 5 % of claims get p <= 0.05)
    rng = np.random.default_rng(0)
    ps = [rank_pvalue(lambda dx, dy, dt: rng.normal(), rng.normal(), k=40, seed=i)["p"] for i in range(400)]
    assert np.mean(np.array(ps) <= 0.05) < 0.08
