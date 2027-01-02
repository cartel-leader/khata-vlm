import json

import pytest

from khata.eval.compare import changes, difference, load_hits, mean_over_seeds, summary


def run(*right, n=100):
    """n compute questions. The given ones are answered right."""
    return {("compute", f"test-{i}"): float(i in right) for i in range(n)}


def test_answers_on_disk_are_checked_again(tmp_path):
    rows = [{"id": "test-0", "kind": "read", "gold": "50", "output": "<answer>50</answer>"},
            {"id": "test-0", "kind": "compute", "gold": "50", "output": "<answer>60</answer>"}]
    (tmp_path / "answers_test.jsonl").write_text("\n".join(map(json.dumps, rows)))
    # The two questions share a bill, so the type must be part of the key.
    assert load_hits(tmp_path, "test") == {("read", "test-0"): 1.0, ("compute", "test-0"): 0.0}


def test_summary_averages_the_seeds():
    s = summary([run(*range(80)), run(*range(60))])["sums"]
    assert (s["accuracy"], s["seeds"], s["n"]) == (0.7, [0.8, 0.6], 100)
    assert s["ci95"][0] < 0.7 < s["ci95"][1]


def test_pairs_find_a_gap_that_two_separate_intervals_would_miss():
    a, b = [run(*range(60))], [run(*range(50))]  # a gets the same questions right, and 10 more
    d = difference(a, b, ("compute",))
    assert d["gap"] == 0.1 and d["ci95"][0] > 0
    assert summary(a)["sums"]["ci95"][0] < summary(b)["sums"]["ci95"][1]  # these overlap
    same = difference(a, a, ("compute",))
    assert same == {"gap": 0.0, "ci95": [0.0, 0.0]}


def test_fixed_and_broken_are_counted_per_seed():
    start, first, second = run(*range(50)), run(*range(10, 70)), run(*range(50))
    # The first seed fixed 20 and broke 10, the second changed nothing.
    assert changes([first, second], [start], ("compute",)) == {"asked": 100, "fixed": 10, "broken": 5}


def test_different_questions_cannot_be_compared():
    with pytest.raises(ValueError, match="same questions"):
        difference([run(n=100)], [run(n=99)], ("compute",))
    with pytest.raises(ValueError, match="same questions"):
        mean_over_seeds([run(n=100), run(n=99)])
