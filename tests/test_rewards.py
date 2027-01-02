import pytest

from khata.data.bill import Bill, Item
from khata.data.dataset import make_example
from khata.train.rewards import reward, right_lines, step_reward


@pytest.mark.parametrize(("answer", "kind", "gold", "expected"), [
    ("1050.50", "compute", "1050.50", 1.0),
    ("1050", "compute", "1050.50", 0.1),
    ("overcharged by 50", "audit", "overcharged by 50", 1.0),
    ("overcharged by 60", "audit", "overcharged by 50", 0.2),
    ("undercharged by 50", "audit", "overcharged by 50", 0.1),
    ("correct", "audit", "correct", 1.0),
    ("maybe", "audit", "correct", 0.0),
])
def test_reward(answer, kind, gold, expected):
    assert reward(f"<think>1+1=2</think><answer>{answer}</answer>", kind, gold) == expected
    # Naming several answers must not collect the reward of the best one.
    assert reward(f"<answer>{answer}</answer><answer>{gold}</answer>", kind, gold) == 0.0


@pytest.mark.parametrize("kind", ["read", "find", "compute", "audit"])
def test_line_checker_accepts_every_worked_solution(kind):
    for i in range(60):
        e = make_example("train", i, kind, with_image=False)
        lines = e["response"].count("; ") + 1 if "<think>" in e["response"] else 0
        assert step_reward(e["response"], kind, e["answer"], e["bill"], lines) == 1.0


def test_line_checker_finds_the_wrong_line():
    bill = Bill("Shop", 1, "01/01/2025", 5, [Item("Tea", 2, 5000, 10000), Item("Jam", 1, 3000, 3000)])
    lines = ["Tea 2x50=100", "Jam 1x30=30", "100+30=130", "CGST 2.5%=3.25", "3.25+3.25=6.50", "130+6.50=136.50"]
    assert right_lines(lines, bill) == [True] * 6
    assert right_lines(["Tea 2x60=120", "Jam 1x30=30", "120+30=150"], bill) == [False, True, True]
    assert right_lines(["Tea 2x50=100", "Jam 1x30=30", "100+30=140"], bill) == [True, True, False]
    assert right_lines(["Tea 2x50=100", "100+77=177"], bill) == [True, False]  # where does 77 come from?


def test_filler_lines_do_not_pay():
    bill = Bill("Shop", 1, "01/01/2025", 0, [Item("Tea", 2, 5000, 10000), Item("Jam", 1, 3000, 3000)])
    def score(lines, answer):
        return step_reward(f"<think>{'; '.join(lines)}</think><answer>{answer}</answer>", "compute", "130", bill, 3)
    full = ["Tea 2x50=100", "Jam 1x30=30", "100+30=130"]
    assert score(full, "130") == 1.0
    assert score(full * 3, "130") < score(full[:2], "130") < 1.0
    assert score(full, "999") < score([], "130")  # a right answer always beats a wrong one
