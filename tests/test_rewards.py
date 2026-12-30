import pytest

from khata.train.rewards import reward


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
