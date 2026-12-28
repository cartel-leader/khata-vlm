import pytest

from scripts.baseline import as_our_format


@pytest.mark.parametrize(("text", "kind", "expected"), [
    ("60000 + 5455 = 65455.", "read", "60000"),
    ("The rate of Milk 500ml is 40.", "read", "40"),
    ("2 x 180 = 360, so the total is 1,050.50", "compute", "1,050.50"),
    ("The bill is incorrect. Overcharged by Rs. 50.", "audit", "overcharged by 50"),
    ("This bill is not correct.", "audit", "not correct"),
    ("Yes, the bill is correct.", "audit", "correct"),
])
def test_baseline_text_is_read_generously(text, kind, expected):
    assert as_our_format(text, kind) == f"<answer>{expected}</answer>"
