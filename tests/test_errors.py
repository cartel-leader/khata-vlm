import pytest

from khata.data.dataset import make_example
from khata.eval.errors import KINDS, first_mistake

RIGHT = ("<think>Rice 2x100=200; Dal 1kg 3x50=150; 200+150=350; CGST 2.5%=8.75; 8.75+8.75=17.50; "
         "350+17.50=367.50; printed 387.50; 387.50-367.50=20</think><answer>overcharged by 20</answer>")


@pytest.mark.parametrize(("old", "new", "reason"), [
    ("Rice 2x100=200", "Rice 3x100=300", "quantity"),
    ("Dal 1kg 3x50=150", "Dal 1kg 3x60=180", "rate"),
    ("Dal 1kg 3x50=150", "Dal 1kg 3x50=160", "product"),
    ("Dal 1kg 3x50=150; ", "", "number of items"),
    ("200+150=350", "200+150=340", "adding"),
    ("200+150=350", "200+160=360", "number copied wrongly"),
    ("CGST 2.5%=8.75", "CGST 9%=31.50", "GST rate"),
    ("CGST 2.5%=8.75", "CGST 2.5%=8.57", "GST amount"),
    ("printed 387.50", "printed 378.50", "printed total"),
    ("387.50-367.50=20", "387.50-367.50=30", "difference"),
    ("by 20", "by 30", "answer does not follow"),
])
def test_first_mistake_is_named(old, new, reason):
    assert first_mistake(RIGHT, RIGHT.replace(old, new)) == reason
    assert reason in KINDS


def test_only_the_first_mistake_counts():
    wrong = RIGHT.replace("200+150=350", "200+150=340").replace("350+17.50=367.50", "340+17.50=357.50")
    assert first_mistake(RIGHT, wrong) == "adding"


def test_a_skipped_item_is_not_called_a_misread_quantity():
    assert first_mistake(RIGHT, RIGHT.replace("Rice 2x100=200; ", "")) == "number of items"


def test_a_wrong_name_is_not_the_reason():
    wrong = RIGHT.replace("Rice", "Raita").replace("387.50-367.50=20", "387.50-367.50=10")
    assert first_mistake(RIGHT, wrong) == "difference"


def test_an_answer_without_working_is_named():
    assert first_mistake(RIGHT, "<answer>correct</answer>") == "no working"


def test_real_solutions_have_no_mistake_in_them():
    for i in range(50):
        text = make_example("test", i, "audit", with_image=False)["response"]
        assert first_mistake(text, text) == "answer does not follow"  # nothing before the answer
