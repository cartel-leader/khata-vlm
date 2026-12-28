import pytest

from khata.config import load_config


def test_override_changes_value_and_type():
    cfg = load_config("configs/sft.yaml", ["train.batch_size=4", "seed=7"])
    assert cfg["train"]["batch_size"] == 4
    assert cfg["seed"] == 7


def test_typo_is_an_error():
    with pytest.raises(KeyError):
        load_config("configs/sft.yaml", ["train.batchsize=4"])
