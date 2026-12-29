import os
import sys
import time

import torch
import torch.multiprocessing as mp

import khata.train.sft
from khata.checkpoint import load_weights
from khata.data.collate import training_batch
from khata.data.dataset import make_example
from khata.model.backbones import tiny_lm, tiny_vision
from khata.model.vlm import KhataVLM
from khata.train.sft import Trainer, lr_scale
from tests.test_vlm import SIZE, CharTokenizer

CFG = {"batch_size": 2, "accumulate": 1, "connector_steps": 2, "max_steps": 6, "warmup_steps": 1,
       "lr": {"connector": 1e-3, "lm": 1e-3, "vision": 1e-3}, "clip": 1.0, "workers": 0,
       "log_every": 1, "eval_every": 3, "max_minutes": 10, "resume_from": None}
CPU = torch.device("cpu")


def trainer(out, rank=0, world=1, **changes):
    torch.manual_seed(0)
    model = KhataVLM(tiny_vision(), tiny_lm())
    return Trainer(model, CharTokenizer(), {**CFG, "out_dir": out, **changes}, CPU, rank, world,
                   size=SIZE)


def weights(t):
    return torch.cat([p.detach().flatten() for p in t.model.parameters()])


def test_learning_rate_shape():
    curve = [lr_scale(s, start=10, warmup=5, end=100) for s in range(101)]
    assert curve[:10] == [0.0] * 10          # frozen before its start
    assert curve[10:15] == sorted(curve[10:15]) and max(curve) == curve[14] > 0.98
    assert curve[14:] == sorted(curve[14:], reverse=True)
    assert abs(curve[-1] - 0.05) < 1e-9      # ends at the floor


def test_step_a_trains_only_the_connector(tmp_path):
    t = trainer(tmp_path, max_steps=2)
    before = {n: p.clone() for n, p in t.model.named_parameters()}
    t.fit()
    changed = {n.split(".")[0] for n, p in t.model.named_parameters() if not torch.equal(p, before[n])}
    assert changed == {"connector"}
    # Really frozen, not only a learning rate of 0: no gradients means less memory and time.
    assert not any(p.requires_grad for p in [*t.model.lm.parameters(), *t.model.vision.parameters()])


def test_step_b_trains_every_part(tmp_path):
    t = trainer(tmp_path, max_steps=4)
    before = {n: p.clone() for n, p in t.model.named_parameters()}
    t.fit()
    assert not [n for n, p in t.model.named_parameters() if torch.equal(p, before[n])]


def test_small_batches_add_up_to_one_big_batch(tmp_path):
    """A short answer in one batch and long ones in the other: tokens must still count equally."""
    rows = [make_example("train", 0, "read"), *(make_example("train", i, "audit") for i in (1, 2))]
    results = []
    for groups in ([rows], [rows[:1], rows[1:]]):
        t = trainer(tmp_path, connector_steps=0)
        t.set_lr(0)
        micro = [training_batch(g, CharTokenizer(), t.model.image_tokens, SIZE) for g in groups]
        loss, norm = t.train_step(t.wrap(0), micro)
        results.append((loss, norm))
    assert torch.allclose(torch.tensor(results[0]), torch.tensor(results[1]), rtol=1e-4)


def test_resumed_run_equals_unbroken_run(tmp_path):
    whole = trainer(tmp_path / "whole")
    assert whole.fit() == 6

    # max_minutes 0 stops after the first log, like a session that runs out of time.
    broken = trainer(tmp_path / "broken", log_every=4, max_minutes=0)
    assert broken.fit() == 4
    resumed = trainer(tmp_path / "new", resume_from=tmp_path / "broken")
    assert resumed.fit() == 6
    assert torch.allclose(weights(whole), weights(resumed), atol=1e-7)


def _worker(rank, folder):
    # Naming the local network interface avoids a slow host name lookup on macOS.
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    torch.set_num_threads(1)  # two processes would fight over the same cores
    torch.distributed.init_process_group("gloo", f"file://{folder}/meet", rank=rank, world_size=2)
    t = trainer(f"{folder}/two", rank, 2, batch_size=1)
    if rank == 0:  # a slow disk: the other process must wait for the files
        original = khata.train.sft.save_weights
        khata.train.sft.save_weights = lambda *a: (time.sleep(1), original(*a))
    t.fit()
    load_weights(t.model, t.out / "weights_000006.pt")
    torch.save(weights(t), f"{folder}/rank{rank}.pt")
    torch.distributed.destroy_process_group()


def test_two_gpus_equal_one_gpu_with_a_double_batch(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path),), nprocs=2)
    one = trainer(tmp_path / "one", batch_size=2)
    one.fit()
    a, b = (torch.load(tmp_path / f"rank{r}.pt") for r in (0, 1))
    assert torch.equal(a, b)
    # The files hold 16-bit weights, so round the single run the same way.
    assert torch.allclose(a, weights(one).half().float(), atol=2e-4)
