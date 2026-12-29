"""A run that is killed and resumed must end with the same weights as one that never stopped."""
import signal
import subprocess
import sys

import torch

from khata.checkpoint import load_latest, save_checkpoint

STEPS, SAVE_EVERY, KILL_AT = 40, 10, 25


def train(out_dir, kill_at=None):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    start = load_latest(out_dir, model=model, opt=opt)
    for step in range(start, STEPS):
        if step == kill_at:
            signal.raise_signal(signal.SIGKILL)
        x = torch.randn(16, 4)
        loss = (model(x) - x.sum(1, keepdim=True)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % SAVE_EVERY == 0:
            save_checkpoint(out_dir, step + 1, model=model, opt=opt)
    return start, model.state_dict()


def test_kill_and_resume_matches_uninterrupted(tmp_path):
    _, expected = train(tmp_path / "full")

    code = f"from tests.test_checkpoint import train; train({str(tmp_path / 'cut')!r}, {KILL_AT})"
    proc = subprocess.run([sys.executable, "-c", code], check=False)
    assert proc.returncode == -signal.SIGKILL

    start, resumed = train(tmp_path / "cut")
    assert start == 20  # last save before the kill at step 25
    for name in expected:
        assert torch.equal(expected[name], resumed[name]), name


def test_half_written_file_is_ignored_and_old_ones_removed(tmp_path):
    model = torch.nn.Linear(2, 2)
    for step in (1, 2, 3):
        save_checkpoint(tmp_path, step, model=model)
    (tmp_path / "step_0000004.tmp").write_bytes(b"broken")
    assert load_latest(tmp_path, model=model) == 3
    assert len(list(tmp_path.glob("*.pt"))) == 2
