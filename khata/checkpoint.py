"""Save and resume training. Free GPU sessions can stop at any time."""
import os
from pathlib import Path

import torch


def _rng_state():
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state):
    torch.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(out_dir, step, keep=2, **objects):
    """objects: anything with a state_dict, e.g. model=, optimizer=, scaler=."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {name: obj.state_dict() for name, obj in objects.items()}
    payload.update(step=step, rng=_rng_state())

    # Write to a temp file, then rename. If we are killed mid-write,
    # the previous checkpoint is still intact.
    path = out_dir / f"step_{step:07d}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)

    for old in sorted(out_dir.glob("step_*.pt"))[:-keep]:
        old.unlink()
    return path


def load_latest(out_dir, map_location="cpu", **objects):
    """Restore the newest checkpoint in place. Returns the step to continue from (0 if none)."""
    files = sorted(Path(out_dir).glob("step_*.pt"))
    if not files:
        return 0
    payload = torch.load(files[-1], map_location=map_location, weights_only=True)
    for name, obj in objects.items():
        obj.load_state_dict(payload[name])
    _set_rng_state({k: ([t.cpu() for t in v] if isinstance(v, list) else v.cpu())
                    for k, v in payload["rng"].items()})
    return payload["step"]


def save_weights(model, path):
    """Only the weights, in 16-bit: about 0.5 GB instead of 2.7 GB with the optimizer."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, tmp)
    os.replace(tmp, path)


def load_weights(model, path):
    """Copies into the model's own 32-bit weights."""
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
