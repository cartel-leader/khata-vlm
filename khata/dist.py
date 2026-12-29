"""Small helpers so the same code runs on one device or on several GPUs (started by torchrun)."""
import os

import torch
import torch.distributed as dist


def setup():
    """Returns rank, number of processes and this process's device."""
    if "RANK" not in os.environ:
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        return 0, 1, torch.device(name)
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    return dist.get_rank(), dist.get_world_size(), device


def total(value, device):
    """Sum of a number over all processes."""
    if not dist.is_initialized():
        return value
    x = torch.tensor(float(value), device=device)
    dist.all_reduce(x)
    return x.item()


def wait():
    """Hold every process here until all of them have arrived."""
    if dist.is_initialized():
        dist.barrier()


def gather(rows):
    """Join the lists of all processes. Every process gets the full list."""
    if not dist.is_initialized():
        return rows
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, rows)
    return [r for part in parts for r in part]
