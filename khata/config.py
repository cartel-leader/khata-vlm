"""Load a yaml config and apply key=value overrides from the command line."""
import glob

import yaml


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node[p]
        # A typo such as train.batchsize=4 should fail here, not be silently ignored.
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = yaml.safe_load(value)
    return cfg


def find(pattern):
    """The first path that matches, or None if no path was given."""
    if pattern is None:
        return None
    paths = sorted(glob.glob(pattern, recursive=True))
    if not paths:
        raise FileNotFoundError(pattern)
    return paths[0]
