"""The head a run trained, read from its ``cli_arguments.json`` (torch-free, so the GUI uses it too).

deeptune.py records the head flags as given: null when the user left them out (infer.py then applies the same
defaults, 2 and 1000). Since H1 it also records the head actually built, as ``effective_added_layers`` /
``effective_embed_size``, so a reader never has to guess. :func:`recorded_head` gives the flags when they were given,
else the recorded effective head, else the defaults (runs made before H1).
"""
from __future__ import annotations

DEFAULT_ADDED_LAYERS = 2
DEFAULT_EMBED_SIZE = 1000


def recorded_head(cli_args: dict) -> tuple[int, int]:
    """``(added_layers, embed_size)`` to rebuild a run's model with."""
    def first(*keys, default):
        for k in keys:
            v = cli_args.get(k)
            if isinstance(v, int) and not isinstance(v, bool):
                return v
        return default
    added = first('added_layers', 'effective_added_layers', default=DEFAULT_ADDED_LAYERS)
    embed = first('embed_size', 'effective_embed_size', default=DEFAULT_EMBED_SIZE)
    return added, embed
