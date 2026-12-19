#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "contrastive-rl-pytorch",
#     "einops>=0.8.2",
#     "ema-pytorch>=0.8.3",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2.0",
#     "numpy",
#     "pillow",
#     "supermimic-pytorch>=0.2.0",
#     "torch>=2.5",
#     "torch-einops-utils>=0.2.10",
#     "tqdm",
#     "vit-pytorch>=1.27.1",
#     "x-mlps-pytorch>=0.7.2",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

"""Backward-compatible MicroDuck entrypoint for generalized `web_apartment.py`."""

from __future__ import annotations

import functools
import fire

import web_apartment as _impl
from web_apartment import *  # noqa: F401, F403

main = functools.partial(_impl.main, robot = 'microduck')


def __getattr__(name: str):
    return getattr(_impl, name)


if __name__ == '__main__':
    fire.Fire(main)
