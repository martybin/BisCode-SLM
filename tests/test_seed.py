"""Seed helper covers the libraries that are already installed."""

from __future__ import annotations

import torch

from bistuncoder.utils.seed import set_seed


def test_set_seed_repeats_cpu_draws():
    set_seed(42)
    first = torch.rand(4)
    set_seed(42)
    second = torch.rand(4)
    assert torch.equal(first, second)
