"""Spatial helpers shared by native replay and its CPU fixtures."""

import torch
import torch.nn.functional as F


def image_grid(tokens, h, w):
    return tokens.transpose(1, 2).reshape(len(tokens), -1, h, w)


def image_tokens(grid):
    return grid.flatten(2).transpose(1, 2)


def pooled_centers(h, w, device):
    """Indices of upper left corners; +0.5 native RoPE shifts locate centers."""
    return (torch.arange(0, h, 2, device=device)[:, None] * w
            + torch.arange(0, w, 2, device=device)[None, :]).flatten()


def detail_band(delta, h, w):
    grid = image_grid(delta.float(), h, w)
    low = F.avg_pool2d(grid, 2, 2).repeat_interleave(2, -2).repeat_interleave(2, -1)
    return image_tokens(grid - low)
