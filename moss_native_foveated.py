"""Spend a fixed native replay token budget on 1x1, 2x2, and 4x4 cells."""

from dataclasses import dataclass
from itertools import combinations

import torch
from torch.nn import functional as F

from moss_scale_loop import image_grid, image_tokens


TOPOLOGIES = ("uniform", "fixed_mixed", "adaptive_mixed")
BUCKET = 8
CHOICES = tuple((*split, *merge) for split in combinations(range(BUCKET), 2)
                for merge in combinations((i for i in range(BUCKET) if i not in split), 2))


def validate_mixed_grid(h, w):
    if h < 4 or h % 2 or w < 4 * BUCKET or w % (4 * BUCKET):
        raise ValueError("mixed replay needs an even height and width divisible by 32")


def choose_tiles(split_gain, merge_cost):
    """Maximize retained variation in each bucket, with disjoint splits and merges."""
    best_gain, quadrant = split_gain.max(dim=-1)
    choices = torch.tensor(CHOICES, device=split_gain.device)
    benefit = best_gain[..., choices[:, :2]].sum(-1) - merge_cost[..., choices[:, 2:]].sum(-1)
    chosen = choices[benefit.argmax(dim=-1)]
    return chosen, quadrant.gather(-1, chosen[..., :2])


@dataclass
class PackedLayout:
    tokens: torch.Tensor
    rope: torch.Tensor
    sizes: torch.Tensor
    split: torch.Tensor
    merged: torch.Tensor
    pixel_sites: torch.Tensor
    coarse_slots: torch.Tensor
    fine_slots: torch.Tensor
    hw: tuple[int, int]

    def expand(self, delta):
        h, w = self.hw
        rows = torch.arange(len(delta), device=delta.device)[:, None]
        coarse = delta[rows, self.coarse_slots]
        fine = delta[rows[..., None], self.fine_slots]
        mean = fine.mean(dim=2)
        coarse[rows, self.split] = mean
        field = F.interpolate(image_grid(coarse, h // 2, w // 2), size=self.hw,
                              mode="bilinear", align_corners=False)
        image_tokens(field)[rows[..., None], self.pixel_sites[self.split]] += fine - mean[:, :, None]
        return field


def pack_mixed(image, pe, shifted, hw, topology):
    """Pack in raster order of the 2x2 cells, expanding or dropping slots as needed."""
    h, w = hw
    validate_mixed_grid(h, w)
    if topology not in TOPOLOGIES[1:]:
        raise ValueError("expected fixed or adaptive mixed replay")
    batch = len(image)
    ch, cw = h // 2, w // 2
    device = image.device
    cells = torch.arange(ch * cw, device=device)
    pixels = (cells // cw * (2 * w) + cells % cw * 2)[:, None]
    pixels = pixels + torch.tensor([0, 1, w, w + 1], device=device)
    tile_starts = (cells.reshape(ch, cw)[:h // 4 * 2:2, ::2]).flatten()
    tile_cells = tile_starts[:, None] + torch.tensor([0, 1, cw, cw + 1], device=device)
    regions = torch.arange(len(tile_cells) // BUCKET, device=device)
    rows = torch.arange(batch, device=device)[:, None]

    fine = image.float()
    pooled = image_tokens(F.avg_pool2d(image_grid(fine, h, w), 2, 2))
    macro = pooled[:, tile_cells]
    fused = macro.mean(dim=2)
    if topology == "adaptive_mixed":
        variance = fine.var(dim=1, correction=0)
        weight = (variance + 0.05 * variance.mean(dim=1, keepdim=True) + 1e-6).reciprocal()[:, None]
        within = fine[:, pixels].sub_(pooled[:, :, None]).square_().mean(dim=2)
        gain = (within * weight).mean(dim=-1)[:, tile_cells].reshape(batch, -1, BUCKET, 4)
        # A merge changes four equally weighted cell means; a split recovers just one cell.
        between = macro.sub_(fused[:, :, None]).square_().mean(dim=2)
        cost = ((between * weight).mean(dim=-1) * 4).reshape(batch, -1, BUCKET)
        chosen, quadrant = choose_tiles(gain, cost)
    else:
        chosen = ((regions[:, None] * 3 + torch.tensor([0, 4, 2, 6], device=device)) % BUCKET)
        chosen = chosen.expand(batch, -1, -1)
        quadrant = ((regions[:, None] + torch.tensor([0, 2], device=device)) % 4).expand(batch, -1, -1)
    tile = chosen + regions[None, :, None] * BUCKET
    splits = tile_cells[tile[..., :2], quadrant].reshape(batch, -1)
    merges = tile[..., 2:].reshape(batch, -1)
    members = tile_cells[merges]
    anchors = members[..., 0]

    owner = cells.expand(batch, -1).clone()
    owner.scatter_(1, members.flatten(1), anchors[..., None].expand_as(members).flatten(1))
    counts = (owner == cells).long().scatter_(1, splits, 4)
    starts = counts.cumsum(dim=1) - counts
    offset = torch.arange(4, device=device)
    row, cell, slot = (offset < counts[..., None]).nonzero(as_tuple=True)
    if len(row) != batch * len(cells):
        raise RuntimeError("mixed replay changed the image token budget")
    finer = counts[row, cell] == 4
    pooled[rows, anchors] = fused[rows, merges]
    token = torch.where(finer[:, None], image[row, pixels[cell, slot]], pooled[row, cell].to(image.dtype))

    fused_anchors = torch.zeros_like(counts, dtype=torch.bool).scatter_(1, anchors, True)
    coarser = fused_anchors[row, cell]
    # The shifted grid is at +0.5; advancing one site gives the 4x4 centre at +1.5.
    center = pixels[cell, 0] + coarser * (w + 1)
    mask = finer.reshape(-1, *([1] * (pe.ndim - 2)))
    rope = torch.where(mask, pe.expand(batch, *pe.shape[1:])[row, pixels[cell, slot]],
                       shifted.expand(batch, *shifted.shape[1:])[row, center])
    sizes = torch.where(finer, 1, torch.where(coarser, 4, 2)).reshape(batch, -1)
    return PackedLayout(token.reshape(batch, len(cells), -1), rope.reshape(batch, len(cells), *pe.shape[2:]),
                        sizes, splits, anchors, pixels, starts.gather(1, owner),
                        starts.gather(1, splits)[..., None] + offset, hw)
