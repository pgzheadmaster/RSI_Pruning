"""Stream the immutable keep mask of a selected pruning candidate."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .benchmark_data import sha256


class PackedParent:
    def __init__(self, manifest, *, verify=False):
        self.path = Path(manifest).resolve(strict=True)
        record = json.loads(self.path.read_text(encoding="utf-8"))
        self.modules = record["modules"]
        self.pruned = record["pruned"]
        self.digest = record["mask_sha256"]
        file = Path(record["packed_masks"])
        if not file.is_absolute():
            file = self.path.parent / file
        offset = removed = 0
        for name, item in self.modules.items():
            size = math.prod(item["shape"])
            if (len(item["shape"]) != 2 or not size or item["offset"] != offset
                    or (size + 7) // 8 != item["bytes"] or not 0 <= item["pruned"] <= size):
                raise ValueError(f"Malformed parent mask metadata for {name}.")
            offset += item["bytes"]
            removed += item["pruned"]
        if file.stat().st_size != offset or removed != self.pruned:
            raise ValueError("The parent mask is incomplete.")
        if verify and sha256(file) != self.digest:
            raise ValueError("The packed parent mask does not match its recorded SHA-256.")
        self.bits = np.memmap(file, mode="r", dtype=np.uint8)

    def keep(self, module):
        item = self.modules[module]
        start = item["offset"]
        keep = np.unpackbits(self.bits[start:start + item["bytes"]], bitorder="little",
                             count=math.prod(item["shape"])).reshape(item["shape"])
        return torch.from_numpy(keep.view(np.bool_))

    @torch.no_grad()
    def apply(self, model):
        for name, entry in self.modules.items():
            weight = model.get_submodule(name).weight
            if list(weight.shape) != entry["shape"]:
                raise ValueError(f"Parent mask shape does not match {name}.")
            keep = self.keep(name)
            if keep.numel() - int(keep.sum()) != entry["pruned"]:
                raise ValueError(f"Parent mask count does not match {name} metadata.")
            weight.masked_fill_(~keep.to(weight.device), 0)
