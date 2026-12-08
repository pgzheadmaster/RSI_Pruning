"""Run a checked unified policy in the bounded CPU worker."""

from contextlib import ExitStack
from pathlib import Path
import sys
from time import perf_counter

import torch

from diagnosis.validator import _limit_worker_memory, _load_policy

from .allocation import _validate_counts
from .benchmark_data import sha256
from .bounded_allocation import project_target_sparsities
from .live_programs import FrozenInputs, _candidate_masks, _candidate_plan, read_json, write_json


class PolicyInputs(FrozenInputs):
    """Expose copies of observations and the current policy's score function."""

    def weight(self, module, selection=None):
        weight = super().weight(module, selection)
        return weight if self.parent is not None else weight.clone()

    def structure(self, module):
        info = super().structure(module)
        for key in ("input_l2", "output_l2"):
            info[key] = info[key].clone()
        return info

    def importance(self, module):
        scores = self.score_weights(self, module)
        shape = tuple(self._module_data[module]["weight_shape"])
        if (not isinstance(scores, torch.Tensor) or scores.shape != shape or scores.is_complex()
                or scores.dtype == torch.bool or not torch.isfinite(scores).all().item()):
            raise ValueError(f"{module}: return a finite real score matrix with shape {shape}.")
        return scores


def run(config, output):
    start = perf_counter()
    code = Path(config["policy"])
    source = code.read_text(encoding="utf-8")
    candidate_dir = output / "candidate"
    candidate_dir.mkdir()
    rate = config["context"]["target_sparsity"]
    with torch.inference_mode(), ExitStack() as stack:
        api = PolicyInputs(Path(config["observed"]), config, stack)
        _limit_worker_memory()
        policy = _load_policy(source)
        api.score_weights = policy["score_weights"]
        loaded = perf_counter()
        proposals = policy["allocate_sparsity"](api, tuple(api.rows), rate)
        counts, allocation = project_target_sparsities(proposals, config["modules"], config["target_pruned"],
                                                      config["bounds"])
        _validate_counts(counts, config["modules"], config["target_pruned"])
        allocated = perf_counter()

        def grouping(api, name, _budget):
            value = policy["get_grouping"](api, name)
            if isinstance(value, str):
                rows, cols = config["modules"][name]["weight_shape"]
                if value == "rowwise":
                    return None
                if value == "global":
                    return [{"slice": [0, rows, 0, cols]}]
                if value == "columnwise":
                    return [{"slice": [0, rows, j, j + 1]} for j in range(cols)]
                raise ValueError(f"{name}: unknown grouping {value!r}.")
            return value

        plan = _candidate_plan(api, grouping, candidate_dir, counts, cap=None)
        planned = perf_counter()
        mask = _candidate_masks(api, output, counts, variants=("candidate",))["candidate"]
        packed = perf_counter()
    write_json(output / "execution.json", {
        "policy": str(code), "policy_sha256": sha256(code), "parent_mask_sha256": api.parent.digest if api.parent else None,
        "mask_manifest": str(candidate_dir / "masks.json"), "mask_sha256": mask["mask_sha256"], "groups": plan,
        "counts": counts, "target_pruned": config["target_pruned"], **allocation,
        "worker_seconds": {"load_and_compile": loaded - start, "allocate_and_project": allocated - loaded,
                           "group_plan": planned - allocated, "score_sort_and_pack": packed - planned},
    })


if __name__ == "__main__":
    torch.set_num_threads(4)
    config_path, output = map(Path, sys.argv[1:])
    run(read_json(config_path), output)
