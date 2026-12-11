"""Check and run the diagnosis tensor program in a bounded CPU worker."""

from __future__ import annotations

import ast
import builtins
import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from .information import Information
from .policy_ops import _OPS


_API = {
    "structure", "weight", "input", "output", "token_mask", "importance",
    "context", "parent_mask", "trial_mask", "probe_points", "sensitivity", "round_counts", "gram",
}
_ALLOCATION_ENTRIES = {"allocate", "allocate_sparsity"}
_GROUPING_ENTRY = "construct_groups"
_PROGRAMMING_ENTRIES = _ALLOCATION_ENTRIES | {_GROUPING_ENTRY}
_BUILTINS = set("Exception RuntimeError ValueError ZeroDivisionError abs all any bool dict divmod enumerate float hasattr int isinstance len list set max min range reversed round slice sorted sum tuple type zip".split())
_TORCH = set(
    """abs add addmm all amax amin any arange argsort as_tensor bfloat16 bmm bool cat
    cholesky_inverse cholesky_solve clamp clamp_max clamp_min corrcoef count_nonzero cov cumsum diag diag_embed diagonal
    div dot einsum empty empty_like eq exp expm1 eye float16 float32 float64 full full_like
    gather ge gt int32 int64 isfinite isinf isnan le lerp log log1p log_softmax logical_and logical_not logical_or
    lt matmul max maximum mean median min minimum mm mul mv nan_to_num ne neg no_grad nonzero norm
    ones ones_like outer permute pow quantile reciprocal reshape rsqrt sigmoid sign sort
    sqrt square squeeze stack std sub sum t tanh tensor topk trace transpose tril triu
    unsqueeze var where zeros zeros_like""".split()
)
_LINALG = {"norm", "vector_norm", "solve", "svdvals", "cholesky", "cholesky_ex", "solve_triangular", "pinv", "inv", "eigh", "lstsq"}
_MATH = {"sqrt", "log", "log1p", "log2", "log10", "exp", "expm1", "fabs", "pow", "isfinite", "isnan", "ceil", "floor", "cos", "sin", "pi"}
_FUNCTIONAL = {"cross_entropy", "nll_loss", "kl_div", "mse_loss", "l1_loss", "smooth_l1_loss", "cosine_similarity", "log_softmax", "softmax", "relu", "silu", "gelu", "normalize", "huber_loss"}
_TENSOR = set(
    """L Q R S T U Vh abs add add_ addmm addmm_ all amax amin any argsort bmm bool cholesky_inverse cholesky_solve clamp clamp_ clamp_max clamp_max_
    clamp_min clamp_min_ clone contiguous copy_ cpu cumsum detach device diag diag_embed diagonal dim
    div div_ dot double dtype eq exp expm1 expand expand_as fill_ flatten float gather ge
    get gt eigenvalues eigenvectors factor index_add_ index_copy_ index_put_ index_select index_select_ indices info isfinite isinf isnan item items keys solution
    le lerp log log1p logical_and logical_not logical_or long lt mT masked_fill masked_fill_
    matmul max mean median min mm mul mul_ mv nan_to_num ndim ne neg new_empty new_full
    new_ones new_zeros no_grad nonzero norm numel permute pow quantile reciprocal reshape reshape_as
    rsqrt scatter scatter_ shape sigmoid sign size softmax sort sqrt square squeeze std sub sub_ sum
    t tanh to tolist topk trace transpose tril triu type_as unsqueeze append copy count discard endswith extend index lower pop replace rsplit setdefault split startswith strip union update upper values var view where
    zero_""".split()
)
_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.Return,
    ast.If, ast.IfExp, ast.For, ast.Break, ast.Continue, ast.Pass, ast.Expr,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.operator, ast.unaryop,
    ast.boolop, ast.cmpop, ast.Call, ast.Attribute, ast.keyword, ast.Subscript,
    ast.Slice, ast.Constant, ast.JoinedStr, ast.FormattedValue, ast.Name, ast.Load, ast.Store, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.Lambda, ast.comprehension,
    ast.Try, ast.ExceptHandler, ast.With, ast.withitem,
)


def _allowed_attribute(node: ast.Attribute) -> bool:
    owner = node.value
    if isinstance(owner, ast.Name) and owner.id == "api":
        return node.attr in _API
    if isinstance(owner, ast.Name) and owner.id == "torch":
        return node.attr in _TORCH or node.attr == "linalg"
    if isinstance(owner, ast.Name) and owner.id == "ops":
        return node.attr in _OPS
    if isinstance(owner, ast.Name) and owner.id == "math":
        return node.attr in _MATH
    if isinstance(owner, ast.Name) and owner.id == "F":
        return node.attr in _FUNCTIONAL
    if (
        isinstance(owner, ast.Attribute)
        and isinstance(owner.value, ast.Name)
        and owner.value.id == "torch"
        and owner.attr == "linalg"
    ):
        return node.attr in _LINALG
    return node.attr in _TENSOR


class _PreloadedTorch(ast.NodeTransformer):
    def visit_Import(self, node: ast.Import):
        if all(
            (e.name in ('torch', 'math') and e.asname in (None, e.name))
            or (e.name == 'torch.nn.functional' and e.asname in (None, 'F'))
            for e in node.names
        ):
            return ast.copy_location(ast.Pass(), node)
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module in ('torch.nn', 'torch') and all(
            e.name in ('functional', 'nn') and e.asname in (None, 'F', e.name)
            for e in node.names
        ):
            return ast.copy_location(ast.Pass(), node)
        return node


_POLICY_SIGNATURES = {
    "score_weights": ("api", "module"),
    "allocate_sparsity": ("api", "modules", "target_sparsity"),
    "get_grouping": ("api", "module"),
}
_OPTIONAL_POLICY_SIGNATURES = {
    "compensate_weights": ("api", "module", "W_orig", "keep_mask"),
    "select_recovery_targets": ("api", "modules", "drift_report"),
    "compute_recovery_loss": ("logits", "teacher_logits", "hidden", "teacher_hidden", "labels"),
    "recovery_config": ("api", "drift_report", "total_steps"),
    "rewire_schedule": ("api", "drift_report", "total_steps"),
    "rewire_scores": ("api", "module", "W", "W_parent", "grad", "mask", "parent_mask"),
}


def _compile_program(source: str, entry: str, *, policy=False):
    tree = _PreloadedTorch().visit(ast.parse(source))
    signatures = {
        "sensitivity": ("api", "module", "rates"),
        "allocate": ("api", "modules", "target_pruned"),
        "allocate_sparsity": ("api", "modules", "target_pruned"),
        _GROUPING_ENTRY: ("api", "module", "prune_count"),
    }
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    expected = _POLICY_SIGNATURES if policy else {entry: signatures.get(entry, ("api", "module"))}
    if policy and any(not isinstance(node, (ast.FunctionDef, ast.Pass, ast.Assign)) and not (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    ) for node in tree.body):
        raise ValueError("Define the policy entrypoints and helpers at file scope.")
    programming = policy or entry in _PROGRAMMING_ENTRIES
    if policy:
        def_names = {node.name for node in definitions}
        for opt_name, opt_args in _OPTIONAL_POLICY_SIGNATURES.items():
            if opt_name in def_names:
                expected = {**expected, opt_name: opt_args}
    for name, names in expected.items():
        signature = f"{name}({', '.join(names)})"
        entries = [node for node in definitions if node.name == name]
        if len(entries) != 1:
            raise ValueError(f"Provide one {signature} entrypoint.")
        fn = entries[0]
        params = fn.args
        declared = tuple(arg.arg for arg in params.args)
        legacy_sensitivity = name == "sensitivity" and declared == (*names, "mask_rule")
        if (
            (declared != names and not legacy_sensitivity)
            or params.posonlyargs or params.kwonlyargs or params.defaults
            or params.vararg or params.kwarg or fn.decorator_list
        ):
            raise ValueError(f"Expected def {signature}:")
    helpers = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for node in ast.walk(tree):
        bounded_loop = (programming or entry == "sensitivity") and isinstance(node, (ast.AugAssign, ast.While))
        if not isinstance(node, _NODES) and not bounded_loop:
            raise ValueError(f"Unsupported syntax in tensor program: {type(node).__name__}.")
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("__")):
            raise ValueError("Use plain helper functions with public names.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Private runtime names are unavailable.")
        read_only_store = isinstance(node, ast.Attribute) or (
            isinstance(node, ast.Subscript) and (not programming or (policy and not isinstance(node.value, ast.Name)))
        )
        if read_only_store and isinstance(node.ctx, ast.Store):
            raise ValueError("Write to local variables. Observation data is read-only.")
        if isinstance(node, ast.Attribute) and not _allowed_attribute(node):
            if not (programming or entry == "sensitivity") or node.attr != "append":
                raise ValueError(f"Unsupported attribute or operation: {node.attr}.")
        if isinstance(node, ast.keyword) and node.arg in (None, "out", "requires_grad"):
            raise ValueError("Use explicit keyword arguments and read-only, gradient-free operations.")
        if isinstance(node, ast.Call):
            target = node.func
            if not isinstance(target, ast.Attribute) and (
                not isinstance(target, ast.Name) or target.id not in _BUILTINS | helpers
            ):
                raise ValueError(f"Unsupported call: {ast.unparse(target)}. Use a reader, tensor operation, builtin, or local helper.")
    return compile(tree, "<diagnosis program>", "exec")


def _brief(value: Any, depth: int = 0) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() <= 16:
            return value.tolist()
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "preview": value.reshape(-1)[:8].tolist(),
        }
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value[:400] if isinstance(value, str) else value
    if depth >= 3:
        return type(value).__name__
    if isinstance(value, dict):
        return {str(k)[:80]: _brief(v, depth + 1) for k, v in list(value.items())[:12]}
    if isinstance(value, (tuple, list)):
        return [_brief(v, depth + 1) for v in value[:12]]
    return type(value).__name__



class AllocationInformation:
    """Read the input of one allocation candidate in its CPU worker."""

    def __init__(self, snapshot: dict[str, Any]) -> None:
        self._module_data = snapshot["module_data"]
        self._scores = snapshot.get("importance", {})
        self._module_paths = snapshot.get("module_paths", {})
        self._context = snapshot.get("allocation_context", {})
        self._cached_name = None
        self._cached_data = {}

    def _module_snapshot(self, module: str) -> dict[str, Any]:
        if self._cached_name != module:
            self._cached_data = {}
            self._cached_name = None
            path = self._module_paths.get(module)
            if path is not None:
                self._cached_data = torch.load(path, map_location="cpu", weights_only=True)
            self._cached_name = module
        return self._cached_data

    def _observation(self, module: str) -> Information:
        values = self._module_snapshot(module)
        if "weight" not in values:
            raise ValueError(f"No calibration observation was supplied for {module!r}.")
        return Information(values)

    def structure(self, module: str) -> dict[str, Any]:
        return deepcopy(self._module_data[module])

    def importance(self, module: str) -> torch.Tensor:
        if module in self._scores:
            return self._scores[module].clone()
        return self._module_snapshot(module)["importance"].clone()

    def sensitivity(self, module: str) -> float | list[dict[str, Any]]:
        data = self._module_data[module]
        return deepcopy(data["sensitivity"] if "sensitivity" in data else data["curve"])

    def probe_points(self, module: str) -> list[dict[str, Any]]:
        return deepcopy(self._module_data[module].get("probes", []))

    def context(self) -> dict[str, Any]:
        return deepcopy(self._context)

    def parent_mask(self, module: str) -> torch.Tensor | None:
        mask = self._module_snapshot(module).get("parent_mask")
        return None if mask is None else mask.clone()

    def weight(self, module: str, selection: tuple[int | slice, ...] | None = None) -> torch.Tensor:
        return self._observation(module).weight(module, selection).clone()

    def input(self, module: str, call: int = 0) -> torch.Tensor:
        return self._observation(module).input(module, call).clone()

    def output(self, module: str, call: int = 0) -> torch.Tensor:
        return self._observation(module).output(module, call).clone()

    def token_mask(self, module: str) -> torch.Tensor:
        return self._observation(module).token_mask(module).clone()


def _limit_worker_memory():
    if sys.platform == "win32":
        try:
            import win32api
            import win32job
        except ImportError:
            return None
        job = win32job.CreateJobObject(None, f"RSI-Prune-Worker-{os.getpid()}")
        kind = win32job.JobObjectExtendedLimitInformation
        limits = win32job.QueryInformationJobObject(job, kind)
        limits["ProcessMemoryLimit"] = 4 * 1024**3
        limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
        win32job.SetInformationJobObject(job, kind, limits)
        win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
        return job
    if sys.platform == "linux":
        import resource

        address_space = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        requested = address_space + 3 * 1024**3
        limit = min(v for v in (soft, hard, requested) if v != resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    return None


def _sensitivity_result(result: Any, rates: tuple[float, ...], legacy: bool) -> dict[str, Any]:
    if type(result) in (int, float):
        result = torch.as_tensor(result, dtype=torch.float64)
    elif isinstance(result, (list, tuple)):
        dtype = torch.float64 if all(type(value) in (int, float) for value in result) else None
        result = torch.as_tensor(result, dtype=dtype)
    if (
        not isinstance(result, torch.Tensor)
        or result.dtype == torch.bool or result.is_complex()
        or not torch.isfinite(result).all().item()
    ):
        raise ValueError("Sensitivity scores must be real and finite.")
    if legacy:
        if result.shape != (len(rates),) or (result < 0).any().item():
            raise ValueError("A legacy error curve requires one nonnegative estimate per rate.")
        return {"estimated_errors": result.tolist()}
    if result.ndim == 0:
        return {"score_kind": "scalar", "scores": result.item()}
    if result.shape == (len(rates),):
        return {"score_kind": "curve", "scores": result.tolist()}
    raise ValueError("Return one scalar or one sensitivity score per requested rate.")


def _validate_groups(
    result: Any, module: dict[str, Any], parent_mask: torch.Tensor | None,
) -> dict[str, Any]:
    """Validate a partition of live weights and its additional pruning budgets."""
    name = module["name"]
    if not isinstance(result, (list, tuple)) or len(result) != 2:
        raise ValueError(f"{name}: return groups and group_budgets.")
    groups, budgets = result
    if not isinstance(groups, (list, tuple)) or not isinstance(budgets, (list, tuple)) or len(groups) != len(budgets):
        raise ValueError(f"{name}: return a list of groups and one budget per group.")
    if any(type(budget) is not int or budget < 0 for budget in budgets):
        raise ValueError(f"{name}: each group budget must be a nonnegative integer.")
    prune_count = module["newly_pruned"]
    if sum(budgets) != prune_count:
        raise ValueError(f"{name}: group budgets sum to {sum(budgets)} but P1 requires {prune_count}.")

    rows, cols = module["weight_shape"]
    size = rows * cols
    covered = torch.zeros((rows, cols), dtype=torch.bool)
    flat_covered = covered.view(-1)
    flat_parent = parent_mask.reshape(-1) if parent_mask is not None else None
    normalized = []
    capacities = []
    for i, (group, budget) in enumerate(zip(groups, budgets)):
        label = f"{name} group {i}"
        if not isinstance(group, dict) or len(group) != 1:
            raise ValueError(f"{label}: use one slice or indices descriptor.")
        if "slice" in group:
            bounds = group["slice"]
            if (
                not isinstance(bounds, (tuple, list)) or len(bounds) != 4
                or any(type(index) is not int for index in bounds)
            ):
                raise ValueError(f"{label}: a slice needs four integer bounds.")
            r0, r1, c0, c1 = bounds
            if not (0 <= r0 < r1 <= rows and 0 <= c0 < c1 <= cols):
                raise ValueError(f"{label}: slice bounds are outside the weight matrix.")
            region = covered[r0:r1, c0:c1]
            if parent_mask is None:
                if region.any().item():
                    raise ValueError(f"{label}: overlaps an earlier group.")
                capacity = region.numel()
                region.fill_(True)
            else:
                live = parent_mask[r0:r1, c0:c1]
                if (region & live).any().item():
                    raise ValueError(f"{label}: overlaps an earlier group on a live weight.")
                capacity = int(live.sum().item())
                region.logical_or_(live)
            normalized.append({"slice": [r0, r1, c0, c1]})
        elif "indices" in group:
            values = group["indices"]
            if isinstance(values, torch.Tensor) and values.ndim == 1 and values.dtype in (torch.int32, torch.int64):
                indices = values.long()
                if ((indices < 0) | (indices >= size)).any().item():
                    raise ValueError(f"{label}: a flat index is outside the weight matrix.")
            elif isinstance(values, (list, tuple)) and all(type(i) is int and 0 <= i < size for i in values):
                indices = torch.tensor(values, dtype=torch.int64)
            else:
                raise ValueError(f"{label}: use in-bounds flat integer indices.")
            if indices.unique().numel() != indices.numel() or flat_covered[indices].any().item():
                raise ValueError(f"{label}: repeats a live weight.")
            if flat_parent is not None and not flat_parent[indices].all().item():
                raise ValueError(f"{label}: explicit indices must refer to live weights.")
            capacity = indices.numel()
            flat_covered[indices] = True
            normalized.append({"indices": indices.tolist()})
        else:
            raise ValueError(f"{label}: use one slice or indices descriptor.")
        if budget > capacity:
            raise ValueError(f"{label}: budget {budget} exceeds its live capacity {capacity}.")
        capacities.append(capacity)

    missing = size - module["parent_pruned"] - sum(capacities)
    if missing:
        raise ValueError(f"{name}: groups leave {missing} live weights uncovered.")
    return {"groups": normalized, "group_budgets": list(budgets), "group_capacities": capacities}


def _tensor_namespace(program):
    safe_torch = SimpleNamespace(**{name: getattr(torch, name) for name in _TORCH})
    safe_torch.linalg = SimpleNamespace(**{name: getattr(torch.linalg, name) for name in _LINALG})
    safe_math = SimpleNamespace(**{name: getattr(math, name) for name in _MATH})
    safe_f = SimpleNamespace(**{name: getattr(F, name) for name in _FUNCTIONAL})
    safe_ops = SimpleNamespace(**_OPS)
    namespace = {
        # Torch native operations can perform lazy internal imports.
        "__builtins__": {name: getattr(builtins, name) for name in _BUILTINS | {"__import__"}},
        "torch": safe_torch,
        "math": safe_math,
        "F": safe_f,
        "ops": safe_ops,
    }
    exec(program, namespace)
    return namespace


def _tensor_function(program, entry: str):
    """Load a checked program with access to the diagnosis tensor operations."""
    return _tensor_namespace(program)[entry]


def _load_policy(source: str):
    namespace = _tensor_namespace(_compile_program(source, "policy", policy=True))
    out = {name: namespace[name] for name in _POLICY_SIGNATURES}
    for name in _OPTIONAL_POLICY_SIGNATURES:
        if name in namespace:
            out[name] = namespace[name]
    return out


def _evaluate_importance(function, snapshot: dict[str, Any]) -> torch.Tensor:
    """Evaluate the same frozen D1 program for inspection and execution."""
    module = snapshot["module"]
    scores = function(Information(snapshot), module)
    shape = snapshot["weight"].shape
    if (not isinstance(scores, torch.Tensor) or scores.shape != shape
            or scores.is_complex() or not torch.isfinite(scores).all().item()):
        raise ValueError(f"{module}: expected one finite real score for every weight, shape {list(shape)}.")
    return scores


def _worker(
    job: Path, snapshot_path: Path, entry: str, inspection_module: str | None = None,
) -> None:
    torch.set_num_threads(2)
    memory_job = _limit_worker_memory()

    program = _compile_program((job / "program.py").read_text(encoding="utf-8"), entry)
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=True)
    legacy = False
    with torch.no_grad():
        function = _tensor_function(program, entry)
        if entry == _GROUPING_ENTRY:
            api = AllocationInformation(snapshot)
            result = {}
            for name, module in snapshot["module_data"].items():
                groups = function(api, name, module["newly_pruned"])
                parent_mask = api.parent_mask(name) if module["parent_pruned"] else None
                result[name] = _validate_groups(groups, module, parent_mask)
        elif entry in _ALLOCATION_ENTRIES:
            result = function(AllocationInformation(snapshot), tuple(snapshot["module_data"]), snapshot["target_pruned"])
        elif inspection_module is not None:
            result = function(AllocationInformation(snapshot), inspection_module)
        else:
            if entry == "inspect" and "importance_source" in snapshot:
                d1 = _tensor_function(_compile_program(snapshot["importance_source"], "importance"), "importance")
                frozen = {"module": snapshot["module"], "weight": snapshot["weight"],
                          "metadata": snapshot["importance_metadata"], "parent_mask": snapshot.get("parent_mask")}
                snapshot["importance"] = _evaluate_importance(d1, frozen)
                if "d2_trial_rate" in snapshot:
                    from pruning.live_programs import _trial_mask

                    snapshot["trial_mask_factory"] = lambda: _trial_mask(
                        snapshot["module"], snapshot["importance"], snapshot.get("parent_mask"), snapshot["d2_trial_rate"]
                    )
            args = (Information(snapshot), snapshot["module"])
            if entry == "sensitivity":
                args += (snapshot["rates"],)
                legacy = function.__code__.co_argcount == 4
                if legacy:
                    if "mask_rule" not in snapshot:
                        raise ValueError("Use sensitivity(api, module, rates) for an autonomous diagnosis.")
                    args += (snapshot["mask_rule"],)
            result = function(*args)

    if entry == "importance":
        shape = snapshot["weight"].shape
        if not isinstance(result, torch.Tensor) or result.shape != shape:
            got = tuple(result.shape) if isinstance(result, torch.Tensor) else type(result).__name__
            raise ValueError(f"Expected score tensor with shape {tuple(shape)}, got {got}.")
        if result.is_complex() or not torch.isfinite(result).all().item():
            raise ValueError("Scores must be real and finite.")
        torch.save(result.detach().contiguous(), job / "scores.pt")
        report = {"shape": list(result.shape), "dtype": str(result.dtype), "finite": True}
    elif entry == "sensitivity":
        report = _sensitivity_result(result, snapshot["rates"], legacy)
    elif entry in _ALLOCATION_ENTRIES:
        if not isinstance(result, dict) or any(type(key) is not str or type(value) is not int for key, value in result.items()):
            raise ValueError("Return a dict of module names to exact integer counts.")
        report = {"counts": result}
    elif entry == _GROUPING_ENTRY:
        report = {"modules": result}
    else:
        report = {"observation": _brief(result)}
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
    if entry == "inspect" and len(serialized) > 4096:
        raise ValueError("Return fewer observation values for this inspection.")
    (job / "result.json").write_text(serialized, encoding="utf-8")


def run_program(
    source: str, entry: str, snapshot_path: Path, job: Path,
    *, timeout: int = 25, inspection_module: str | None = None,
) -> dict[str, Any]:
    """Run an observation or pruning program in the bounded CPU process."""
    if entry not in {"inspect", "importance", "sensitivity"} | _PROGRAMMING_ENTRIES:
        raise ValueError(f"Unknown diagnostic entrypoint {entry!r}.")
    if inspection_module is not None and entry != "inspect":
        raise ValueError("Only an inspection accepts a module selection.")
    job.mkdir()
    (job / "program.py").write_text(source, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    command = [
        sys.executable, "-m", "diagnosis.validator", str(job.resolve()),
        str(snapshot_path.resolve()), entry,
    ]
    if inspection_module is not None:
        command.append(inspection_module)
    try:
        completed = subprocess.run(
            command,
            cwd=job,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"Tensor program exceeded {timeout} seconds.") from error
    if completed.returncode:
        detail = completed.stderr.strip().splitlines()
        raise ValueError(detail[-1][:800] if detail else f"Worker exited with {completed.returncode}.")
    return json.loads((job / "result.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *sys.argv[4:])
