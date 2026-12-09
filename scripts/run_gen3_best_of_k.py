"""Run Gen-3 (50%->60%) Best-of-K Test-Time Sampling cleanly using /dev/shm for heavy mask staging."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from pruning.live_programs import read_json, write_json

REPO = Path("/home/ljx/RSI_Prune")
PY = str(REPO / ".eval_env/bin/python")
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "4"}

STAGE2_DIR = REPO / "outputs/ornith-stage2-fastverify-20261209/sparse_inherited"
GEN3_REF_CFG = REPO / "outputs/ornith-ladder-60-70-20261209/rsi_chain/gen3_s60/wanda_ref/execution_input.json"
CANON_M2_BIN = REPO / "outputs/ornith-ladder-60-70-20261209/rsi_chain/m2_50_parent/candidate/masks.bin"
REF50 = REPO / "outputs/ornith-unified-wanda-20261207-164908"
FEEDBACK_DIR = REPO / "outputs/ornith-policy-feedback-probe-20261207-142704"
GATE_DIR = Path("/home/ljx/data/benchmark/gate")

WANDA_CODE = """def score_weights(api, module):
    W = api.weight(module).float()
    info = api.structure(module)
    return W.abs() * info["input_l2"].unsqueeze(0)

def allocate_sparsity(api, modules, target_sparsity):
    return {m: target_sparsity for m in modules}

def get_grouping(api, module):
    return "rowwise"
"""


def run_cmd(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=ENV, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def build_mask(exec_cfg: dict, policy_path: Path, out_dir: Path, device: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "execution_input.json"
    write_json(cfg_path, {**exec_cfg, "policy": str(policy_path)})
    run_cmd([PY, "-u", "-m", "pruning.policy_execution", str(cfg_path), str(out_dir), device])
    return Path(read_json(out_dir / "execution.json")["mask_manifest"])


def _copy_lightweight(src: Path, dst: Path) -> None:
    """Copy all JSON/py/txt/jsonl artifacts (excluding .bin) from shm work dir to persistent output."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        if item.is_file() and item.suffix != ".bin":
            rel = item.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--samples-per-round", type=int, default=4)
    parser.add_argument("--evals-per-round", type=int, default=2)
    parser.add_argument("--max-trials", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--work-dir", type=Path, default=Path("/dev/shm/ljx_bok_gen3_s60"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = args.work_dir.resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Materialize M2 (50% g2_v4) parent mask in /dev/shm and symlink canonical path for observe_report.json
        m2_dir = work / "m2_50_parent"
        m2_pol = STAGE2_DIR / "v4/policy.py"
        cfg50 = read_json(REF50 / "execution_input.json")
        print("Step 1: Materializing M2 (50% g2_v4) parent mask in /dev/shm...", flush=True)
        m2_manifest = build_mask(cfg50, m2_pol, m2_dir, args.device)
        shm_m2_bin = m2_dir / "candidate/masks.bin"
        CANON_M2_BIN.parent.mkdir(parents=True, exist_ok=True)
        if CANON_M2_BIN.exists() or CANON_M2_BIN.is_symlink():
            CANON_M2_BIN.unlink()
        CANON_M2_BIN.symlink_to(shm_m2_bin)
        print(f"Symlinked {CANON_M2_BIN} -> {shm_m2_bin}", flush=True)

        # 2. Build 60% Wanda reference mask on top of M2 in /dev/shm
        ref_dir = work / "wanda_ref_s60"
        ref_dir.mkdir(parents=True, exist_ok=True)
        wanda_pol = ref_dir / "policy.py"
        wanda_pol.write_text(WANDA_CODE, encoding="utf-8", newline="\n")

        exec_cfg = read_json(GEN3_REF_CFG)
        exec_cfg["parent_mask_manifest"] = str(m2_manifest)
        print("Step 2: Building 60% Wanda reference mask on top of M2 in /dev/shm...", flush=True)
        ref_manifest = build_mask(exec_cfg, wanda_pol, ref_dir, args.device)
        write_json(ref_dir / "summary.json", {
            "execution": read_json(ref_dir / "execution.json"),
            "mask_manifest": str(ref_manifest),
        })

        # 3. Run Best-of-K sparse editor (M2 50% -> 60%) with Deterministic Acceptance Gate + Gate eval
        rsi_work = work / "rsi_best_of_k"
        print(f"Step 3: Launching Best-of-K sparse editor (K={args.samples_per_round}, M={args.evals_per_round}, T={args.temperature})...", flush=True)
        run_cmd([
            PY, "-u", str(REPO / "scripts/run_policy_feedback.py"),
            "--editor", "sparse",
            "--editor-mode", "best_of_k",
            "--samples-per-round", str(args.samples_per_round),
            "--evals-per-round", str(args.evals_per_round),
            "--temperature", str(args.temperature),
            "--max-trials", str(args.max_trials),
            "--generation", "3",
            "--history", str(STAGE2_DIR / "history_updated.json"),
            "--device", args.device,
            "--worker-device", args.device,
            "--reference", str(ref_dir),
            "--feedback", str(FEEDBACK_DIR),
            "--gate", str(GATE_DIR),
            "--output", str(rsi_work),
        ])
        print(f"Step 4: Archiving lightweight artifacts to {out}...", flush=True)
        _copy_lightweight(rsi_work, out / "rsi_best_of_k")
    finally:
        if CANON_M2_BIN.is_symlink():
            CANON_M2_BIN.unlink()
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        print("Cleaned up /dev/shm staging and symlink.", flush=True)

    print("=== Gen-3 Best-of-K Clean 6/6 Validation COMPLETED! ===", flush=True)


if __name__ == "__main__":
    main()
