"""Run Gen-3 (50%->60%) Best-of-K Test-Time Sampling validation reusing gen3_s60/observe."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

from pruning.live_programs import read_json, write_json

REPO = Path("/home/ljx/RSI_Prune")
PY = str(REPO / ".eval_env/bin/python")
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "4"}

STAGE2_DIR = REPO / "outputs/ornith-stage2-fastverify-20261209/sparse_inherited"
GEN3_REF_CFG = REPO / "outputs/ornith-ladder-60-70-20261209/rsi_chain/gen3_s60/wanda_ref/execution_input.json"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--samples-per-round", type=int, default=4)
    parser.add_argument("--evals-per-round", type=int, default=2)
    parser.add_argument("--max-trials", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Re-materialize M2 (50% g2_v4) parent mask if needed
    m2_dir = REPO / "outputs/ornith-ladder-60-70-20261209/rsi_chain/m2_50_parent"
    m2_manifest = m2_dir / "candidate/masks.json"
    if m2_manifest.is_file() and (m2_dir / "candidate/masks.bin").is_file():
        print("Step 1: Reusing existing M2 (50% g2_v4) parent mask.", flush=True)
    else:
        m2_pol = STAGE2_DIR / "v4/policy.py"
        cfg50 = read_json(REF50 / "execution_input.json")
        print("Step 1: Re-materializing M2 (50% g2_v4) parent mask...", flush=True)
        m2_manifest = build_mask(cfg50, m2_pol, m2_dir, args.device)

    # 2. Build 60% Wanda reference mask on top of M2 using archived Gen-3 execution_input.json
    ref_dir = out / "wanda_ref_s60"
    ref_dir.mkdir(parents=True, exist_ok=True)
    wanda_pol = ref_dir / "policy.py"
    wanda_pol.write_text(WANDA_CODE, encoding="utf-8", newline="\n")

    exec_cfg = read_json(GEN3_REF_CFG)
    exec_cfg["parent_mask_manifest"] = str(m2_manifest)
    print("Step 2: Building 60% Wanda reference mask on top of M2...", flush=True)
    ref_manifest = build_mask(exec_cfg, wanda_pol, ref_dir, args.device)
    write_json(ref_dir / "summary.json", {
        "execution": read_json(ref_dir / "execution.json"),
        "mask_manifest": str(ref_manifest),
    })

    # 3. Run Best-of-K sparse editor (M2 50% -> 60%) with Deterministic Acceptance Gate + Gate eval
    rsi_out = out / "rsi_best_of_k"
    if rsi_out.exists():
        import shutil
        shutil.rmtree(rsi_out)
    print(f"Step 3: Launching Best-of-K sparse editor (K={args.samples_per_round}, M={args.evals_per_round}, T={args.temperature})...", flush=True)
    try:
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
            "--output", str(rsi_out),
        ])
    finally:
        (m2_dir / "candidate/masks.bin").unlink(missing_ok=True)
        (ref_dir / "candidate/masks.bin").unlink(missing_ok=True)
        print("Released temporary M2 and wanda_ref masks.bin.", flush=True)

    print("=== Gen-3 Best-of-K Validation COMPLETED! ===", flush=True)


if __name__ == "__main__":
    main()
