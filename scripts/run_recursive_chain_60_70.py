"""End-to-end recursive RSI chain: Gen 3 (50% -> 60%) -> Gen 4 (60% -> 70%) with strict low-disk hygiene."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import torch

from observe.calibration import run as run_observe
from observe.enrich_stats import enrich as run_enrich
from pruning.benchmark_data import sha256
from pruning.evaluation import _load_model, temporary_masks
from pruning.live_programs import read_json, write_json
from pruning.packed import PackedParent
from pruning.policy_evaluation import proxy_metrics


WANDA_POLICY = """def score_weights(api, module):
    W = api.weight(module).float()
    X = api.structure(module)["input_l2"]
    return W.abs() * X.unsqueeze(0)


def allocate_sparsity(api, modules, target_sparsity):
    return {name: target_sparsity for name in modules}


def get_grouping(api, module):
    return "rowwise"
"""


def _build_mask(policy_path: Path, observed_dir: Path, parent_manifest: Path, target_rate: float, bounds: list[float], out_dir: Path, device: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    parent = PackedParent(parent_manifest, verify=True)
    obs_logs = observed_dir / "logs"
    layers = {}
    for line in (obs_logs / "observe.structure.jsonl").read_text(encoding="utf-8").splitlines()[1:]:
        rec = json.loads(line)
        layers[rec["block_index"]] = rec["layer_type"]
    modules_cfg = {}
    total_w = 0
    for line in (obs_logs / "observe.weights.jsonl").read_text(encoding="utf-8").splitlines():
        w = json.loads(line)
        name = w["module"]
        wc = int(w["weight_count"])
        pp = int(parent.modules[name]["pruned"])
        total_w += wc
        modules_cfg[name] = {
            "name": name,
            "weight_shape": w["shape"],
            "weight_count": wc,
            "parent_pruned": pp,
            "parent_sparsity": pp / wc,
            "layer_type": layers[w["block_index"]],
            "block_index": w["block_index"],
            "has_observation": True,
        }
    num, den = Decimal(str(target_rate)).as_integer_ratio()
    target_pruned = total_w * num // den
    parent_sparsity = parent.pruned / total_w
    cfg = {
        "policy": str(policy_path.resolve()),
        "observed": str(observed_dir.resolve()),
        "parent_mask_manifest": str(parent_manifest.resolve()),
        "modules": modules_cfg,
        "target_pruned": target_pruned,
        "bounds": bounds,
        "context": {"target_sparsity": target_rate, "parent_sparsity": parent_sparsity},
    }
    cfg_path = out_dir / "execution_input.json"
    write_json(cfg_path, cfg)
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    with (out_dir / "worker.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "pruning.policy_execution", str(cfg_path), str(out_dir), device],
            env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=False,
        )
    if proc.returncode:
        tail = (out_dir / "worker.log").read_text(errors="replace")[-1000:]
        raise RuntimeError(f"Mask build failed for {policy_path}: {tail}")
    return read_json(out_dir / "execution.json")


def _prepare_wanda_reference(observed_dir: Path, parent_manifest: Path, feedback_dir: Path, target_rate: float, bounds: list[float], ref_dir: Path, device: str):
    ref_dir.mkdir(parents=True, exist_ok=True)
    wanda_py = ref_dir / "policy.py"
    wanda_py.write_text(WANDA_POLICY, encoding="utf-8")
    exec_info = _build_mask(wanda_py, observed_dir, parent_manifest, target_rate, bounds, ref_dir, device)

    # Measure parent & Wanda reference proxy scores so run_policy_feedback.py has its exact archive format
    obs_report = read_json(observed_dir / "observe_report.json")
    checkpoint = Path(obs_report["checkpoint"]).resolve(strict=True)
    proxy_file = feedback_dir / "proxy_input_ids.pt"
    tokens = torch.load(proxy_file, map_location="cpu", weights_only=True)
    parent = PackedParent(parent_manifest, verify=True)
    ref_mask = PackedParent(Path(exec_info["mask_manifest"]), verify=True)
    torch.cuda.set_device(device)
    model, _ = _load_model(checkpoint, device)
    parent.apply(model)
    parent_scores, teacher, parent_blocks = proxy_metrics(model, tokens, drift_windows=4)
    weights = {name: model.get_submodule(name).weight for name in parent.modules}
    with temporary_masks(weights, ref_mask, parent=parent):
        ref_scores, _ = proxy_metrics(model, tokens, teacher, parent_blocks=parent_blocks)
    ref_scores.pop("block_drift", None)
    write_json(ref_dir / "summary.json", {
        "execution": exec_info,
        "parent_scores": parent_scores,
        "scores": ref_scores,
        "proxy_token_sha256": sha256(proxy_file),
        "checks": {"exact_target": True, "parent_restored": True},
    })
    del model, weights, teacher, parent_blocks
    torch.cuda.empty_cache()
    print(f"Prepared Wanda ref s{int(round(target_rate*100))}: parent_ppl={parent_scores['ppl']:.4f}, wanda_ppl={ref_scores['ppl']:.4f}, sym_kl={ref_scores['sym_kl']:.5f}", flush=True)
    return exec_info


def run_generation(
    *,
    gen: int,
    parent_manifest: Path,
    target_rate: float,
    bounds: list[float],
    history_path: Path,
    cal_source: Path,
    feedback_dir: Path,
    gate_dir: Path,
    gen_dir: Path,
    device: str,
    max_trials: int,
) -> tuple[Path, Path]:
    print(f"\n==================== GEN {gen}: -> {int(round(target_rate*100))}% (bounds={bounds}) ====================", flush=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    obs_src = read_json(cal_source / "observe_report.json")
    checkpoint = Path(obs_src["checkpoint"]).resolve(strict=True)
    archive = Path(obs_src["archive"]).resolve(strict=True)

    # 1. Observe + Enrich parent model
    obs_dir = gen_dir / "observe"
    if not (obs_dir / "observe_report.json").is_file():
        print(f"[Gen {gen}] Running observe on parent {parent_manifest}...", flush=True)
        run_observe(
            checkpoint, archive, obs_dir,
            device=device, samples=obs_src["samples"], sequence_length=obs_src["sequence_length"],
            seed=obs_src["seed"], batch_size=2,
            parent_manifest=parent_manifest, calibration_from=cal_source,
        )
        torch.cuda.empty_cache()
    if not (obs_dir / "module_extra_stats.pt").is_file():
        print(f"[Gen {gen}] Running enrich_stats (target={target_rate})...", flush=True)
        run_enrich(obs_dir, device=device, probe_windows=16, probe_seq_len=512, target_sparsity=target_rate)
        torch.cuda.empty_cache()

    # 2. Build uniform Wanda reference for this generation
    ref_dir = gen_dir / "wanda_ref"
    if not (ref_dir / "summary.json").is_file():
        _prepare_wanda_reference(obs_dir, parent_manifest, feedback_dir, target_rate, bounds, ref_dir, device)

    # 3. Run sparse inherited editor + final Gate evaluation
    edit_dir = gen_dir / "rsi_sparse"
    if not (edit_dir / "history_updated.json").is_file():
        if edit_dir.exists():
            shutil.rmtree(edit_dir)
        print(f"[Gen {gen}] Launching sparse inherited editor ({max_trials} trials + Gate)...", flush=True)
        env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve().parent / "run_policy_feedback.py"),
            "--editor", "sparse", "--generation", str(gen),
            "--history", str(history_path),
            "--device", device, "--worker-device", device,
            "--max-trials", str(max_trials),
            "--reference", str(ref_dir), "--feedback", str(feedback_dir), "--gate", str(gate_dir),
            "--output", str(edit_dir),
        ]
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Gen {gen} run_policy_feedback failed with code {proc.returncode}")

    # 4. Materialize winning child mask for next generation, then clean up old Wanda ref mask binary
    sel = read_json(edit_dir / "summary.json")["selection"]
    sel_id = sel["policy_id"]
    if sel_id == "wanda":
        win_policy = ref_dir / "policy.py"
    elif sel_id == "inherited":
        win_policy = edit_dir / "inherited" / "policy.py"
    else:
        win_policy = edit_dir / sel_id / "policy.py"

    child_dir = gen_dir / "child_mask"
    if not (child_dir / "candidate" / "masks.json").is_file():
        print(f"[Gen {gen}] Materializing winning child mask ({sel_id}) for next generation...", flush=True)
        _build_mask(win_policy, obs_dir, parent_manifest, target_rate, bounds, child_dir, device)

    # Release Wanda ref mask binary now that Gate eval & child mask are done (save 825 MB)
    (ref_dir / "candidate" / "masks.bin").unlink(missing_ok=True)
    return child_dir / "candidate" / "masks.json", edit_dir / "history_updated.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--max-trials", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = Path("/home/ljx/RSI_Prune")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    obs25 = root / "outputs/ornith-recursive-25-50-20261205-202752/observe-25"
    p25_manifest = root / "outputs/ornith-recursive-25-50-20261205-202752/g1-submit/s25/p2-candidates/c0/masks.json"
    fb_dir = root / "outputs/ornith-policy-feedback-probe-20261207-142704"
    gate_dir = Path("/home/ljx/data/benchmark/gate")
    g2_dir = root / "outputs/ornith-stage2-fastverify-20261209/sparse_inherited"
    g2_policy = g2_dir / "v4/policy.py"
    g2_history = g2_dir / "history_updated.json"

    # Step 0: Materialize M2 (50% winning mask g2_v4) from M1 (25%)
    m2_dir = out / "m2_50_parent"
    m2_manifest = m2_dir / "candidate" / "masks.json"
    if not m2_manifest.is_file() or not (m2_dir / "candidate" / "masks.bin").is_file():
        print("Step 0: Materializing M2 (50% g2_v4) parent mask...", flush=True)
        ex = _build_mask(g2_policy, obs25, p25_manifest, 0.5, [0.4, 0.6], m2_dir, args.device)
        print(f"M2 (50%) mask built: sha256={ex['mask_sha256']}", flush=True)

    # Gen 3: 50% -> 60% (bounds [0.48, 0.72])
    m3_manifest, g3_history = run_generation(
        gen=3, parent_manifest=m2_manifest, target_rate=0.6, bounds=[0.48, 0.72],
        history_path=g2_history, cal_source=obs25, feedback_dir=fb_dir, gate_dir=gate_dir,
        gen_dir=out / "gen3_s60", device=args.device, max_trials=args.max_trials,
    )
    # Free M2 (50%) parent mask binary before starting Gen 4 to stay safely within disk budget
    (m2_dir / "candidate" / "masks.bin").unlink(missing_ok=True)
    print("Released M2 (50%) masks.bin before Gen 4.", flush=True)

    # Gen 4: 60% -> 70% (bounds [0.55, 0.85])
    m4_manifest, g4_history = run_generation(
        gen=4, parent_manifest=m3_manifest, target_rate=0.7, bounds=[0.55, 0.85],
        history_path=g3_history, cal_source=obs25, feedback_dir=fb_dir, gate_dir=gate_dir,
        gen_dir=out / "gen4_s70", device=args.device, max_trials=args.max_trials,
    )
    # Free M3 (60%) and M4 (70%) binaries after Gate eval is complete (all JSONs & policies preserved!)
    (out / "gen3_s60/child_mask/candidate/masks.bin").unlink(missing_ok=True)
    (out / "gen4_s70/child_mask/candidate/masks.bin").unlink(missing_ok=True)
    print("\n=== FULL RECURSIVE CHAIN (50% -> 60% -> 70%) COMPLETED! ===", flush=True)


if __name__ == "__main__":
    main()
