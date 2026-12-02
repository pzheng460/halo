"""Profile and compare a supervised-position LM head using two points of the stock Qwen3 LoRA row."""

# ruff: noqa: T201 -- stdout carries progress and machine-readable trial records.

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path.cwd() / "scripts/benchmarks/reference"))
from launching import launch_env, launch_overrides, render_config
from rows import Point, load_rows

ROW = "qwen3-4b-sft-lora-1gpu"
HERE = Path(__file__).resolve().parent


def checked(command, filename, env):
    with filename.open("w") as log:
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        print(filename.read_text(errors="replace")[-7500:], flush=True)
        raise SystemExit(process.returncode)


def gradient_comparison(first, second):
    a = torch.load(first, map_location="cpu", weights_only=True)
    b = torch.load(second, map_location="cpu", weights_only=True)
    assert sorted(a) == sorted(b)
    x = torch.cat([a[name] for name in sorted(a)]).double()
    y = torch.cat([b[name] for name in sorted(b)]).double()
    delta = x - y
    return {
        "parameters": len(a),
        "sample_elements": x.numel(),
        "cosine": float(torch.nn.functional.cosine_similarity(x, y, dim=0)),
        "relative_l2": float(delta.norm() / x.norm()),
        "max_abs_delta": float(delta.abs().max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    row = load_rows()[ROW]
    tmpl = Path(row["config"]).read_text()
    sizes = (1024, 8192)
    print("PREPARE", sizes, flush=True)
    checked(
        [
            sys.executable,
            "scripts/benchmarks/reference/compare.py",
            "data",
            ROW,
            "--root",
            str(root),
            "--seq",
            "1024",
            "--seq",
            "8192",
        ],
        root / "prepare.log",
        os.environ,
    )
    outputs = {}
    projection_trials = []
    for rep in range(1, args.repeats + 1):
        for size in sizes if rep % 2 else tuple(reversed(sizes)):
            variants = ("base", "compact") if (rep + (size == 8192)) % 2 else ("compact", "base")
            for variant in variants:
                name = f"{size}-{rep}-{variant}"
                run_dir = root / name
                run_dir.mkdir(exist_ok=True)
                values = launch_env(root, row, Point(size, 1), args.steps, run_dir)
                env = {
                    **os.environ,
                    **values,
                    **row["env"],
                    "PROBE_INSTRUMENT": str(int(rep == 1)),
                    "HF_DATASETS_CACHE": str(run_dir / "datasets"),
                }
                config = run_dir / "config.yaml"
                config.write_text(render_config(tmpl, values))
                print("START", name, flush=True)
                start = time.monotonic()
                checked(
                    [
                        sys.executable,
                        str(HERE / "probe.py"),
                        row["script"] if variant == "base" else str((HERE / "train.py").relative_to(Path.cwd())),
                        str(config),
                        *launch_overrides(row, yaml.safe_load(tmpl)),
                    ],
                    run_dir / "launch.log",
                    env,
                )
                elapsed = time.monotonic() - start
                full = json.loads(Path(values["REF_OUT"]).read_text())
                observed = json.loads((run_dir / "probe.json").read_text())
                metrics = {
                    k: full[k]
                    for k in (
                        "num_steps",
                        "measured_from_step",
                        "step_times_s",
                        "losses",
                        "grad_norms",
                        "tokens_per_second_per_gpu",
                        "peak_mem_allocated_gib",
                        "peak_mem_reserved_gib",
                        "gpu_name",
                        "versions",
                    )
                }
                metrics.update(observed)
                metrics.update(
                    seq=size,
                    repeat=rep,
                    variant=variant,
                    wall_s=elapsed,
                    batch_sha256=hashlib.sha256(
                        json.dumps(full["batch_digests"], sort_keys=True).encode()
                    ).hexdigest(),
                )
                if rep == 1 and all((root / f"{size}-1-{side}" / "grads.pt").exists() for side in ("compact", "base")):
                    metrics["gradient_check"] = gradient_comparison(
                        root / f"{size}-1-base" / "grads.pt", root / f"{size}-1-compact" / "grads.pt"
                    )
                assert full["num_steps"] == args.steps
                if size in outputs:
                    assert outputs[size] == metrics["batch_sha256"]
                outputs[size] = metrics["batch_sha256"]
                if rep == 1:
                    projection_trials.append(
                        {
                            key: metrics[key]
                            for key in (
                                "seq",
                                "variant",
                                "batch_sha256",
                                "num_steps",
                                "measured_from_step",
                                "gpu_name",
                                "projection_outputs",
                            )
                        }
                    )
                print("TRIAL " + json.dumps(metrics, separators=(",", ":")), flush=True)
    trace = {"reference_row": ROW, "model": row["model"]["id"], "trials": projection_trials}
    (root / "projection_window.json").write_text(json.dumps(trace, indent=2) + "\n")


if __name__ == "__main__":
    main()
