"""Compare long-context capacity on one H100. Run from the candidate tree with a clean base checkout."""

# ruff: noqa: T201 -- stream each completed trial before the next GPU launch.

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from scripts.benchmarks.reference.judging import digest_sha256
from scripts.benchmarks.reference.launching import (
    DOES_NOT_FIT,
    FITS,
    OOM_PATTERN,
    launch_env,
    launch_overrides,
    render_config,
    run_launch,
)
from scripts.benchmarks.reference.rows import Point, load_rows, resolve_largest_batch

ROW = "qwen3-4b-sft-lora-1gpu"
LENGTHS = (16384, 32768)
VARIANTS = ("base", "compact")
CANDIDATE_SCRIPTS = {
    "compact": "competition/experiments/supervised_head/train.py",
    "tiled": "competition/experiments/supervised_head/train_tiled.py",
    "fast": "scripts/training/sft.py",
}


def run_trial(root, base, head, row, point, variant, repeat, steps):
    tree = base if variant == "base" else head
    name = f"{point.key}-{variant}-{repeat}"
    run_dir = root / name
    run_dir.mkdir()
    values = launch_env(root, row, point, steps, run_dir)
    template = (tree / row["config"]).read_text()
    config = run_dir / "config.yaml"
    config.write_text(render_config(template, values))
    script = row["script"] if variant == "base" else CANDIDATE_SCRIPTS[variant]
    command = [
        sys.executable,
        "scripts/benchmarks/reference/recording.py",
        script,
        str(config),
        *launch_overrides(row, yaml.safe_load(template)),
    ]
    log = run_dir / "launch.log"
    env = {**values, **row["env"], "HF_DATASETS_CACHE": str(run_dir / "datasets")}
    env["HALO_QWEN3_FLASH_CE"] = "1" if variant == "fast" else "0"
    print("START", name, flush=True)
    start = time.monotonic()
    status = run_launch(command, tree, env, log, timeout=300, grace=10)
    trial = {
        "seq": point.seq,
        "batch": point.batch,
        "variant": variant,
        "repeat": repeat,
        "entrypoint": script,
        "env": {"HALO_QWEN3_FLASH_CE": env["HALO_QWEN3_FLASH_CE"]},
        "status": status,
        "wall_s": time.monotonic() - start,
    }
    if status == FITS:
        raw = json.loads(Path(values["REF_OUT"]).read_text())
        if raw["num_steps"] != steps or raw["world_size"] != 1 or "H100" not in raw["gpu_name"]:
            raise RuntimeError(f"Wrong completed workload: {name}")
        trial.update(raw, batch_sha256=digest_sha256(raw["batch_digests"]))
        with Path(values["REF_CANON"]).open() as source:
            trial["canonical_supervised_per_row"] = [
                sum(label != -100 for label in json.loads(line)["labels"][1:])
                for line in itertools.islice(source, steps * point.batch)
            ]
    else:
        lines = log.read_text(errors="replace").splitlines()
        if status == DOES_NOT_FIT:
            trial["oom"] = next(line.strip() for line in reversed(lines) if OOM_PATTERN.search(line))
        else:
            trial["error"] = "\n".join(lines[-35:])
    print("TRIAL " + json.dumps(trial, separators=(",", ":")), flush=True)
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base-tree", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prepared", action="store_true", help="use data already baked by compare.py data")
    parser.add_argument("--variants", nargs="+", choices=["base", *CANDIDATE_SCRIPTS], default=VARIANTS)
    parser.add_argument(
        "--points",
        nargs="+",
        metavar="SEQxBATCH",
        help="probe only these shapes; batches outside the reference cap are exploratory",
    )
    args = parser.parse_args()
    if args.steps < 6 or args.repeats < 1:
        parser.error("need at least six steps and one repeat")
    gpu_names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if gpu_names != ["NVIDIA H100 80GB HBM3"]:
        parser.error(f"this capacity benchmark requires a single H100 SXM 80 GB; nvidia-smi reports {gpu_names}")
    base, head, root = args.base_tree.resolve(), Path.cwd(), args.root.resolve()
    variants = args.variants
    if len(set(variants)) != len(variants):
        parser.error("use each variant once")
    for variant in variants:
        if variant != "base" and not (head / CANDIDATE_SCRIPTS[variant]).is_file():
            parser.error(f"{variant} requires {CANDIDATE_SCRIPTS[variant]} in the candidate checkout")
    root.mkdir(parents=True, exist_ok=True)
    row = load_rows()[ROW]
    points = []
    for value in args.points or []:
        seq, separator, batch = value.partition("x")
        if separator != "x" or not seq.isdecimal() or not batch.isdecimal():
            parser.error(f"invalid point {value}")
        point = Point(int(seq), int(batch))
        if point.seq not in LENGTHS or point.batch < 1 or point in points:
            parser.error(f"expected a unique 16K or 32K shape, got {value}")
        if args.steps * point.batch > row["steps"] * resolve_largest_batch(row, point.seq):
            parser.error(f"{value} needs more distinct canonical rows than the reference row bakes")
        points.append(point)
    if not args.prepared:
        subprocess.run(
            [
                sys.executable,
                "scripts/benchmarks/reference/compare.py",
                "data",
                ROW,
                "--root",
                str(root),
                "--seq",
                "16384",
                "--seq",
                "32768",
            ],
            cwd=base,
            env={**os.environ, "PYTHONPATH": str(base)},
            check=True,
        )
    trials = []
    fit = {}

    def measure(point, variant, rep):
        trial = run_trial(root, base, head, row, point, variant, rep, args.steps)
        trials.append(trial)
        (root / "capacity.json").write_text(
            json.dumps(
                {
                    "reference_row": ROW,
                    "model": row["model"]["id"],
                    "model_revision": row["model"]["revision"],
                    "steps": args.steps,
                    "repeats": args.repeats,
                    "trials": trials,
                },
                indent=2,
            )
            + "\n"
        )
        if trial["status"] not in (FITS, DOES_NOT_FIT):
            raise RuntimeError(f"{point.key} {variant}: {trial['status']}\n{trial['error']}")
        return trial["status"] == FITS

    # Find both endpoints on each implementation. Test interior batches wherever
    # an endpoint OOM leaves the largest fitting batch undetermined.
    if not points:
        points = [Point(seq, batch) for seq in LENGTHS for batch in (1, resolve_largest_batch(row, seq))]
    for variant in variants:
        for point in points:
            fit[point, variant] = measure(point, variant, 1)
    for seq in () if args.points else LENGTHS:
        cap = resolve_largest_batch(row, seq)
        pending = [v for v in variants if not fit[Point(seq, cap), v]]
        for batch in range(cap - 1, 1, -1):
            if not pending:
                break
            point = Point(seq, batch)
            points.append(point)
            for variant in variants:
                fit[point, variant] = measure(point, variant, 1)
            pending = [v for v in pending if not fit[point, v]]
    for rep in range(2, args.repeats + 1):
        for point in points if rep % 2 else reversed(points):
            for variant in variants if rep % 2 else reversed(variants):
                if fit[point, variant] and not measure(point, variant, rep):
                    raise RuntimeError(f"{point.key} {variant} fit inconsistently")
    print("FINISHED", len(trials), flush=True)


if __name__ == "__main__":
    main()
