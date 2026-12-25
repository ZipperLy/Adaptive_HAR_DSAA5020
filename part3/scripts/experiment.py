"""Explicit commands; this module never falls back to synthetic models/data."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from adaptivehar_part3.calibration import calibrate, save_calibration
from adaptivehar_part3.data_io import read_json
from adaptivehar_part3.experiments import execute_plan, validate_plan, write_json
from adaptivehar_part3.model_io import load_keras
from adaptivehar_part3.reporting import plot_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "calibrate", "run"):
        cmd = sub.add_parser(command); cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--fixture", action="store_true", help="Reject research files; accept only labeled test fixtures")
        if command != "check": cmd.add_argument("--output", type=Path, required=True)
    plot = sub.add_parser("plot"); plot.add_argument("--run", type=Path, required=True); plot.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plot":
        plot_run(args.run, args.output); return
    plan = read_json(args.plan); base = args.plan.resolve().parent
    if args.command in ("calibrate", "run") and plan.get("readiness", {}).get("quality_main_study_released") is False:
        parser.error("Quality main study blocked by declared observability prerequisites; check/docs only until protocol is resolved")
    # Before importing Keras; no modification of global user settings.
    os.environ["KERAS_BACKEND"] = "torch"; os.environ["KERAS_HOME"] = str(ROOT/".keras-experiments")
    os.environ["MPLCONFIGDIR"] = str(ROOT/".matplotlib-experiments")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["OMP_NUM_THREADS"] = str(plan["measurement"]["threads"])
    os.environ["MKL_NUM_THREADS"] = str(plan["measurement"]["threads"])
    if args.command == "check":
        validate_plan(plan, base, fixture=args.fixture)
        print("Input contract checks passed; no models executed, no research results generated."); return
    import torch
    torch.set_num_threads(plan["measurement"]["threads"]); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == "calibrate":
        # This branch does not load any test NPZ, even for preliminary checks.
        bundles = validate_plan(plan, base, fixture=args.fixture, calibration_only=True)
        args.output.mkdir(parents=True, exist_ok=False)
        index = {}
        for spec in plan["models"]:
            model = load_keras(base, spec, plan["schema"])
            frozen, trace = calibrate(model, bundles["validation"], plan["quality"], plan["search"], base)
            child = args.output/spec["id"]; save_calibration(child, frozen, trace)
            file = child/"frozen_policy.json"
            index[spec["id"]] = {"path": str(file.resolve()), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
        write_json(args.output/"calibration_index.json", index)
    elif args.command == "run":
        execute_plan(plan, base, args.output, load_keras, fixture=args.fixture)


if __name__ == "__main__": main()
