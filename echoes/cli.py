"""Unified command line: `python -m echoes <command> [--profile NAME]`. The Makefile calls these."""
from __future__ import annotations

import argparse
import importlib
import sys

from .config import ensure_dirs, load_profile

# command -> (module, function). Each function takes the loaded profile and the parsed arguments.
COMMANDS = {
    "data-discover": ("echoes.pipelines.acquire", "discover"),
    "data-download": ("echoes.pipelines.acquire", "download_all"),
    "data-validate": ("echoes.pipelines.acquire", "validate"),
    "preprocess": ("echoes.pipelines.prepare", "preprocess"),
    "create-splits": ("echoes.pipelines.prepare", "create_splits"),
    "embed": ("echoes.pipelines.embed", "embed_all"),
    "train-audio": ("echoes.pipelines.train", "train_audio"),
    "train-vision": ("echoes.pipelines.train", "train_vision"),
    "train-ecology": ("echoes.pipelines.ecology", "train_ecology"),
    "train-self-supervised": ("echoes.pipelines.selfsup", "train_self_supervised"),
    "train-fusion": ("echoes.pipelines.fusion", "train_fusion"),
    "fit-open-set": ("echoes.pipelines.openset", "fit_open_set"),
    "calibrate": ("echoes.pipelines.openset", "calibrate"),
    "train-vision-activity": ("echoes.pipelines.camtrap", "train_vision_activity"),
    "evaluate": ("echoes.pipelines.evaluate", "evaluate_all"),
    "discover-patterns": ("echoes.pipelines.discover", "discover_patterns"),
    "benchmark": ("echoes.pipelines.evaluate", "benchmark"),
    "seed-demo": ("echoes.pipelines.discover", "seed_observations"),
    "refresh-demo": ("echoes.pipelines.discover", "refresh_observations"),
    "build-trends": ("echoes.pipelines.trends", "build_trends"),
    "dataset-report": ("echoes.pipelines.dataset_report", "dataset_report"),
    "registry-docs": ("echoes.pipelines.docs", "write_registries"),
    "species-info": ("echoes.services.species_info", "build"),
    "extend-data": ("echoes.pipelines.extend", "extend_data"),
    "extend-splits": ("echoes.pipelines.extend", "extend_splits"),
    "extend-vision": ("echoes.pipelines.extend", "extend_vision"),
    "extend-ecology": ("echoes.pipelines.extend", "extend_ecology"),
    "compare-vision": ("echoes.pipelines.extend", "compare_vision"),
    "eval-scenes": ("echoes.pipelines.extend", "eval_scenes"),
    "run": ("echoes.pipelines.serve", "run"),
    "stop": ("echoes.pipelines.serve", "stop"),
    "test": ("echoes.pipelines.serve", "test"),
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="echoes", description="ECHOES biodiversity intelligence platform")
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--profile", default=None, help="smoke | local | hackathon | research")
    ap.add_argument("--only", default=None, help="comma-separated sub-steps, where a command supports it")
    ap.add_argument("--force", action="store_true", help="recompute even when outputs exist")
    args, rest = ap.parse_known_args(argv)
    args.rest = rest
    ensure_dirs()
    from .services import power

    power.full_speed()  # Windows slows down long jobs that have no window of their own
    profile = load_profile(args.profile)
    mod, fn = COMMANDS[args.command]
    result = getattr(importlib.import_module(mod), fn)(profile, args)
    if result is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
