# -*- coding: utf-8 -*-

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from lod2_building_pipeline.config_loader import load_config


def run_script(script_relative_path: str):
    script_path = PROJECT_ROOT / script_relative_path

    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    print("=" * 80)
    print(f"Running: {script_relative_path}")
    print("=" * 80)

    subprocess.run([sys.executable, str(script_path)], check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run preprocessing, HEAT inference, and georeferencing."
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Reuse existing work/heat_input crops instead of regenerating them.",
    )
    parser.add_argument(
        "--skip-heat-inference",
        action="store_true",
        help="Skip HEAT inference and reuse its existing output.",
    )
    parser.add_argument(
        "--skip-postprocessing",
        action="store_true",
        help="Do not georeference the HEAT output.",
    )
    parser.add_argument(
        "--setup-heat-ops-from-local",
        action="store_true",
        help=(
            "Copy an extension from LOCAL_HEAT_OPS_SOURCE_DIR. Normally unnecessary "
            "after running scripts/build_heat_ops.py."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(resolve_input_files=not args.skip_preprocessing)

    print("=" * 80)
    print("LOD2 Building Pipeline - preprocessing + HEAT inference")
    print("=" * 80)
    print("Project root      :", cfg.PROJECT_ROOT)
    print("Preprocess output :", cfg.PREPROCESS_OUTPUT)
    print("HEAT input        :", cfg.HEAT_INPUT_DIR)
    print("HEAT output       :", cfg.HEAT_OUTPUT_DIR)
    print("=" * 80)

    if not args.skip_preprocessing:
        run_script("scripts/run_preprocessing.py")

    # Preparing these aliases is cheap and idempotent, including when existing
    # preprocessing output is reused.
    if not args.skip_heat_inference:
        run_script("scripts/prepare_heat_input.py")

    if args.setup_heat_ops_from_local:
        run_script("scripts/setup_heat_ops_from_local.py")

    if not args.skip_heat_inference:
        run_script("scripts/run_heat.py")

    if not args.skip_postprocessing:
        run_script("scripts/run_postprocessing.py")

    print("=" * 80)
    print("Preprocessing + HEAT inference workflow finished.")
    print("=" * 80)


if __name__ == "__main__":
    main()
