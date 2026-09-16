# -*- coding: utf-8 -*-

import os
import subprocess
import sys
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from lod2_building_pipeline.config_loader import load_config


CONTAINER_HEAT_DIR = PurePosixPath("/opt/heat")
BUILD_COMMAND = (
    "cd /opt/heat/models/ops "
    "&& python3 setup.py build_ext --inplace "
    "&& python3 -c \"import torch; import MultiScaleDeformableAttention as module; "
    "print('Verified import:', module.__file__)\""
)


def build_singularity_command(cfg, heat_code_dir: Path):
    singularity_image = Path(cfg.SINGULARITY_IMAGE)

    if not singularity_image.exists():
        raise FileNotFoundError(f"Missing Singularity image: {singularity_image}")

    cmd = [
        "singularity",
        "exec",
        "--cleanenv",
        "--nv",
        "-B", f"{heat_code_dir}:{CONTAINER_HEAT_DIR}",
    ]

    for bind_path in getattr(cfg, "SINGULARITY_EXTRA_BINDS", []):
        cmd.extend(["-B", str(bind_path)])

    cmd.extend([
        str(singularity_image),
        "bash",
        "-lc",
        BUILD_COMMAND,
    ])

    return cmd


def build_docker_command(cfg, heat_code_dir: Path):
    docker_image = str(cfg.DOCKER_IMAGE)

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--shm-size=1g",
    ]
    if os.name != "nt" and hasattr(os, "getuid"):
        cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"])

    cmd.extend([
        "-v", f"{heat_code_dir}:{CONTAINER_HEAT_DIR}",
        docker_image,
        "bash",
        "-lc",
        BUILD_COMMAND,
    ])
    return cmd


def main():
    cfg = load_config(resolve_input_files=False)

    backend = getattr(cfg, "CONTAINER_BACKEND", "singularity").lower()
    heat_code_dir = PROJECT_ROOT / "third_party" / "heat"

    if not heat_code_dir.exists():
        raise FileNotFoundError(f"Missing HEAT code folder: {heat_code_dir}")

    if backend == "singularity":
        cmd = build_singularity_command(cfg, heat_code_dir)
    elif backend == "docker":
        cmd = build_docker_command(cfg, heat_code_dir)
    else:
        raise ValueError(f"Unsupported CONTAINER_BACKEND: {backend}")

    print("=" * 80)
    print("Building HEAT CUDA ops")
    print("=" * 80)
    print("Backend   :", backend)
    print("HEAT code :", heat_code_dir)
    print("=" * 80)

    subprocess.run(cmd, check=True)

    built_ops = sorted(
        (heat_code_dir / "models" / "ops").glob(
            "MultiScaleDeformableAttention*.so"
        )
    )
    if not built_ops:
        raise RuntimeError(
            "HEAT ops build command completed, but no "
            "MultiScaleDeformableAttention*.so was created in "
            f"{heat_code_dir / 'models' / 'ops'}"
        )

    for built_op in built_ops:
        print("Built      :", built_op)

    print("=" * 80)
    print("HEAT CUDA ops build finished.")
    print("=" * 80)


if __name__ == "__main__":
    main()
