# -*- coding: utf-8 -*-
"""Install the tested SAM3 stack and checkpoint inside ``third_party``."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAM3_DIR = PROJECT_ROOT / "third_party" / "sam3"
SAM3_REPOSITORY = "https://github.com/facebookresearch/sam3.git"
SAM3_COMMIT = "660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7"

TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
TORCH_VERSION = "2.10.0+cu128"
TORCHVISION_VERSION = "0.25.0+cu128"

HF_REPOSITORY = "facebook/sam3"
HF_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
CHECKPOINT_NAME = "sam3.pt"
CHECKPOINT_SHA256 = (
    "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
)
CHECKPOINT_PATH = SAM3_DIR / "checkpoints" / CHECKPOINT_NAME


def run(command: list[str], *, cwd: Path | None = None) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def git_output(*arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(SAM3_DIR), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def ensure_sam3_checkout() -> None:
    if shutil.which("git") is None:
        raise RuntimeError(
            "Git is required. Recreate/update the Conda environment from "
            "environments/environment_pipeline.yml."
        )

    if not SAM3_DIR.exists():
        SAM3_DIR.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                SAM3_REPOSITORY,
                str(SAM3_DIR),
            ]
        )
    elif not (SAM3_DIR / ".git").is_dir():
        raise RuntimeError(
            f"{SAM3_DIR} exists but is not a Git checkout. Move it aside and rerun."
        )

    origin = git_output("remote", "get-url", "origin")
    if origin.rstrip("/").removesuffix(".git") != SAM3_REPOSITORY.removesuffix(
        ".git"
    ):
        raise RuntimeError(f"Unexpected SAM3 Git origin: {origin}")

    # SAM3's own .gitignore excludes checkpoints/, so any reported path here
    # is an unexpected source modification or untracked file.
    dirty = git_output("status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise RuntimeError(
            f"The SAM3 checkout has modified tracked files:\n{dirty}\n"
            "Preserve or revert those changes before running this installer."
        )

    has_commit = subprocess.run(
        ["git", "-C", str(SAM3_DIR), "cat-file", "-e", f"{SAM3_COMMIT}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0
    if not has_commit:
        run(["git", "-C", str(SAM3_DIR), "fetch", "origin", SAM3_COMMIT])

    run(["git", "-C", str(SAM3_DIR), "checkout", "--detach", SAM3_COMMIT])
    actual_commit = git_output("rev-parse", "HEAD")
    if actual_commit != SAM3_COMMIT:
        raise RuntimeError(
            f"SAM3 revision mismatch: expected {SAM3_COMMIT}, got {actual_commit}"
        )


def install_python_dependencies() -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"Python 3.12 is required; this interpreter is {sys.version.split()[0]}. "
            "Activate the lod2_pipeline Conda environment first."
        )

    if sys.platform not in {"win32", "linux"}:
        raise RuntimeError("This CUDA pipeline is supported on Windows and Linux.")

    import numpy as np

    numpy_version = tuple(int(part) for part in np.__version__.split(".")[:2])
    if not (numpy_version >= (1, 26) and numpy_version < (2, 0)):
        raise RuntimeError(
            f"SAM3 requires NumPy >=1.26,<2; found {np.__version__}. Run `conda "
            "env update --name lod2_pipeline --file "
            "environments/environment_pipeline.yml --prune` first."
        )

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "setuptools==80.9.0",
            "wheel",
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            f"torch=={TORCH_VERSION}",
            f"torchvision=={TORCHVISION_VERSION}",
            "--index-url",
            TORCH_INDEX_URL,
        ]
    )
    if sys.platform == "win32":
        # Conda Pillow and pip torchvision both ship jpeg8.dll on Windows.
        # The self-contained Pillow wheel makes canonical SAM3 imports work.
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                "pillow==12.3.0",
            ]
        )

    runtime_dependencies = [
        "timm==1.0.29",
        "ftfy==6.1.1",
        "regex==2026.9.3",
        "iopath==0.1.10",
        "typing-extensions==4.16.0",
        "huggingface-hub==1.30.0",
        "einops==0.8.1",
        "psutil==7.0.0",
        "pycocotools==2.0.10",
    ]
    if sys.platform == "win32":
        # PyTorch bundles Triton on Linux. Windows needs this matching build.
        runtime_dependencies.append("triton-windows==3.6.0.post26")

    run([sys.executable, "-m", "pip", "install", *runtime_dependencies])
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            "--no-deps",
            "-e",
            str(SAM3_DIR),
        ]
    )
    run([sys.executable, "-m", "pip", "check"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_checkpoint() -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_PATH.exists():
        try:
            from huggingface_hub import hf_hub_download

            cached_path = Path(
                hf_hub_download(
                    repo_id=HF_REPOSITORY,
                    filename=CHECKPOINT_NAME,
                    revision=HF_REVISION,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not download the gated SAM3 checkpoint. Request access at "
                "https://huggingface.co/facebook/sam3, run `hf auth login`, and "
                "then rerun this script."
            ) from exc

        try:
            os.link(cached_path, CHECKPOINT_PATH)
            print(f"Hard-linked cached checkpoint to {CHECKPOINT_PATH}")
        except OSError:
            print(f"Copying checkpoint to {CHECKPOINT_PATH} ...")
            shutil.copy2(cached_path, CHECKPOINT_PATH)

    print("Verifying SAM3 checkpoint checksum ...", flush=True)
    actual_hash = sha256(CHECKPOINT_PATH)
    if actual_hash != CHECKPOINT_SHA256:
        raise RuntimeError(
            f"Checkpoint checksum mismatch for {CHECKPOINT_PATH}.\n"
            f"Expected: {CHECKPOINT_SHA256}\nActual:   {actual_hash}\n"
            "Move the file aside and rerun this installer."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-model-check",
        action="store_true",
        help="Verify imports only instead of loading the 3.45 GB model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Installing SAM3 under: {SAM3_DIR}")
    ensure_sam3_checkout()
    install_python_dependencies()
    ensure_checkpoint()

    verify_command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "verify_sam3.py"),
        "--checkpoint",
        str(CHECKPOINT_PATH),
    ]
    if args.skip_model_check:
        verify_command.append("--imports-only")
    run(verify_command, cwd=PROJECT_ROOT)

    print("SAM3 installation and verification completed successfully.")


if __name__ == "__main__":
    main()
