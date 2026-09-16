# -*- coding: utf-8 -*-
"""Verify the pinned Torch/SAM3 installation, with an optional real-tile test."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAM3_DIR = (PROJECT_ROOT / "third_party" / "sam3").resolve()
DEFAULT_CHECKPOINT = EXPECTED_SAM3_DIR / "checkpoints" / "sam3.pt"
EXPECTED_CHECKPOINT_SHA256 = (
    "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the pinned sam3.pt checkpoint.",
    )
    parser.add_argument(
        "--imports-only",
        action="store_true",
        help="Do not construct the model from the checkpoint.",
    )
    parser.add_argument(
        "--tile-test",
        action="store_true",
        help="Run one 1024x1024 tile from the satellite raster.",
    )
    parser.add_argument(
        "--raster",
        type=Path,
        help="Raster for --tile-test (defaults to the single TIF in input/).",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit CPU-only verification (the full pipeline will be very slow).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tile_test and args.imports_only:
        raise ValueError("--tile-test cannot be combined with --imports-only")
    if args.raster is not None and not args.tile_test:
        raise ValueError("--raster requires --tile-test")

    # Validate the normal standalone import order in an isolated process. The
    # main process then imports the actual pipeline module, whose geospatial
    # libraries intentionally load before pip's CUDA libraries on Windows.
    canonical_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; import torchvision; "
                "from sam3.model_builder import build_sam3_image_model"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if canonical_probe.returncode != 0:
        raise RuntimeError(
            "Canonical Torch/SAM3 import failed:\n"
            f"{canonical_probe.stdout}{canonical_probe.stderr}"
        )
    print("Canonical Torch/SAM3 import: passed")

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from lod2_building_pipeline.preprocessing import heat_data_creator

    import rasterio
    import sam3
    import torch
    import torchvision
    import triton
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    if (
        torch.__version__ != "2.10.0+cu128"
        or torchvision.__version__ != "0.25.0+cu128"
        or torch.version.cuda != "12.8"
    ):
        raise RuntimeError(
            "Unexpected Torch stack: expected torch 2.10.0+cu128, torchvision "
            "0.25.0+cu128, and CUDA 12.8; got "
            f"{torch.__version__}, {torchvision.__version__}, and CUDA "
            f"{torch.version.cuda}."
        )

    sam3_source = Path(sam3.__file__).resolve()
    if not sam3_source.is_relative_to(EXPECTED_SAM3_DIR):
        raise RuntimeError(
            f"SAM3 imported from {sam3_source}, expected it under {EXPECTED_SAM3_DIR}."
        )

    cuda_available = torch.cuda.is_available()
    if not cuda_available and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not available to PyTorch. Check the NVIDIA driver and ensure "
            "the lod2_pipeline environment is active."
        )

    print(f"Python        : {sys.version.split()[0]}")
    print(f"Torch         : {torch.__version__}")
    print(f"Torchvision   : {torchvision.__version__}")
    print(f"Torch CUDA    : {torch.version.cuda}")
    print(f"Triton        : {triton.__version__}")
    print(f"Rasterio      : {rasterio.__version__}")
    print(f"CUDA available: {cuda_available}")
    if cuda_available:
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
    print(f"SAM3 source   : {sam3_source}")

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SAM3 checkpoint not found: {checkpoint_path}\n"
            "Run: python scripts/setup_sam3.py"
        )

    print("Checkpoint    :", checkpoint_path)
    print("Checking checkpoint SHA-256 ...", flush=True)
    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            "SAM3 checkpoint SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_CHECKPOINT_SHA256}\nActual:   {checkpoint_hash}"
        )

    if args.imports_only:
        print("SAM3 import verification passed.")
        return

    device = "cuda" if cuda_available else "cpu"
    print(f"Loading SAM3 model on {device} ...", flush=True)
    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint_path),
        load_from_HF=False,
        device=device,
    )
    processor = Sam3Processor(model, device=device, confidence_threshold=0.20)
    parameter_device = str(next(model.parameters()).device)
    print(f"Model device  : {parameter_device}")

    if args.tile_test:
        import numpy as np
        from rasterio.windows import Window

        if args.raster is not None:
            raster_path = args.raster.resolve()
        else:
            input_dir = PROJECT_ROOT / "input"
            matches = sorted(
                {
                    path.resolve()
                    for pattern in ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
                    for path in input_dir.glob(pattern)
                    if path.is_file()
                }
            )
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected exactly one satellite TIF in {input_dir}; found {matches}. "
                    "Alternatively pass --raster PATH."
                )
            raster_path = matches[0]

        with rasterio.open(raster_path) as dataset:
            tile_width = min(1024, dataset.width)
            tile_height = min(1024, dataset.height)
            column = max((dataset.width - tile_width) // 2, 0)
            row = max((dataset.height - tile_height) // 2, 0)
            window = Window(column, row, tile_width, tile_height)
            rgb = dataset.read(indexes=[1, 2, 3], window=window)

        rgb_hwc = np.moveaxis(rgb, 0, -1)
        rgb_uint8 = heat_data_creator.rgb_to_uint8(rgb_hwc)
        mask = heat_data_creator.sam3_predict_union_mask(processor, rgb_uint8)
        if mask.shape != (tile_height, tile_width) or mask.dtype != np.uint8:
            raise RuntimeError(
                f"Unexpected mask result: shape={mask.shape}, dtype={mask.dtype}"
            )
        print(f"Tile tested    : {raster_path} @ ({column}, {row})")
        print(f"Mask result    : {mask.shape}, uint8, {int(mask.sum())} positive pixels")
        if cuda_available:
            peak_gib = torch.cuda.max_memory_allocated() / 1024**3
            print(f"Peak CUDA use  : {peak_gib:.2f} GiB")

    print("SAM3 model verification passed.")


if __name__ == "__main__":
    main()
