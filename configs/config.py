# -*- coding: utf-8 -*-
"""
Tracked defaults for the pipeline.

For machine-specific settings, copy this file to ``config_local.py`` and edit
that ignored file. The config loader uses the local file when it exists.
"""

from pathlib import Path


# Root of this repository
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "input"


def find_single_input_file(patterns, label):
    # Windows glob matching is case-insensitive, so e.g. ``*.tif`` and
    # ``*.TIF`` can both return the same file. Resolve and de-duplicate the
    # paths before enforcing the "exactly one input" rule.
    matches = sorted(
        {
            path.resolve()
            for pattern in patterns
            for path in INPUT_DIR.glob(pattern)
            if path.is_file()
        }
    )

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No {label} found in {INPUT_DIR}. "
            f"Expected exactly one file matching: {patterns}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"More than one {label} found in {INPUT_DIR}. "
            f"Please keep exactly one matching file. Found: {matches}"
        )

    return matches[0]



# ---------------------------------------------------------------------
# Preprocessing input/output
# ---------------------------------------------------------------------

# Full satellite GeoTIFF input
SATELLITE_TIF = (
    find_single_input_file(
        ["*.tif", "*.tiff", "*.TIF", "*.TIFF"], "satellite GeoTIFF"
    )
    if globals().get("_RESOLVE_INPUT_FILES", True)
    else None
)

# Folder where preprocessing outputs will be written
PREPROCESS_OUTPUT = PROJECT_ROOT / "work" / "heat_input"

# Local SAM3 checkpoint installed by scripts/setup_sam3.py
SAM3_CHECKPOINT_PATH = (
    PROJECT_ROOT / "third_party" / "sam3" / "checkpoints" / "sam3.pt"
)


# ---------------------------------------------------------------------
# HEAT runtime
# ---------------------------------------------------------------------

# Singularity image or Docker-derived .sif image
SINGULARITY_IMAGE = Path("/path/to/heat_with_tensorboard.sif")

# Folder containing HEAT checkpoint files
CHECKPOINTS_DIR = PROJECT_ROOT / "third_party" / "heat" / "checkpoints"

# Main HEAT checkpoint relative to CHECKPOINTS_DIR
CHECKPOINT_RELATIVE_PATH = Path("heat_checkpoint_finetuned_512/checkpoint_best.pth")
CHECKPOINT_SHA256 = "f3fe3dade3d490ecd1d2e0ed878f78a17b87edd8383b12934c917b181d992b05"

# Container backend used by scripts/run_heat.py
# Supported values planned:
#   "singularity" = HPC / Singularity runtime
#   "docker"      = local Docker runtime
CONTAINER_BACKEND = "singularity"
DOCKER_IMAGE = (
    "vaibhavrajan79/heat_deformable-detr-image"
    "@sha256:f2c5452c4d319643f0fd0e8b47251d4f985a0a53d2c802d059366b09b1b278f6"
)
# Published tag: train_and_test (full corner evidence export, schema 2).


# ---------------------------------------------------------------------
# HEAT input/output inside this repo
# ---------------------------------------------------------------------

HEAT_INPUT_DIR = PREPROCESS_OUTPUT
HEAT_OUTPUT_DIR = PROJECT_ROOT / "work" / "heat_output"


# ---------------------------------------------------------------------
# HEAT inference settings
# ---------------------------------------------------------------------

IMAGE_SIZE = 512
CORNER_THRESH = 0.003
EDGE_THRESH = 0.50
INFER_TIMES = 1

HEAT_RESULT_NAME = ""


# ---------------------------------------------------------------------
# Optional local precompiled HEAT ops
# ---------------------------------------------------------------------

# Public users can ignore this and build ops using docs/build_heat_ops.md later.
LOCAL_HEAT_OPS_SOURCE_DIR = Path("/path/to/existing/heat/models/ops")

# ---------------------------------------------------------------------
# Postprocessing
# ---------------------------------------------------------------------

POSTPROCESS_OUTPUT_DIR = PROJECT_ROOT / "work" / "georeferenced_output"

# ---------------------------------------------------------------------
# LiDAR preprocessing / cropping
# ---------------------------------------------------------------------

MAIN_LIDAR_PATH = (
    find_single_input_file(["*.laz", "*.LAZ"], "main LiDAR LAZ")
    if globals().get("_RESOLVE_INPUT_FILES", True)
    else None
)
LIDAR_INPUT_DIR = PROJECT_ROOT / "work" / "Lidar_input"

LIDAR_EXTRA_BUFFER_M = 0.0
LIDAR_POINTS_PER_CHUNK = 2_000_000
SAVE_MERGED_LIDAR_DEBUG_FILE = True
MERGED_LIDAR_DEBUG_NAME = "merged_cropped_buildings_from_metadata.laz"


# ---------------------------------------------------------------------
# Interactive LoD2 / 3D reconstruction stage
# ---------------------------------------------------------------------

LOD2_3D_OUTPUT_DIR = PROJECT_ROOT / "work" / "3D_output"
LOD2_SNAPSHOT_DIR = LOD2_3D_OUTPUT_DIR / "snapshots"
LOD2_RMSE_CSV_PATH = LOD2_3D_OUTPUT_DIR / "roof_rmse_results.csv"

# Optional folder used to restrict which buildings are processed.
# If None, all matching GeoJSON + LAZ + GeoTIFF triplets are processed.
PROCESS_ONLY_FROM_DIR = None

# If True, scripts/run_preprocessing.py also crops the main LiDAR file
# into per-building LAZ files using geo_metadata.json.
RUN_LIDAR_CROP_IN_PREPROCESSING = True
