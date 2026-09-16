# HEAT runtime notes

This project uses HEAT as the 2D roof skeleton extraction backend.

The public repository does not include:

- local machine paths
- checkpoints
- compiled CUDA extension files
- Singularity .sif images
- training or inference outputs

## Docker image

Published image:

    docker pull vaibhavrajan79/heat_deformable-detr-image:train_and_test

Pinned release used by the configuration:

    docker pull vaibhavrajan79/heat_deformable-detr-image@sha256:f2c5452c4d319643f0fd0e8b47251d4f985a0a53d2c802d059366b09b1b278f6

The September 2026 update adds full corner evidence to inference NPY files while preserving their existing graph fields. It uses the original installed runtime and weights; it does not retrain HEAT or reinstall dependencies. The old `with_tensorboard` image remains available at digest `sha256:3e6bb363715fd18d15b87ae65f632ee71bf1dd717e330e5b51d347a0f351315b`.

See [HEAT prediction export](heat_prediction_export.md) for the schema, coordinate mapping and unchanged graph contract. The packaged training scripts and TensorBoard remain available. Inference was tested using the packaged code without a host source mount; both training command parsers and TensorBoard were checked, without starting a new training run.

The pipeline's launcher bind-mounts `third_party/heat` onto `/opt/heat`, replacing the packaged source for that container. The host copy must therefore contain both the updated `infer.py` and `prediction_export.py`. An old local inference script will keep producing old-format results even with the new image. [Docker bind-mount behavior](https://docs.docker.com/engine/storage/bind-mounts/).

Docker Desktop runs the Linux engine used by HEAT on Windows. The engine must remain running in the background during inference; the dashboard window can be closed. Docker Hub stores and distributes images rather than running your GPU workload. [Docker Desktop's WSL backend](https://docs.docker.com/desktop/features/wsl/).

## Running with Singularity on HPC

Create or provide a Singularity image, copy `configs/config.py` to the ignored
`configs/config_local.py`, and set its path in the local file.

Example values inside `configs/config_local.py`:

    SINGULARITY_IMAGE = Path("/path/to/heat_with_tensorboard.sif")
    CHECKPOINTS_DIR = Path("/path/to/checkpoints")

Then run:

    python scripts/prepare_heat_input.py
    python scripts/run_heat.py

## HEAT CUDA ops

The compiled file:

    MultiScaleDeformableAttention*.so

is not committed to GitHub because it is machine-specific.

Build it through the pipeline helper:

    python scripts/build_heat_ops.py

This builds the extension inside the configured Docker/Singularity backend.

Or, if you already have a compatible compiled `.so` locally, set this in
`configs/config_local.py`:

    LOCAL_HEAT_OPS_SOURCE_DIR = Path("/path/to/existing/heat/models/ops")

Then run:

    python scripts/setup_heat_ops_from_local.py
