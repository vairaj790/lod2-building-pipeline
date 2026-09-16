# LoD2 Building Pipeline

This repository is a pipeline for generating georeferenced 2D roof skeletons from satellite imagery and fusing them with LiDAR for downstream LoD2 building reconstruction.

The pipeline takes satellite imagery and LiDAR point-cloud data as input and produces georeferenced roof skeletons and interactive LoD2 building reconstructions. In general, the workflow first identifies building-like regions from satellite imagery, extracts 2D roof structures, restores their map coordinates, and then combines them with LiDAR height information to generate 3D building geometry.

The main external models used in this pipeline are:

- **SAM 3**: used during preprocessing to segment building/roof-like regions from satellite imagery and generate per-building image crops.
- **HEAT**: used to predict 2D roof skeletons from the cropped building images.

Current implemented stages:

1. **Preprocessing**: Cropping satellite imagery into HEAT-compatible per-building crops
2. **Preprocessing**: Cropping a LiDAR point file into per-building crops
3. **HEAT**: Running HEAT inference through Docker or Singularity
4. **Postprocessing**: Reassigning georeferencing to HEAT outputs
5. **Main LoD2 Generation**: Interactive 2D skeleton correction and LiDAR-based LoD2 reconstruction

![LoD2 building pipeline workflow](docs/figures/Workflow_LOD2_PIPELINE.png)

## Repository structure

    configs/
      config.py                         Configuration file

    environments/
      environment_pipeline.yml          Environment for preprocessing and postprocessing
      environment_interactive_lod2.yml  Environment for interactive LoD2 reconstruction

    scripts/
      setup_sam3.py                      Install pinned Torch/SAM3 and checkpoint
      verify_sam3.py                     Verify imports, model load, and a real raster tile
      run_preprocessing.py              Run satellite preprocessing using SAM3 and LiDAR cropping
      prepare_heat_input.py             Prepare HEAT-compatible input folder
      build_heat_ops.py                 Build HEAT CUDA extension
      run_heat.py                       Run HEAT inference
      run_postprocessing.py             Reassign georeferencing to HEAT outputs
      run_interactive_lod2.py           Run interactive 2D/3D LoD2 reconstruction
      run_pipeline.py                   Run preprocessing + HEAT + postprocessing workflow

    src/
      lod2_building_pipeline/
        preprocessing/
        postprocessing/
        lod2/

    third_party/
      heat/                             Modified HEAT code used by the pipeline
      sam3/                             Local pinned SAM3 checkout (created during setup)

## Requirements

- Conda
- An NVIDIA GPU and a driver compatible with CUDA 12.8
- Docker with NVIDIA GPU support, or Singularity/Apptainer with `--nv`
- A Hugging Face account with access to the gated [facebook/sam3 model](https://huggingface.co/facebook/sam3)

Run all commands below from the repository root.

## Install the pipeline environment

Create the main pipeline environment:

    conda env create -f environments/environment_pipeline.yml
    conda activate lod2_pipeline

For an environment that already exists, update it first:

    conda env update --name lod2_pipeline --file environments/environment_pipeline.yml --prune
    conda activate lod2_pipeline

### Install Torch and SAM3

SAM3 is installed inside this repository at `third_party/sam3`; The source folder and its approximately 3.45 GB checkpoint are intentionally ignored by Git. The tracked setup script recreates them at exact, tested revisions.

First request access to the gated model page linked above, then authenticate in the activated environment:

    hf auth login

Run the installer:

    python scripts/setup_sam3.py

The installer performs all of the following:

- installs PyTorch 2.10.0 and torchvision 0.25.0 from the CUDA 12.8 wheel index;
- installs a compatible Pillow wheel on Windows to avoid a native-DLL collision with torchvision;
- clones Meta's SAM3 source at commit `660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7` into `third_party/sam3`;
- installs the additional runtime dependencies needed by this SAM3 checkout;
- downloads the pinned `facebook/sam3` checkpoint to `third_party/sam3/checkpoints/sam3.pt` and verifies its SHA-256;
- imports SAM3, checks CUDA, and constructs the model from the local checkpoint.

The operation is safe to rerun. If the checkpoint is already in the Hugging Face cache on the same drive, the installer hard-links it instead of storing another 3.45 GB copy.

After adding the satellite input, test one real 1024 x 1024 raster tile without running the complete preprocessing stage:

    python scripts/verify_sam3.py --tile-test

Success must include `CUDA available: True`, a SAM3 source path under this repository, and `SAM3 model verification passed.`

Torch and SAM3 run in the host Conda environment. HEAT runs in Docker or Singularity and has a separate containerized Torch/CUDA environment.

## Local configuration

Do not put machine-specific paths in the tracked `configs/config.py`. Create a private local copy:

Windows PowerShell:

    Copy-Item configs/config.py configs/config_local.py

Linux:

    cp configs/config.py configs/config_local.py

The loader checks for the exact path `configs/config_local.py`. When that file exists, it uses it instead of `configs/config.py` and prints `Using local config: ...` at startup. The local file is ignored by Git.

For Docker, set:

    CONTAINER_BACKEND = "docker"

For Singularity/Apptainer, set:

    CONTAINER_BACKEND = "singularity"
    SINGULARITY_IMAGE = Path("/absolute/path/to/heat_with_tensorboard.sif")

Keep the local SAM3 checkpoint setting as:

    SAM3_CHECKPOINT_PATH = PROJECT_ROOT / "third_party" / "sam3" / "checkpoints" / "sam3.pt"

## Add input data

Place exactly one satellite image (`.tif` or `.tiff`) and one LiDAR point cloud (`.laz`) in:

    input/

## HEAT runtime

The HEAT backend can be run through:

    CONTAINER_BACKEND = "singularity"

or:

    CONTAINER_BACKEND = "docker"

The Docker image used by default is:

    vaibhavrajan79/heat_deformable-detr-image:train_and_test

## Download the HEAT checkpoint

Linux:

    pushd third_party/heat/checkpoints
    wget -O heat_checkpoint_finetuned_512.zip "https://cloud.uni-jena.de/public.php/dav/files/eftr8LboGGoSSEQ/?accept=zip"
    unzip heat_checkpoint_finetuned_512.zip
    rm -f heat_checkpoint_finetuned_512.zip
    popd

Windows PowerShell:

    Push-Location third_party/heat/checkpoints
    Invoke-WebRequest -Uri "https://cloud.uni-jena.de/public.php/dav/files/eftr8LboGGoSSEQ/?accept=zip" -OutFile heat_checkpoint_finetuned_512.zip
    Expand-Archive -LiteralPath .\heat_checkpoint_finetuned_512.zip -DestinationPath .
    Remove-Item -LiteralPath .\heat_checkpoint_finetuned_512.zip
    Pop-Location

Confirm that this file exists:

    third_party/heat/checkpoints/heat_checkpoint_finetuned_512/checkpoint_best.pth

Its expected SHA-256 is `f3fe3dade3d490ecd1d2e0ed878f78a17b87edd8383b12934c917b181d992b05`; `run_heat.py` checks it before starting the container.

## Build HEAT CUDA ops

The compiled file `MultiScaleDeformableAttention*.so` is not committed because it is machine- and container-specific. Build it once for each machine/runtime:

    python scripts/build_heat_ops.py

The script builds the extension inside the configured Docker or Singularity environment and verifies that it can be imported there.

## Run main pipeline

After completing the setup above, run preprocessing, HEAT inference, and output georeferencing with one command:

    python scripts/run_pipeline.py

Preprocessing is enabled by default for a fresh run. To reuse an existing `work/heat_input` directory:

    python scripts/run_pipeline.py --skip-preprocessing

The same stages can also be run individually. Preprocessing creates HEAT per-building crops, `geo_metadata.json`, and per-building LiDAR crops:

    python scripts/run_preprocessing.py

Prepare HEAT input:

    python scripts/prepare_heat_input.py

Run HEAT inference:

    python scripts/run_heat.py

Reassign georeferencing to HEAT outputs:

    python scripts/run_postprocessing.py

## Interactive LoD2 reconstruction

The final LoD2 reconstruction stage is interactive. It opens 2D and 3D windows for correcting roof skeletons, validating geometry, and fusing roof/base heights from LiDAR. It uses the georeferenced HEAT output produced in the previous stage together with the cropped LiDAR files to generate 3D building models.

This stage requires a graphical Python session.

Create the interactive environment:

    conda env create -f environments/environment_interactive_lod2.yml
    conda activate lod2_interactive

Run:

    python scripts/run_interactive_lod2.py

### 2D DELETE mode controls

    Left click near geometry     Select nearest edge/vertex
    Left drag                    Rectangle-select vertices/edges
    E                            Delete selected edge(s)
    V                            Delete selected vertex/vertices and incident edges
    U                            Undo last delete
    A                            Accept/save updated 2D skeleton
    D                            Switch to DELETE mode
    T                            Toggle GeoTIFF overlay
    C                            Tag connected components
    3                            Build 3D result and open 3D validator
    Q                            Quit batch without saving
    Close window                 Quit batch without saving

### 2D EDIT mode controls

    Left click                   Add new vertex
    Right click                  Select point/line
    Right double click           Connect two selected points
    X                            Delete selected point/line
    U or Z                       Undo last edit action
    A                            Accept/save edited 2D skeleton
    D or E                       Switch mode

### 3D preview controls

    N                            Save and next
    P                            Save and previous
    R                            Redo this file without saving
    Q                            Quit batch without saving
    L                            Toggle LiDAR/debug overlays
    O                            Toggle previous red roof edges
    F                            Toggle fitted blue roof plane overlays
    G                            Toggle generated roof surfaces
    W                            Toggle wall surfaces
    S                            Save PNG snapshot
    Close window                 Quit without saving

## Acknowledgements and citations

This pipeline builds on external codes and models. If you use this repository, please also cite the original works listed below.

### SAM 3

This project uses [SAM 3](https://github.com/facebookresearch/sam3) for segmentation-based preprocessing.

BibTeX:

    @misc{carion2025sam3segmentconcepts,
          title={SAM 3: Segment Anything with Concepts},
          author={Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and Roman Rädle and Triantafyllos Afouras and Effrosyni Mavroudi and Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and Aishwarya Kamath and Ho Kei Cheng and Piotr Dollár and Nikhila Ravi and Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
          year={2025},
          eprint={2511.16719},
          archivePrefix={arXiv},
          primaryClass={cs.CV},
          url={https://arxiv.org/abs/2511.16719},
    }

### HEAT

This project uses a modified version of the outdoor reconstruction [HEAT](https://github.com/woodfrog/heat) for 2D roof skeleton extraction.

BibTeX:

    @inproceedings{chen2022heat,
         title={HEAT: Holistic Edge Attention Transformer for Structured Reconstruction},
         author={Chen, Jiacheng and Qian, Yiming and Furukawa, Yasutaka},
         booktitle={IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
         year={2022}
    }
