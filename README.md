# FLiTo: Fast High-Fidelity 3D Generation via Image Supervision

[Dorian Chan*](https://dorianchan.com/), [Niki Nezakati*](https://nikinezakati.github.io), [Muhammed Kocabas](https://github.com/mkocabas), 
[Vishwanath Saragadam](https://vishwa91.github.io), [Oncel Tuzel](https://www.onceltuzel.net), [Jen-Hao Rick Chang*](https://rick-chang.github.io)

**ICLR 2027**

<p align="center">
<a href="https://arxiv.org/abs/2612.29504"><img src='https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white' alt='arXiv'></a>
<a href="https://apple-aiml-research.github.io/ml-flito/"><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
<a href="https://huggingface.co/apple/FLiTo"><img src='https://img.shields.io/badge/Hugging_Face-Models-yellow?logo=huggingface&logoColor=white' alt='Hugging Face'></a>
</p>


## Overview

![teaser](/assets/teaser.png)

FLiTo is a fast one-step image-to-3D model: it takes 0.2 s on B200 and 3.2 s on a MacBook with M5 Max.
We design novel losses that retain the high quality of [LiTo](https://github.com/apple/ml-lito) (Surface Light
Field Tokenization, ICLR 2026) during distillation. FLiTo generates the latent tokens of LiTo's tokenizer, which
decodes them into 3D Gaussians with view-dependent appearance, and into meshes.  

This repository contains:
- the interactive image-to-3D demo, for Linux with GPU or macOS with Apple silicon;
- the training recipes: the FLiTo distillation recipes, and the MeanFlow LiTo teacher two of them
  start from;
- the LiTo code they build on (`import lito`): the tokenizer and the generator trainer. To train the
  tokenizer itself, use [ml-lito](https://github.com/apple/ml-lito).

> **Note:** ml-flito and ml-lito both install a Python package named `lito`. Install them in separate
> environments. The steps below create a new virtual environment inside the repo.    

## Installation

### Prerequisites
- **macOS 14+ on Apple silicon**: for the demo only. It uses [MLX](https://github.com/ml-explore/mlx).
- **Linux with an NVIDIA GPU**: for training and the demo. The environment is written for A100, H100 and B200
  GPUs and tested on B200; it needs an NVIDIA driver for CUDA 12.8 (R570 or newer). Its CUDA extensions are
  compiled for those GPUs' compute capabilities, `TORCH_CUDA_ARCH_LIST="8.0;9.0;10.0"` in `pyproject.toml`
  (code for 8.0 also runs on later 8.x GPUs, such as the L40S). For another GPU, add its
  [compute capability](https://developer.nvidia.com/cuda-gpus) to that list before you run the setup, e.g.
  `"8.0;9.0;10.0;12.0"` for an RTX PRO 6000 Blackwell (untested).
- [pixi](https://pixi.sh) 0.82.0 manages the environment; the setup scripts install that version (into
  `~/.pixi/bin`) unless it is already installed. `pixi.lock` pins the whole environment (Python 3.11,
  PyTorch 2.9.1, CUDA 12.8, ...).

### Steps

Clone the repository with its submodules:

```sh
git clone --recurse-submodules --single-branch https://github.com/apple-aiml-research/ml-flito.git
cd ml-flito
```

Then run the block for your machine: it sets up the environment (under `.pixi/`) and starts the demo. The
optional lines add the demo's extras; run them before starting the demo.

**macOS, demo** (setup: a few minutes)

```sh
bash env/setup_mac.sh
pixi run setup_mtlgemm    # optional: faster SDF and PBR meshes (needs Xcode's Metal Toolchain, see below)
pixi run hf auth login    # optional: background removal on the GPU, not the CPU (accept BRIA's terms at
                          # https://huggingface.co/briaai/RMBG-2.0 first)
pixi run python demos/flito/fastapi_flito_demo.py --port 8000
```

**Linux, demo only** (setup: about 25 minutes on a B200 node)

```sh
PIXI_ENV=infer bash env/setup.sh
pixi run -e infer python demos/flito/fastapi_flito_demo.py --port 8000
```

**Linux, training and demo** (setup: about 2.5 hours on a B200 node)

```sh
bash env/setup.sh
pixi run python demos/flito/fastapi_flito_demo.py --port 8000
```

Then open `http://localhost:8000` in a browser (on a remote machine, forward the port first:
`ssh -L 8000:localhost:8000 <machine>`). See [Interactive image-to-3D demo](#interactive-image-to-3d-demo) for
the demo's options.

Notes:
- The demo-only setup creates the smaller `infer` environment, without the training packages. Run every command in
  it with `pixi run -e infer ...`, as above.
- On Linux, `env/setup.sh` also installs, with `apt` (as root or with `sudo`), the system libraries that headless
  Open3D and Blender need. It then compiles several CUDA extensions against the environment
  (`pixi run post-install`). Most of the training setup's time goes to gsplat, which only training uses.
- `MAX_JOBS` sets how many compile jobs run at once. By default, it is 80% of the available memory at 16 GB per job,
  capped at the number of CPUs. To use less memory, set it yourself (e.g. `MAX_JOBS=4 bash env/setup.sh`).
- `pixi run setup_mtlgemm` builds Metal FlexGEMM. It needs Xcode's Metal Toolchain, installed once with
  `xcodebuild -downloadComponent MetalToolchain`.

### PBR mesh (optional, work in progress)

The demo can also turn a result into a mesh with PBR materials (see
[Interactive image-to-3D demo](#interactive-image-to-3d-demo)). It is work in progress, released as a preview, and
off by default. To try it, set it up once, then start the demo with `--enable_pbr_mesh`:

**macOS, or Linux with the training and demo environment**

```sh
pixi run setup_pbr_mesh
pixi run python demos/flito/fastapi_flito_demo.py --port 8000 --enable_pbr_mesh
```

**Linux, demo only**

```sh
pixi run -e infer setup_pbr_mesh
pixi run -e infer python demos/flito/fastapi_flito_demo.py --port 8000 --enable_pbr_mesh
```

On Linux the setup builds FlexGEMM (about 2 minutes). On a Mac, TRELLIS.2's decoders run on MLX, or about 1.7x
faster after `pixi run setup_mtlgemm`.

## Pretrained models

| Generator | Description | Quality | Runtime (B200) | Runtime (H100) | Runtime (M5 Max) | Download |
| --- | --- | --- | --- | --- | --- | --- |
| LiTo flow-matching teacher | the multi-step flow-matching model the FLiTo models are distilled from, sampled as in the paper (25 Heun steps, CFG 3.0) | highest | 5.1 s | 6.5 s | 188 s | [flito_teacher_fm.ckpt](https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_teacher_fm.ckpt) |
| FLiTo 1-step | 1-step generator ("ours", 1 step, in the paper) | prototyping | 0.2 s | 0.2 s | 3.2 s | [flito_1step.ckpt](https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt) |
| FLiTo 4-step, DMD init | 4-step generator ("ours (DMD init)", 4 steps, in the paper) | prototyping | 0.3 s | 0.4 s | 8.5 s | [flito_4step_dmdinit.ckpt](https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_4step_dmdinit.ckpt) |
| FLiTo 4-step, MF init | 4-step generator ("ours (MF init)", 4 steps, in the paper) | prototyping | 0.4 s | 0.5 s | 9 s | [flito_4step_mfinit.ckpt](https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_4step_mfinit.ckpt) |

Runtime is from an input image to 3D Gaussians: generating the latent tokens plus decoding them into 3D Gaussians,
averaged over 50 Objaverse objects. It excludes background removal and saving the result.

| Tokenizer and O-Voxel head | Description | Download |
| --- | --- | --- |
| LiTo tokenizer (with fine-tuned voxel decoder) | the LiTo tokenizer with its voxel decoder fine-tuned on mesh occupancy, for better mesh cells; the demo's SDF and PBR meshes take their cells from it | [lito_new_ft_voxel.ckpt](https://huggingface.co/apple/FLiTo/resolve/v1.0/lito_new_ft_voxel.ckpt) |
| LiTo O-Voxel head (work in progress) | predicts [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) latents from LiTo tokens, for the demo's PBR mesh (`--enable_pbr_mesh`); expect triangle soups at regions with complex geometry | [lito_ovoxel_head.ckpt](https://huggingface.co/apple/FLiTo/resolve/v1.0/lito_ovoxel_head.ckpt) |

All the checkpoints are in the [Hugging Face repo](https://huggingface.co/apple/FLiTo), from which the demo and the
training recipes download them. The generator checkpoints include the tokenizer. Pass a URL or a local path wherever a
checkpoint is expected; URLs are downloaded once into `artifacts/checkpoints/` and reused.

All above generators are trained to take input images of 518 x 518 resolution. 

The generators are trained on Objaverse and ObjaverseXL objects (see [Training data](#training-data)), which
include few humans and animals, so their results on humans and animals are poorer than on generic objects.

## Usage

### Interactive image-to-3D demo

![demo](/assets/demo.png)

The demo is a FastAPI server. It runs on Linux with GPU and on macOS with Apple silicon:

```bash
# at the repo root
pixi run python demos/flito/fastapi_flito_demo.py --port 8000
```

In a terminal, the demo first shows a menu of the released models, with their quality, speed on your kind of
machine and download size. Enter starts the highlighted model; Space adds more to compare side by side (on a Mac,
or with one GPU, one model at a time is recommended). The menu also shows how to skip it next time:
`--checkpoint_url` with the model's short name (see below).

Then open `http://localhost:8000` in a browser and upload an image (on a remote machine, forward the port
first: `ssh -L 8000:localhost:8000 <machine>`). The result is shown as 3D Gaussians
and can be downloaded as `.spz` or `.ply`.

**SDF mesh.** The *SDF mesh* button turns a result's tokens into a mesh with the tokenizer's own mesh
decoder.  The mesh can be downloaded as `.glb`. This is the mesh decoder from LiTo. 

**PBR mesh (work in progress).** Enabled by `--enable_pbr_mesh`, the demo also offers a *PBR mesh* button,
which turns a result's tokens into a mesh with per-vertex PBR materials (base colour, metallic, roughness,
alpha): an O-Voxel head predicts [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) latents from the tokens,
and TRELLIS.2-4B's shape and material decoders decode them into a 1024³ O-Voxel and its mesh. PBR mesh is work
in progress and is released as a preview. Specifically, at regions with complex geometry it usually produces triangle soups. 
To set it up, see [PBR mesh (optional, work in progress)](#pbr-mesh-optional-work-in-progress).

**Background removal.** The demo cuts the object out of the input with BRIA RMBG-2.0 (rembg's `bria-rmbg`),
licensed for non-commercial use only. On a Mac it runs BRIA's PyTorch model on the GPU once this machine may
download it from Hugging Face: accept BRIA's terms at
[huggingface.co/briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) once, then run
`pixi run hf auth login`. Until then it runs on the CPU with the same masks. On an
M5 Max an image takes about 1 s on the GPU and 7 s on the CPU. On
Linux it runs on CUDA.

Useful flags:
- `--checkpoint_url`: one or more checkpoints, which skips the menu: the released models' short names
  (`flito_teacher_fm`, `flito_1step`, `flito_4step_dmdinit`, `flito_4step_mfinit`), local paths or URLs. Without
  it and outside a terminal (a script, a job's log), the demo serves FLiTo 1-step. With several, each input image
  goes through all of them, shown side by side:
  ```bash
  pixi run python demos/flito/fastapi_flito_demo.py --port 8000 --checkpoint_url flito_1step flito_4step_dmdinit
  ```
- `--port`: the port to serve on (default `7860`).
- `--multi_sampler`: only for checkpoints written by training (see
  [Exporting a generator](#exporting-a-generator)), which record several samplers. Each released
  checkpoint records the sampler its results use, and the demo uses it by default.
- `--enable_pbr_mesh`: offer the *PBR mesh* (work in progress, see above). With it, `--pbr_mesh_dtype` sets
  TRELLIS.2's decoders' precision (`auto`: fp32 on CUDA, fp16 on a Mac), `--pbr_mesh_head_checkpoint_url` the
  O-Voxel head, and `--no_pbr_mesh_warmup` skips its start-up decode.
- `--help` lists the rest: per-checkpoint `--device` and `--name`, the decoders' backends, background removal, the
  first 3DGS file format, and the SDF mesh's options.

Notes:
- At start-up the demo runs one generation and one SDF mesh to warm up (`torch.compile` on CUDA), and
  one PBR mesh with `--enable_pbr_mesh`. The first start downloads about 8 GB, each file once and with a
  progress bar: the generator (3.6–4.1 GB; FLiTo 1-step is 4.1 GB),
  `lito_new_ft_voxel.ckpt` (1.1 GB), DINOv2 (1.2 GB, torch.hub), the background-removal model (about 1 GB),
  VGG16 (0.55 GB, torchvision; the generator's LPIPS loss) and the TRELLIS sparse-structure VAE (0.25 GB,
  Hugging Face Hub).
  `--enable_pbr_mesh` adds the O-Voxel head (0.33 GB) and TRELLIS.2-4B's decoders (1.9 GB).
- On an M5 Max, going from an image to 3D Gaussians takes about 3.2 s with FLiTo 1-step and about 8.5 s
  with FLiTo 4-step (DMD init). The flow-matching teacher takes about 3 minutes: its 25 Heun steps with
  CFG are 100 network evaluations. An SDF mesh takes another 6 s or so (the mesh decoder 3–4 s,
  FlexiCubes 2–3 s), about 2 s less after `pixi run setup_mtlgemm`.
- On a B200, going from an image to 3D Gaussians takes 0.2 s with FLiTo 1-step, and an SDF mesh 0.5 s. The first
  PBR meshes after start-up take up to 2 minutes while FlexGEMM tunes its kernels for new mesh sizes; later ones
  take about 10 s.

### Using the pretrained point-cloud tokenizer

[`notebooks/demo_tokenizer.ipynb`](notebooks/demo_tokenizer.ipynb) encodes a point cloud into LiTo
latent tokens and decodes them into 3D Gaussians, a mesh, and a resampled point cloud. It needs Linux
with an NVIDIA GPU, and the example point cloud that
[`notebooks/render_data.ipynb`](notebooks/render_data.ipynb) writes (see [Training data](#training-data)).

## Training

### Recipes

| Config | Trains | Starts from | Released model trained on |
| --- | --- | --- | --- |
| [`configs/teachers/lito_meanflow.yaml`](configs/teachers/lito_meanflow.yaml) | MeanFlow LiTo teacher | the frozen LiTo tokenizer | 32 nodes x 8 GPUs |
| [`configs/flito/flito_1step.yaml`](configs/flito/flito_1step.yaml) | FLiTo 1-step | MeanFlow teacher | 32 nodes x 8 H100 |
| [`configs/flito/flito_4step_dmdinit_stage1.yaml`](configs/flito/flito_4step_dmdinit_stage1.yaml) | FLiTo 4-step, DMD init: stage 1, DMD only | flow-matching teacher | 8 nodes x 8 GPUs |
| [`configs/flito/flito_4step_dmdinit.yaml`](configs/flito/flito_4step_dmdinit.yaml) | stage 2: DMD plus the reward losses | stage 1 | 16 nodes x 8 GPUs |
| [`configs/flito/flito_4step_mfinit.yaml`](configs/flito/flito_4step_mfinit.yaml) | FLiTo 4-step, MF init | MeanFlow teacher | 16 nodes x 8 GPUs |

All use a batch size of 1 per GPU. Each FLiTo recipe holds three generators in `LiToDiTMultiTrainer`:
the student, the frozen flow-matching teacher (DMD's real score), and DMD's fake-score network, which
trains alongside the student. The losses are DMD and, except in stage 1, feature distances under
SigLIP / MAE / CLIP judges, an HPSv3 preference loss, CLIP view similarity, and reconstruction of the
input view. Each config's header describes its recipe;
[`documentation/multi-trainer-design.md`](documentation/multi-trainer-design.md) explains the config
schema and every knob.

At start-up a run downloads the checkpoints it starts from (above), DINOv2 (torch.hub), and the judges
from the Hugging Face Hub: SigLIP, MAE, CLIP, HPSv3, and Qwen2-VL-7B-Instruct (HPSv3's backbone,
about 15 GB). The MAE judge's weights are licensed CC-BY-NC-4.0.


### Training data

The recipes read [webdataset](https://github.com/webdataset/webdataset) tar shards, listed by split
dicts: JSON files `{"train": [...], "valid": [...], "test": [...]}` whose entries are local paths or
http(s) URLs of shards. Each recipe lists eight split dicts under `$FLITO_DATA_ROOT` (default `./data`):

```text
$FLITO_DATA_ROOT/
├─ TRELLIS500KObjaverse/{diffuse_light,trellis_light,random_light}/{sphere_views,cond_views}/split.json
└─ TRELLIS500KObjaverseXLGitHub/random_light/{sphere_views,cond_views}/split.json
```

Set `FLITO_DATA_ROOT`, or edit `split_dict_urls` in the config. Each sample holds an object's surface
points (position, color, and the camera each point was seen from, sampled from renders of a ring of
views) and rendered views of the object: views from a sphere of cameras in the `sphere_views` shards,
and conditioning views from randomly placed cameras in the `cond_views` shards. The recipes condition
on either kind. The objects are rendered under three lightings: a diffuse environment, the lighting of
TRELLIS's rendering script, and random point, spot and area lights.

**Data splits.** [`assets/data_splits/obj_split_dict.json`](assets/data_splits/obj_split_dict.json)
(Objaverse) and [`assets/data_splits/objxl_split_dict.json`](assets/data_splits/objxl_split_dict.json)
(ObjaverseXL, GitHub subset) are the train / valid / test uid splits, the same as LiTo's. They are the
intersection of a random split with the TRELLIS-500K dataset, without objects that have significant
transparent surfaces: 84,825 Objaverse and 155,275 ObjaverseXL training objects (240.1k in total).
Objaverse entries are `<folder>/<uid>`, the object's path in the Objaverse 1.0 Hugging Face repo
(`glbs/<folder>/<uid>.glb` in [allenai/objaverse](https://huggingface.co/datasets/allenai/objaverse)).
ObjaverseXL entries are `github/<file extension>/<id>`, where `<id>`
is `uuid.uuid5(uuid.NAMESPACE_DNS, fileIdentifier)` of the object's file identifier, its GitHub URL in
ObjaverseXL's metadata.

**Making shards.** [`notebooks/render_data.ipynb`](notebooks/render_data.ipynb) renders a mesh with
Blender 4.2 (`plibs.data_utils.render_multi_mesh_sample`) and packs it into a sample with
`lito.preprocess_scripts.tar_utils.save_one_sample_from_rendered_rgbds`. Such a sample holds the
points and the conditioning views together, and the recipes read it. The notebook is a starting point
for building a dataset, not the pipeline that rendered ours: it does not reproduce the separate
sphere-view and conditioning-view render passes, their view counts and resolutions, or the three
lightings above. On Linux, Blender is downloaded on first use into `$BLENDER_ROOT_DIR` (default
`~/.cache/blender`); on macOS, install it at `/Applications/Blender.app`.

### Running

```bash
# at the repo root, on one node: Lightning uses every visible GPU
pixi run python scripts/train.py --config configs/flito/flito_1step.yaml

# or, inside the environment
pixi shell
python scripts/train.py --config configs/flito/flito_1step.yaml
```

`scripts/train.py` merges the config over [`configs/default_config.yaml`](configs/default_config.yaml).
Checkpoints, the resolved config and the TensorBoard logs are written to `artifacts/` (`artifact_dir`,
`checkpoint_dir`). An interrupted run resumes from its `last.ckpt`; `resume_checkpoint_url` resumes from
another checkpoint. To log to [Weights & Biases](https://wandb.ai), set `wandb_project` (and
`wandb_entity`), and provide `WANDB_API_KEY` or run `wandb login`.

The batch size is per GPU, so a run on fewer GPUs than the released model's (see [Recipes](#recipes))
trains with a smaller global batch.

### Exporting a generator

A training checkpoint holds every generator of its recipe, and records the samplers its validation
used. The demo can serve one directly (`--multi_sampler q` selects the student with its EMA weights),
or you can export the student as a standalone generator checkpoint:

```bash
python scripts/export_generator_ckpt.py --input <training.ckpt> --list    # generators and samplers
python scripts/export_generator_ckpt.py --input <training.ckpt> --output generator.ckpt
```

## Coordinate systems

We use the same coordinate system as Open3D and Gaussian Splatting: x points right, y points up, and z
points toward the viewer.

In image coordinates, x points to the right of the image, y points to the bottom, z (depth) increases
away from the camera, and the origin is the top-left corner of the image.

## License

- The code is released under [LICENSE](LICENSE).
- The pretrained models are released under [LICENSE_MODEL](LICENSE_MODEL).
- Generated samples provided with this repository are released under
  [LICENSE_DATA](LICENSE_DATA).
- [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) lists the third-party code and its licenses, and the pretrained
  weights that the demo and the recipes download at runtime. Those weights are not distributed with
  this repository and keep their own licenses. In particular, the demo's default background remover
  (BRIA RMBG-2.0) and the MAE judge used in training are licensed for non-commercial use only
  (CC-BY-NC-4.0).

## Acknowledgements

Our codebase is built using multiple open-source contributions; please see
[ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) for more details.

## Citations

```bibtex
@inproceedings{chan2027flito,
    author    = {Dorian Chan$^\ast$ and Niki Nezakati$^\ast$ and Muhammed Kocabas and Vishwanath Saragadam and Oncel Tuzel and Jen-Hao Rick Chang$^\ast$},
    title     = {{FLiTo: Fast High-Fidelity 3D Generation via Image Supervision}},
    booktitle = {International Conference on Learning Representations},
    year      = {2027},
}
```

FLiTo builds on LiTo:

```bibtex
@inproceedings{chang2026lito,
    author    = {Jen-Hao Rick Chang$^\ast$ and Xiaoming Zhao$^\ast$ and Dorian Chan and Oncel Tuzel},
    title     = {{LiTo: Surface Light Field Tokenization}},
    booktitle = {International Conference on Learning Representations},
    year      = {2026},
}
```
