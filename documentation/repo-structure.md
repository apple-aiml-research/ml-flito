# Repository structure

```text
ml-flito/
├─ src/lito/                    the importable package (`import lito`)
│  ├─ models/                   tokenizer encoders / decoders, DiT and mean-flow DiT, DINOv2 conditioning,
│  │                            FLiTo losses and judges (DMD, FD, HPSv3, PickScore, CLIP similarity)
│  ├─ trainers/                 LightTokenizationTrainer (tokenizer), LiToDiTTrainer (generator),
│  │  └─ multi/                 LiToDiTMultiTrainer (FLiTo distillation): spec, losses, cameras, export
│  ├─ datasets/                 webdataset loader for the rendered Objaverse shards
│  ├─ flow/, odelibs/           flow-matching / mean-flow paths and ODE solvers
│  ├─ mlx/                      MLX inference backends for Apple silicon
│  ├─ integrations/             third-party code lito depends on, with its licenses:
│  │  ├─ trellis/               the TRELLIS pieces lito needs beyond upstream (sparse-structure VAE
│  │  │                         pipeline, mesh extraction), on top of third_party/TRELLIS
│  │  └─ hpsv3/                 the HPSv3 reward model, ported to the transformers 5.x Qwen2-VL API
│  ├─ eval_scripts/             checkpoint loading (st_model_utils) and the demo's image / camera helpers
│  ├─ script_utils/             config instantiation, Lightning setup, LR schedules, cache dirs
│  ├─ preprocess_scripts/       packing rendered data into webdataset tars
│  └─ configs/lito.yaml         the tokenizer architecture of every released checkpoint
├─ libraries/
│  ├─ plibs/                    3D utilities: structures (meshes, point clouds, cameras, RGBD), rendering,
│  │                            gaussians, rigid motion, downloads
│  └─ blender_rendering/        configurable Blender rendering, used to render training data
├─ third_party/TRELLIS/         git submodule: microsoft/TRELLIS (sparse tensors, SS-VAE, mesh decoder blocks)
├─ third_party/sam-3d-objects/  git submodule: facebookresearch/sam-3d-objects (comparison demo only)
├─ configs/
│  ├─ default_config.yaml       defaults merged under every training config by scripts/train.py
│  ├─ flito/                    the FLiTo recipes (1-step, 4-step DMD init in two stages, 4-step MF init)
│  └─ teachers/                 the MeanFlow LiTo teacher recipe
├─ scripts/
│  ├─ train.py                  training entry point: `python scripts/train.py --config <config>`
│  ├─ export_generator_ckpt.py  turn a multi-trainer checkpoint into a plain generator checkpoint
│  └─ launch/                   multi-node launch examples (one process per node; SLURM)
├─ demos/flito/                 FastAPI image-to-3D demo (CUDA, or MLX on a Mac)
├─ demos/compare/               comparison demo vs SAM 3D Objects / TRELLIS / MDT-dist (CUDA), with the
│                               baselines' glue (`baselines/`)
├─ notebooks/                   tokenizer walkthrough, data rendering
├─ assets/                      data splits (Objaverse / ObjaverseXL uids)
├─ env/                         environment setup (Linux / macOS) and CUDA-extension build scripts
└─ documentation/               design notes: the multi-trainer, the reward / judge losses
```

## Rules

* `scripts/` and `demos/` are thin entry points that call into `lito`; nothing in `src/lito` imports
  them.
* Third-party code lives either as a pinned git submodule under `third_party/` (used unmodified) or,
  when lito needs changes, under `src/lito/integrations/<name>/` with the upstream license and a
  notice of what changed.
* Configs are OmegaConf YAML. Training configs name the classes they build (`target:`) and their
  arguments; prefer adding a config over hard-coding a value.
* Imports needed only for training (the dataset loader, FD judges, validation FID, loggers) stay out
  of the inference path, so the demo installs and imports without them (`pip install ".[infer]"`).
