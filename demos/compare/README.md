# Comparison demo

A FastAPI demo that runs one input image through several image-to-3D models at once and shows the results
side by side in one synced 3D Gaussian viewer: LiTo / FLiTo checkpoints, and the baselines
[SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) (as released, and with its distilled
samplers), [TRELLIS](https://github.com/microsoft/TRELLIS) and [MDT-dist](https://github.com/Zanue/MDT-dist).
The baselines' outputs are placed in LiTo's frame, so every column is seen from the same input camera.

It needs Linux with NVIDIA GPUs (one per slot works best; slots can share a GPU).

## Setup

At the repo root, after the main installation (`bash env/setup.sh`):

```bash
git submodule update --init --recursive   # third_party/sam-3d-objects (and TRELLIS)
bash demos/compare/setup.sh               # SAM3D's extra python packages and MoGe, into the pixi env
bash demos/compare/download_checkpoints.sh
```

### Checkpoints

`download_checkpoints.sh` fetches each baseline's release from the Hugging Face Hub into `artifacts/compare/`:

| Release | Hub repo | Local directory |
| --- | --- | --- |
| SAM 3D Objects | [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) (gated: request access, then `pixi run hf auth login`) | `artifacts/compare/sam-3d-objects/checkpoints` |
| TRELLIS (also MDT-dist's base pipeline) | [`microsoft/TRELLIS-image-large`](https://huggingface.co/microsoft/TRELLIS-image-large) | `artifacts/compare/TRELLIS-image-large` |
| MDT-dist | [`Zanwei/mdt-dist`](https://huggingface.co/Zanwei/mdt-dist) | `artifacts/compare/mdt-dist` |

SAM 3D Objects also downloads its depth model, MoGe (`Ruicheng/moge-vitl`), on first use.

## Running

```bash
pixi run python demos/compare/fastapi_compare_demo.py --port 8000 \
    --checkpoint_url https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt sam3d_distill mdt_dist \
    --device cuda:0 cuda:1 cuda:2
```

Then open `http://localhost:8000`. Each `--checkpoint_url` entry is one column ("slot"):

| Entry | Model |
| --- | --- |
| a URL or path of a `.ckpt` | a LiTo / FLiTo checkpoint, loaded as in `demos/flito/fastapi_flito_demo.py` |
| `sam3d` | SAM 3D Objects as released (full CFG, both stages original) |
| `sam3d_distill` | SAM 3D Objects with both stages distilled |
| `sam3d_distill_ss` / `sam3d_distill_slat` | only the sparse structure / only the appearance stage distilled |
| `trellis` | TRELLIS as released |
| `mdt_dist` | MDT-dist: TRELLIS with MDT-dist's two flow transformers, sampled with MDT-dist's own samplers |

A baseline entry takes an optional `:<directory>` to use another copy of its release, e.g.
`mdt_dist:/data/mdt-dist`. Per-slot lists (`''` = the default): `--device`, `--name` (column label),
`--multi_sampler` (LiTo checkpoints written by training, see the main README), and `--align`.

**Alignment.** LiTo generates in its own frame: z up, the input camera on the +x axis looking at the
origin. The baselines do not, so each slot has an alignment mode, chosen per slot in the page or with
`--align`. The fit modes use only the input image's mask, the information every method was given.

| Family | Modes (default first) |
| --- | --- |
| LiTo | `fit`: keep LiTo's placement, fit size and distance to the input mask; `none` |
| SAM 3D Objects | `fit`: SAM3D's predicted rotation, size and position fit to the mask; `pose_rot`: predicted rotation only; `none` |
| TRELLIS / MDT-dist | `search_fit`: search the viewing direction on the input view, then refine rotation, size and position; `search`: search only, then fit size and position; `none` |

`--normalize unit_extent` additionally recenters every object and scales it to unit size.

**Sessions.** Every upload is a session under `results/compare_sessions/<session_id>/`: the inputs, each
slot's raw output and aligned Gaussians, and the `.spz` files the viewer loads. "Render current view" and
"Render 360 video" in the page write PNGs / MP4s there and record their settings in `session.json`;
`render_compare_session.py` re-renders them offline, e.g. at a higher resolution:

```bash
pixi run python demos/compare/render_compare_session.py \
    --session results/compare_sessions/<session_id> --width 2048 --height 2048
```

## Licenses

The baselines are not part of this repository. SAM 3D Objects (code, a git submodule, and weights) is
under the [SAM License](https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE); TRELLIS
and its weights are MIT; MDT-dist's weights are Apache-2.0; MoGe is MIT / Apache-2.0. See the
repository's ACKNOWLEDGEMENTS.
