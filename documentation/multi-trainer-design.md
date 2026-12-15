# LiToDiTMultiTrainer

A guide to the multi-generator trainer: what it is, how to write a config for it, and what
actually happens when it runs.

Read §1–§3 first — they're the mental model, and most confusion about this trainer comes
from not having it. After that, jump around.

---

## Contents

1. [What this is, and when you need it](#1-what-this-is-and-when-you-need-it)
2. [Five minutes: a complete config](#2-five-minutes-a-complete-config)
3. [What happens in one training step](#3-what-happens-in-one-training-step)
4. [Generators](#4-generators)
5. [Rollouts](#5-rollouts)
5b. [Replay buffers](#5b-replay-buffers)
6. [Phases](#6-phases)
7. [Losses and roles](#7-losses-and-roles)
8. [How work is shared](#8-how-work-is-shared)
9. [Finding out what's available](#9-finding-out-whats-available)
10. [Worked example: DMD from scratch](#10-worked-example-dmd-from-scratch)
10b. [Is it working? And how to iterate faster](#10b-is-it-working-and-how-to-iterate-faster)
11. [Validation, and the errors you'll actually hit](#11-validation-and-the-errors-youll-actually-hit)
12. [Adding a new loss type](#12-adding-a-new-loss-type)
13. [Evaluation](#13-evaluation)
14. [Design decisions worth knowing](#14-design-decisions-worth-knowing)
15. [Checkpoints: resume, finetune, and export](#15-checkpoints-resume-finetune-and-export)
16. [Known limitations](#16-known-limitations)

---

## 1. What this is, and when you need it

`LiToDiTMultiTrainer` trains **several models at once, with several optimizers, under
several objectives** — all declared in config.

You do **not** need it for one model and one loss. `LiToDiTTrainer` already does that, and
this trainer wraps it rather than replacing it: every generator here *is* a
`LiToDiTTrainer`, and every loss delegates to a method on one. Reach for the multi trainer
when you need one of these:

| you want                                                                                                                   | why plain `LiToDiTTrainer` is not a good choice |
|----------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------|
| a student trained against a **frozen reference** (DMD, distillation)                                                       | two models                                      |
| **two objectives with a weight between them** (reconstruction + KL/DMD)                                                    | two models                                      |
| an **auxiliary network** with its own optimizer and update ratio (DMD's fake score; a GAN critic once `gan_*` lands — §16) | one optimizer                                   |
| the same model under **two sampling regimes** (a 4-step and a 30-step rollout)                                             | one sampling path                               |

The design goal: a new *recipe* is a config change, not a subclass. Adding a new loss
*type* is code (§12), but combining existing pieces is not.

### The whole schema in one sentence

> You declare **generators** (models), **rollouts** (ways to sample a model), and
> **phases** (optimizers). Each phase lists **losses**, and each loss binds its model
> arguments — its **roles** — to generators, optionally through a rollout. An optional
> **buffers** block lets one phase replay samples another already produced.

### Where to start, and where the code lives

**Don't write a config from scratch — copy a shipped one.** The released recipes, in increasing
complexity:

| recipe | shape |
|---|---|
| `configs/flito/flito_4step_dmdinit_stage1.yaml` | 3 generators, 2 phases, DMD only (`dmd_kl` + `dmd_fake_flow_matching`). The DMD core of §10. |
| `configs/flito/flito_4step_dmdinit.yaml` | the same generators plus the judge losses: feature distances, HPSv3, CLIP view similarity, input-view reconstruction |
| `configs/flito/flito_1step.yaml`, `configs/flito/flito_4step_mfinit.yaml` | the same loss set, with mean-flow students initialized from the MeanFlow teacher |

The `params:` block of a generator's `config` is an ordinary `LiToDiTTrainer` config, so
copy that part from whatever single-model recipe you were already running.

| file | what's in it |
|---|---|
| `src/lito/trainers/multi/spec.py` | the schema: every dataclass, `LOSS_META`, and all validation. Torch-free. |
| `src/lito/trainers/multi/context.py` | `_BatchCache` and `_StepContext` — the providers of §8 |
| `src/lito/trainers/multi/loss_types.py` | every loss: one `compute_*` objective and one adapter each |
| `src/lito/trainers/lito_dit_multi_trainer.py` | the LightningModule: construction, optimizers, the step loop |

---

## 2. Five minutes: a complete config

A complete, runnable recipe: one model, one objective. Everything else in this document is
an elaboration of this shape.

```yaml
plm_config:
  target: lito.trainers.lito_dit_multi_trainer.LiToDiTMultiTrainer
  params:
    # WHICH MODEL this run exports. Not a default for anything — see §4.
    main_generator: "main"

    # ---- BLOCK 1: the models -------------------------------------------
    generators:
      main:
        trainable: true
        config:
          target: lito.trainers.lito_dit_trainer.LiToDiTTrainer
          params: {...}          # a normal LiToDiTTrainer config

    # ---- BLOCK 2: ways to sample a model -------------------------------
    # A rollout is a named recipe for turning noise into a latent by integrating an ODE
    # (§5). Only losses that operate on a GENERATED sample need one; `fm` compares against
    # real data, so this recipe declares none.
    rollouts: {}

    # ---- BLOCK 3: optimizers, in execution order -----------------------
    phases:
      - name: "opt_main"
        params:
          include_modules:       # exactly which parameters this optimizer owns
            - "generators.main"
        lr: 1.0e-5

        # ---- BLOCK 4: losses, nested inside their phase ----------------
        losses:
          - loss_type: "fm"      # flow matching
            weight: 1.0
            roles:
              generator: {module: "main"}

    # ---- BLOCK 5: evaluation ------------------------------------------
    # Each entry samples a generator at validation and logs l1/psnr/FID for it (§13).
    valid_samplers:
      - name: "main_30"
        generator: "main"
        steps: 30
```

Run it:

```bash
python scripts/train.py --config <your_config>.yaml
```

Two rules people trip over:

- **Losses live inside a phase.** There is no top-level `losses:`. The nesting *is* how a
  loss knows which optimizer updates it, so a loss has no `phase:` key.
- **Every role names its module explicitly.** No defaulting, ever. A loss operating on a
  model it never named is how a multi-generator recipe silently trains the wrong one.

Blocks reference each other **by name**: a role's `module` is a `generators` key, its
`rollout` is a `rollouts` key, a phase's `include_modules` are dotted module paths. All of
it is checked at startup (§11).

---

## 3. What happens in one training step

This is the section that makes the rest click. One `training_step`, in order. (It uses
terms defined later — `schedule` and `updates_per_iter` in §6, the losses in §7 — but the
shape is what matters here.)

```
collate the batch, build the batch cache   (shared by every phase; detached values only)

for each phase, in declaration order:
    if its schedule says skip this iteration:  continue
    for each of its updates_per_iter:

        ctx = _StepContext(...)          # FRESH: memoizes this phase's work
        toggle_optimizer(opt)            # requires_grad=False on every OTHER optimizer
        loss = Σ wᵢ · lossᵢ(ctx)         # every loss in this phase, ONE graph
                                         #   a role with a `buffer` may replay a past
                                         #   sample here instead of rolling out (§5b)
        optimizer.zero_grad()
        manual_backward(loss)            # ONE backward for the whole phase
        assert every owned param got a gradient
        clip → optimizer.step() → scheduler.step()
        untoggle_optimizer(opt)
        del ctx                          # this phase's graphs die here
```

Five consequences, each answering a question people ask:

**1. One backward per phase, not per loss.** The phase objective is `Σ wᵢ·lossᵢ`. Losses in
a phase share one autograd graph, so a single backward accumulates all their contributions
— and activation memory does not multiply by the number of losses.

**2. `toggle_optimizer` is why phases are isolated.** It sets `requires_grad=False` on
every *other* optimizer's parameters, so a gradient only reaches a module inside the phase
that owns it. This is also the source of the one hazard worth remembering — §11, "nothing
trains these parameters".

**3. No autograd graph ever spans a step.** Each phase gets a fresh context, backwards and
steps inside itself, then `del ctx`. So **phase order is a modelling choice, not a
correctness constraint.** If you've read about "D before G" version-counter errors: that
failure needs a graph built before a `step()` and backwarded after, which this loop
structurally prevents.

What order *does* express is modelling. DMD2's TTUR updates the fake score more often than
the student, and putting it first means the KL term sees a fresher score.

**4. Two lifetimes, deliberately different.**

| | `_BatchCache` | `_StepContext` |
|---|---|---|
| lives for | one `training_step` | one phase update |
| holds | `real_latent`, conditioning views — **detached only** | rollouts, decodes, renders — **autograd graphs** |
| why | the tokenizer forward is expensive and gradient-free | every graph must die before the next phase builds its own |

**5. Validation runs the same loop with `optimize=False`** — no toggling, no backward, no
step, and `updates_per_iter` is ignored.

---

## 4. Generators

A generator is a `LiToDiTTrainer`. Declare it inline with `config`, or point at a checkpoint
with `init_from` and let it describe its own architecture:

```yaml
# we declare two generators, named "student" and "anchor"
generators:
  student:
    trainable: true
    config: {target: lito.trainers.lito_dit_trainer.LiToDiTTrainer, params: {...}}

  anchor:
    trainable: false                       # frozen: requires_grad=False + .eval()
    init_from: "https://.../model-best.ckpt"  # architecture AND weights from the ckpt (URL or local path)
    config_overrides: {cfg_scale: 1.0}     # safe tweaks on top
    ema:
      replace_live_weights: true           # bake the EMA into the live weight
      keep: false                          # drop the ema network to save memory 
```

**`init_from` is the safer path.** A checkpoint carries the config that built it
(`checkpoint["config"]["plm_config"]`), so the architecture cannot mismatch its own weights.
`config_overrides` then tweaks it — but only keys in `SAFE_OVERRIDE_KEYS`, unless you set
`allow_unsafe_overrides: true`. The exclusions matter: shape-changing keys at least raise,
but `latent_mean`, `latent_std` and `pretrained_model_checkpoint_url` change what a latent
*means* while every shape still matches, so they fail **silently**.

`init_from` expects a **single-model** (`LiToDiTTrainer`) checkpoint. To start from a previous
*multi-trainer* run instead, see §15.

Other fields:

- **`freeze_submodules: ["patch_encoder"]`** — freeze part of an otherwise trainable model.
- **`cond_view_indices`** — which conditioning views this generator's encoder consumes.
  Distinct from a loss's `view_indices`, which is what you *supervise*.
- **`cond_width_px` / `cond_height_px` / `cond_resize_antialias`** — the resolution this
  generator's encoder works at. See just below.
- **`ema`** — `replace_live_weights`, `update`, `keep` (bool, default true), `start_iter`,
  `update_when_phases`, `decay`, `decay_target`.

### Each generator has its own conditioning resolution

The dataloader delivers **one** resolution for the whole batch. Each generator's patch
encoder then resizes that to **its own** target, inside its own forward. So generators can
run at different resolutions with no coordination at all:

```yaml
generators:
  generator:                       # the student: 1036, four views
    cond_width_px: 1036
    cond_height_px: 1036
    cond_view_indices: [0, 1, 2, 3]
  generator_anchor:                # the frozen teacher: 518, one view
    cond_width_px: 518
    cond_height_px: 518
    cond_view_indices: [0]
```

Omit them (the default, `null`) and the generator inherits whatever its own `config` or
`init_from` checkpoint declared. That inheritance is why this was *already* happening
before the fields existed — with three `init_from` generators, three checkpoints each
carried their own resolution and the config said nothing. Hence the startup line:

```
[multi] conditioning: generator=1036x1036(views [0,1,2,3]) generator_anchor=518x518(views [0]) ...
```

It reports what was actually **built**, so inherited values show up too. `+aa` after the
size means antialiasing is on.

**Set the dataloader at or above your largest generator.** A generator whose target is
*above* the delivered batch upsamples — inventing no detail while paying for it, since 2×
resolution is 4× tokens through quadratic attention, and it lengthens the DiT's joint
attention sequence as well. `cond_views` warns once per generator when that happens:

> `WARNING generators.generator: the dataloader delivers 518x518 conditioning but this
> generator's encoder needs 1036x1036, so the extra pixels are interpolated rather than
> real -- ~4.0x the encoder tokens for no extra information.`

It warns rather than raises, because having only low-resolution data for a
high-resolution checkpoint is a real situation, not a config error.

A list means "sample one per iteration" during training. In eval the choice is
deterministic and **never discards detail**: the closest option *at or above* the input
wins, so a 300px input against `[252, 518, 1036]` resizes **up** to 518 rather than down
to 252. Only when every option is smaller than the input is loss unavoidable, and then the
largest is used.

```yaml
    cond_width_px: [252, 518, 1036]
    cond_height_px: [252, 518, 1036]     # zipped index-wise; same length required
```

#### Changing the resolution a generator was trained at

**You can, and nothing will stop you — which is the thing to be careful about.** No
parameter shape depends on the conditioning resolution: DINOv2 interpolates its position
embedding every forward, the learnable head is channel-wise, and the DiT reads the
conditioning token count off the tensor. (`cond_pos_mtx` looks like a counterexample and
isn't — it is sized over the *time/cfg* tokens.)

So a checkpoint loads cleanly at any resolution and then silently reads a token count and
per-token receptive field it never learned. Expect to finetune if you move it much; do not
expect zero-shot equivalence. Two consequences worth pricing in:

| resolution | tokens per view | note |
|---|---|---|
| 252 | 329 | |
| 518 | 1374 | `(res/14)² + 5` — the 5 are CLS + 4 registers |
| 1036 | 5481 | 4× the 518 count, and attention is quadratic in it |

This is also why `cond_width_px` / `cond_height_px` are **not** in `SAFE_OVERRIDE_KEYS`:
they belong with `latent_mean` in the *fails silently* bucket, not with the
shape-changing keys that fail loudly at load. Use the first-class fields above rather
than `config_overrides` — same effect, no blanket `allow_unsafe_overrides`, and they show
up in the startup log.

**`cond_resize_antialias`** low-pass filters the resize, so detail the target grid cannot
represent does not fold back as aliases. Default `false`, which is the historical behavior
every existing checkpoint was trained with, so leaving it alone changes nothing.

The encoder applies it **only where a dimension actually shrinks**. Antialiasing is a
downsampling tool — an upsample has no detail to lose, and asking for it there would only
route through a different kernel and perturb the result by ~1e-7 for nothing. Because the
gate is per-resize rather than per-config, you can set it once on a recipe whose generators
resize in different directions and it applies where it helps and is inert where it doesn't.
It pairs naturally with raising the loader to your largest generator, which is what puts
the smaller ones on the downsampling side.

It's preprocessing only: no shape changes, so checkpoints stay compatible either way. But
it does change what the model sees, so treat turning it on for an existing checkpoint the
same as a resolution change.


### `main_generator` means "the model this run exports"

Nothing more than a book-keeping. It is **not** a default for any loss role. It serves the checkpoint contract:
loading a bare `LiToDiTTrainer` state dict remaps it into `generators.<main>.*`, it selects
which generator the "did the weights actually load?" guard checks, and
`checkpoint["multi_main_generator"]` records it for export tooling (§15).

### Frozen modules are shared automatically

Three generators would otherwise hold three copies of the frozen tokenizer and three
DINOv2 trunks (~300M each). `optim_config.share_frozen_modules` (default **true**) rebinds
them to one instance when the identifying config matches. Safe **only** because these are frozen in every configuration —
the rule is *share frozen modules, never share trainable ones*. Note it shares the DINO
trunk inside `SpatialDinov2`, not the wrapper, whose head is trainable.

That split is also why sharing survives the per-generator resolutions above: the trunk is
resolution-agnostic (it interpolates its position embedding per forward) and the target
lives on the wrapper, which is *not* shared. So a 1036 generator and a 518 one keyed on the
same `patch_encoder_name` share one trunk and still each get their own resolution.

---

## 5. Rollouts

A rollout is a **recipe for sampling a generator** — an ODE integration turning noise into
a latent:

```yaml
rollouts:
  q_grad:                       # a name; role bindings refer to it
    generator: "student"        # WHICH model it rolls out
    engine: "fm"                # "fm" | "imf" | "imf_inst", etc
    num_steps: 30
    method: "euler"             # or "heun"
    with_grad: true             # build an autograd graph through the integration
    # How to backprop. Valid values depend on the engine:
    #   fm  -> "per_step_grad_ckpt" | "unrolled" | "ode_adjoint"
    #   imf -> "per_step_grad_ckpt" | "unrolled"   (no adjoint; see below)
    grad_method: "per_step_grad_ckpt"
  q_nograd:
    generator: "student"
    num_steps: 30
    with_grad: false
    grad_method: "none"         # the sentinel for "no backward"; may be omitted
```

`grad_method` trades activation memory against recompute: `unrolled` keeps every step's
activations (O(num_steps)), `per_step_grad_ckpt` keeps ~one step's and re-runs each
forward during backward. Both give the same gradients. `ode_adjoint` exists for `fm`
only — `imf` rejects it at startup, because the continuous adjoint assumes
`dx/dt = f(t, x)` while the imf u-head returns the *mean* velocity over an interval, so
mean flow is not an ODE for it to reverse-solve.

On a `with_grad: false` rollout the value is inert (no backward, nothing to trade) and
defaults to `"none"`. A real value there is accepted and normalized away, so flipping
`with_grad` off to debug doesn't force a second edit — but a *misspelling* is still a
startup error either way.

Three things to internalize:

**A rollout names exactly one generator; a generator can have several rollouts.** `q_grad`
and `q_nograd` above roll out the same student under different regimes. That's why a
rollout *name* is a complete key.

**`with_grad` is the most consequential field.** `true` means a loss can train the
generator *through* the sampling process. `false` runs it under `no_grad`, producing fixed
data. DMD needs one of each (§10).

**In the same phase, the output of a rollout is cached and can be reused.** `ctx.rollout(name)` memoizes per phase, so
two losses naming `q_grad` share one 30-step integration and one compute graph. Where the rollout
dominates the step, that's the difference between viable and 2×. See §8.

Other fields: `num_steps_min` / `num_steps_max` (sample the step count per iteration),
`use_ema`, `cfg_scale`, `ffn_use_grad_checkpointing`, `group_size` (draw G samples per
conditioning, for group-relative RL), `record_trajectory`, `stochastic` (not implemented),
`save_to_buffer` (store the result for replay — see below).

### A rollout owns its conditioning

Two fields decide how a rollout conditions, both declared here rather than on the generator:

| field | |
|---|---|
| `num_cond_views` | how many delivered views to condition on; `null` = whatever the generator would. A **count**, same meaning as the generator's own `num_cond_views` (the first N). |
| `prob_drop_cond_camera` | per-**sample** probability of zeroing the camera-derived conditioning. Default 0. |

**Why on the rollout and not the generator.** Both describe *how a sample was generated*, so
one generator called by two rollouts may legitimately want different values — and a replay
buffer entry has to record the ones actually in force. The dropout mask is drawn once per
`(batch, rollout)`: per sample (a single draw per batch would correlate every sample in a
step), stable across every conditioning forward in the iteration, and local rather than
rank-synced, since ranks hold different samples.

**`prob_drop_cond_camera` is deliberately *not* read from the generator's `optim_config`,**
even though `LiToDiTTrainer.training_step` reads it there. That value arrives from the
`init_from` checkpoint, so it is invisible in the recipe and cannot differ per rollout. The
default here is no dropping whatever the checkpoint says, and a checkpoint carrying a
nonzero value earns a startup warning naming the field that replaces it.

Sites that are **not** rollouts — the latent losses (`fm`/`af`/`imf`/`imf_v2`/`tvm`) and
`dmd_kl`'s two score-net evaluations — take the generator's own view selection and drop
nothing. They have no sample to augment.

Three things warn at startup rather than failing, all reported by `_report_conditioning`
alongside the resolved values: `prob_drop_cond_camera > 0` on a generator whose architecture
consumes no cameras (inert); `num_cond_views` set alongside an explicit
`generators.<name>.cond_view_indices` (the count wins, the list is ignored); and a
checkpoint-inherited `prob_drop_cond_camera` (ignored). The first cannot be a spec-level
check — the `cond_use_*` flags come from the checkpoint, and `spec.py` is torch-free.

---

## 5b. Replay buffers

*Optional, and most recipes omit it. Skip unless one phase pays for an expensive rollout
that a more frequent phase could reuse.*

The motivating case is DMD. `opt_fake_score` runs every iteration while `opt_generator`
runs every tenth, so the cheap-looking phase dominates: at 20 integrator steps it costs
~24 DiT-forward-equivalents per iteration against ~70 once per ten for the generator —
about three quarters of all training compute. And ~85% of that is the rollout, with only
~15% actually fitting the score net. A buffer lets the score net train on samples the
generator phase *already paid for*.

```yaml
buffers:
  q_pool:
    capacity: 32              # SAMPLES, not batches
    min_size: 8               # hold this many before serving anything
    split: "train"            # "train" | "valid" | "both"
    clear_every_epoch: false  # valid instances only

rollouts:
  q_grad:   {generator: "generator", num_steps: 20, with_grad: true,  save_to_buffer: "q_pool"}
  q_nograd: {generator: "generator", num_steps: 20, with_grad: false, save_to_buffer: "q_pool",
             grad_method: "none"}

# ... in a loss's roles:
  data:
    module: "generator"
    rollout: "q_nograd"       # the fallback, and NOT optional
    buffer: "q_pool"
    prob_from_buffer: 0.9
    first_iter_from_buffer: 0 # no replay before this iteration
```

**A write is never gated on a read.** The writer and the reader are different rollouts in
different phases, so raising `prob_from_buffer` cannot starve the pool. Writing from *both*
rollouts is usually right: `opt_generator` often has a `first_iter` warmup, during which
`q_grad` contributes nothing while the reading phase runs every iteration.

**An entry is a self-contained record of one sample's provenance,** and that is the design
constraint the shape follows from:

| field | |
|---|---|
| `x1` | the sample |
| `rgbd` | **every** conditioning view the batch delivered — `rgb`, `alpha`, `H_c2w`, `intrinsic` |
| `obj2world` | this object's `H_obj2world` (4×4 pure rotation) and `scale_obj2world` (scalar) — the similarity that maps the original render frame to the world frame training happens in. `None` for a dataset mode that does not emit it; present-or-absent must be **constant** for a pool's lifetime |
| `cond_view_indices` | which of those formed the conditioning input |
| `drop_camera` | the per-sample camera-dropout draw that was in force |
| `provenance` | which generator / rollout / engine / resolved step count / cfg / EMA produced it, and when |

Nothing is re-derived at read time. Slicing by the *reading* generator's `num_cond_views`,
or redrawing the dropout mask, would make one stored row mean different things depending on
who read it and what their batch happened to carry — and the dataloader already permutes
which views it delivers per sample (`obj_wdset.py`), so there is no stable external
reference to recover. `obj2world` is stored for exactly the same reason: a camera synthesized
in the object frame (`cameras.compose_in_object_coord: true`) must use the transform of the
object the latent encodes, and taking the current batch's would orbit the wrong axis at the
wrong scale — for the wrong object — without crashing or moving the loss.

**`cond_view_indices` is per row,** and rows need not agree — in content or in length. Two
rollouts of generators with different `cond_view_indices` may write into one pool. The price
is that **a read serves one sample at a time, so a buffer read requires `batch_size: 1`**:
with per-row selections a multi-row draw would be ragged in the view dimension, and after
encoding ragged in the token dimension (`m = q' × tokens_per_view`), which cannot be
batched without padding and an attention mask. That is asserted rather than fallen back
from, so a config that can never replay says so at the first read instead of looking like
one that merely is not saving anything. The assert sits *after* the read draw, so a
`prob_from_buffer: 0` binding — the shipped default — constrains nothing.

**Why the conditioning is stored at all.** `dmd_fake_flow_matching` fits
`s_fake ≈ ∇log q_t(z | y)` — a *conditional* score. Pairing a replayed `z` with the current
batch's `y` would fit the **wrong conditional**, not a stale one, and it would look
perfectly healthy in the loss curve.

**Why views and not encoder tokens.** At 1036px, `get_image_conditioning` returns 5476
tokens per view at `dim_cond_token: 5120` — ~112 MB per view per sample. The views
themselves are ~4.3 MB as uint8, so a read re-runs the encoder: it saves the ODE but not
the conditioning forward, which at 20 steps is still ~85% of the phase.

**Why *all* views and not just the conditioning ones.** ~18 MB per sample against ~5 MB,
which is nothing next to the host memory these jobs have, and it buys two simplifications
rather than one feature: a replayed sample can be **rendered** against its own ground truth
from any viewpoint, and a reader never has to agree with the writer about view selection.

**Both paths return the same record,** so a loss never branches on provenance:

```python
sample = ctx.rollout_for(lspec, role="data")
sample["x1"]          # (b, nl, dl)
sample["cond"]        # what the encoder consumes: rgb, alpha, H_c2w, intrinsic,
                      #   drop_camera, view_indices, width_px, height_px
sample["rgbd"]        # every delivered view — what `render` slices
sample["provenance"]  # one dict per row
sample["from_buffer"] # which path ran
sample["num_steps"]   # None when replayed: nothing was integrated
```

`cond` is assembled by one shared `build_cond_inputs`, called on the current batch for a
live rollout and on the stored row for a replayed one — it *is* the argument list of
`get_image_conditioning`, which is what lets "the conditioning that produced this sample"
be a single stored value with nothing to keep in step. `width_px` / `height_px` ride along
because an intrinsic matrix is only meaningful with the resolution it was calibrated at,
and `render` rescales intrinsics whenever it draws at a different size.

**Three ways a read falls back to the rollout,** all silent and all by design: the draw came
up false; the buffer has no instance for this split; or `can_serve` is false — it holds
fewer rows than the draw needs, or has not reached `min_size`. The last is what makes warmup
self-healing: a recipe whose writer starts at iteration 1000 simply rolls out until the pool
has warmed, with no cold-start knob.

**Two gates, on two different things, and both must pass.** `BufferSpec.min_size` gates on
pool **population**; `RoleBinding.first_iter_from_buffer` gates on training **progress**.
Population is no proxy for progress: a pool fed by an `every_n_iters: 1` rollout is full
within a few iterations, long before a generator phase with `first_iter: 1000` has stepped
even once. So `min_size` answers "is there enough variety to draw from" and
`first_iter_from_buffer` answers "is the run far enough along that replaying is acceptable at
all" — early samples come from a model still moving fast, so they go stale quickly, and a
fake-score net warming up may want only fresh samples until it has caught up.

**Neither gate stops writing.** A gated read falls back to its rollout, and that rollout
still stores its result — which is what lets `min_size` open at all, and what means
`first_iter_from_buffer: 1000` with `capacity: 32` opens onto the most recent 32 samples
rather than onto an empty pool. The ring simply wraps during the window.

**`min_size` is a diversity floor, not a warmup nicety.** A pool holding one or two rows
serves the same one or two samples over and over, so a loss reading it at a high
`prob_from_buffer` trains on almost no variety while `num_buffer_reads` reports success. It
counts rows *held*, so `clear_every_epoch` re-arms it — which for a short validation pass can
mean a `valid` pool never serves at all. It must be `<= capacity`, rejected at startup:
otherwise the pool could never reach it and every read would fall back silently, forever.

**`capacity` is the staleness dial,** and in this topology it reads directly: `q_grad`
writes once per generator update, so `capacity` samples span roughly that many versions of
`q`. That matters because `dmd_kl` deliberately reads `s_fake` live rather than from an EMA
— *"staleness in the fake score biases the KL directly"* — and a buffer reintroduces the
same thing through another door, more mildly and with a legible dial. Writing from
`q_nograd` too (every iteration) mixes in fresh samples and makes the same capacity span
far less history.

**`buffer_draw_synced` defaults to true, and you want that.** Correctness does not require
it: both paths give gradient to exactly the same parameters, because `buffer` is rejected on
a `with_grad: true` rollout, so no collective can mismatch. But DDP's backward all-reduce is
a barrier, so wall-clock is the max over ranks. With independent draws at `p = 0.9` the
chance that *no* rank rolls out is `0.9 ** world_size` — 43% at 8 ranks, 3% at 32 — so the
FLOP saving stays real while the wall-clock saving decays to nothing. Set it false only on a
single device.

**"Once per iteration" is also the draw's SCOPE, not just its rank behaviour.** It is made in
`_draw_iteration_randoms` before any phase runs, so every read decision for a given rollout
*within that iteration* is the same boolean — shared across two phases naming the rollout,
and across all of a phase's `updates_per_iter` repeats. A single-phase, single-update recipe
(which is what ships) consults it exactly once and cannot tell the difference.

The coupling costs less than it looks. Expected rollouts per iteration is
`(1 - prob_from_buffer) × updates_per_iter` either way — coupling raises only the
**variance**, making an iteration all-replay or all-rollout rather than a mix, and every rank
is coupled identically so the barrier is unaffected. There is no correctness difference
either: each read draws a fresh row, so *k* coupled replays still hand the loss *k*
different samples.

Why it is not drawn per call: `generator_shared`'s **state** must stay identical across
ranks, and `_draw_iteration_randoms` is its only consumption site under this trainer.
Drawing from it inside `_serve_from_buffer` would put a shared RNG behind control flow, and
a desync there would corrupt the `num_steps` draws *permanently* — surfacing as a hang many
iterations later, nowhere near the cause. See §16.

**Validation.** `split: "train"` (the default) means the pool simply does not exist during
validation, so validation neither replays nor writes — no special case in the read path.
`split: "both"` makes two independent instances, which is the mechanism that keeps
validation samples out of the training stream. If you do use a `valid` pool, prefer
`clear_every_epoch: true`: otherwise the validation metric depends on validation *history*
(the pass at iteration 2000 replaying samples buffered at 1000), and
`model_saving_monitor_loss` ranks checkpoints on exactly such a metric.

**Not stored, not synced, no graph.** Nothing goes in the checkpoint (it refills within
`capacity` iterations, and keeping it out avoids a resume-time shape landmine). Nothing
syncs across ranks — DDP already averages gradients, so W local pools give *more* sample
diversity per step than one shared pool. And no autograd graph is retained, which is forced
rather than chosen: a value outliving one phase update cannot hold one, because
`optimizer.step()` invalidates it. Same invariant as `_BatchCache`.

### The one invariant the config must keep

Not validated — checking it means teaching the resolver what makes two sampling recipes
equivalent, which is more machinery than the failure justifies.

**Every rollout writing to one pool, and every rollout a reading role falls back to, should
define the same sampling recipe** — same `generator`, `engine`, `num_steps`, `method`,
`cfg_scale`, `use_ema`. Otherwise the pool is a mixture of two distributions and `s_fake` is
fitted to something `dmd_kl` does not sample. *If you raise `num_steps`, raise it on both.*
And note `num_steps_min/max` cannot be matched across a buffer at all: the per-iteration
draw is keyed by rollout **name**, so two rollouts with identical bounds still disagree
every iteration.

There is no second invariant about view selection. There used to be — views were stored
pre-sliced, so the reader had to want what the writer took. Storing every delivered view
plus the indices that selected them removes the requirement rather than documenting it.

### What is validated

Everything that would otherwise fail silently or hang: dangling buffer names; `buffer`
without a `rollout` to fall back to; `buffer` on a `with_grad: true` rollout;
`prob_from_buffer` outside `[0, 1]` or set without a `buffer`; two roles naming one rollout
disagreeing about the read policy (the draw is per rollout, so it would be ambiguous *and*
would break the shared-tensor guarantee); `save_to_buffer` with `group_size > 1` (a
`(b*g, …)` sample against `(b, …)` conditioning has no consistent entry); a declared pool
nothing writes or reads; and `clear_every_epoch` on a train-only pool, where it would do
nothing. At runtime: a write larger than `capacity`, a write whose per-sample shape disagrees with
what the pool already holds (the *delivered* view count, not the conditioning selection),
a read on a batch of more than one sample, and a render asking a record for a view it does
not carry.

### What to watch

| metric | healthy | what it catches |
|---|---|---|
| `train/buffer/<name>_train/size` | climbs to `capacity`, flattens | stuck at 0 → nothing is writing |
| `train/buffer/<name>_train/age_mean` | plateaus near `capacity / (2 × writes per iter)` | — |
| `train/buffer/<name>_train/age_max` | plateaus near `capacity / writes per iter` | **grows without bound → the writer stopped** |
| `train/buffer/<name>_train/age_{min,std}` | flat | — |
| `{phase}/num_rollouts` | drops toward `1 - prob_from_buffer` of its old value | replay is not actually happening |
| `{phase}/num_buffer_reads` / `_writes` | — | which path ran |

**`age_max` is the one that catches a silent failure.** `size` saturates at `capacity` and
then reports nothing, so a pool whose writer has stopped — its phase passed `last_iter`,
someone dropped `save_to_buffer` — looks identical to a healthy one while the loss trains on
frozen samples. Ages are the only signal: the whole pool ages together, so `age_max` climbs
and `age_std` stays flat.

Ages are logged rather than the stored `train_iter` because age is **stationary** once the
pool fills, so the number on the axis is the quantity of interest. Raw iteration numbers
would give four lines climbing with training that you read the gaps between.

These reduce to rank **means** (`sync_dist=True`), so `age_max` is the mean over ranks of
each rank's maximum, not a global maximum — pools are per-rank and local. Same for
`age_std`, and for every other metric here.

---

## 6. Phases

**One phase = one optimizer = one backward = one step.** List order is execution order.

```yaml
phases:
  - name: "opt_fake_score"
    params:
      include_modules:               # this optimizer's parameters
        - "generators.generator_fake.velocity_estimator"
        - "generators.generator_fake.patch_encoder"
      exclude_modules: []            # applied after includes
    lr: 1.0e-5
    betas: [0.9, 0.999]
    weight_decay: 0.01
    grad_clip: 10.0
    lr_scheduler_config: {target: ..., params: {...}}
    schedule:
      every_n_iters: 1               # active when (iter - first_iter) % this == 0
      first_iter: 0
      last_iter: null
      updates_per_iter: 1            # backward+step this many times on the SAME batch
    losses: [...]
```

### `include_modules` is the optimizer's parameter set

Matched against `named_parameters()` and **filtered by `requires_grad`**:

```python
[p for n, p in self.named_parameters() if p.requires_grad and selector.matches(n)]
```

So a coarse `"generators.main"` also works — the frozen tokenizer, the DINO trunk and the
EMA copies are all already `requires_grad=False`, so they aren't picked up. Use the
fine-grained form when you need two submodules of one generator on **different optimizers**
(a lower LR for the patch encoder, say), since a phase has a single `lr`.

Before switching to a coarse path, check what it would select:

```python
[n for n, p in trainer.gen("main").named_parameters() if p.requires_grad]
```

### `every_n_iters` vs `updates_per_iter`

Different knobs, and the difference matters:

- `every_n_iters: 5` — this phase steps on every 5th *iteration*: a 5:1 ratio against a
  phase with `every_n_iters: 1`, across **different batches**.
- `updates_per_iter: 3` — three backward+step cycles on the **same** batch, within one
  iteration. You cannot resample a batch inside `training_step`, which is why this exists.

Worked: phase A with `every_n_iters: 3`, phase B with `every_n_iters: 2`, both from 0:

```
iter:  0    1    2    3    4    5    6    7    8
A:     ✓    ·    ·    ✓    ·    ·    ✓    ·    ·
B:     ✓    ·    ✓    ·    ✓    ·    ✓    ·    ✓
```

An iteration where **no** phase is active still consumes a batch and does nothing.

`freeze_during_warmup`, `betas_warmup` and `lr_warmup` apply while `schedule.first_iter`
has not been reached — for a phase that should warm up against a fixed counterpart.

### `tracked_phase`: which phase counts as "a step"

Under manual optimization Lightning advances `trainer.global_step` **once per
`optimizer.step()`, across every phase** — so a two-phase run runs it at 2× the
iteration count, a three-phase run at 3×. That number is not cosmetic: it is the `{step}`
in checkpoint filenames, the period of `every_n_train_steps`, and the budget for
`max_steps`, and none of those can be pointed at a different counter.

`tracked_phase` names the one phase whose step counts; the rest step *uncounted*. So
`global_step` means **iterations**, the same as `train_iter`, whatever the phase count:

```yaml
    tracked_phase: null      # or a phase name
```

`null` picks the first phase that steps on every iteration (`every_n_iters: 1`, no
`first_iter` / `last_iter` gate, `updates_per_iter: 1`); failing that, the first with
`every_n_iters: 1`. A single-phase config always tracks its one phase. Naming a
*scheduled* phase is allowed — `global_step` then counts that phase's steps rather than
iterations, which is the only option when nothing runs unconditionally. The startup line
tells you which way it went:

```
[multi] global_step tracks phase 'opt_fake_score'; the other 1 phase(s) step uncounted
```

Everything then shares one x-axis: `global_step`, `train_iter`, the TensorBoard scalar
axis, the image plots, and checkpoint filenames. Before this, an image was stamped 1302
while the loss curve for the same moment sat at 639.

**Two consequences worth knowing.** Checkpoint numbering changes scale, so filenames from
runs before and after this are not comparable — an old `iter00022500` on a two-phase
recipe was ~11250 iterations. And `max_steps` now means iterations, so an existing value
trains for ~N× longer than it used to on an N-phase recipe.

---

## 7. Losses and roles

Worth reading slowly: "role" is the one concept with no counterpart in the single-model
trainer.

### A role is the loss's module argument

Each loss type is a function with explicit arguments:

```python
compute_dmd_kl_loss(x1, teacher_gen, teacher_cond_tokens,
                    fake_score_gen, fake_score_cond_tokens, t_min, ...)
```

The arguments that are **models** are its roles. `teacher_gen` is filled by the `teacher`
role; config binds an actual generator to it. Everything else — scalars, weights, switches
— is an ordinary keyword argument.

So a loss block has exactly three kinds of key:

```yaml
- name: "kl"                 # (1) RESERVED: metric namespace; defaults to loss_type
  loss_type: "dmd_kl"        #     selects the implementation
  weight: 0.25               #     multiplier into this phase's summed objective
  weight_schedule: null      #     optional linear ramp; replaces `weight`

  roles:                     # (2) MODULE ARGUMENTS
    generator:  {module: "student", rollout: "q_grad"}
    teacher:    {module: "anchor", use_ema: true}
    fake_score: {module: "fake"}

  t_min: 0.02                # (3) PARAMS: everything else
  num_t_samples: 1
```

The reserved keys — `name`, `loss_type`, `weight`, `weight_schedule` — are available on
every loss.

### A role binding has five fields

| field | meaning |
|---|---|
| `module` | **required.** A `generators` key. No default. |
| `rollout` | a `rollouts` key — sample the module instead of using it directly. Omit for none. |
| `use_ema` | read the module's EMA copy instead of its live weights. Default false. |
| `buffer` | a `buffers` key — serve this role from a pool of PAST rollouts instead of sampling. Requires `rollout` as the fallback. Default none. See [§5b](#5b-replay-buffers). |
| `prob_from_buffer` | probability of replaying rather than sampling. Nonzero requires `buffer`. Default 0. |
| `first_iter_from_buffer` | iteration before which this role never replays, however full the pool is. Default 0. |
| `buffer_draw_synced` | draw that decision once per iteration, rank-shared. Default true, and you want the default. |

The first three are the common case; the buffer trio is opt-in and most recipes omit it.
All of them are on the same axis — *how do I obtain this role's value* — which is why
`buffer` lives here rather than on the rollout.

**`rollout` is per role, not per loss.** That's what lets one loss roll out two different
models at two different step counts — a 4-step student against a 30-step teacher — which
the older per-loss form could not express.

**`rollouts[r].generator` must equal `module`.** The rollout already names what it rolls
out, so a disagreement means one of them is wrong; it's a startup error. The redundancy is
deliberate: you can read a loss block and see which model each role is, without
cross-referencing the `rollouts:` block.

**`weight: 0` skips the loss entirely** — its function is never called. The cheap way to
disable one without deleting it.

### The loss types

| loss_type | roles | rollout | delegates to |
|---|---|---|---|
| `fm` | `generator` | no | `gen.compute_velocity_loss` |
| `af` | `generator` | no | `gen.af_compute_loss` |
| `imf` | `generator` | no | `gen.imf_compute_loss` |
| `imf_v2` | `generator` | no | `gen.imf_compute_loss_v2` |
| `tvm` | `generator` | no | `gen.tvm_compute_loss` |
| `img_recon` | `generator` | **yes** | `tokenizer.compute_loss_recon`, after decode + render |
| `dmd_fake_flow_matching` | `generator`, `data` | **yes** | `score_gen.compute_velocity_loss` — the same delegate as `fm` |
| `dmd_kl` | `generator`, `teacher`, `fake_score` | **yes** | `models/dmd_loss.py::DMDLoss` |
| `realuid_fake` | `generator`, `data` | **yes** | `loss_types.py::compute_realuid_fake_loss` |
| `realuid_distill` | `generator`, `teacher`, `fake_score` | **yes** | `loss_types.py::compute_realuid_distill_loss` |

The delegate column is the useful one: the first five are the `LiToDiTTrainer` objectives
you already know, reachable from here without changing anything about them. Read the
delegate's docstring for what the loss actually computes.

**The RealUID pair** (arXiv:2509.22459 Algorithm 1) mirrors the DMD pair, with the same role names so
the two can sit side by side in one phase. `realuid_fake` replaces
`dmd_fake_flow_matching`: it fits the fake velocity field to the generator's samples **and
to real data**, weighted by `alpha, beta ∈ (0,1]` — that is where real-data supervision
enters, and it needs no discriminator. `realuid_distill` replaces (or joins) `dmd_kl` in the
generator phase. At `alpha = beta = 1` the pair reduces to FGM and `realuid_fake` is exactly
`dmd_fake_flow_matching`'s objective.

Three things about them that do not generalize from the DMD pair:

* **`realuid_distill` backpropagates through both networks.** `theta` enters their input
  `x_t`, so the gradient contains `dv/dx_t` — it is a first-class term of the FGM/SiD
  estimator, not an approximation. `dmd_kl` reads both score nets under `no_grad` and gets
  its gradient as a detached constant. So this loss holds two grad-carrying DiT forwards
  (`use_grad_checkpointing` is the lever), and it **requires `drop_path: 0.0`** on the
  teacher and the fake model, which it asserts: `_eval_mode` cannot help, because its
  contract is `no_grad`-only and the backward runs after it unwinds.
* **Summing `realuid_fake` with `dmd_fake_flow_matching` is degenerate.** The family is
  closed under weighted sums, so `w1·dmd_fake_flow_matching + w2·realuid_fake(a,b)` equals
  `(w1+w2)·realuid_fake(a_eff, b_eff)` with `(a_eff, b_eff)` the convex combination of
  `(1,1)` and `(a,b)`. Move `alpha`/`beta` instead. Summing `realuid_distill` with `dmd_kl`
  is **not** degenerate — different divergences — and is a supported configuration; name the
  same rollout in both and they share one ODE.
* **`alpha` means different things in the two losses.** In `realuid_fake` it and `beta` act
  independently. In `realuid_distill` it multiplies *both* terms, so only `beta/alpha` shapes
  the target and `alpha` is a learning-rate scale.

`imf` / `imf_v2` / `tvm` read the generator's **second** EMA slot
(`velocity_estimator_ema_target`) inside their own math, so those generators need
`ema.decay_target` set.

`img_recon` subsumes what the old `fd` and `e2e` *modes* had in common: both were
"differentiable rollout → render → image loss". The 1-step-vs-k-step difference lives
entirely in the rollout spec, which is why there is no `fd` or `e2e` loss type.

### Why `dmd_fake_flow_matching` has two roles

The example that makes roles click. It fits a score network to the *student's* samples:

```python
compute_dmd_fake_flow_matching_loss(score_gen, x1, cond_tokens, ...)
```

- `score_gen` is the model being trained → the `generator` role.
- `x1` is samples of the **student**, used as fixed data → from a rollout whose generator
  is the student, *not* the score net.

Two different models, so two roles:

```yaml
- loss_type: "dmd_fake_flow_matching"
  roles:
    generator: {module: "generator_fake"}                 # fitted
    data:      {module: "generator", rollout: "q_nograd"} # its training data, detached
```

You cannot collapse these: binding `q_nograd` to `generator` would violate
`module == rollouts[r].generator`. That's the rule earning its keep — previously you had to
read `RolloutSpec.generator` to discover that the score net trains on someone else's output.

---

## 8. How work is shared

*If you are writing a config, you need one fact from this section: two losses naming the
same rollout pay for it once. The rest matters when you add a loss type.*

The expensive things — the tokenizer forward, an ODE rollout, a decode, a render — are
**pulled**, not passed. A loss asks the context; the context computes once and memoizes.

```python
ctx.real_latent(generator=...)                    -> {latent, xyz}       # batch, detached
ctx.compute_cond_tokens(generator=..., grad=...)  -> {tokens}            # NOT memoized
ctx.rollout_for(lspec, role=...)                  -> {x1, views, ...}    # phase, memoized
ctx.decode(rollout_name=..., ...)                 -> {gs_dicts, feature, xyz}
ctx.gt_views(rollout_name=..., ...)               -> {straight_rgb, alpha, H_c2w, ...}  # no splat
ctx.render(rollout_name=..., view_indices=...)    -> {premultiplied_rgb, alpha, gt_rgb, ...}
ctx.render_cameras(rollout_name=..., camera_name=...)  -> {premultiplied_rgb, alpha, ...}  # NO gt
```

`render` and `render_cameras` are separate methods, not one with a `cameras=` switch: they share
only the splat (`_render_given_H_c2w_intrinsic`), and every caller already knows statically which
it wants because `resolve_training_spec` makes a loss declare `view_indices` XOR `cameras`. A
synthesized pose has no ground truth, so `render_cameras` **omits** `gt_rgb` / `gt_alpha` —
a missing key raises at the first step, where a plausible-looking wrong target would be trained
against in silence.

Two camera modes exist, declared in `spec.CAMERA_MODE_META` with the builders in `multi/cameras.py`:

| mode | what it does | when |
|---|---|---|
| `orbit_cond_camera` | rigidly rotates a *delivered* camera about the up axis by a random azimuth | the default — radius, elevation and fov all carry over from a real dataset camera, so framing is in-distribution by construction |
| `random_lookat` | draws a fresh pinhole on a shell within `\|elevation\| <= max_elevation_angle`, looking at the origin | the A/B arm — it can leave the reference camera's latitude, but it *invents* a distance so its fov has to be derived rather than inherited |

Both take `compose_in_object_coord`. `true` composes in the object frame and maps the finished pose
out through the `(H_obj2world, scale_obj2world)` similarity, so the up axis is the object's own and
the framing constants mean what they meant at render time. `false` treats world `+z` as the up axis,
which under the dataset's `z_up` transform is the *conditioning camera's* up — cheaper, and the A/B
baseline. The scalar **cancels** for an orbit (divided out going in, multiplied back coming out) and
does **not** for `random_lookat`, which invents its pinhole in the object frame; that is the one mode
for which `scale_obj2world` is load-bearing.

**The memo key is the rollout NAME.** Two losses naming `q_grad` get the same tensor
object with the same graph — not an equal copy. In the `singleview_dmd` recipe that's
`img_recon` and `dmd_kl` sharing one 15–30 step rollout. `{phase}/num_rollouts` is logged,
so you can *check* it happened rather than assume.

Two consequences:

- **Two different rollout names with identical settings pay twice.** The key is the name,
  not the settings. `{phase}/num_rollouts` will tell you.
- **Sharing is per phase update.** Two phases naming the same rollout each pay once,
  because `_StepContext` is dropped between them.

`rollout_for` is also where a [replay buffer](#5b-replay-buffers) is consulted, because the
buffer binding lives on the role while `ctx.rollout(name)` takes only a name. A replayed
sample is memoized under the same rollout name, so the shared-tensor guarantee holds
whichever path produced it — which is also why the read decision is drawn per rollout name
rather than per role. Both paths return `views` and `cameras` alongside `x1`, so a loss
never has to branch on `from_buffer`.

### The exception: conditioning tokens are recomputed every call

`compute_cond_tokens` memoizes nothing, and the name says so. A deliberate reversal,
because caching looks obviously right:

A live conditioning tensor carries a graph through the patch encoder's trainable head, and
a graph can be backwarded once. Sharing one across phases therefore needed a claim protocol
(exactly one phase may take it with grad) **and** eager construction before the first
`toggle_optimizer` — because toggling flips `requires_grad` on every other optimizer's
parameters, so if the first phase to ask didn't own the encoder, the forward happened with
the encoder switched off, and the owning phase later received a tensor with no path to it.
The encoder then silently never trained: no error, plausible loss curve.

Recomputing removes the hazard by construction — each caller builds its graph under its own
phase's toggle state. The cost is real but small: DINOv2's trunk is frozen, so a forward
builds graph nodes only for the trainable head, roughly 1% of a step against a 15–30 step
checkpointed rollout.

### Want to share something new?

Add a **typed provider method** to `_StepContext`, the way `rollout` / `decode` / `render`
were added. Resist a config-level "buffer" that one loss writes and another reads: that
makes losses order-dependent, and today a loss knows nothing about what else runs in its
phase — the property that lets you compose them freely.

---

## 9. Finding out what's available

**`LOSS_META` in `src/lito/trainers/multi/spec.py` is the single source of truth.** If a
loss type isn't there, it doesn't exist.

```bash
pixi run python -c "
from lito.trainers.multi.spec import LOSS_META
for n, m in LOSS_META.items():
    print(n, '| roles:', sorted(m.roles), '| needs_rollout:', m.needs_rollout)
    print('    params:', dict(m.param_keys))
"
```

**Or just typo a key.** Unknown keys are rejected with the allowed set printed:

```
SpecError: phases[1].losses[0] (loss_type='dmd_kl'): unknown key(s) ['t_mim'];
           allowed: ['anchor_cfg_scale', 'loss_type', 'max_t_chunk_size', 'name',
                     'num_t_samples', 'roles', 't_max', 't_min', 'weight',
                     'weight_mode', 'weight_schedule']
```

That fires at spec resolution, before the dataloader or any checkpoint download — seconds,
not minutes.

For what a parameter *does*, read the `compute_*` function's docstring in `loss_types.py`.
Its signature is the answer to "what does this loss read?".

Also: the trainer prints its resolved spec at startup — generators, phases, each loss's role
bindings, and samplers.

---

## 10. Worked example: DMD from scratch

Distribution Matching Distillation is the recipe this trainer was built for, so building it
up shows why each block exists. The released recipes built on it are
`configs/flito/flito_4step_dmdinit_stage1.yaml` (DMD only) and `configs/flito/flito_4step_dmdinit.yaml`
(DMD plus the judge losses) — read them alongside this section; the snippets below are a simplified
version. The objective:

> maximize `E_q[reward] − β·KL(q ‖ p)`

where `q` is the student, `p` a frozen reference, the reward is image reconstruction, and β
is the one real hyperparameter.

**Step 1 — the models.** Three, because the estimator needs three:

```yaml
generators:
  generator:         {trainable: true,  init_from: "https://.../best.ckpt"}   # q, the student
  generator_anchor:  {trainable: false, init_from: "https://.../best.ckpt"}   # p, the reference
  generator_fake:    {trainable: true,  init_from: "https://.../best.ckpt"}   # s_fake
```

Why `generator_fake`? `KL(q ‖ p)` needs the *score* of `q`, and `q` is an implicit
distribution with no tractable density. So the score has to be **learned** from q's own
samples, continuously, by a network that tracks q as it moves.

All three start from the same checkpoint, which makes the KL exactly 0 at iteration 0 — a
good sanity check.

**Step 2 — two rollouts of the student.** One carrying gradient, one not:

```yaml
rollouts:
  q_grad:   {generator: "generator", num_steps: 30, with_grad: true,  grad_method: "per_step_grad_ckpt"}
  q_nograd: {generator: "generator", num_steps: 30, with_grad: false, grad_method: "none"}
```

The KL gradient reaches the student *through* its sample, so that path needs a graph. The
fake score trains on the student's output as **fixed data**, so that path must not have one
— otherwise its loss could push the student toward being easier to denoise.

**Step 3 — two phases.** The fake score updates more often (TTUR), and first, so the KL
sees a fresher score:

```yaml
phases:
  - name: "opt_fake_score"
    params: {include_modules: ["generators.generator_fake.velocity_estimator",
                               "generators.generator_fake.patch_encoder"]}
    schedule: {every_n_iters: 1}
    losses:
      - loss_type: "dmd_fake_flow_matching"
        weight: 1.0
        roles:
          generator: {module: "generator_fake"}                 # fitted
          data:      {module: "generator", rollout: "q_nograd"} # on q's detached samples

  - name: "opt_generator"
    params: {include_modules: ["generators.generator.velocity_estimator",
                               "generators.generator.patch_encoder"]}
    schedule: {every_n_iters: 5}
    losses:
      # the reward, held at 1.0 as the unit
      - name: "recon"
        loss_type: "img_recon"
        weight: 1.0
        roles:
          generator: {module: "generator", rollout: "q_grad"}
        view_indices: [0]

      # the regularizer. `weight` IS beta.
      - name: "kl"
        loss_type: "dmd_kl"
        weight: 0.25
        roles:
          generator:  {module: "generator", rollout: "q_grad"}   # same rollout as recon!
          teacher:    {module: "generator_anchor"}               # p, detached
          fake_score: {module: "generator_fake"}                 # s_fake, detached
        t_min: 0.02
        t_max: 0.98
```

**Step 4 — read the sharing.** `recon` and `kl` both name `q_grad`, so the phase runs
**one** 30-step rollout, not two. Confirm with `opt_generator/num_rollouts == 1`.

### Things about this recipe worth understanding

**Why the teacher has no rollout.** `dmd_kl` doesn't sample `p`; it *evaluates* it at a
noised version of q's sample. Same for `fake_score`. Both are read under `no_grad` and
enter as detached values — which is also why phase order here is a free modelling choice.

**`use_ema` on the teacher.** Usually you want `ema.replace_live_weights: true` on the
anchor instead: it bakes the EMA into the live weights once, needs no plumbing, and shows
up in the startup log. `use_ema: true` on the role is for what baking *can't* express —
reading a different copy of a generator that is also used live, i.e. a mean-teacher DMD
where `p` is q's own EMA.

**`num_t_samples` and `max_t_chunk_size`.** Extra timestep draws are cheap in FLOPs (they
reuse the same rollout) but they multiply peak activation memory in the score nets.
`max_t_chunk_size: 1` gives k-fold variance reduction at k=1 memory, paying k score
forwards instead of one batched call. Exactly equivalent, not an approximation.

**The same two knobs on `dmd_fake_flow_matching` — and why they are not the same bargain.**
That phase has the same shape of waste: it pays for a rollout and then takes *one*
timestep draw against it, so at `batch_size: 1` the whole gradient is conditioned on a
single noise level. `num_t_samples: k` there draws k timesteps against the one sample, and
because the conditioning is replicated with a differentiable `repeat`, the k copies'
gradients sum back into one encoder head — no second encoder forward. That makes it
strictly cheaper than reaching the same place with `updates_per_iter`, which cannot share
the grad-carrying encoder forward at all (the graph dies with its `_StepContext`).

What it reduces is only the `(t, noise)` term of the variance. Decompose it as
`Var[g] = Var_y[..] + E_y Var_{z|y}[..] + E_{y,z} Var_{t,noise}[..]` and this knob divides
the third term. Variance over *which sample the rollout produced* needs a bigger
`batch_size`; `group_size` on the rollout would be the other lever, but it is not wired
for this loss (the score net's conditioning is built at the unexpanded batch size, and the
objective asserts the two agree rather than failing deep inside the DiT).

`max_t_chunk_size` carries over by name and meaning, **not** by cost. In `dmd_kl` both
score nets run under `no_grad` and only a detached gradient accumulates, so chunking is
free. In `dmd_fake_flow_matching` the net is being *trained*, so splitting the draws and
summing their losses would keep every chunk's graph alive and save nothing at all. So each
chunk is wrapped in `torch.utils.checkpoint` instead: peak activation drops to one chunk's
worth, paid for with one extra forward per chunk (~4 forward-equivalents per draw instead
of 3). There is deliberately no separate "checkpoint the chunks" flag, because chunking
without one would be a pure no-op.

Three properties worth knowing before you set it:

- **A single chunk is not checkpointed.** `-1`, or any value `>= num_t_samples`, runs one
  batched call with no recompute — wrapping it would hold the same rows on recompute that
  the eager forward held, so it is cost for no saving.
- **Exact in the reduction, not bit-identical across settings.** Chunks are accumulated
  size-weighted and divided by `k` once, so a trailing short chunk (`k=5,
  max_t_chunk_size=2` runs 2, 2, 1) still reconstructs the k-draw mean exactly. But `t`
  and the path noise are drawn *inside* the delegate, so a different chunk size consumes
  the RNG differently: two runs differing only here are statistically equivalent and not
  bit-comparable.
- **`ffn_use_grad_checkpointing` is still the first lever.** It is orthogonal, composes
  with this (both non-reentrant), and helps when even `num_t_samples: 1` does not fit.

Which of the two phases to spend on is a measurement, not a guess: watch
`train/opt_fake_score/phase_loss_step` across the window between generator updates
(`every_n_iters` on the generator phase). Still falling at the end of the window means the
score net is *chasing* q and wants more steps; flat means it has converged to the current q
and the residual is gradient noise, which is what `num_t_samples` removes.

**What to watch.** `dmd_kl/grad_norm` is the health metric: near zero when q ≈ p, and it's
the number to compare against the reconstruction gradient when tuning β. The `dmd_kl` loss
*value* is **not** a KL estimate — it's a surrogate whose gradient is what matters
(`0.5·mean(grad²)`), so don't read it as a divergence.

---

## 10b. Is it working? And how to iterate faster

### The four things to check on a new recipe

**1. Read the resolved spec.** The trainer prints it at startup: every generator with its
trainable/frozen state and EMA decisions, every phase with what it owns, every loss with its
role bindings, every sampler. If a role is bound to the wrong model, this is where you see
it — before waiting for a curve.

**2. `{phase}/num_rollouts` and `{phase}/num_renders`.** These exist so sharing is
*visible* rather than assumed. If you meant two losses to share one rollout and this says
`2`, they named different rollouts. (Logged when `optim_config.log_context_stats` is true,
the default.)

**3. `{phase}/phase_loss`** is that phase's summed, weighted objective — one series per
phase, so you can see whether a phase is doing anything at all.

**4. `{phase}/skipped_nonfinite`** counts steps dropped for a non-finite gradient. A
non-zero rate here explains a curve that has stalled without erroring.

Add the loss-specific ones for your recipe: for DMD, `dmd_kl/grad_norm` against the
reconstruction gradient is how you tune β (§10).

### Iterating fast

A multi-generator recipe downloads a checkpoint per generator at startup, which dominates
the edit-run loop. Two knobs:

- **`optim_config.debug_checkpoint_cache_dir: "artifacts"`** — reuse downloaded checkpoints
  across runs instead of a per-process temp dir. **Single-process only**: every rank
  constructs the module, so with DDP they would race on one path and a rank can read a file
  another is still writing. Asserted against `WORLD_SIZE > 1`.
- **`devices: 1`** for a single-GPU debug run. Do *not* reach for `strategy: 'auto'` to get
  there — `scripts/train.py` only forwards `find_unused_parameters` on the `'ddp'` branch, so
  `'auto'` silently drops it and a multi-phase run then fails at the first backward.

Beyond that: shrink `num_steps` on your rollouts (a 2-step rollout exercises the same code
path as a 30-step one), set `limit_val_batches` small, and remember `weight: 0` disables a
loss without deleting it.

---

## 11. Validation, and the errors you'll actually hit

Everything below is a **startup** error unless marked otherwise. `resolve_training_spec` is
torch-free and runs before the dataloader, so these cost seconds.

| you'll see | it means |
|---|---|
| `unknown key(s) [...]; allowed: [...]` | typo. The allowed set is printed — also the fastest way to discover options (§9). |
| `roles: missing role(s) ['generator']` | this loss type declares a role you didn't bind. Every role is required. |
| `roles: unknown role(s) ['techer']` | that role isn't in this loss type's `LOSS_META` entry. |
| `roles.<r>.module: unknown generator 'x'` | no such `generators` key. |
| `roles.<r>: module is 'a' but rollout 'r' rolls out 'b'` | the binding and the rollout disagree about which model. |
| `operates on a GENERATED sample, so at least one role must be bound with a rollout:` | e.g. `img_recon` with no rollout anywhere. |
| `generators: ['x'] declared but referenced by no loss / sampler` | dead declaration costing memory and checkpoint bytes. Delete it or use it. |
| `phase 'p' selected zero trainable parameters from [...]` | `include_modules` matched nothing — usually a path typo. Paths are trainer-level: `generators.<name>.<submodule>`. |
| `N trainable parameter(s) are claimed by MORE THAN ONE phase` | two optimizers own the same parameter, so it would be stepped twice. |
| `N trainable parameter(s) are claimed by NO phase` | trainable but in no optimizer: they receive gradients and are never updated. Add them to a phase, freeze them, or list them in `unassigned_ok`. |
| `ema.keep is false, but [...] read its EMA` | something wants a copy you dropped. |
| **first step:** `N of M parameters owned by this phase's optimizer received NO gradient` | see below. |

### "Nothing trains these parameters"

The one hazard worth internalizing. `toggle_optimizer` sets `requires_grad=False` on every
*other* optimizer's parameters, so a gradient only reaches a module inside the phase that
owns it. Claim a patch encoder in phase B while only phase A builds a gradient into it and
**no gradient ever arrives**: AdamW holds ~300M parameters it never updates, nothing
raises, and both loss curves look perfectly healthy.

`_assert_every_owned_param_got_gradient` catches it by observing the gradients that
actually arrived, once per optimizer on its first update. Either a loss that should train
those parameters is in a different phase, or `include_modules` claims more than the phase's
losses touch.

It fires at the first step rather than at startup, deliberately: observing real gradients
has nothing to get wrong, whereas a static declaration of "this loss trains that module"
does.

### Two runtime asserts you may also meet

- `loss 'kl' (dmd_kl) needs a rollout with 'with_grad: true'` — the KL gradient is
  delivered through the sample, so a detached rollout would train nothing.
- `use_ema was requested but this generator has no velocity_estimator_ema` — `ema.keep`
  dropped the slot.

And one runtime **warning**, printed once per generator on the first batch:

- `the dataloader delivers 518x518 conditioning but this generator's encoder resizes UP
  to 1036x1036` — raise the data config's `target_width_px` / `target_height_px` to at
  least your largest generator and let the smaller ones downsample (§4). A warning
  rather than an error because only-low-resolution data for a high-resolution checkpoint
  is a real situation.

---

## 12. Adding a new loss type

Two edits, and nothing else.

**1. Declare it** in `spec.LOSS_META`:

```python
"my_loss": LossMeta(
    roles=frozenset({"generator", "reference"}),   # its module arguments
    needs_rollout=False,
    param_keys=dict(temperature=1.0),
),
```

**2. Implement it** in `loss_types.py`, as two functions:

```python
def compute_my_loss(gen, reference_gen, x, temperature: float = 1.0) -> T.Dict[str, T.Any]:
    """The objective. Explicit typed args, no _StepContext -- so it is directly
    unit-testable with plain tensors."""
    ...
    return dict(loss=..., some_metric=...)   # every non-loss key is a logged metric


@register("my_loss")
def _my_loss_from_context(ctx, lspec) -> T.Dict[str, T.Any]:
    """The adapter. Pulls those args out of the context, and does nothing else."""
    return compute_my_loss(
        gen=ctx.gen(_role_module(lspec=lspec, role="generator")),
        reference_gen=ctx.gen(_role_module(lspec=lspec, role="reference")),
        x=ctx.real_latent(generator=_role_module(lspec=lspec))["latent"],
        temperature=lspec.params["temperature"],
    )
```

The split is the point. Every adapter has the same shape, `fn(ctx, lspec) -> dict`, which
is what lets `_run_phases` call them uniformly — but that signature hides what a loss
actually reads. So the objective lives one layer down, where its **signature is the
documentation**. Read the `compute_*` function to understand a loss; read the adapter only
to see where its inputs come from.

Two rules for the returned dict: `"loss"` is a scalar tensor to backprop, and every other
key is a metric logged at `{split}/{phase}/{loss_name}/{key}`. Metrics must be detached —
`_run_phases` does not detach for you.

`register` asserts that `LOSS_META` and the implementation registry agree, so a
half-finished addition fails at startup rather than at the first step of the phase using it.

---

## 13. Evaluation

**`valid_samplers`** declare the evaluation protocol independently of the training recipe,
so metrics stay comparable across recipes:

```yaml
valid_samplers:
  - name: "q"
    generator: "generator"
    steps: 30
    use_ema: true          # default: the model you would ship
    every_n_val: 1         # run every Nth validation
    view_indices: [0, 1, 2, 3]
    cfg_scale: 1.0
```

Each sampler renders its samples and logs `l1_loss`, `psnr`, and FID/KID under
`valid/sample_<name>/...`. Those metric names are what `model_saving_monitor_loss` refers
to, so a monitor pointing at a metric no sampler produces raises at the first checkpoint —
`"valid/sample_q/l1_loss_epoch"` is the shape that works.

Two things about FID: samplers must agree on their view set (asserted), and **cleanfid
resizes everything to 299×299 internally**, so FID is computed at that resolution
regardless of your render size.

### Image plots reuse the samplers

There is no separate plotting recipe — plots sample through a declared `valid_samplers`
entry, so the pictures match the metric. Each logs its own `{train,valid}/samples_<name>`.

```yaml
optim_config:
  train_plot_every_iters: 500     # <= 0 disables train plots
  valid_plot_samplers: null       # null = ALL declared; [names] = those; [] = off
  train_plot_samplers: ["q"]
  plot_num_views: 4               # NOT the sampler's view_indices — see below
  plot_num_samples: 4
  plot_width_px: 256
  plot_height_px: 256
```

**Why two sampler lists.** Their costs differ by an order of magnitude. A *validation*
plot runs on the same context the FID pass just used, so the rollout and decode are
already paid for and only the render is new. A *training* plot builds a throwaway
grad-free context and pays a full rollout + decode + render. So "everything at
validation, just the student while training" is the usual shape, and `[]` turns one split
off without touching `train_plot_every_iters`.

**Validation plots only cover samplers active that epoch.** An `every_n_val: 4` sampler
is not rolled out on the other three just to draw it — and on those epochs its metrics
weren't measured either, so plotting it would break the "pictures match the metric"
property. Train plots deliberately ignore `every_n_val`: it counts validation epochs,
which has no meaning per training iteration.

**Plots show more views than the objective supervises**, via `plot_num_views` rather than
the sampler's `view_indices`. That is the point — seeing viewpoints the model was never
scored on is how a single-view objective collapsing to a billboard becomes visible.

Plotting is best-effort: a logger that cannot take images reports once
(`[multi] WARNING image plotting is disabled for the rest of this run: ...`) and training
continues. A visualization must never fail a step.

For checkpoints and export, see §15.

---

## 14. Design decisions worth knowing

Each of these answers a "why is it like this" that comes up.

**Composition, not inheritance.** Every generator is a `LiToDiTTrainer` and every loss
delegates to a method on one. The multi trainer holds no model code, so improvements to
`LiToDiTTrainer` land here for free.

**A loss knows nothing about the other losses in its phase.** Nothing in `loss_types.py`
knows what else is running. That's what lets you compose losses from config, and it's why
sharing is pull-based (§8) rather than one loss handing something to another.

**No config-level inference.** Roles don't default to `main_generator`, `ema.keep` isn't
"auto", and rollouts aren't inherited from a phase. Each of those existed and each was
removed: an inferred value is invisible where you read the config, and the validators that
tried to resolve inherited values silently gave up when they were absent.

**Metadata is one thing per concept.** `LossMeta` once had seven parallel role-keyed
collections that had to be kept mutually consistent by hand, with nothing checking that a
role named in one was even declared in another. It now holds a set of role names and three
scalars. Everything a role might have declared about itself turned out to be derivable,
checkable where it's used, or speculative.

**Where the render gradient goes is not configurable.** `GaussianDecoderXv` computes
`xyz = offset(latent) + region_coord`, and `region_coord` comes from thresholding an
occupancy grid then `torch.nonzero` — not differentiable at any setting. A knob promising a
gradient the code cannot deliver is worse than no knob.

---

## 15. Checkpoints: resume, finetune, and export

Read this before your first long run. The one thing to internalize:

> **Weights are matched by NAME. Optimizer state is matched by POSITION.**

Almost every checkpoint question follows from that asymmetry.

### Where checkpoints come from

Lightning's `ModelCheckpoint` callback writes them during training — periodically
(`every_n_train_steps`) and on the best `model_saving_monitor_loss` (§13). Nothing about
that is specific to this trainer. What *is* specific is what ends up inside, and how it
comes back.

### What a checkpoint contains

A standard Lightning checkpoint of the LightningModule, plus three keys of our own:

| key | contents |
|---|---|
| `state_dict` | **every generator**, under `generators.<name>.*` — velocity estimator, patch encoder, EMA copies, the frozen tokenizer. Plus LPIPS and friends. |
| `optimizer_states` | a **list**, one entry per phase, **in phase order** |
| `lr_schedulers`, `epoch`, `global_step`, `loops` | progress and dataloader position |
| `multi_phase_names` | the phase names that wrote those optimizer states. **Read on resume** and compared against your config (below). |
| `multi_main_generator` | which generator is primary. Recorded for provenance; nothing reads it back. |
| `multi_generator_configs` | each generator's resolved config, so the file is self-describing. Read by `scripts/export_generator_ckpt.py`, which is why export works offline. |

Three caveats on "contains every generator":

- **EMA copies with `keep: false` are not there.** The module is deleted at construction, so
  its keys never enter the state dict. Flip `keep` between runs and the key sets differ.
- **`init_from` weights load at construction, then get overridden** by any key the outer
  load carries for that generator. `_report_generator_load` prints which generators the
  outer load actually supplied, so the precedence is visible rather than inferred.
- **Shared frozen modules are written once per generator.** `state_dict()` does not dedup
  shared submodules (unlike `named_parameters()`), so three generators sharing one tokenizer
  still write three copies. `share_frozen_modules` saves RAM, not checkpoint bytes.

### Two load paths, and they are not variants of each other

|  | **resume** | **finetune** |
|---|---|---|
| config | `resume_checkpoint_url`, or a `last.ckpt` found in the job's `recovery_dir` | `finetune_checkpoint_url`, or per-generator `init_from` |
| mechanism | `trainer.fit(ckpt_path=...)` | `plm.load_state_dict(sd, strict=False)` |
| weights | ✓ by name | ✓ by name |
| optimizer state | ✓ **by position** | ✗ **never touched** |
| schedulers, `global_step`, epoch, dataloader position | ✓ | ✗ |
| hook it reaches | `on_load_checkpoint` → phase-name check | `load_state_dict` → remap + velocity-estimator check |

**The finetune path cannot load optimizer state, and this is not a subtlety.** Three
independent reasons: `scripts/train.py` extracts `checkpoint["state_dict"]` and never reads
the sibling `optimizer_states`; `nn.Module.load_state_dict` only ever touches `_parameters`
and `_buffers`, so it has no concept of an optimizer; and it runs *before* `trainer.fit`, so
`configure_optimizers` has not been called and there is nothing to clobber yet. The
optimizers are then built from the already-loaded weights, which is what you want.

### How weights are matched

By string key, recursively, exactly like any `nn.Module`:

```
generators.student.velocity_estimator.blocks.0.attn.qkv.weight
generators.anchor.patch_encoder.learnable_model.weight
```

A key present in both the checkpoint and the model is loaded. A key the model wants but the
checkpoint lacks lands in `missing_keys`; the reverse lands in `unexpected_keys`. `strict`
is False here on purpose, because the optional stateful loss modules (LPIPS, FD/MIND queues)
legitimately may be absent.

That is the whole rule, and it is what makes the three edits you are most likely to make
harmless:

| you | what happens to weights |
|---|---|
| **add** a generator | its keys are in `missing_keys`. It keeps whatever it was constructed with — random init, or its own `init_from`. Everyone else still loads. |
| **remove** a generator | its keys are in `unexpected_keys` and ignored. |
| **rename** a generator | the old name is unexpected, the new one missing, so it trains from scratch. If it was the **main** generator that raises (below); for any other, nothing raises — check the `[multi] load_state_dict supplied N key(s) for generator ...` lines, and treat a *missing* line as the warning. |

`strict=False` is also how a wrong checkpoint would *silently* train from scratch, so
`_assert_velocity_estimator_loaded` replaces the safety `strict=True` would have given: if
the incoming dict had no keys under `generators.<main>.velocity_estimator.`, or any expected
one was missing, it raises rather than letting the run look like a finetune.

**Loading a single-model checkpoint.** A bare `LiToDiTTrainer` checkpoint has un-namespaced
keys (`velocity_estimator.…`, `patch_encoder.…`) that match nothing here. `load_state_dict`
detects that — no key starts with `generators.`, but some key starts with a known generator
submodule prefix — and rewrites those keys under `generators.<main_generator>.`. Together
with the guard above, this is where `main_generator` does real work: it decides which
generator a single-model checkpoint lands in. Get it wrong and
`_assert_velocity_estimator_loaded` says so.

### How optimizer state is matched, and why that constrains resume

Two levels, both positional, no names at any point.

Lightning pairs optimizers with saved states by list index (`strategies/strategy.py`):

```python
for optimizer, opt_state in zip(self.optimizers, optimizer_states):
    optimizer.load_state_dict(opt_state)
```

And a PyTorch optimizer state dict is keyed by **integer position** in its own parameter
list — an optimizer never knows parameter names. Try it on any optimizer:

```python
>>> opt.state_dict()["state"].keys()
dict_keys([0, 1])                        # indices, not names
>>> opt.state_dict()["param_groups"][0]["params"]
[0, 1]
```

So `phases[0]` receives `optimizer_states[0]` because it is *first*, not because it is named
`opt_generator`. Change the phase list and the pairing silently shifts:

| you do | what would happen without the guard |
|---|---|
| swap two phases, equal param counts | **wrong Adam moments, silently.** No error, no warning. |
| swap two phases, different param counts | `ValueError: loaded state dict contains a parameter group that doesn't match the size of optimizer's group` |
| append a phase | `zip` stops at the shorter list: the new phase gets fresh state, the rest are correct. Fine by luck. |
| insert a phase at the front | every phase inherits the previous one's moments. |
| remove a phase | remaining optimizers take the *first* saved states; the rest are discarded. |

A failure that depends on luck is the worst kind, so `on_save_checkpoint` records
`multi_phase_names` and `on_load_checkpoint` compares:

> `phase mismatch on resume: checkpoint was written with phases ['a','b'] but this config
> declares ['b','a']`

A checkpoint with **no** `multi_phase_names` was written by a different trainer class, and
cross-class resume is refused outright. That source optimizer was built from
`self.parameters()` — everything, including EMA copies and the frozen tokenizer — while a
phase optimizer here is a `requires_grad`-filtered subset, so positional restore would
misassign per-parameter moments. The error message points you at the weight-only path.

### So: can I change the recipe and continue from a checkpoint?

**Yes — with weight-only loading, which is the mechanism for exactly this.** Weights are
name-matched, so they transfer across arbitrary changes to phases, losses, and the generator
set. Only optimizer momentum, LR-schedule position and step count are lost — and Adam
moments accumulated under a *different objective* are of dubious value anyway.

| you changed | use |
|---|---|
| nothing (crash, preemption) | `resume_checkpoint_url` — full state, including optimizers |
| loss **weights** or params (`weight: 0.25 → 0.5`, `t_min`, …), phases untouched | `resume_checkpoint_url` still works. The guard checks phase *names*, not losses. |
| phases added / removed / reordered, or the loss set, or which generators exist | weight-only: `finetune_checkpoint_url` or per-generator `init_from` (which one — see just below), in a **new job** |

#### First, which weight-only path?

They differ in what they expect to read, and getting this wrong is the most likely stumble:

| | reads | use it when |
|---|---|---|
| `generators.<name>.init_from` | a **generator-shaped** checkpoint (one `LiToDiTTrainer`) | you want one specific generator, and you also want its architecture recovered from the file |
| `finetune_checkpoint_url` | a **whole-module** state dict | you want to repopulate several generators at once from a previous multi-trainer run |

`init_from` reads the architecture out of `checkpoint["config"]["plm_config"]` and builds it.
Point it at a *multi-trainer* checkpoint and that config describes a `LiToDiTMultiTrainer`,
so construction fails loudly rather than doing something odd:

> `generators.<name>.config.target must build a LiToDiTTrainer, got LiToDiTMultiTrainer`

So a multi-trainer checkpoint needs one of: **export a generator first** and `init_from`
that, or `finetune_checkpoint_url` the whole thing and let name matching sort it out.

#### Worked example: drop the KL term and keep training the student

Say you have a DMD run and want to continue with reconstruction only — no fake score, no KL.
The phase list changes, so resume is out. Two ways:

**(a) whole-module, by name.** Simplest, and it needs no preprocessing:

```yaml
# NO resume_checkpoint_url, and launch a NEW job (see the gotcha below).
finetune_checkpoint_url: "https://.../multi-run/model-best.ckpt"

generators:
  generator:
    config: {...}                    # architecture stated here, since nothing recovers it
phases:
  - name: "opt_generator"            # the fake-score phase is simply gone
    params: {include_modules: ["generators.generator"]}
    losses:
      - loss_type: "img_recon"
        weight: 1.0
        roles: {generator: {module: "generator", rollout: "q_grad"}}
```

`generators.generator.*` keys match by name and load. The keys for the generators you
deleted (`generators.generator_fake.*`, `generators.generator_anchor.*`) are reported as
unexpected and ignored. The removed phase's optimizer state is never read at all — which is
right, since that optimizer no longer exists.

**(b) export first, then `init_from`.** More steps, but the exported file carries its own
architecture, so you do not restate `config:` and cannot get it wrong:

```bash
python scripts/export_generator_ckpt.py \
    --input  /path/to/multi-run/model-best.ckpt \
    --output /path/to/exported-generator.ckpt \
    --generator generator                       # omit to export the main generator
```

```yaml
generators:
  generator:
    init_from: "https://.../exported-generator.ckpt"
```

Either way the student's weights carry over, and you start with fresh optimizers and a fresh
LR schedule.

### The gotcha that will bite you

`finetune_checkpoint_url` is **ignored if any resume path exists** (`train.py`):

```python
if (ckpt_path is None) and (config.get("finetune_checkpoint_url", None) is not None):
```

`ckpt_path` is set from `resume_checkpoint_url` **or** from `<recovery_dir>/last.ckpt`, which
an earlier run of the job left behind (the checkpoint callback writes it at every save). That
auto-recovery is the point — a preempted job restarted with the same config resumes itself —
but it means **a restarted job silently ignores `finetune_checkpoint_url`**, and if you also
changed the phases, the phase-name guard fires
and tells you what happened.

To genuinely do weight-only continuation: remove `resume_checkpoint_url`, **and** launch a
new job so `<recovery_dir>/last.ckpt` does not exist.

### Export

`scripts/export_generator_ckpt.py` extracts one generator into a bare `LiToDiTTrainer`
checkpoint, offline — no GPU, no config, nothing built:

```bash
python scripts/export_generator_ckpt.py \
    --input  /path/to/multi-run/model-best.ckpt \
    --output /path/to/exported-generator.ckpt \
    --generator generator                       # optional; defaults to the main generator
```

It takes the architecture from `multi_generator_configs` and the default choice from
`multi_main_generator` — which is exactly what makes the output loadable by anything that
expects a single-model checkpoint: inference scripts, `LiToDiTTrainer`, and another run's
`init_from`. It prints the generator name, tensor count and iteration so you can confirm you
exported the one you meant.

---

## 16. Known limitations

**Startup checks deliberately absent**, to keep the first version lean. Each guarded a
real, silent failure:

- **Latent-space agreement.** `dmd_kl` compares the student's latent against the teacher's
  and the fake score's. Mismatched `dim_latent` is loud, but dims that happen to match
  while `latent_mean` / `latent_std` differ is silent: "the same z" then means different
  things to the two models.
- **The DMD teacher must not be trained by any phase.** `grad_θ KL(q_θ ‖ p)` is derived
  treating `log p` as a function of z alone, so a trainable `p` lets the objective be
  driven down by moving the *reference* toward the generator. The KL curve looks healthy
  and the regularizer does nothing.
- **`ema.keep: false` + `use_ema: true`** on a role is an assert at the first step rather
  than at startup.

**Not implemented:** discriminators and the `gan_d` / `gan_g` / `fd` / `mind` loss types;
manual gradient accumulation (`training_step` asserts `accumulate_grad_batches == 1`);
`RolloutSpec.stochastic`.

**Replay buffer bounds** (§5b), each a deliberate trade rather than an oversight:

- **A read serves one sample, so it requires `batch_size: 1`.** Entries carry their own
  `cond_view_indices` and may differ in how many views they used, so a multi-row draw would
  be ragged in the view dimension — and after encoding, in the token dimension. Asserted at
  the first read. Lifting it means padding plus an attention mask through the DiT's
  cross-attention.
- **One read decision per rollout per iteration**, shared across phases and across
  `updates_per_iter` repeats. Expected cost is unchanged; only its variance rises. The fix,
  if a reading phase ever runs `updates_per_iter > 1`, is to derive one rank-shared *seed*
  per iteration and draw per call from a dedicated generator — which keeps
  `generator_shared` to its single consumption site, and confines any desync to one
  iteration instead of corrupting `num_steps` from then on.
- **One pool, one delivered view count and one stored shape.** Set by the first write and
  asserted thereafter; the conditioning *selection* is free to vary per row.

**Units traps:**

- `lr_scheduler_config.warmup_steps` counts **phase updates**, not iterations. With
  `every_n_iters: 5`, `warmup_steps: 2000` is 10,000 training iterations.
- `ModelCheckpoint(every_n_train_steps=...)` keys on `trainer.global_step`, which under
  manual optimization counts `optimizer.step()` calls — so it drifts against the
  batch-based `val_check_interval`, and a checkpoint can rank on a stale validation metric.

**Other rough edges:** `compute_gen_metrics_given_imgs` writes FID PNGs into the source
tree; rank-0 print guards are ineffective during `__init__` because `global_rank` is 0
before a Trainer attaches; `strategy` must be `'ddp'` (not `'auto'`) or
`find_unused_parameters` is silently dropped — asserted at startup.
