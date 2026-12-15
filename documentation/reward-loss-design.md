# Reward / judge losses in the multi-trainer

Design for `clip_similarity`, and by extension `pickscore` / `hpsv3` — frozen-judge losses
scored on images rendered from a rollout's latent.

Written 2026-08-20 as the design record of the judge losses; revised after review. The code is the
source of truth where the two differ, and "the plan" below refers to the internal implementation plan,
which is not part of this repository. The questions this answers:

1. **§2–3** Where does `CLIPSimilarityLoss` live, and where is the model inside it built?
2. **§4** How do several judge losses share one 3DGS decode / one render? What if they want
   *different* cameras?
3. **§5** Is the shape flexible enough for `HPSv3Loss` / `PickScoreLoss`?

§6 is the change list. §7 is what still needs deciding.

---

## 1. The rule this design follows

The framework already has a three-layer shape and every existing loss obeys it. Judge losses
should too, with one substitution.

| layer | lives in | knows about | example |
|---|---|---|---|
| **1. math** | `models/*_loss.py` or a `compute_*` function | tensors only | `FDLoss`, `compute_img_recon_loss`, `DMDLoss` |
| **2. adapter** | `multi/loss_types.py`, `@register(...)` | `ctx` + `lspec` | `_img_recon_from_context` |
| **3. declaration** | `multi/spec.py` `LOSS_META` + YAML | names, defaults, validation | `"img_recon": LossMeta(...)` |

For a *stateless* loss, layer 1 is a `compute_*` function. For a *stateful* one — a frozen judge
with weights — layer 1 is an `nn.Module`, exactly as `FDLoss` already is. Nothing else changes.

> **`CLIPSimilarityLoss` is layer 1. It never sees `ctx`, the trainer, `gs_dicts`, or the
> batch — only tensors. Everything that knows about rollouts and cameras is the ~15-line
> adapter in layer 2.**

That is why theirs feels coupled and this won't:
`RLReward.compute(trainer, gs_dicts, rgbd_dict_cond, batch)` fuses layers 1 and 2, so a reward
cannot be unit-tested, cannot be reused outside the trainer, and its signature has to be wide
enough for every reward that will ever exist.

`FDLoss` is the precedent to copy verbatim: `forward(gen_images, ref_images) -> {"loss", ...}`.

---

## 2. Where the class lives — and no base class

```
src/lito/models/clip_similarity_loss.py   -> CLIPSimilarityLoss
src/lito/models/feature_encoders.py       -> unchanged for SigLIP; + _TimmCLIPProjEncoder /
                                             "clip_vitl14_proj" ONLY for the CLIP A/B arm
src/lito/models/hpsv3_loss.py             -> HPSv3Loss, PairedHPSv3Loss
src/lito/models/pickscore_loss.py         -> PickScoreLoss, PairedPickScoreLoss
```

Siblings of `fd_loss.py`, which is already where a frozen-encoder loss goes. This
list is what SHIPPED; an earlier draft of this section put the two preference judges in one
`preference_loss.py`, and one file per judge won instead — they share no code (each freezes itself,
loads through its own `_build_model` seam, and owns its own `_sanity_check`), so a shared module
would only have coupled two independent import graphs.

### There is deliberately no `FrozenJudge` base class

An earlier draft of this document proposed one. It was wrong, and the reason generalizes.

What such a base could actually share is **five lines** — `requires_grad_(False)` and `.eval()`.
Everything else it appeared to offer is either a declaration (`target_size`, `name`), a
convention that needs no code (the `reduction` vocabulary), or a hook each subclass implements
entirely itself (`sanity_check`). Against that:

* **The framework already checks the real property, exactly.** A judge registered in
  `_frozen_module_paths` is covered by `_assert_declared_frozen_is_frozen`, which *observes*
  that no parameter has `requires_grad=True` and names the offenders. `isinstance(judge,
  FrozenJudge)` only asserts that somebody inherited the right thing. This is the same argument
  `_assert_every_owned_param_got_gradient` makes in its own docstring: EXACT rather than
  declared, so there is no metadata to get wrong.
* **The eval-pin is already handled twice over.** `LiToDiTMultiTrainer.train` re-pins every
  path in `_frozen_module_paths` after each Lightning `model.train()`, and for CLIP the
  weights live inside a `FeatureEncoder`, whose own `train()` is already a permanent no-op.
* **A judge has no parameters of its own.** `CLIPSimilarityLoss.parameters()` *is* the
  encoder's parameters. There is nothing for a base class to freeze that is not already frozen.

So: **judges are plain `nn.Module`s that freeze themselves in `__init__`.** Three explicit lines
at the point where the model is actually created, which is where a reader looks. The shared
conventions are documented in ONE place — `JudgeSpec`'s docstring in `spec.py`, which is what a
judge author reads:

```
Conventions every judge follows (documented, not inherited -- there is no base class; see
documentation/reward-loss-design.md §2):

  inputs      (b, q, h, w, 3) premultiplied on black, [0, 1], channels-LAST. Exactly what
              ``ctx.render`` and ``ctx.gt_views`` return, so an adapter passes them through
              unreshaped. The judge owns the (b, q) -> (b*q) flatten and the permute to
              channels-first, because the reduction over views is part of its objective.
  reduction   "mean" -> (,) ; "per_sample" -> (b,). ``per_sample`` is what a future
              best-of-k selection or a GRPO advantage needs, so the vocabulary is fixed now
              rather than retrofitted.
  returns     a dict with ``loss`` (a quantity to MINIMIZE) plus detached scalars for
              logging, like ``FDLoss``.
  no weight   the phase applies ``weight`` / ``weight_schedule`` from the loss declaration
              (``_compute_phase_loss``), so a ``weight`` constructor arg would be applied
              twice. (``FDLoss`` has one only because it predates the framework.)
  frozen      freeze parameters and ``.eval()`` at the END of ``__init__``. Enforced, not
              trusted: the trainer registers ``judges.<name>`` in ``_frozen_module_paths``
              and ``_assert_declared_frozen_is_frozen`` fails at startup otherwise.
```

### `CLIPSimilarityLoss`

> **The AUTHORITATIVE signature lives in `lito/models/clip_similarity_loss.py`, and its
> `LOSS_META` entry in `lito/trainers/multi/spec.py`.** This block is kept for the *reasoning* in
> its comments (why the L2 normalization is
> mandatory, why the reference side runs under `no_grad`, why the similarity is fp32). Three
> arguments moved from `__init__` to `forward` after review — `view_reduction`, plus the new
> `margin` and `use_grad_checkpointing` — so that two losses can share ONE judge instance with
> different reductions; and the signature gained `alpha` on both sides so the judge can composite
> over its own background. Read the plan for what to type.

```python
class CLIPSimilarityLoss(nn.Module):
    """Negative CLIP image-image cosine similarity between a reference and scored views.

    The objective: renders of the generated 3D from OTHER cameras should still depict the
    object in the reference image. It is the semantic complement to ``img_recon`` -- that term
    pins pixels at the views it supervises and a billboard can satisfy it, while this one is
    viewpoint-invariant and penalizes a novel view that no longer reads as the same object.

    See documentation/reward-loss-design.md §2 for the judge conventions this follows (and why there is
    no base class). Frozen and eval-pinned at the end of ``__init__``; the trainer additionally
    asserts that at startup.

    Args:
        encoder_name:
            Passed to ``build_feature_encoder``. Must be SINGLE-layer: the similarity is
            between one embedding per image, so a multi-layer encoder would be ambiguous.
            Asserted. Default ``"siglip_so400m"`` -- already registered, and its ``attn_pool``
            (MAP head) output IS SigLIP's contrastive embedding. The CLIP alternative is
            ``"clip_vitl14_proj"``, which must emit the PROJECTED 768-d joint space, never the
            1024-d pre-projection trunk CLS that ``"clip_vitl14"`` returns for ``FDLoss``: the
            contrastive objective was trained on the projected embedding, so that is the only
            space where a cosine similarity is calibrated, and it is the space the published
            image-image metric (CLIP-I) uses. See §7.
        bg_mode:
            How the premultiplied inputs are composited before encoding. One background draw
            per ``forward`` call, shared by the reference and scored views -- a per-view draw
            would put the background difference itself into the similarity.
        sanity_check:
            Run ``_sanity_check`` at the end of construction. Cheap insurance against a
            failure mode already seen in this repo: an unwarmed CLIP tokenizer / weight load
            returns near-constant noise for every input, and a reward that is silently
            constant does not crash, does not move the loss curve, and trains on nothing.
    """

    def __init__(
        self,
        encoder_name: str = "siglip_so400m",
        bg_mode: str = "random_gray",
        sanity_check: bool = True,
    ):
        super().__init__()
        self.img_encoder = build_feature_encoder(encoder_name)  # built on CPU
        assert self.img_encoder.num_layers == 1, (
            f"CLIPSimilarityLoss needs a single-layer encoder (one embedding per image); "
            f"{encoder_name!r} emits {self.img_encoder.num_layers}."
        )
        self.encoder_name = encoder_name
        self.bg_mode = bg_mode
        # Advertised so `_print_resolved_spec` can show what resolution this judge wants, and
        # the adapter can assert `width_px >= target_size` rather than upsampling into it (§4).
        self.target_size = self.img_encoder.target_size

        # Frozen + eval-pinned here, explicitly. `FeatureEncoder` already does both for its own
        # weights; repeating it costs nothing and means this holds for any future encoder.
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        if sanity_check:
            self._sanity_check()

    def _sanity_check(self):
        """Assert the encoder discriminates: identical images score ~1, different ones lower.

        Two random-noise images are not semantically meaningful, which is the point -- a
        BROKEN encoder returns the same embedding for both and scores 1.0 on the second check
        too. See the ``sanity_check`` arg.
        """
        ...  # identical -> ~1.0 ; two different noise images -> strictly lower

    def _embed(self, composited_rgb: torch.Tensor) -> torch.Tensor:
        """L2-normalized embedding of every view.

        Args:
            composited_rgb:
                (b, q, h, w, 3), [0, 1], already composited over the background.

        Returns:
            (b, q, d), unit-norm embeddings, fp32.
        """
        b, q = composited_rgb.shape[:2]
        # (b, q, h, w, 3) -> (b*q, 3, h, w): the encoder's contract. It resizes to its own
        # `target_size` internally (bicubic + antialias), which is why the GT anchor is handed
        # over at NATIVE resolution -- see the plan §2.2 finding 7.
        #
        # NOTE this is channels-LAST on the way in, unlike `FDLoss.forward`'s (b, 3, h, w).
        # Deliberate: it is exactly what `ctx.render` / `ctx.gt_views` return, so an adapter
        # passes them through unreshaped, and the (b, q) -> (b*q) flatten belongs to whoever
        # owns the reduction over views.
        imgs = composited_rgb.flatten(0, 1).permute(0, 3, 1, 2)  # (b*q, 3, h, w)
        # A side carrying no gradient is encoded under no_grad -- ~300M-1B params' worth of
        # activations saved, and the reference IS gradient-free under `reference: "gt"`.
        gctx = contextlib.nullcontext() if composited_rgb.requires_grad else torch.no_grad()
        with gctx:
            embed = self.img_encoder(imgs)[0]  # (b*q, d); single-layer -> list of length 1
        # fp32 for the dot product: the encoder may run bf16 internally, but a cosine
        # similarity of 768/1152-d bf16 vectors loses precision exactly where the loss lives.
        # Same discipline as DMDLoss -- fp32 arithmetic, bf16 network.
        embed = embed.float()  # (b*q, d)
        # MANDATORY. CLIP similarity is cosine similarity; an unnormalized dot product is
        # dominated by feature magnitude, and it still trains -- badly, and with no symptom.
        embed = torch.nn.functional.normalize(embed, dim=-1)  # (b*q, d)
        return embed.reshape(b, q, -1)  # (b, q, d)

    def forward(
        self,
        premultiplied_rgb_ref: torch.Tensor,  # (b, qa, h, w, 3) premultiplied on black
        alpha_ref: torch.Tensor,              # (b, qa, h, w, 1)
        premultiplied_rgb: torch.Tensor,      # (b, qb, h, w, 3) grad-carrying
        alpha: torch.Tensor,                  # (b, qb, h, w, 1)
        reduction: str = "mean",              # mean -> (,) ; per_sample -> (b,)
        view_reduction: str = "mean",         # mean | worst_view | best_view
        margin: T.Optional[float] = None,     # None -> -similarity ; else relu(margin - sim)
        use_grad_checkpointing: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """Negative CLIP similarity of every scored view against the reference view(s).

        Returns:
            dict with:
                loss:
                    (,) or (b,). Every loss in this framework is a quantity to MINIMIZE;
                    returning a score instead inverts the objective and produces a plausible
                    curve with a diverging model.
                similarity:
                    (,) detached mean cosine similarity in [-1, 1]. THE number to read -- it
                    is interpretable on its own, unlike the negated loss.
                similarity_worst_view:
                    (,) detached mean over samples of the per-sample MINIMUM over scored
                    views. Reported even under ``view_reduction="mean"``, because "the average
                    view is fine and one view is broken" is the failure this loss exists to
                    catch and the mean hides it.
                avg_bg_value: (,) the MEAN background level drawn this call, for logging.
                bg_color: (b, 1, 1, 1, c) the actual per-sample draw. Non-scalar, so the
                    adapter's ``_keep_scalars`` drops it before it reaches ``self.log``.
        """
        # One background draw, shared by both sides. Composite with the over-operator on a
        # PREMULTIPLIED source: out = src + (1 - a) * bg. No division, so it is stable at the
        # object edge where alpha -> 0 -- the reason this takes premultiplied rgb + alpha.
        #
        # Composited OUTSIDE any grad-checkpoint boundary, and only the encoder forward on the
        # grad-carrying side is checkpointed. That removes the RNG-across-recompute hazard
        # (the background draw would be re-drawn during recompute) instead of managing it with
        # `preserve_rng_state`.
        ...
        # (b, qa, d) x (b, qb, d) -> (b, qa, qb). Every reference view is an equally valid
        # anchor, so that axis is averaged unconditionally; the SCORED axis is the one
        # `view_reduction` governs. The hinge is applied AFTER the view reduction: reducing
        # first means "penalize if the worst view is below margin", while hinging first and then
        # taking the smallest per-view penalty would select the least-penalized view and invert
        # the intent. That ordering matters for `relu` (a dead zone at 0 kills the gradient) and
        # not for `softplus`, which is why `PairedHPSv3Loss` reduces the other way around.
        sim = torch.einsum("bad,bqd->baq", embed_ref, embed)  # (b, qa, qb)
```


The two easiest things to get silently wrong are called out in the code: **the L2
normalization** and **the negation**.

---

## 3. Where the model is constructed: a `judges:` config block

A registered loss adapter is a plain function — it cannot own weights. So the judge is a
submodule of `LiToDiTMultiTrainer`, constructed from its declaration and reached through `ctx`.

**A fifth top-level block, peer to `generators` / `rollouts` / `buffers`:**

```yaml
judges:
  view_sim:
    target: lito.models.clip_similarity_loss.CLIPSimilarityLoss
    params:
      encoder_name: "siglip_so400m"   # what defines the MODEL; `view_reduction` is per-loss
      bg_mode: "random_gray"
```

and a loss names it:

```yaml
- name: "clip"
  loss_type: "clip_similarity"
  weight: 0.05
  judge: "view_sim"
  roles:
    generator: {module: "generator", rollout: "q_grad"}
  reference: "gt"                  # anchor on the input photo (§4)
  reference_view_indices: null     # -> the generator's own cond views
  view_indices: null               # -> the complement, the views being scored
  view_reduction: "mean"           # per-LOSS, so two losses share one judge instance
  margin: 0.86
  width_px: 224                    # the judge's target_size; SCORED render only
  height_px: 224
```

The full, current config (with every comment) is in the plan's §4; this fragment shows only the
shape of the reference.


### Why a named block rather than the alternatives

**Not inside a generator** (today's `FDLoss` pattern, `lito_dit_trainer.py:1124-1164`). That
builds the judge because `optim_config["loss_weight_fd_rgb"] > 1e-6` — a weight in the
*generator's* config deciding module construction, the push-not-pull pattern this framework
exists to remove. It also gives one copy **per generator**: a DMD recipe has three, so a 7B
HPSv3 would be instantiated three times.

**Not inferred from loss params.** Building one judge per distinct `(loss_type, params)` tuple
would dedup automatically, but the key would be a dict — fragile across ordering and float
formatting, and invisible in the log.

**Named, not value-keyed** — the opposite call from renders in §4, for a reason: a judge is an
**identity**, a 300M–7B parameter object that must be *the same instance* for two losses. A
render is a **value**. Identity wants names; values want value-keys.

### Construction, in `LiToDiTMultiTrainer.__init__`, after generators

```python
# ---- 3b. Construct judges ----
# Frozen scoring models (CLIP / PickScore / HPSv3) shared by every loss that names them.
# Built here, not inside a generator: a judge is per-RECIPE, and per-generator construction
# would instantiate a 7B preference model once per generator in a DMD recipe.
self.judges = nn.ModuleDict()
for name, jspec in self.spec.judges.items():
    # No type assert beyond what ModuleDict enforces. There is no judge base class; the
    # property that matters -- actually frozen -- is checked exactly by
    # `_assert_declared_frozen_is_frozen` via the path registered below. See §2.
    self.judges[name] = config_utils.instantiate_from_config(jspec.config)
    self._frozen_module_paths.append(f"judges.{name}")
```

Everything else falls out of mechanisms that already exist:

| concern | why it is already handled |
|---|---|
| device placement | `nn.ModuleDict` on the LightningModule → Lightning moves it |
| eval pinning | `_frozen_module_paths` + the `train()` override |
| frozen-ness **enforced** | `_assert_declared_frozen_is_frozen` — exact, names offenders |
| excluded from optimizers | `_select_params` filters on `p.requires_grad` |
| not flagged unclaimed | `_assert_param_assignment_complete` skips `requires_grad=False`; no `unassigned_ok` entry needed |
| resolved-spec log | one new line per judge in `_print_resolved_spec` |
| loading a checkpoint without judges | `load_state_dict(strict=False)`, whose docstring already covers "optional stateful loss modules (LPIPS, FD/MIND feature queues) legitimately may be absent" |

### One instance per judge — but the heavy submodule can be shared ACROSS judges

"One instance per recipe" above is about not building a judge *per generator*. Two DIFFERENT judges
that happen to hold the same frozen weights are a second axis, and
`LiToDiTMultiTrainer._SHAREABLE_JUDGE_MODULES` covers it: `judge class -> (attribute, expected type)`,
walked after every judge is constructed, aliasing duplicates onto one instance. It keys on
`(type(module), module.name)`, asserts the module is frozen, and — because sharing DISCARDS the
recipient's own weights — runs `_same_state_diff` to verify the two really are interchangeable rather
than trusting the key.

Three properties worth knowing before adding an entry:

* **Matched by `isinstance`, so a subclass inherits its parent's entry.** That is deliberate: an
  exact `type()` lookup would silently stop sharing the moment anyone subclassed a judge, and the
  symptom would be gigabytes of duplicated weights rather than an error. It is what lets
  `PairedHPSv3Loss` share `HPSv3Loss`'s backbone with no entry of its own.
* **Frozen AND stateless, or it does not belong there.** `FDLoss`'s running queues are per-
  distribution and must never be shared (that is what `exclusive_judge` catches at the config level);
  an HPSv3 backbone qualifies only because its one piece of mutable state, `_ids_cache`, lives on the
  JUDGE rather than on `.model`.
* **It is a post-hoc rebind, so both copies are BUILT first.** GPU memory is halved — the rebind runs
  in `__init__`, long before Lightning moves the module — but transient host RAM is not, and the
  second load is paid in full. At 16.6 GB per copy that is worth knowing before blaming the sharing
  for a slow startup.

**Checkpoint size** is the one genuinely new thing. HPSv3 is 7B; it must not be written.

```python
def on_save_checkpoint(self, checkpoint):
    ...
    # Frozen judges are rebuilt from `judges:` at construction, so writing them only wastes
    # bytes -- and HPSv3 is a 7B model, i.e. tens of GB per checkpoint. `load_state_dict` is
    # strict=False, so a checkpoint without them loads unchanged.
    for key in [k for k in checkpoint["state_dict"] if k.startswith("judges.")]:
        del checkpoint["state_dict"][key]
```

In `on_save_checkpoint` rather than by overriding `state_dict()`, so in-process introspection
still sees the real module tree.

---

## 4. Sharing the decode and the renders

### The decode is already shared, unconditionally

`ctx.decode` is memoized on `(rollout_name, init_coord_src)` and is **camera-agnostic by
design** — its docstring: "the per-latent decode happens ONCE here and the result feeds any
number of camera sets, so a multi-view render costs one decode."

So `img_recon` + `clip_similarity` + `pickscore` in one phase, all naming rollout `q_grad`,
already produce **one** rollout and **one** decode. `{phase}/num_rollouts` is logged today;
`num_decodes` is *tracked and never logged* — a one-line fix, worth it because the decode is a
tokenizer forward over 8192 latents.

### Renders stay value-keyed. This is the load-bearing decision

`ctx.render` is memoized on `(rollout_name, init_coord_src, view_indices, w_px, h_px)`. **Do not
add a `renders:` config block.** The reason is a real distinction, not a preference:

> A **rollout is stochastic**: two identical specs draw different noise and produce *different
> samples*. Sharing must be deliberate about *which* sample — so rollouts are named, and
> `_StepContext.rollout`'s docstring says exactly that ("THE KEY IS THE NAME, NOT THE
> SETTINGS").
>
> A **render on delivered views is a deterministic function** of `(gs_dicts, cameras, size)` —
> the tokenizer is frozen and eval-pinned, and splatting is deterministic. Two identical
> requests are the *same value*. Value-keyed memoization is therefore not an optimization, it
> is semantically exact, and it means sharing can never be **missed** by forgetting to reuse a
> name.

Name-keying renders would make sharing *visible* but *optional*. Value-keying makes it
*automatic* and *unmissable*. For a deterministic derived quantity, automatic wins.

### Share the images; do not re-render per judge — *but only when the views coincide*

1. **Every judge already resizes internally** (`FeatureEncoder._preprocess` → `target_size`,
   bicubic + antialias), so a per-judge render resolution buys **nothing** in correctness.
2. **A splat and its backward dominate a resize** by orders of magnitude, and the splat backward
   is the memory-dominant term of a rollout+render phase.
3. **Rendering high and downsampling beats rendering at the judge's native size**
   (antialiasing); rendering low and upsampling is worse.

The practical consequence, which belongs in every config comment: two losses share a render
**iff** they agree on `(view_indices, width_px, height_px, init_coord_src)`.

> **REVERSED for `clip_similarity` as configured.** An earlier draft of this section concluded:
> render at `img_recon`'s `518` and let the judge downsample, because asking for the judge's
> `target_size` "costs a whole second splat". That reasoning assumed the two losses render the
> **same views**. They do not — `img_recon` supervises view `[0]` and `clip_similarity` scores the
> *complement* — so the second splat is **irreducible either way**, and once it is, the only
> remaining term is its cost, which is ~quadratic in resolution. So render the judge's views at
> the judge's own `target_size` (224 for SigLIP): 5.4x cheaper than 518 for the same input to the
> encoder. Assert `width_px >= judge.target_size` so a config can never *upsample* into it.
>
> The GT anchor is the opposite case and goes the other way: it pays **no splat at all**, and
> `_resize_views` uses bilinear with **no antialias**, so resizing it early only aliases it for
> free. Hand it over at native resolution and let the judge's bicubic+antialias `_preprocess` do
> the downsample. See the plan §2.2 finding 7 and §1.1 (aliasing moved these very numbers by
> 0.008–0.012).

Either way `target_size` should be printed per judge at startup, because which direction applies
depends on whether the views coincide:

```
  judge view_sim: CLIPSimilarityLoss(siglip_so400m) target_size=224
  judge pickscore: PickScoreLoss target_size=224
    -> same views + same size -> one render serves both
```


### What if different losses want different cameras?

Two axes, which an earlier draft conflated.

**Axis A — different subsets of the views the dataloader delivered. Works today, no change.**
`view_indices` is part of the render memo key, so `img_recon` on `[0]` and `clip_similarity` on
`[1, 2, 3]` each get their own render, and any two losses that *do* agree share automatically.
That is one splat per distinct view set: irreducible, correct, and reported by
`{phase}/num_renders`. `sample["rgbd"]` holds **every** delivered view (not only the ones the
encoder conditioned on), so any delivered camera is addressable — including for a replayed
sample, whose own bundle travels with it.

One wrinkle worth knowing: if two losses request the same render but only one needs gradient,
they share the grad-carrying one and the no-grad consumer simply does not backprop. Correct,
very slightly wasteful, and not worth a second memo entry to avoid.

**Axis B — cameras that are not in the batch at all** (a random orbit, a canonical 3/4 view, a
turntable for a video reward). Not expressible today, and the design follows from one
observation: **a synthesized camera set is normally stochastic** — a random azimuth per
iteration. That is the same property that forces rollouts to be named:

| quantity | determinism | keying |
|---|---|---|
| rollout | stochastic | **named** |
| render on delivered views | deterministic | **value** |
| render on synthesized cameras | **stochastic** | **named** |

So axis B is a `cameras:` block, drawn once per iteration in `_draw_iteration_randoms` — which
already exists for `num_steps` and buffer reads, and is **rank-synced**, which is mandatory
rather than nice: a per-rank camera draw makes ranks build different graphs and the gradient
all-reduce deadlocks (that method's docstring names this hazard). Losses naming the same camera
set then share one render, exactly like a rollout:

```yaml
cameras:
  hard_novel:
    source: "orbit_around_cond"
    azimuth_deg_min: 30
    azimuth_deg_max: 120
    num_views: 3
```

`ctx.render` then takes **either** `view_indices` (delivered) **or** `cameras` (named,
synthesized), never both. Purely additive, and **not needed for `clip_similarity` now** —
delivered novel views suffice, and our dataloader ships 4 views.

### `ctx.gt_views` — the one missing primitive

With `reference: "gt"` the anchor is the **input photograph**, not a render. Today the only way
to reach it is `ctx.render(rollout, view_indices=[0], ...)["gt_rgb"]` — which **splats the
gaussians at that camera purely to discard them**, and pollutes the render memo with a key
nothing else wants. A wasted splat *and* a wasted backward, every step.

So extract the GT half of `render` — view slicing, resize, intrinsic rescale, premultiply, group
expansion — into its own memoized provider, and have `render` call it:

```python
def gt_views(
    self,
    rollout_name: str,
    view_indices: T.Optional[T.Sequence[int]] = None,
    width_px: T.Optional[int] = None,
    height_px: T.Optional[int] = None,
) -> T.Dict[str, torch.Tensor]:
    """The GROUND TRUTH views a sample would be compared against, WITHOUT rendering.

    Split out of ``render`` because a judge whose anchor is the input photograph needs the GT
    and nothing else -- reaching it through ``render`` would splat the gaussians at that
    camera purely to throw them away.

    One definition of "the GT at these views at this resolution", so ``render`` and a
    reference-only consumer cannot disagree about the resize or the intrinsic rescale that
    preserves the field of view instead of cropping.

    Cameras and images come from the SAMPLE's own bundle, so this is meaningful for a replayed
    latent too -- and choosing that bundle is WHY this resolves the rollout, even though ground
    truth needs no model output: a live sample compares against the current batch, a replayed one
    against a past batch holding a different object. See ``render``.

    Returns STRAIGHT rgb, not premultiplied: premultiplying is one-way (recovering straight means
    dividing by alpha, unstable exactly at the object edge), so the lossless form is returned and
    a consumer writes ``rgb * alpha``. ``render`` does exactly that, and adds its own dtype cast
    because only a render knows what dtype it came out in.

    Returns:
        dict with:
            straight_rgb: (b*g, q', h, w, 3) [0, 1] NOT premultiplied, batch dtype.
            alpha:     (b*g, q', h, w, 1) [0, 1].
            H_c2w:     (b*g, q', 4, 4).
            intrinsic: (b*g, q', 3, 3), rescaled if the size was overridden.
            view_indices: the resolved indices.
    """
```

Pure refactor: `render` returns the same dict, `img_recon` is untouched, the CLIP anchor becomes
free, and `render` reads as what it is — `decode` + `gt_views` + splat.

### `reference: "gt"` vs `"render"`

CLIP image-image needs two sides. Side B is always the rendered views being scored. Side A is
the anchor, and the choice is a genuinely different objective:

| `reference` | anchor is | asks | cost |
|---|---|---|---|
| `"gt"` (default) | the **real input photograph** | *does this novel view depict the object in the photo?* | **free** — `ctx.gt_views`, no splat |
| `"render"` | **our own render at the input camera** | *is the generated 3D self-consistent across views?* | one splat, **free** if `img_recon` already renders those views at that size |

`"render"` does **not** check fidelity to the photo at all: a model that invents a different
object but renders it consistently from every angle scores perfectly. It is still defensible
when `img_recon` already pins view `[0]` to the photo in pixel space, so CLIP need not
double-count that signal. Their branch ships both (`ClipReward` ≈ self-consistency,
`ClipInputReward` ≈ grounded). Default `"gt"`: it is what you actually care about, it is free,
and it does not degrade when `img_recon` is weak or absent.

### What it costs, end to end

A phase with `img_recon` (view 0 @ 518) + `clip_similarity` (views 1–3 @ 224, GT anchor at view
0 at native resolution) + `dmd_kl`, all on rollout `q_grad`:

| work | count | why |
|---|---|---|
| rollout (15–30 ODE steps) | **1** | memoized by name; `dmd_kl` and the render path share the tensor *and its graph* |
| decode (tokenizer + voxel) | **1** | camera-agnostic memo |
| splat | **2** | view `[0]` @ 518 and views `[1,2,3]` @ 224 are different camera sets — irreducible |
| GT slice (`gt_views`) | **2** | memoized, negligible; the anchor is not even resized |
| judge forward | 1 grad (3 views) + 1 no-grad (1 anchor view) | anchor is GT → `no_grad` |

Only the two splats are unavoidable, and for a real reason. Nothing is recomputed.


---

## 5. Extending to `PickScoreLoss` / `HPSv3Loss`

The three families and their honest signatures, as shipped:

```python
# image <-> image
CLIPSimilarityLoss.forward(premultiplied_rgb_ref, alpha_ref, premultiplied_rgb, alpha,
                           pairing, reduction, ...)

# image <-> text
PickScoreLoss.forward(premultiplied_rgb, alpha, prompts, reduction, ...)
HPSv3Loss.forward(premultiplied_rgb, alpha, prompts, reduction, ...)

# PAIRED image <-> image, through a text-conditioned judge: the union of the two above
PairedHPSv3Loss.forward(premultiplied_rgb_ref, alpha_ref, prompts_ref,
                        premultiplied_rgb, alpha, prompts, reduction, margin, beta)
PairedPickScoreLoss.forward(premultiplied_rgb_ref, alpha_ref, prompts_ref,
                            premultiplied_rgb, alpha, prompts, reduction, target_preference)
```

**Do not unify these.** A single signature covering all three carries the union of everything, which
is how `RLReward.compute(trainer, gs_dicts, rgbd_dict_cond, batch)` happened. The adapter is the
layer that knows which inputs its judge wants; that is its whole job, and it is ~15 lines.

`PickScoreLoss` and `HPSv3Loss` do share a signature — deliberately, minus HPSv3's two vendored-resize
knobs — and that is what makes them a near one-line config swap for the A/B. What they do NOT share is
code: separate modules, separate `_build_model` seams, separate sanity checks. Where the *adapters*
would have duplicated something subtle, that was extracted instead — `_judge_render_size`,
`_render_for_judge` and `_resolve_prompts` in `loss_types.py`, so the replay-correct caption pairing
and the no-upsample contract cannot drift between the two losses.

### The third family: a paired comparison through a text-conditioned judge

`PairedHPSv3Loss` scores the ground-truth render and our render of the same object **at the same
camera** with one HPSv3 backbone, and returns `softplus(miu_ref.detach() - miu_render)` — the
Bradley-Terry negative log-likelihood that a human prefers our render. It is a **subclass** of
`HPSv3Loss` overriding only `forward`, which is the one place inheritance beats a sibling here: the
7B load, `_score`, the tokenization memo, the checkpointing arming and the sanity check are all the
parent's, and `_SHAREABLE_JUDGE_MODULES` matches subclasses by `isinstance`, so an absolute and a
paired judge in one recipe hold **one** 16.6 GB backbone.

Three things about it generalize to any future paired judge:

* **A pairwise judge should be used pairwise.** HPSv3's head was fitted on preference PAIRS, so a
  difference of two `miu`s is the quantity it is calibrated for and a single `miu` is not. The
  practical payoff is that `HPSv3Loss.margin` — a hand-set level on an unbounded logit scale, which
  its own docstring admits cannot be set in advance — becomes `margin = 0`, "as good as the
  reference", measured per sample and per pose.
* **Both sides must share one prompt.** Bradley-Terry compares two images *under one prompt* and its
  calibration *across* prompts is unconstrained, so a differing caption puts an arbitrary per-prompt
  offset into the difference — no crash, no visible curve change. `prompts_ref` is a separate
  argument so a future unrelated-image reference *can* carry its own caption, and the judge asserts
  the two are equal until something needs otherwise.
* **The reduction order flips, and so must the vocabulary.** This judge reduces a per-view LOSS
  where the other two reduce a per-view SCORE, so `worst_view` is `amax` here and `amin` there. That
  is the whole reason `view_reduction` is named by meaning (below) rather than `min` / `max`.

The one thing it cannot do is score a **synthesized** pose: `ctx.render_cameras` carries no ground
truth, so there is no reference. `cameras` is therefore absent from its `param_keys` — absence as
enforcement, the same mechanism `fd` uses — and the absolute `hpsv3` remains the loss for that case.

### `PairedPickScoreLoss`, and the one place the two paired judges genuinely differ

`paired_pickscore` is the same family — it is PickScore's own Pick-a-Pic training loss, and a softmax
over exactly **two** logits *is* the logistic function of their difference, so `sigmoid(d)` is not an
approximation of the paper's softmax but literally equal to it. Everything above about a pairwise judge
being used pairwise carries over. Two things do not:

* **The gradient can be two-sided, and that is the reason to prefer it.** Writing the target as a
  preference PROBABILITY `t` rather than a margin gives `dL/dd = sigmoid(d) - t`. At the default
  `t = 0.5` ("be indistinguishable from the ground-truth render") the loss *rises* once our render
  pulls ahead, so it pulls an overshoot back. `PairedHPSv3Loss`'s `softplus(margin - d)` has gradient
  bounded in `(-1, 0)`: it only ever pushes `d` up and merely saturates, so it cannot penalize beating
  the reference at all. Over-optimizing a preference model is the canonical ReFL failure, and this is
  a structural guard rather than a hyperparameter tuned to avoid it. `t → 1` recovers the softplus
  exactly, which is the A/B worth running.
* **The loss floors at exactly 0**, because the constant `H(t)` is subtracted — a true KL, not a
  cross-entropy. `PairedHPSv3Loss` floors at `log 2 ≈ 0.6931` and its own docstring flags that as an
  irreducible offset polluting `{phase}/phase_loss`. Same gradient, readable level.

One thing to get right that has no analogue on the HPSv3 side: **the learned `logit_scale` is part of
the objective's shape here**, not a cosmetic rescaling, because it sets where the sigmoid saturates.
The measured cosine band is only `0.163–0.181` wide, so two renders differ by `~0.01–0.02` raw — times
`98.86` that is a `d` of 1–2 logits, a real preference range. Un-scaled, `sigmoid(d) ≈ 0.5025` and the
KL degenerates to a nearly linear objective with no saturation and no pull-back. So
`PairedPickScoreLoss.forward` applies the scale unconditionally and **ignores** `use_logit_scale`,
which remains an absolute-loss knob.

Its adapter also supports `prompt_source: "sample"`, which `paired_hps`'s does not: both sides are
scored under the SAME caption, so the arbitrary per-prompt offset that makes an absolute preference
score uncomparable across objects cancels exactly in the difference. `PairedHPSv3Loss`'s docstring
anticipates this; that adapter simply never wired it up.

### `clip_similarity_same_view` — a fourth family, and the one that needs NO new class

Scoring a render against the ground truth **at the same camera** with an image↔image judge is the
CLIP-I metric: a *semantic reconstruction* term, `img_recon`'s perceptual counterpart rather than
`clip_similarity`'s. Unlike the two paired losses above it is not a comparison of two scores — it is
one similarity between two images — so `paired_*` would be the wrong name, and it is
`clip_similarity_same_view`.

It is the one case where extending an existing judge beat writing a new one. The whole difference is
which entries of the `(b, qa, qb)` similarity matrix are used:

```python
"cross_view"   sim.mean(dim=1)             # (b, qb)  every anchor vs every scored view
"same_view"    (embed_ref * embed).sum(-1) # (b, q)   view i vs view i; requires qa == qb
```

so `pairing` is a **`forward` argument on `CLIPSimilarityLoss`**, and a recipe running both A/B arms
points them at one `judges:` entry — one 400M–1B encoder, and no `_SHAREABLE_JUDGE_MODULES` entry,
because it is literally one class. Compositing, embedding, `view_reduction`, the hinge and every
metric are shared verbatim.

What is **not** shared is the adapter, and that is the point of splitting the loss type. Adding a
`pairing:` key to `clip_similarity` would conditionally invert four of its other keys:

| key | `clip_similarity` | same-pose |
|---|---|---|
| `view_indices: null` | the complement of the conditioning views — views with **no** GT | unusable; one set only |
| `reference_view_indices: null` | the conditioning views — **disjoint** from the scored set | must equal `view_indices` |
| `reference: "render"` | a valid, detached anchor | degenerate: render vs itself = 1.0, no gradient |
| `width_px: null` | the judge's `target_size` | the **batch's** resolution |

Four keys whose meaning flips on a fifth is exactly what the `hpsv3` → `paired_hps` split declined to
build. So `@register("clip_similarity_same_view")` is ~40 lines over `_render_paired_for_judge`, the
same helper the two paired losses use — which is what gives it one splat for both sides, the
native-resolution default, replay-correct GT pairing and `group_size > 1`, none of it re-derived.

Two consequences worth knowing before adding it to a recipe:

* **It can share `img_recon`'s render, and by default does.** Both default to the batch's resolution
  and both name delivered views, so `ctx.render`'s memo key collides on purpose. `clip_similarity`
  can never do this — it owns the complement of the views `img_recon` owns, at a different size.
* **It overlaps `img_recon`, honestly.** At views with GT, LPIPS is the sharper perceptual signal;
  a cosine whose whole usable range is ~0.14 wide adds *tolerance* (plausible texture deviation is
  accepted, semantic drift is not), which makes it an ablation partner for the LPIPS term rather than
  an addition to it. It adds nothing on the unseen-view axis — that is `clip_similarity`'s job.
  Read `similarity_cross_view` (the off-diagonal, reported as a diagnostic) beside `similarity`: the
  gap is how much of the score comes from getting the *pose* right rather than merely depicting the
  same object, and since this encoder's similarity-vs-angle curve is nearly flat (§1) that gap can be
  small. Near zero means `clip_similarity` already covers what this is measuring.

With no base class, each new judge is genuinely standalone. What `pickscore` actually cost, as built:

| step | size |
|---|---|
| `models/pickscore_loss.py` — the judge module (freezes itself, own `_build_model` seam and `_sanity_check`) | ~600 lines, mostly comments |
| a `LOSS_META` entry | ~60 lines with its comments |
| a `@register("pickscore")` adapter | ~40 lines, over three shared helpers |
| a `cache_dirs.KINDS` entry + a `_SHAREABLE_JUDGE_MODULES` entry | 2 lines |
| the `judges:` YAML entry | ~10 lines with its comments |

**No `build_preference_model(name)` registry was needed**, contrary to an earlier draft of this
section. That registry was proposed to hold the weight-download / `cache_dir` logic,
and `models/weight_sources.py::resolve_weight_source` plus `script_utils/cache_dirs.py` now hold
exactly that, reachable by any judge with two calls. A registry mapping a NAME to a builder buys
nothing further here: unlike a feature encoder, a preference judge is one class per checkpoint family,
so the class name in `judges.<name>.target` already is the registry.

Two conventions carry over by documentation, not inheritance:

* **`view_reduction`** collapses the per-view axis, as a `forward` argument (not a constructor one,
  so one judge instance serves several reductions). The vocabulary is **`"mean"` | `"worst_view"` |
  `"best_view"`**, named by MEANING rather than by arithmetic, and that naming is load-bearing:

  | judge | reduces | `"mean"` | `"worst_view"` | `"best_view"` |
  |---|---|---|---|---|
  | `CLIPSimilarityLoss` | `sim` — a score | `.mean(-1)` | `.amin(-1)` | `.amax(-1)` |
  | `HPSv3Loss` | `miu` — a score | `.mean(-1)` | `.amin(-1)` | `.amax(-1)` |
  | `PickScoreLoss` | `cos` — a score | `.mean(-1)` | `.amin(-1)` | `.amax(-1)` |
  | `PairedHPSv3Loss` | per-view **loss** | `.mean(-1)` | `.amax(-1)` | `.amin(-1)` |
  | `PairedPickScoreLoss` | per-view **loss** | `.mean(-1)` | `.amax(-1)` | `.amin(-1)` |

  `min` / `max` would therefore mean **opposite** things in two losses sitting in one phase under
  the same config key, which is why they were renamed. `worst_view` covers `ClipHardViewReward` for
  CLIP and is equally meaningful for a preference model ("the worst view a human would see");
  measurement says prefer `"mean"` for CLIP-style similarity — `worst_view` over random views mostly
  selects view noise (plan §1.5c). `best_view` exists so the vocabulary is identical everywhere
  rather than nearly so, and is discouraged: it scores the view that already needs the least work.
  `resolve_training_spec` validates the three names, so a stale `"min"` fails at startup.

  The legacy `"min"` alias is keyed by **loss type**, not by judge class, and two different reasons
  put a loss type outside it. `paired_hps` / `paired_pickscore` are excluded because `"min"` there
  would select the *opposite* view — the trap the rename closes. `clip_similarity_same_view` is
  excluded because it reduces a score but *postdates* the rename, so there is no pre-rename config
  to keep working. `resolve_training_spec` raises a different message for each; a shared one would
  tell the second reader something false about their loss.
* **`reduction="per_sample"`** is the forward-compatibility hook. Every mode we might port later
  — best-of-k `explore`, `noised_sample_explore`, GRPO advantages — needs a `(b,)` score.
  Because every judge returns one on request, those become adapter-level work with **no change
  to any judge**. This is the single most important thing to get right today, and it costs one
  `if`. It is deliberately NOT reachable from YAML: `_compute_phase_loss` logs every key a loss
  returns, so a `(b,)` loss would break `self.log` — the adapters hard-code `"mean"` until
  something needs otherwise.


---

## 6. Change list

Additive; nothing existing changes behavior.

**`src/lito/models/`**
1. `feature_encoders.py`: **NOTHING REQUIRED.** `build_feature_encoder("siglip_so400m")` already
   returns the contrastive embedding (its `attn_pool` MAP-head output; `fc_norm` and `head` are
   both `Identity`, verified `attn_pool(forward_features(x)) == model(x)`), `target_size=224`,
   `feat_dim=1152`. *Only if you build the CLIP arm of the A/B:*
   `_TimmCLIPProjEncoder(FeatureEncoder)` + `@register_feature_encoder("clip_vitl14_proj")` —
   `timm.create_model(..., num_classes=768, dynamic_img_size=True)` and `forward()` instead of
   `forward_features` + pool, giving CLIP's projected joint-space embedding (`feat_dim=768`).
   Leave `clip_vitl14` untouched: `FDLoss` wants the trunk. See §7.
2. `clip_similarity_loss.py` — `CLIPSimilarityLoss`.
3. *(later)* `preference_loss.py` + `build_preference_model`.

**`src/lito/trainers/multi/spec.py`**
4. `JudgeSpec`: `name: str`, `config: Mapping` (`{target, params}`). Its docstring carries the
   judge conventions (§2) — the one place they live.
5. `_parse_judges` + `judges` on `TrainingSpec` — copy `_parse_buffers`. Also a `judges` kwarg on
   `resolve_training_spec`, threaded into `_validate_references` and
   `_validate_all_declared_are_used`.
6. `LossSpec.judge: Optional[str]`; add `"judge"` to `_LOSS_RESERVED_KEYS` (structural, like
   `roles` — not a `param_key`).
7. `LossMeta.needs_judge: bool = False`; in `_parse_losses`, require `judge` iff
   `meta.needs_judge` and reject it otherwise.
8. Validate `judge` names against `spec.judges` in `_validate_references`; report unused judges
   alongside unused rollouts / buffers.
9. `LOSS_META["clip_similarity"]` — **the authoritative entry is in the plan's §2.1.** It differs
   from an earlier draft of this list in one way that matters: `view_reduction`, `margin` and
   `use_grad_checkpointing` MUST appear in `param_keys`, because `_parse_losses` rejects any loss
   key outside `_LOSS_RESERVED_KEYS | {"roles"} | param_keys`. `reduction` is deliberately absent
   — the adapter hard-codes `"mean"`, since `_compute_phase_loss` logs every returned key and a
   `(b,)` loss would break `self.log`.

**`src/lito/trainers/multi/context.py`**
10. `gt_views(...)` extracted from `render`, memoized on `(rollout, idx, w, h)`; `render` calls it.
    It returns the GT in the BATCH's dtype; `render` keeps its own `.to(est_rgb.dtype)` cast,
    because a standalone `gt_views` has no render dtype to match.
11. `ctx.judge(name)` → `self.trainer.judges[name]`.


**`src/lito/trainers/multi/loss_types.py`**
12. `@register("clip_similarity")` adapter — pulls `ctx.render` / `ctx.gt_views`, calls the
    judge, then `_add_grad_x1_norm`, which gives the per-loss `‖dL/dx1‖` that makes this loss's
    weight tunable against `dmd_kl`'s, for free.

**`src/lito/trainers/lito_dit_multi_trainer.py`**
13. Build `self.judges` after generators; register `judges.<name>` in `_frozen_module_paths`.
14. `_print_resolved_spec`: one line per judge, including `target_size`.
15. `on_save_checkpoint`: strip `judges.*`.
16. Log `{phase}/num_decodes` (tracked already, never logged).

**`tests/lito/`**
17. `CLIPSimilarityLoss` with a stub encoder: identical inputs → similarity 1;
    `view_reduction="worst_view"` picks the worst view; `per_sample` returns `(b,)` whose mean equals
    the `"mean"` reduction; the loss is *negative* similarity (sign).
18. Spec tests: `judge:` on a loss whose meta has `needs_judge=False` is rejected; an unknown
    judge name fails at startup; an unfrozen judge trips
    `_assert_declared_frozen_is_frozen`.

**Deferred, when captions land (§7)**
19. `cameras:` block for synthesized viewpoints (axis B, §4) — only when a judge needs a camera
    the dataloader does not deliver.

---

## 7. Decisions and open points

**Superseded — the default encoder is `siglip_so400m`, not CLIP.** Measured on two objaverse sets
plus an ImageNet control (plan §1.8): the two tie on effect size (Cohen's *d* 3.05 vs 3.13), so
the tiebreak is that SigLIP needs **no new builder** and has a lower different-object floor on
every dataset. `encoder_name` stays a config knob so the CLIP arm can be A/B'd. The paragraph
below is retained because it is still exactly right *about CLIP*, and is what a CLIP arm must do.

**Resolved — if using CLIP, use its PROJECTED embedding, not the trunk.** Checked against timm
1.0.27 rather than assumed:


```
vit_large_patch14_clip_224.openai, num_classes=0   -> forward_features (1, 257, 1024), head=Identity
                                   num_classes=768 -> head Linear(1024 -> 768), forward() (1, 768)
pretrained_cfg num_classes: 768
```

CLIP's contrastive objective operates on the image embedding **after** a linear projection into
the shared multimodal space (768-d for ViT-L/14), L2-normalized. The published image-image
metric (CLIP-I, as used by DreamBooth / Textual Inversion) is cosine similarity of those
projected `encode_image` outputs. Our existing `feature_encoders.clip_vitl14` returns the
**1024-d pre-projection CLS**, because it was built as an FD judge and the FD / CLIP-FID line of
work deliberately uses trunk features — `_TimmViTEncoder` calls `forward_features` + pool, so it
is structurally pre-projection.

So the trunk is the wrong space here: it was never trained under a cosine objective (so
similarity in it is uncalibrated), its numbers are not comparable to any published CLIP-I, and
it is not the space the text tower shares. `pretrained_cfg num_classes: 768` means timm ships
the projection, so this is a ~40-line encoder subclass reusing all the existing loading
machinery. One caveat to comment: timm's head is `Linear(..., bias=True)` while OpenAI's
`visual.proj` has no bias, so the bias loads as zero — harmless, but worth saying so it is not
later mistaken for a bug. Confirm the checkpoint really carries `head.weight` with one
`pretrained=True` call before relying on it.

**Resolved — no judge base class.** See §2.

**Resolved — captions have landed.** `clip_similarity` is image-image and needs none of it, so it
landed first and the text judges were purely additive. The trap this section warned about was
designed for: **text travels with a sample into the replay buffer**, alongside `cond` and
`rgbd`. Otherwise a replayed latent is scored against the *current* batch's caption — the same
bug class `compute_dmd_fake_flow_matching_loss` already warns about ("a replayed latent has to
be paired with the conditioning it was generated from... the wrong conditional, not a stale one,
and invisible in the loss curve").

What shipped, in the three places `spec.py` said it had to reach:

1. The dataset attaches `batch["text"]` to every sample, whatever its mode, so no mode needs a
   `*_with_text` twin. (The released `lito.datasets.obj_wdset` loader delivers no captions; every
   released recipe uses `prompt_source: "fixed"`.)
2. `_StepContext.rollout` and `_serve_from_buffer` carry `text` on the sample record — `(b,)`,
   **unexpanded**, exactly as `cond` and `rgbd` are. `_hpsv3_from_context` expands it in
   `repeat_interleave` order to match how `rollout` expands `cond_tokens`; tiling instead has the
   same length and the same multiset, so nothing downstream would object — every prompt would
   simply describe a different object than the image it scores.
3. `_RolloutBuffer._meta` stores it per row, beside `cond_view_indices`: `_store` is tensor-only,
   and a caption is per-row non-tensor metadata.

The guard, because the failure mode here would otherwise be silence rather than a crash: a
`prompt_source: "sample"` loss whose rollout carries no `text` raises a `RuntimeError` at its first
step (`_resolve_prompts` in `loss_types.py`), naming the loss and the rollout. With the released
loader, which delivers no captions, that is every `"sample"` loss: captions are a dataset-side
addition (a per-sample `text` field).

**Still open — the `weight` scale.** `similarity ∈ [-1, 1]`, so this loss is O(1), whereas
`img_recon` is a mean-reduced pixel loss and `dmd_kl`'s surrogate carries a `1/numel`. The three
are not on comparable scales, so the CLIP weight has to be set against
`{phase}/{loss}/grad_x1_norm` rather than by intuition. Enable `probe.loss_every_n_runs` on the
first run; `_add_grad_x1_norm` in the adapter is what makes that possible.

**Noted, no action — `target_size`.** `_build_clip_vitl14` uses 252 (= 18·14) rather than the FD
paper's 256, to avoid timm's `dynamic_img_pad`. And `_build_siglip_so400m` runs the
**256**-trained `vit_so400m_patch16_siglip_256.v2_webli` at `target_size=224`, which works only
because the loader passes `dynamic_img_size=True` (pos-embed interpolation). Both irrelevant for a
similarity loss (no published reference statistics to match), and load-bearing for trusting the
measurement: it called `build_feature_encoder("siglip_so400m")` verbatim, so its numbers are
for exactly the encoder that ships, interpolation included. Recorded only so neither number is
mistaken for a bug.

All of this has since been implemented (`CLIPSimilarityLoss`, `HPSv3Loss` / `PairedHPSv3Loss`,
`PickScoreLoss`). The first slice was `CLIPSimilarityLoss` + `ctx.gt_views`, testable without
touching the DMD path — the encoder slice disappeared with the move to SigLIP.

