#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The FLiTo demo's start-up model menu, and the released models' short names.

Started in a terminal without --checkpoint_url, the demo (`fastapi_flito_demo.py`) shows the released generators as
a table (quality, speed on this kind of machine, a short description, download size) and starts with what the user
picks: Enter starts the highlighted model, Space adds others to compare side by side. --checkpoint_url also takes the
short names (`flito_1step`, ...), which skip the menu.

Try the menu alone, without loading any model (at the repo root):

    python demos/flito/model_menu.py
"""

import os
import platform
import re
import select
import sys
import typing as T

#: Where the released checkpoints are: the Hugging Face repo, pinned to its release tag.
HF_PREFIX = "https://huggingface.co/apple/FLiTo/resolve/v1.0/"

#: The released generators, in the order of the README's "Pretrained models" table (tests/demos/test_model_menu.py
#: checks that the two agree). `name` is the short name --checkpoint_url takes: the file name without ".ckpt".
#: `speed` is the README's runtime from an input image to 3D Gaussians (generating the latent tokens and decoding
#: them) on each reference machine. `size_gb` is the download.
RELEASED_MODELS: T.List[T.Dict[str, T.Any]] = [
    {
        "name": "flito_teacher_fm",
        "label": "LiTo flow-matching teacher",
        "quality": "highest",
        "speed": {"b200": "5.1 s", "h100": "6.5 s", "m5max": "188 s"},
        "description": "25 Heun steps, CFG 3.0",
        "size_gb": 3.6,
        "url": HF_PREFIX + "flito_teacher_fm.ckpt",
    },
    {
        "name": "flito_1step",
        "label": "FLiTo 1-step",
        "quality": "prototyping",
        "speed": {"b200": "0.2 s", "h100": "0.2 s", "m5max": "3.2 s"},
        "description": '1 step, "ours" in the paper',
        "size_gb": 4.1,
        "url": HF_PREFIX + "flito_1step.ckpt",
    },
    {
        "name": "flito_4step_dmdinit",
        "label": "FLiTo 4-step, DMD init",
        "quality": "prototyping",
        "speed": {"b200": "0.3 s", "h100": "0.4 s", "m5max": "8.5 s"},
        "description": '4 steps, "ours (DMD init)"',
        "size_gb": 3.6,
        "url": HF_PREFIX + "flito_4step_dmdinit.ckpt",
    },
    {
        "name": "flito_4step_mfinit",
        "label": "FLiTo 4-step, MF init",
        "quality": "prototyping",
        "speed": {"b200": "0.4 s", "h100": "0.5 s", "m5max": "9 s"},
        "description": '4 steps, "ours (MF init)"',
        "size_gb": 4.1,
        "url": HF_PREFIX + "flito_4step_mfinit.ckpt",
    },
]

#: The model the demo starts with when nobody picks one: without the menu, and where the menu's cursor starts.
DEFAULT_MODEL = "flito_1step"

#: The tokenizer checkpoint every start also needs (the demo's meshes take their cells from it), downloaded once.
TOKENIZER_URL = HF_PREFIX + "lito_new_ft_voxel.ckpt"
TOKENIZER_SIZE_GB = 1.1

#: The speed column's title for each reference machine `machine_profile` picks.
SPEED_TITLES = {"b200": "Speed (B200)", "h100": "Speed (H100)", "m5max": "Speed (M5 Max)"}

#: The menu's key help, as (text, style) pieces: dim, except "Enter start", in bold in the terminal's own text colour
#: (white on a dark terminal, black on a light one, where a fixed white would vanish).
KEY_HELP = (
    ("↑/↓ move · Space add for side by side · ", "dim"),
    ("Enter start", "bold"),
    (" · Esc quit", "dim"),
)


def model_by_name(name: str) -> T.Dict[str, T.Any]:
    """The `RELEASED_MODELS` entry with this short name.

    Raises:
        KeyError: no released model has it.
    """
    for model in RELEASED_MODELS:
        if model["name"] == name:
            return model
    raise KeyError(name)


def resolve_checkpoint(value: str) -> str:
    """The checkpoint a --checkpoint_url value names: an http(s) URL or an existing local file as given, and a
    released model's short name (`RELEASED_MODELS`) as its Hugging Face URL.

    Raises:
        ValueError: it is none of these.
    """
    if value.startswith(("http://", "https://")) or os.path.isfile(value):
        return value
    try:
        return model_by_name(value)["url"]
    except KeyError:
        names = ", ".join(m["name"] for m in RELEASED_MODELS)
        raise ValueError(
            f"--checkpoint_url {value!r} is not an http(s) URL, an existing file, or a released model ({names})"
        ) from None


def interactive() -> bool:
    """Whether the menu can run here: stdin and stdout are both terminals (not a pipe, a file or a job's log), and the
    terminal can deliver single keys (POSIX `termios`)."""
    try:
        import termios  # noqa: F401

        return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "") != "dumb"
    except (ImportError, AttributeError, ValueError):  # no termios, or closed or replaced streams
        return False


def system_memory_gb() -> T.Optional[float]:
    """This machine's memory, in GiB, or None if unknown."""
    try:
        import psutil

        return psutil.virtual_memory().total / 2**30
    except ImportError:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (AttributeError, OSError, ValueError):
            return None


def probe_machine() -> T.Dict[str, T.Any]:
    """What this machine has, for `machine_profile`: its OS, whether it has Apple's GPU (MPS), its CUDA GPUs (name and
    memory in GiB) and its memory in GiB."""
    import torch

    cuda_gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            cuda_gpus.append({"name": props.name, "memory_gb": props.total_memory / 2**30})
    return {
        "system": platform.system(),
        "mps": bool(torch.backends.mps.is_available()),
        "cuda_gpus": cuda_gpus,
        "memory_gb": system_memory_gb(),
    }


def machine_profile(facts: T.Dict[str, T.Any]) -> T.Dict[str, T.Any]:
    """How the menu treats this machine, from `probe_machine`'s facts (kept apart, so tests can describe any machine).

    Returns:
        speed: the reference machine whose timings the menu shows: "b200" on a B200-class GPU, "h100" on any other
            NVIDIA GPU (the nearest reference), "m5max" on a Mac; "h100" without a GPU too, with a note;
        recommended: how many models to run at once: one per CUDA GPU (the demo gives each model its own); one on a
            Mac, whose GPU and memory every model shares, and one without a GPU;
        note: what the menu's title line says about the machine;
        crowded: the warning when more models than recommended are picked, with "{n}" for how many.
    """
    gpus = facts["cuda_gpus"]
    memory = facts.get("memory_gb")
    if gpus:
        n_gpus = len(gpus)
        name = gpus[0]["name"]
        speed = "b200" if re.search(r"\bG?B[123]00\b", name) else "h100"
        more = "" if all(g["name"] == name for g in gpus) else ", ..."
        gpu_text = f"{name} ({gpus[0]['memory_gb']:.0f} GB){more}"
        if n_gpus == 1:
            note = f"this machine: one GPU, {gpu_text}; one model recommended"
            crowded = "{n} models on one GPU: slower, and may run out of memory"
        else:
            note = f"this machine: {n_gpus} GPUs, {gpu_text}; up to {n_gpus} models side by side, one per GPU"
            crowded = "{n} models on " + f"{n_gpus} GPUs: some share a GPU, which is slower and may run out of memory"
        return {"speed": speed, "recommended": n_gpus, "note": note, "crowded": crowded}
    if facts.get("mps") or facts.get("system") == "Darwin":
        memory_text = f" and {memory:.0f} GB of memory" if memory else ""
        return {
            "speed": "m5max",
            "recommended": 1,
            "note": f"this Mac: one GPU{memory_text}, shared by every model; one model recommended",
            "crowded": "{n} models share this Mac's GPU and memory: slower, and may run out of memory",
        }
    return {
        "speed": "h100",
        "recommended": 1,
        "note": "no GPU found: much slower than the speeds shown; one model recommended",
        "crowded": "{n} models without a GPU: much slower, and may run out of memory",
    }


def downloaded(urls: T.Sequence[str], download_dir_root: str) -> T.Dict[str, bool]:
    """URL -> whether that checkpoint is already downloaded, completely, where the demo keeps its downloads."""
    from lito.eval_scripts.st_model_utils import checkpoint_cache_path
    from plibs import download_utils

    out = {}
    for url in urls:
        path = checkpoint_cache_path(checkpoint_url=url, download_dir_root=download_dir_root)
        out[url] = download_utils.is_fetched(path, publish=os.path.basename(path))
    return out


# ---------------------------------------------------------------------------------------------------------------
# The menu: a pure state machine (`initial_state`, `step`, `picked`), its picture (`render`), and the terminal loop
# (`read_key`, `pick_models`).
# ---------------------------------------------------------------------------------------------------------------


def initial_state(models: T.Sequence[T.Dict[str, T.Any]] = RELEASED_MODELS) -> T.Dict[str, T.Any]:
    """The menu before any key: the cursor on the default model, nothing added.

    Returns:
        cursor: the highlighted row; added: the rows Space added (row indices, sorted); done: the user pressed Enter,
        Esc or q; cancelled: Esc or q.
    """
    cursor = next((i for i, m in enumerate(models) if m["name"] == DEFAULT_MODEL), 0)
    return {"cursor": cursor, "added": [], "done": False, "cancelled": False}


def step(state: T.Dict[str, T.Any], key: str, n_rows: int) -> T.Dict[str, T.Any]:
    """The menu after one key ("up", "down", a row number "1"..., "space", "enter", "cancel"; anything else is
    ignored), as a new state."""
    new = dict(state, added=list(state["added"]))
    if key == "up":
        new["cursor"] = (state["cursor"] - 1) % n_rows
    elif key == "down":
        new["cursor"] = (state["cursor"] + 1) % n_rows
    elif key.isdigit() and 1 <= int(key) <= n_rows:
        new["cursor"] = int(key) - 1
    elif key == "space":
        new["added"] = sorted(set(state["added"]) ^ {state["cursor"]})
    elif key == "enter":
        new["done"] = True
    elif key == "cancel":
        new["done"] = True
        new["cancelled"] = True
    return new


def picked(state: T.Dict[str, T.Any]) -> T.List[int]:
    """The rows Enter starts, in table order: the highlighted row and every row Space added."""
    return sorted(set(state["added"]) | {state["cursor"]})


def next_time_hint(models: T.Sequence[T.Dict[str, T.Any]]) -> str:
    """The flag that starts these models without the menu."""
    return "--checkpoint_url " + " ".join(m["name"] for m in models)


#: Spaces between the table's columns, and the narrowest Description worth showing: on a narrower terminal the menu
#: leaves that column out rather than cutting every column short.
COLUMN_GAP = 2
MIN_DESCRIPTION_WIDTH = 20


def render(
    state: T.Dict[str, T.Any],
    profile: T.Dict[str, T.Any],
    cached: T.Dict[str, bool],
    tokenizer_cached: bool = True,
    models: T.Sequence[T.Dict[str, T.Any]] = RELEASED_MODELS,
    width: int = 120,
):
    """The menu as a rich renderable: the title and the machine's note, the table, what Enter starts and how to skip
    the menu next time, a warning when that is more models than `profile` recommends, and the keys.

    Args:
        state: the menu's state (`initial_state`, `step`).
        profile: `machine_profile`'s answer.
        cached: URL -> already downloaded (`downloaded`).
        tokenizer_cached: whether the tokenizer checkpoint every start needs is downloaded already.
        models: the rows.
        width: the terminal's width: every column but Description keeps its full width, and Description is left out
            when fewer than `MIN_DESCRIPTION_WIDTH` columns remain for it.
    """
    from rich.console import Group
    from rich.table import Table
    from rich.text import Text

    speed_title = SPEED_TITLES[profile["speed"]]
    rows = []
    for i, model in enumerate(models):
        here = i == state["cursor"]
        label = Text(model["label"], style="bold cyan" if here else "")
        if model["name"] == DEFAULT_MODEL:
            label.append(" (default)", style="dim")
        rows.append(
            {
                "mark": Text.assemble(
                    ("❯" if here else " ", "bold cyan"),
                    f" {i + 1} ",
                    ("+" if i in state["added"] else " ", "bold green"),
                ),
                "label": label,
                "quality": Text(model["quality"]),
                "speed": Text(model["speed"][profile["speed"]]),
                "description": Text(model["description"], style="dim"),
                "download": (
                    Text("✓ downloaded", style="green")
                    if cached.get(model["url"])
                    else Text(f"{model['size_gb']:.1f} GB")
                ),
            }
        )
    titles = {"mark": "", "label": "Model", "quality": "Quality", "speed": speed_title, "download": "Download"}
    fixed = {k: max([len(t)] + [r[k].cell_len for r in rows]) for k, t in titles.items()}
    room = width - sum(fixed.values()) - COLUMN_GAP * len(fixed)  # what is left for Description
    columns = ["mark", "label", "quality", "speed"] + (["description"] if room >= MIN_DESCRIPTION_WIDTH else [])
    columns.append("download")

    table = Table(box=None, pad_edge=False, padding=(0, COLUMN_GAP, 0, 0), header_style="bold")
    for key in columns:
        if key == "description":
            table.add_column("Description", no_wrap=True, overflow="ellipsis", max_width=room)
        else:
            table.add_column(titles[key], no_wrap=True, min_width=fixed[key])
    for row in rows:
        table.add_row(*(row[key] for key in columns))

    chosen = [models[i] for i in picked(state)]
    lines = [
        Text("Pick a model for the FLiTo demo", style="bold"),
        Text(profile["note"], style="dim"),
        Text(),
        table,
        Text(),
        Text.assemble(("Starts: ", "bold"), " + ".join(m["label"] for m in chosen)),
        Text("Next time, skip this menu with " + next_time_hint(chosen), style="dim"),
    ]
    if len(chosen) > profile["recommended"]:
        lines.append(Text(profile["crowded"].format(n=len(chosen)), style="yellow"))
    if not tokenizer_cached:
        lines.append(Text(f"The first start also downloads the tokenizer ({TOKENIZER_SIZE_GB} GB).", style="dim"))
    lines.append(Text.assemble(*KEY_HELP))
    return Group(*lines)


#: Escape sequences of the arrow keys (normal and application cursor mode).
ARROW_KEYS = {b"\x1b[A": "up", b"\x1b[B": "down", b"\x1bOA": "up", b"\x1bOB": "down"}
#: Single bytes the menu reads as keys (besides the digits).
PLAIN_KEYS = {
    b"\r": "enter",
    b"\n": "enter",
    b" ": "space",
    b"k": "up",
    b"j": "down",
    b"q": "cancel",
    b"\x03": "cancel",  # Ctrl-C, should the terminal pass it through
}


def read_key(fd: int) -> str:
    """One key from the terminal `fd` (in cbreak mode), named as `step` takes it; "" for keys the menu ignores."""
    data = os.read(fd, 1)
    if not data:  # end of input: nobody is there to answer
        return "cancel"
    if data == b"\x1b":  # Esc alone, or the start of an arrow key's sequence
        if not select.select([fd], [], [], 0.05)[0]:
            return "cancel"
        data += os.read(fd, 8)
        return ARROW_KEYS.get(data[:3], "")
    if data.isdigit():
        return data.decode()
    return PLAIN_KEYS.get(data, "")


def pick_models(
    profile: T.Dict[str, T.Any],
    cached: T.Dict[str, bool],
    tokenizer_cached: bool = True,
    models: T.Sequence[T.Dict[str, T.Any]] = RELEASED_MODELS,
) -> T.Optional[T.List[T.Dict[str, T.Any]]]:
    """Show the menu on this terminal and return the picked models, in table order, or None if the user quits.

    The menu is drawn in place (not full screen) and erased afterwards; the terminal's settings are restored even
    after Ctrl-C. Needs `interactive()`.
    """
    import termios
    import tty

    from rich.console import Console
    from rich.live import Live

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    console = Console()
    state = initial_state(models)

    def picture():
        return render(state, profile, cached, tokenizer_cached, models, width=console.width)  # re-read: resizes

    try:
        tty.setcbreak(fd)  # keys arrive one by one, unechoed; Ctrl-C still interrupts
        with Live(picture(), console=console, auto_refresh=False, transient=True) as live:
            try:
                while not state["done"]:
                    state = step(state, read_key(fd), len(models))
                    live.update(picture(), refresh=True)
            except KeyboardInterrupt:
                state = step(state, "cancel", len(models))
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    if state["cancelled"]:
        return None
    return [models[i] for i in picked(state)]


def describe_pick(models: T.Sequence[T.Dict[str, T.Any]]) -> str:
    """The line the demo prints after the menu, e.g. "Model: FLiTo 1-step (next time: --checkpoint_url flito_1step)"."""
    if len(models) == 1:
        what = f"Model: {models[0]['label']}"
    else:
        what = "Models: " + "; ".join(f"{chr(ord('a') + i)} = {m['label']}" for i, m in enumerate(models))
    return f"{what} (next time: {next_time_hint(models)})"


if __name__ == "__main__":
    if not interactive():
        sys.exit("The menu needs a terminal.")
    root = os.path.abspath(os.path.join("artifacts", "checkpoints"))
    cached = downloaded([m["url"] for m in RELEASED_MODELS] + [TOKENIZER_URL], download_dir_root=root)
    picks = pick_models(machine_profile(probe_machine()), cached, tokenizer_cached=cached[TOKENIZER_URL])
    if picks is None:
        print("No model picked.")
    else:
        print(describe_pick(picks))
        for model in picks:
            print(model["url"])
