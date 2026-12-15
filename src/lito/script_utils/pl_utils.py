#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements the utils to use pytorch-lightning.
import copy
from datetime import datetime
import os
import shlex
import subprocess
import traceback
import typing as T

from rich import get_console

get_console().width = 220  # number of terminal columns (for model summary)

from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, RichModelSummary
from lightning.pytorch.callbacks.progress.tqdm_progress import TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.plugins.environments import LightningEnvironment
from tqdm import tqdm

import torch.optim

from lito.datasets import base
from lito.script_utils.config_utils import instantiate_from_config

# IMPORTANT: pytorch-lightning's default strategy when using multi-node
# ddp is to use pytorch's distributed_sampler with
# num_replica = num_nodes * num_gpu_per_node.


def launch_tensorboard(log_dir: T.Optional[str] = None, port: T.Optional[str] = None):
    """
    Launch a tensorboard process in the background.

    Args:
        log_dir:
            str, Where the tensorboard logs are read from. Defaults to `artifacts`.
        port:
            str, Port to serve on. Defaults to $TENSORBOARD_PORT, else 7788.
    """
    if port is None:
        port = os.environ.get("TENSORBOARD_PORT", "7788")
    if log_dir is None:
        log_dir = "artifacts"

    command = f"tensorboard --logdir {log_dir} --port {port} --bind_all --samples_per_plugin=images=100 "
    print("launching tensorboard via: ", command)
    try:
        subprocess.Popen(
            shlex.split(command),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
        )
    except FileNotFoundError:
        print("tensorboard is not installed; skipping (logs are still written)")


def get_wandb_api_key() -> T.Optional[str]:
    """
    Make a wandb API key available to WandbLogger, if one is configured.

    Checked in order: $WANDB_API_KEY, then a `secrets.txt` in the working directory holding only the
    key. With neither, wandb falls back to its own login (`wandb login`).

    Returns:
        str or None, The key, or None when wandb's own login is used.
    """
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"]
    if os.path.exists("secrets.txt"):
        with open("secrets.txt") as f:
            wandb_api_key = f.read().strip()
        os.environ["WANDB_API_KEY"] = wandb_api_key
        return wandb_api_key
    return None


def get_environment_info(config: T.Dict[str, T.Any]) -> T.Dict[str, T.Any]:
    """
    Gather information about the cluster environment and the output directories.

    Multi-node runs launch ONE process per node (README, "Training"), which Lightning then forks into
    one process per GPU. Each node's process reads where it stands from the environment, the variables
    Lightning's own `LightningEnvironment` uses: `NODE_RANK` (or torchrun's `GROUP_RANK`),
    `MASTER_ADDR` and `MASTER_PORT`. A single node needs none of them.

    Args:
        config:
            dict, The training config (reads `num_nodes`, `devices`, `artifact_dir`, `checkpoint_dir`,
            `recovery_dir`).

    Returns:
        dict with:
            is_interactive:
                bool, Always True here: wandb logging is controlled by `wandb_project` alone.
            node_rank:
                int, Node rank of the current process (multiple gpus on one node share it).
            master_ip:
                str, Address of the rank-0 node.
            master_port:
                int, Port of the rank-0 node.
            num_nodes:
                int, Total number of nodes.
            devices:
                Lightning `devices` (default "auto": every visible GPU).
            local_artifact_dir:
                str, Where logs (tensorboard) are written.
            checkpoint_dir:
                str, Where checkpoints and the input config are written.
            recovery_dir:
                str, Where a `last.ckpt` is looked for to resume an interrupted job.

    Raises:
        RuntimeError: `num_nodes` > 1 but the node rank or the rank-0 address is not set. Without
            them every node would rendezvous with itself on 127.0.0.1 and wait forever.
        ValueError: The node rank is outside [0, num_nodes).
    """
    num_nodes = int(config["num_nodes"])
    node_rank = int(os.environ.get("NODE_RANK", os.environ.get("GROUP_RANK", 0)))
    master_ip = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = int(os.environ.get("MASTER_PORT", 29001))
    if num_nodes > 1:
        missing = []
        if "NODE_RANK" not in os.environ and "GROUP_RANK" not in os.environ:
            missing.append("NODE_RANK")
        if "MASTER_ADDR" not in os.environ:
            missing.append("MASTER_ADDR")
        if missing:
            raise RuntimeError(
                f"num_nodes={num_nodes} needs {' and '.join(missing)} set on every node: NODE_RANK = this "
                f"node's index (0 .. {num_nodes - 1}), MASTER_ADDR = the address of node 0, and optionally "
                f"MASTER_PORT (default 29001). See README, 'Training'."
            )
    if not 0 <= node_rank < num_nodes:
        raise ValueError(f"node rank {node_rank} is outside [0, num_nodes={num_nodes})")
    devices = config.get("devices", "auto")

    local_artifact_dir = config["artifact_dir"] if config["artifact_dir"] is not None else "artifacts"
    checkpoint_dir = config["checkpoint_dir"] if config["checkpoint_dir"] is not None else local_artifact_dir
    recovery_dir = config.get("recovery_dir", None)
    if recovery_dir is None:
        recovery_dir = checkpoint_dir

    return dict(
        is_interactive=True,
        node_rank=int(node_rank),
        master_ip=str(master_ip),
        master_port=int(master_port),
        num_nodes=int(num_nodes),
        devices=devices,
        local_artifact_dir=local_artifact_dir,
        checkpoint_dir=checkpoint_dir,
        recovery_dir=recovery_dir,
    )


class CustomClusterEnvironment(LightningEnvironment):
    """
    Lightning cluster environment with an explicit node rank and rank-0 address.

    See https://lightning.ai/docs/pytorch/stable/clouds/cluster_expert.html. If "LOCAL_RANK" is not in
    the environment, Lightning launches the per-GPU processes itself.
    """

    def __init__(
        self,
        node_rank: int,
        main_address: str,
        main_port: int,
    ):
        super().__init__()
        self._node_rank = int(node_rank)
        self._main_address = str(main_address)
        self._main_port = int(main_port)

    @property
    def main_address(self) -> str:
        """The main address through which all processes connect and communicate."""
        return self._main_address

    @property
    def main_port(self) -> int:
        """An open and configured port in the main node for processes communication."""
        return self._main_port

    def node_rank(self) -> int:
        """The rank (index) of the node on which the current process runs."""
        return self._node_rank


def setup_loggers(
    config: T.Dict[str, T.Any], env_info: T.Dict[str, T.Any], is_interactive: bool
) -> T.List[T.Union[TensorBoardLogger, WandbLogger]]:
    """Set up tensorboard and wandb and return a list of loggers."""

    # create tensorboard logger and run tensorboard on all nodes
    # tensorboard log are saved to local artifact dir (for speed)
    tensorboard_dir = env_info["local_artifact_dir"]
    os.makedirs(tensorboard_dir, exist_ok=True)
    tb_logger = TensorBoardLogger(
        save_dir=tensorboard_dir,
        name=config.get("name", "lightning_logs"),
    )
    if config.get("launch_tensorboard", False):
        launch_tensorboard(tensorboard_dir)
    loggers = [tb_logger]

    # wandb, on node 0, whenever a project is configured
    _ = is_interactive  # kept for callers; wandb is gated on `wandb_project` alone
    if env_info["node_rank"] == 0 and config["wandb_project"] is not None:
        get_wandb_api_key()

        try:
            wandb_name = config["wandb_name"]
            wandb_logger = WandbLogger(
                name=wandb_name,
                project=config["wandb_project"],
                entity=config["wandb_entity"],
            )
            print(f"wandb name: {config['wandb_name']}")
        except:
            # try again with different name
            print(f"Failed to use wandb name: {config['wandb_name']}")
            now = datetime.now().strftime("%m-%d_%H:%M:%S")
            if config["wandb_name"] is None:
                config["wandb_name"] = str(now)
            else:
                config["wandb_name"] = f"{config['wandb_name']}_{str(now)}"

            wandb_name = config["wandb_name"]
            wandb_logger = WandbLogger(
                name=config["wandb_name"],
                project=config["wandb_project"],
                entity=config["wandb_entity"],
            )
            print(f"Successfully used wandb name: {config['wandb_name']}")

        # save config to wandn
        wandb_logger.log_hyperparams(config)
        loggers.append(wandb_logger)

    return loggers


def setup_plugins(config: T.Dict[str, T.Any], env_info: T.Dict[str, T.Any]) -> T.List[T.Any]:
    cluster_env = CustomClusterEnvironment(
        node_rank=env_info["node_rank"],
        main_address=env_info["master_ip"],
        main_port=env_info["master_port"],
    )
    return [cluster_env]


class ValAwareModelCheckpoint(ModelCheckpoint):
    """`ModelCheckpoint` that saves AFTER validation whenever validation runs.

    WHY. Lightning's step trigger (`every_n_train_steps`) fires in `on_train_batch_end`,
    which `training_epoch_loop.advance()` calls BEFORE `on_advance_end()` runs the
    validation for that same `global_step`. So the file is written with the metric from
    the PREVIOUS validation: `model-best-iter{N}-loss{X}` pairs step-N weights with X
    measured at step `N - val_check_interval`. The corrected save that `on_validation_end`
    would then do is dropped, because `_should_skip_saving_checkpoint` sees
    `_last_global_step_saved == trainer.global_step`. Net effect: every filename, and the
    `save_top_k` ranking built from it, is one validation cycle stale.

    Triggering on `on_validation_end` instead pairs each file with its own validation, and
    lands on Lightning's `RESTARTED_ON_LAST` resume path, which skips re-running a
    validation that already completed before the checkpoint was saved.

    `every_n_epochs=1` is NOT an epoch cadence here -- `(current_epoch + 1) % 1 == 0` is
    always true, so it just clears the `>= 1` guard and the save happens once per
    validation. That is what makes this safe for a length-less `IterableDataset` whose
    epochs may never end.

    That path only exists if validation runs, so the trigger is picked in `setup`, once
    `trainer.enable_validation` is known (data sources are attached before the setup hook).
    With validation off there is no metric to wait for, and the step trigger is kept.

    Args:
        every_n_train_steps:
            Step period, used as-is when validation is disabled.
    """

    def __init__(self, *args, every_n_train_steps: int, **kwargs):
        super().__init__(*args, every_n_train_steps=every_n_train_steps, **kwargs)
        self._step_period = every_n_train_steps  # fallback period, in optimizer steps

    def setup(self, trainer, pl_module, stage: str) -> None:
        super().setup(trainer, pl_module, stage)
        if stage != "fit":
            return

        # `_every_n_*` are not part of `state_dict`, so this re-runs cleanly on resume.
        # Exactly one trigger is left >= 1, preserving the mutual-exclusivity invariant
        # that `__validate_init_configuration` only checks at construction.
        if trainer.enable_validation:
            self._every_n_train_steps = 0  # disable the pre-validation trigger
            self._every_n_epochs = 1  # -> save on every `on_validation_end`
            mode = "on_validation_end (metric matches the step in the filename)"
        else:
            self._every_n_train_steps = self._step_period
            self._every_n_epochs = 0
            mode = f"on_train_batch_end every {self._step_period} steps (no validation to wait for)"

        if trainer.is_global_zero:
            print(f"{type(self).__name__}: saving {mode}")

    def on_validation_end(self, trainer, pl_module) -> None:
        """Save `last.ckpt` every validation, not only when top-k also saved.

        WHY. `ModelCheckpoint.on_validation_end` gates the `last.ckpt` write behind
        `_last_global_step_saved == trainer.global_step`, i.e. behind a top-k save having
        just landed at this step -- whereas `on_train_batch_end` writes it unconditionally.
        So once `save_top_k` fills up and the monitored metric stops improving, `last.ckpt`
        freezes at the last improvement and silently stops tracking training.

        `_should_skip_saving_checkpoint` is False only when `super()` did NOT already save
        at this step, so this adds a write exactly in the case Lightning skips. Both of its
        inputs (`global_step`, the trainer state) are rank-invariant, so every rank makes
        the same call and the DDP collectives inside `_save_checkpoint` stay in lockstep.
        """
        super().on_validation_end(trainer, pl_module)
        if not self._should_skip_saving_checkpoint(trainer) and not self._should_save_on_train_epoch_end(trainer):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))


def setup_callbacks(config: T.Dict[str, T.Any], env_info: T.Dict[str, T.Any]):
    """
    Prepare callback function to perform tasks during the course of training.
    E.g., checkpoint, progress bar, etc.
    """
    callbacks = []

    # model summary
    model_summary = RichModelSummary(max_depth=3)
    callbacks.append(model_summary)

    # checkpoint
    save_freq = config["plm_config"]["params"]["optim_config"]["val_check_interval"]
    if config["fast_dev_run"] > 0:
        save_freq = min(save_freq, config["fast_dev_run"])
    print(
        f"node rank {env_info['node_rank']} will "
        f"save model to {env_info['checkpoint_dir']} every {save_freq} training iters."
    )

    if config.get("model_saving_monitor_loss", None) is not None:
        monitor_loss = config["model_saving_monitor_loss"]
    else:
        monitor_loss = None  # "loss/total_loss"

    os.makedirs(env_info["checkpoint_dir"], exist_ok=True)
    save_top_k = config.get("save_top_k", 50)
    checkpoint_callback = ValAwareModelCheckpoint(
        monitor=monitor_loss,
        save_last=True,
        save_top_k=save_top_k,
        dirpath=env_info["checkpoint_dir"],
        filename=f"model-best-iter{{step:08d}}-loss{{{monitor_loss}:.8f}}",
        auto_insert_metric_name=False,
        mode="min",
        every_n_train_steps=max(1, save_freq),
    )
    callbacks.append(checkpoint_callback)

    # learning rate
    lr_callback = LearningRateMonitor(logging_interval="step")
    callbacks.append(lr_callback)

    # progress bar
    progress_bar = TQDMProgressBar(refresh_rate=1)
    callbacks.append(progress_bar)

    return callbacks


def get_datamodule(config) -> base.BaseDataModule:
    data_config = config["data_config"]
    # create data module specific to the dataset
    data_module = instantiate_from_config(data_config)
    return data_module


def scale_lr_by_batch_size(
    lr_256: float,
    batch_size: int,
    world_size: int,
) -> float:
    """
    Adjust learning rate based on the linear scaling rule from Goyal et al.

    Args:
        lr_256:
            defines the lr when global_batch_size = 256
        batch_size:
            the local batch size on each gpu
        world_size:
            the total number of processes (e.g., num_gpus * num_nodes)
    """
    scaled_lr = lr_256 * batch_size * world_size / 256.0
    return scaled_lr


def plot_lr_schedule(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    num_iters: int,
):
    """
    Plot the lr schedule in console and return the learning rates.
    """
    optimizer = copy.deepcopy(optimizer)
    scheduler = copy.deepcopy(scheduler)
    scheduler.optimizer = optimizer

    lrs = []
    iters = []

    for i in tqdm(range(num_iters)):
        try:
            optimizer.step()  # important
            scheduler.step()

            # Store current learning rate
            # current_lr = scheduler.get_last_lr()[0]
            current_lr = optimizer.param_groups[0]["lr"]
            lrs.append(current_lr)
            iters.append(i + 1)
        except:
            traceback.print_exc()
            break

    print(f"finished computing lr, plotting", flush=True)
    import plotext as plt

    # don't want to draw too many points
    num_jumps = max(1, len(iters) // 1000)
    sub_iters = iters[::num_jumps]
    sub_lrs = lrs[::num_jumps]

    plt.plot(sub_iters, sub_lrs)
    plt.xscale("log")
    plt.title("Learning Rate Schedule")
    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")
    plt.show()

    return iters, lrs
