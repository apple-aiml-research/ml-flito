#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Export one generator out of a LiToDiTMultiTrainer checkpoint as a standalone
# LiToDiTTrainer checkpoint.
#
# A THIN CLI over ``lito.trainers.multi.export``. The logic moved into the package because
# ``lito.eval_scripts.st_model_utils`` now uses it to load multi-trainer checkpoints in memory (no
# temp file, no re-download, no judges), and the repo's dependency direction is
# ``scripts/ -> src/lito/`` only. See that module's header for WHY the plain ``load_model`` path is
# not good enough -- in particular that it would build every judge, including HPSv3's 7B Qwen2-VL.
#
# Exporting to a FILE (what this script does) is still worth it for deployment or for anything run
# repeatedly: it makes the checkpoint a plain LiToDiTTrainer one, so no consumer needs to know it came
# from a composed trainer.
#
# Usage:
#   python scripts/export_generator_ckpt.py \
#       --input  /path/to/multi_trainer.ckpt \
#       --output /path/to/generator.ckpt \
#       [--generator generator]          # default: the recorded main generator
#       [--list]                         # print the generators and samplers, write nothing

import argparse

import torch

from lito.trainers.multi import export


def main():
    """Parse arguments, export, and report what was written."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="LiToDiTMultiTrainer checkpoint")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="where to write the generator checkpoint; not required with --list",
    )
    parser.add_argument(
        "--generator",
        type=str,
        default=None,
        help="generator to export; defaults to the checkpoint's main generator",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help=(
            "print the generators and the recorded valid_samplers recipes, then exit. The sampler "
            "recipe is what an eval has to reproduce to be comparable to the training FID, and "
            "what the demo's --multi_sampler selects."
        ),
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)

    if args.list:
        if not export.is_multi_trainer_checkpoint(checkpoint):
            print(f"{args.input} is not a LiToDiTMultiTrainer checkpoint (no `multi_generator_configs`).")
            return
        print(f"generators: {export.generator_names(checkpoint)}")
        print(f"main_generator: {checkpoint.get('multi_main_generator', None)!r}")
        print("valid_samplers:")
        print(export.describe_samplers(checkpoint))
        return

    if args.output is None:
        parser.error("--output is required unless --list is given")

    exported = export.export_generator_checkpoint(checkpoint=checkpoint, generator_name=args.generator)
    torch.save(exported, args.output)

    name = exported["exported_from"]["generator"]
    print(
        f"exported generator {name!r} "
        f"({len(exported['state_dict'])} tensors, iter {exported['global_step']}) "
        f"-> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
