#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Support package for ``lito.trainers.lito_dit_multi_trainer.LiToDiTMultiTrainer``.
#
# Import order is one-directional and worth preserving:
#
#     spec.py  <-  context.py  <-  loss_types.py  <-  lito_dit_multi_trainer.py
#
#   spec.py      declarative dataclasses + ``resolve_training_spec``. Torch-free so
#                config validation is unit-testable without a GPU, and so
#                loss metadata (``LOSS_META``) can live next to the validator.
#   context.py   the pull mechanism: ``_BatchCache`` (per step) and ``_StepContext``
#                (per phase) memoize expensive intermediates.
#   loss_types.py  loss implementations, registered by name against ``LOSS_META``.
#
# See documentation/multi-trainer-design.md.
