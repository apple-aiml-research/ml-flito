#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

pixi run ruff check --force-exclude --select I --fix .
pixi run ruff format --force-exclude .
