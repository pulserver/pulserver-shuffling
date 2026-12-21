#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p mid_control
ln -sfn ../fullmid mid_control/full
cd mid_control
bash ../pair_cube.sh
