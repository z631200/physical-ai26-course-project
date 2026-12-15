#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source ./activate-sim.sh
exec python -u ../watch-cups.py "$@"
