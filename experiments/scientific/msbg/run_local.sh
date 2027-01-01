#!/usr/bin/env bash
set -euo pipefail
# Convenience local reproduction. The GitHub Actions workflow is the canonical
# four-runner execution and records cgroup limits and uploaded artifacts.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
WORK="${ROOT}/.msbg-work"
mkdir -p "${WORK}"
if [[ ! -d "${WORK}/MSBG/.git" ]]; then
  git clone --depth 1 https://github.com/tum-pbs/MSBG.git "${WORK}/MSBG"
fi
sudo apt-get update
sudo apt-get install -y build-essential g++ make libtbb-dev libpng-dev libjpeg-dev zlib1g-dev libx11-dev libxext-dev xvfb time
cd "${WORK}/MSBG"
mkdir -p build
cd build
bash ../mk
xvfb-run -a /usr/bin/time -v ./msbg_demo -c1 -r256 -b16 -u4 -i640,480 -v2
