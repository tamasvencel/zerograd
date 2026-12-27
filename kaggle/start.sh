#!/bin/bash
# Runs a packed job (kaggle/job.py pack) on a rented machine: Ubuntu 24.04, as root,
# with an NVIDIA driver of version 580 or newer. Everything ends up in ./output.
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ ! -e /kaggle ] || { echo "/kaggle already exists: move the output of the job before away first"; exit 1; }
rm -rf /tmp/zerograd  # only this job's own temporary files

# The programs were built with CUDA 13.0, and need its libraries.
curl -fsSLo /tmp/keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i /tmp/keyring.deb
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-0 libcublas-13-0 libgomp1 python3-venv
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"

# A Python of its own, with what llama.cpp's converter imports.
python3 -m venv /tmp/zerograd-python
/tmp/zerograd-python/bin/pip install -q numpy safetensors huggingface_hub
/tmp/zerograd-python/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu

# The job looks for its files where Kaggle has them.
mkdir -p /kaggle "$PWD/output"
ln -s "$PWD/output" /kaggle/working
cp -r input /kaggle/input
/tmp/zerograd-python/bin/python -u run.py 2>&1 | tee log.txt
