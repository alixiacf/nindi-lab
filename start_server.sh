#!/usr/bin/env bash
source ~/miniconda/etc/profile.d/conda.sh
mkdir -p /tmp/opencode
conda activate artai_gpu
cd "$(dirname "$0")"
setsid nohup python -u nindis_server.py > /tmp/opencode/nindis_server.log 2>&1 < /dev/null &
echo "servidor lanzado (pid $!) · http://localhost:8765 · log: /tmp/opencode/nindis_server.log"
