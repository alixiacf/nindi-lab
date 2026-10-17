#!/usr/bin/env bash
source ~/miniconda/etc/profile.d/conda.sh
mkdir -p /tmp/opencode
conda activate artai_gpu
cd "$(dirname "$0")"
for pid in $(pgrep -f nindis_server.py); do
  [ "$(ps -o comm= -p $pid 2>/dev/null)" = "python" ] && kill "$pid" 2>/dev/null
done
sleep 1
setsid nohup python -u nindis_server.py > /tmp/opencode/nindis_server.log 2>&1 < /dev/null &
echo "servidor lanzado (pid $!) · esperando a que el puerto respondo..."
for i in $(seq 1 30); do
  sleep 1
  if curl -s -o /dev/null --max-time 2 http://localhost:8765/v5; then
    echo "✅ SERVIDOR LISTO (arranque en ${i}s) → abre http://localhost:8765  (lab v5 · también /v5)"
    echo "--- mensajes de nindis_server ---"
    tail -n 6 /tmp/opencode/nindis_server.log
    echo "--- resultados en: $(cd "$(dirname "$0")" && pwd)/results ---"
    echo "para ver los mensajes en vivo:  tail -f /tmp/opencode/nindis_server.log"
    exit 0
  fi
done
echo "❌ el servidor no respondio en 30s — mira el log: /tmp/opencode/nindis_server.log"
