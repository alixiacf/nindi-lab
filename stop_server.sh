#!/usr/bin/env bash
for pid in $(pgrep -f nindis_server.py); do
  if [ "$(ps -o comm= -p "$pid" 2>/dev/null)" = "python" ]; then
    kill "$pid" 2>/dev/null && echo "muerto pid $pid"
  fi
done
sleep 1
if ss -tln | grep -q 8765; then
  echo "aun hay listener en 8765"
  exit 1
fi
echo "servidor parado, puerto libre"
