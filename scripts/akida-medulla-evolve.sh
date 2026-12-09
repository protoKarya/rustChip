#!/usr/bin/env bash
# Akida MEDULLA evolve — direct beat, no new cron.
# Watch → route plate → fleet absorb paths.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ECO="${ECOPRIMALS:-/home/eastgate/Development/ecoPrimals}"
PLAY="${AKIDA_PLAY:-/tmp/akida-play}"
mkdir -p "$PLAY"

cd "$ROOT"
echo "[medulla] play_medulla on silicon…"
cargo run -p akida-driver --example play_medulla --release

# Mirror into FootPrint + HUD absorb surfaces when present
for dest in \
  "$ECO/data/fleet/akida-medulla.json" \
  "$PLAY/akida-medulla.json"
do
  if [[ -f "$PLAY/akida-medulla.json" && "$dest" != "$PLAY/akida-medulla.json" ]]; then
    cp -f "$PLAY/akida-medulla.json" "$dest" 2>/dev/null || true
  fi
done

HUD="$ECO/infra/hud/site/public/data"
if [[ -d "$HUD" && -f "$ECO/data/fleet/akida-medulla.json" ]]; then
  cp -f "$ECO/data/fleet/akida-medulla.json" "$HUD/akida-medulla.json" 2>/dev/null || true
fi

FP="$ECO/protists/footPrint"
if [[ -d "$FP/public/data" && -f "$ECO/data/fleet/akida-medulla.json" ]]; then
  cp -f "$ECO/data/fleet/akida-medulla.json" "$FP/public/data/akida-medulla.json" 2>/dev/null || true
fi

echo "[medulla] plate:"
python3 -c "
import json
from pathlib import Path
p=Path('$ECO/data/fleet/akida-medulla.json')
d=json.loads(p.read_text())
w=d.get('watch',{})
r=d.get('route',{})
print('  dominant=', w.get('dominant'), 'prefer=', r.get('prefer_default'), 'hz=', round(w.get('hz',0),1))
print('  law=', d.get('law'))
"
echo "[medulla] EVOLVE_DONE"
