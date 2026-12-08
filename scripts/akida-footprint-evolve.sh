#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Akida × FootPrint evolve — DIRECT invoke (no new cron).
# probe → score → history → geojson → absorb mirrors
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PLAY="${PLAY_DIR:-/tmp/akida-play}"
ECO="${ECOPRIMAL_ROOT:-/home/eastgate/Development/ecoPrimals}"
FP="$ECO/protists/footPrint"
HUD="$ECO/infra/hud/site/public/data"
BIN="$ROOT/target/release/examples/play_footprint_probe"
BURST="$ROOT/target/release/examples/play_burst"
MODEL="${AKIDA_MODEL:-$PLAY/footprint_classifier.fbz}"

mkdir -p "$PLAY" "$PLAY/history"

echo "=== akida-footprint-evolve $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

python3 - "$PLAY/live-probes.json" <<'PY'
import json, sys, time, urllib.request, urllib.error, statistics
out = sys.argv[1]
targets = [
    ("self", "http://127.0.0.1:8080/", "hyper"),
    ("state", "http://127.0.0.1:8080/data/now.json", "sub"),
    ("manifest", "http://127.0.0.1:8080/data/manifest.json", "local"),
    ("footprint", "http://127.0.0.1:8096/", "local"),
    ("pulse", "http://127.0.0.1:8080/data/akida-footprint-pulse.json", "sub"),
    ("forgejo", "http://192.168.4.248:3000/", "lan"),
    ("ollama", "http://127.0.0.1:11436/api/tags", "hyper"),
    ("spore", "http://192.168.4.3/", "lan"),
]
def probe(url):
    for method in ("HEAD", "GET"):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, method=method)
            with urllib.request.urlopen(req, timeout=1.5) as r:
                if method == "GET":
                    r.read(32)
                return (time.perf_counter() - t0) * 1000.0, True
        except urllib.error.HTTPError:
            return (time.perf_counter() - t0) * 1000.0, True
        except Exception:
            if method == "GET":
                return (time.perf_counter() - t0) * 1000.0, False
    return 999.0, False
samples = []
for name, url, tier in targets:
    xs, oks = [], []
    for _ in range(3):
        ms, ok = probe(url)
        xs.append(ms); oks.append(ok)
        time.sleep(0.01)
    samples.append({
        "name": name, "url": url, "tier": tier,
        "rtt_ms": round(statistics.median(xs), 2),
        "ok": any(oks),
    })
    print(f"  probe {name:10} ok={any(oks)} rtt={statistics.median(xs):6.2f}ms")
open(out, "w").write(json.dumps({"ts": time.time(), "samples": samples}, indent=2))
print("wrote", out)
PY

if [[ ! -x "$BIN" ]]; then
  echo "building play_footprint_probe..."
  (cd "$ROOT" && cargo build -p akida-driver --example play_footprint_probe --release -q)
fi
"$BIN"

# history append (evolve memory)
PULSE="$PLAY/akida-footprint-pulse.json"
if [[ -f "$PULSE" ]]; then
  python3 - "$PULSE" "$PLAY/history/membrane-scores.jsonl" <<'PY'
import json, sys, time
pulse = json.load(open(sys.argv[1]))
hist = sys.argv[2]
live = pulse.get("live") or {}
hw = pulse.get("hw") or {}
row = {
  "ts": time.time(),
  "class": live.get("sw_class_name"),
  "conf": live.get("sw_score"),
  "features": live.get("features"),
  "hz": hw.get("throughput_hz"),
  "p50_us": hw.get("p50_us"),
  "mode": pulse.get("mode"),
}
with open(hist, "a") as f:
    f.write(json.dumps(row) + "\n")
# EMA summary
classes = []
try:
    for line in open(hist):
        j = json.loads(line)
        if j.get("class"):
            classes.append(j["class"])
except FileNotFoundError:
    pass
from collections import Counter
c = Counter(classes[-64:])
summary = {
  "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "samples": len(classes),
  "last64": dict(c),
  "last": classes[-1] if classes else None,
  "dominant": c.most_common(1)[0][0] if c else None,
}
open(hist.replace("membrane-scores.jsonl", "membrane-ema.json"), "w").write(json.dumps(summary, indent=2) + "\n")
print("history", summary)
PY
fi

# geojson at MY POINT
python3 - "$PULSE" "$FP/public/data/reality/akida-footprint.geojson" <<'PY'
import json, sys, time
from pathlib import Path
pulse = json.load(open(sys.argv[1]))
br = (-84.5432722, 42.68860425)
colors = {
  "hyper-local": "#e74c3c", "sub-local": "#f39c12",
  "local": "#3498db", "remote/null": "#9b59b6",
}
features = [{
  "type": "Feature",
  "geometry": {"type": "Point", "coordinates": list(br)},
  "properties": {
    "kind": "akida-npu",
    "name": "eastGate AKD1000 · EVOLVE",
    "role": "APEX NPU",
    "device": pulse.get("hw", {}).get("device"),
    "chip": pulse.get("hw", {}).get("chip"),
    "throughput_hz": pulse.get("hw", {}).get("throughput_hz"),
    "p50_us": pulse.get("hw", {}).get("p50_us"),
    "live_class": (pulse.get("live") or {}).get("sw_class_name"),
    "live_conf": (pulse.get("live") or {}).get("sw_score"),
    "mode": pulse.get("mode"),
    "colorLock": "#e74c3c",
  },
}]
off = 0
for row in pulse.get("rows", []):
    label = row.get("label", "")
    if not (label.startswith("live") or label.startswith("synth:")):
        continue
    dx = ((off % 4) - 1.5) * 0.00025
    dy = ((off // 4) - 1) * 0.00025
    off += 1
    cname = row.get("sw_class_name") or "local"
    features.append({
      "type": "Feature",
      "geometry": {"type": "Point", "coordinates": [br[0] + dx, br[1] + dy]},
      "properties": {
        "kind": "akida-probe-class",
        "name": f"Akida · {label}",
        "label": label,
        "sw_class": row.get("sw_class"),
        "sw_class_name": cname,
        "sw_score": row.get("sw_score"),
        "esn_score": row.get("esn_score"),
        "colorLock": colors.get(cname, "#95a5a6"),
      },
    })
fc = {
  "type": "FeatureCollection",
  "name": "akida-footprint",
  "properties": {
    "kind": "akida-footprint",
    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "principle": "EVOLVE · probe→score→history→geojson · FootPrint absorbs",
    "live_class": (pulse.get("live") or {}).get("sw_class_name"),
    "hw_hz": pulse.get("hw", {}).get("throughput_hz"),
    "count": len(features),
  },
  "features": features,
}
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[2]).write_text(json.dumps(fc, indent=2) + "\n")
print("geojson", sys.argv[2], "n=", len(features))
PY

# absorb mirrors
cp -f "$PLAY/akida-footprint-pulse.json" "$FP/public/data/akida-footprint-pulse.json"
cp -f "$PLAY/akida-footprint-pulse.json" "$ECO/data/akida-footprint-pulse.json"
cp -f "$PLAY/akida-footprint-pulse.json" "$HUD/akida-footprint-pulse.json"
cp -f "$PLAY/akida-footprint-pulse.json" "$HUD/now-akida.json"
mkdir -p "$HUD/reality" /opt/Gaia/data/reality /opt/Gaia/gardens/proto/footPrint/public/data/reality 2>/dev/null || true
cp -f "$FP/public/data/reality/akida-footprint.geojson" "$HUD/reality/" 2>/dev/null || true
cp -f "$PLAY/akida-footprint-pulse.json" /opt/Gaia/data/ 2>/dev/null || true
cp -f "$FP/public/data/reality/akida-footprint.geojson" /opt/Gaia/data/reality/ 2>/dev/null || true
cp -f "$PLAY/akida-footprint-pulse.json" /opt/Gaia/gardens/proto/footPrint/public/data/ 2>/dev/null || true
cp -f "$FP/public/data/reality/akida-footprint.geojson" /opt/Gaia/gardens/proto/footPrint/public/data/reality/ 2>/dev/null || true
if [[ -f "$PLAY/history/membrane-ema.json" ]]; then
  cp -f "$PLAY/history/membrane-ema.json" "$FP/public/data/akida-membrane-ema.json"
  cp -f "$PLAY/history/membrane-ema.json" "$HUD/akida-membrane-ema.json"
  cp -f "$PLAY/history/membrane-ema.json" "$ECO/data/akida-membrane-ema.json"
fi

# optional microburst
if [[ -x "$BURST" && -f "$MODEL" ]]; then
  "$BURST" "$MODEL" 500 || true
fi

echo "=== EVOLVE DONE ==="
curl -sS -m 2 http://127.0.0.1:8080/data/akida-footprint-pulse.json \
  | python3 -c 'import sys,json; j=json.load(sys.stdin); print("serve", j.get("live",{}).get("sw_class_name"), "hz", round(j.get("hw",{}).get("throughput_hz") or 0))' \
  || true
