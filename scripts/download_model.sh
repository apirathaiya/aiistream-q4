#!/usr/bin/env bash
# Download the exact checkpoint AiiStream Q4 was validated against, and verify every byte.
# ~32 GB (text-only 4-bit conversion; the engine streams ~30 GB of it from the SSD).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
"$PY" - "$ROOT" <<'PYEOF'
import hashlib, json, os, shutil, sys
from huggingface_hub import hf_hub_download
root = sys.argv[1]
pins = json.load(open(os.path.join(root, "scripts", "model_pins.json")))
ckpt = os.path.join(root, "model", "checkpoint")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
for name, want in pins["files"].items():
    dest = os.path.join(ckpt, name)
    if os.path.exists(dest) and os.path.getsize(dest) == want["size"] and sha(dest) == want["sha256"]:
        print(f"ok (cached)   {name}"); continue
    p = hf_hub_download(pins["repo"], name, revision=pins["revision"])
    shutil.copyfile(p, dest)
    got = sha(dest)
    if got != want["sha256"]: sys.exit(f"SHA-256 MISMATCH for {name}: {got} != {want['sha256']}")
    print(f"ok (verified) {name}")
print("checkpoint ready and byte-verified at revision", pins["revision"])
PYEOF
