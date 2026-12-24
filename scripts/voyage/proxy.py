"""Add an isolated SNI context to this boat's existing host proxy."""

import os
import shutil
import subprocess
from pathlib import Path

base = Path("/Users/Shared/boat_maintenance")
proxy = base / "scripts/proxy80.mjs"
cert = base / "certs"
root = Path.home() / "Library/Application Support/OCC-Net/voyage"
text = proxy.read_text()
if '"occ-net.local": 8790' in text:
    raise SystemExit("already installed")
marker = '  https.on("upgrade", upgradeHandler("https"));'
assert marker in text and "const ROUTES = {" in text
if not (root / "proxy80.original.mjs").exists():
    shutil.copy2(proxy, root / "proxy80.original.mjs")
for filename in ["occ-net.pem", "occ-net-key.pem"]:
    dest = cert / filename
    if dest.exists() and dest.read_bytes() != (root / filename).read_bytes():
        raise ValueError("Certificate exists")
    shutil.copyfile(root / filename, dest)
    os.chmod(dest, 0o600)
text = text.replace(
    "const ROUTES = {",
    'const ROUTES = {\n  "occ-net.local": 8790, // read-only OCC-Net voyage monitor',
)
text = text.replace(
    marker,
    """  // Keep the existing sites' default certificate intact.
  try {
    https.addContext("occ-net.local", {
      key: readFileSync(`${CERT_DIR}/occ-net-key.pem`),
      cert: readFileSync(`${CERT_DIR}/occ-net.pem`),
    });
  } catch {
    console.error("[proxy] OCC-Net TLS certificate unavailable");
  }
"""
    + marker,
)
staged = proxy.with_name("proxy80.occ-net-stage.mjs")
with staged.open("x") as output:
    output.write(text)
subprocess.run(["/opt/homebrew/bin/node", "--check", str(staged)], check=True)
shutil.copymode(proxy, staged)
staged.replace(proxy)
