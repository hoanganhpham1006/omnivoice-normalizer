#!/usr/bin/env python3
"""Install a versioned, read-only Linux x86-64 Mecari runtime. No pip or npm."""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mecari_runtime import FILES, ROOT, WORKER, checksum, verify

NODE = "node-v24.24.0-linux-x64"
ASSETS = {
    NODE + ".tar.xz": (
        "https://nodejs.org/dist/v24.24.0/" + NODE + ".tar.xz",
        "e18f625c59096773a08eabc889e41a9b44a265478ca3ad36441b66f8216dde17",
    ),
    "MECARI-LICENSE": (
        (
            "https://raw.githubusercontent.com/google/mecari/"
            "994d38eee2924335db26acabe0be9809ee539ede/LICENSE"
        ),
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    ),
    "mecari_prons.bin.xz": (
        ("https://github.com/google/mecari/releases/download/models-20261212/mecari_prons.bin.xz"),
        FILES["mecari_prons.bin.xz"],
    ),
    **{
        name: ("https://google.github.io/mecari/" + name, FILES[name])
        for name in ("mecari_wasm_wrapper.js", "mecari_wasm_wrapper.wasm")
    },
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline-dir", type=Path, help="Use the five original, pinned downloads")
    ap.add_argument("--prefix", type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.prefix
    if not root.is_absolute() or platform.machine() != "x86_64" or sys.platform != "linux":
        sys.exit("Use an absolute path on Linux x86-64")
    if root.exists():
        verify(root)
        print("Already installed and verified:", root)
        return
    old_mask = os.umask(0o022)
    try:
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as td:
            dest = Path(td) / "release"
            dest.mkdir()
            for name, (url, sha256) in ASSETS.items():
                source = (args.offline_dir or Path(td)) / name
                if args.offline_dir is None:
                    subprocess.run(
                        [
                            "curl",
                            "-fsSL",
                            "--proto",
                            "=https",
                            "--retry",
                            "2",
                            "--max-time",
                            "180",
                            "-o",
                            str(source),
                            url,
                        ],
                        check=True,
                    )
                if checksum(source) != sha256:
                    sys.exit("Unexpected SHA-256 for " + name + ". Use the archived release.")
                if name == NODE + ".tar.xz":
                    with tarfile.open(source, "r:xz") as archive:
                        for member, file in (("bin/node", "node"), ("LICENSE", "NODE-LICENSE")):
                            with archive.extractfile(NODE + "/" + member) as f:
                                (dest / file).write_bytes(f.read())
                else:
                    shutil.copyfile(source, dest / name)
            shutil.copyfile(WORKER, dest / WORKER.name)
            for path in dest.iterdir():
                path.chmod(0o755 if path.name == "node" else 0o644)
            verify(dest)
            dest.rename(root)
    finally:
        os.umask(old_mask)
    print("Verified and installed:", root)


if __name__ == "__main__":
    main()
