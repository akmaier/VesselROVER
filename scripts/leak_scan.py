#!/usr/bin/env python3
"""Data-safety scanner — the guardrail that keeps this public repo clinical-data-free.

Runs in CI (and can be wired as a pre-commit hook). It FAILS the build if any
*tracked* file looks patient-derived or oversized:
  - DICOM files (by extension, or the ``DICM`` magic at byte 128),
  - clinical path/name markers (patient*, shanghai, inVitro, curation dumps, DB),
  - model weights (*.pth/*.pt/*.ckpt/*.onnx/*.safetensors),
  - any file larger than ``MAX_BYTES``.

This repository must contain ONLY public/synthetic data and code. If you see a
failure here, remove the offending file before committing or pushing.
"""
from __future__ import annotations

import os
import subprocess
import sys

MAX_BYTES = 5 * 1024 * 1024
BAD_EXT = (".dcm", ".pth", ".pt", ".ckpt", ".onnx", ".safetensors", ".gif", ".mp4", ".avi")
BAD_SUBSTR = ("patient", "shanghai", "invitro", "clearstent.db",
              "categories.json", "dsa_runs.tsv")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line]


def is_dicom(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def main() -> int:
    bad: list[tuple[str, str]] = []
    files = tracked_files()
    for p in files:
        lp = p.lower()
        if lp.endswith(BAD_EXT):
            bad.append((p, "forbidden extension"))
        if any(s in lp for s in BAD_SUBSTR):
            bad.append((p, "clinical marker in path"))
        if os.path.isfile(p):
            if os.path.getsize(p) > MAX_BYTES:
                bad.append((p, f">{MAX_BYTES // 1024 // 1024} MB"))
            if is_dicom(p):
                bad.append((p, "DICOM magic bytes"))
    if bad:
        print("DATA-SAFETY SCAN FAILED — remove these before committing/pushing:")
        for p, why in bad:
            print(f"  {p}  [{why}]")
        return 1
    print(f"data-safety scan OK — {len(files)} tracked files, none patient-derived")
    return 0


if __name__ == "__main__":
    sys.exit(main())
