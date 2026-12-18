#!/usr/bin/env python3
"""Stored results check. No companion code needed.

Run from the repository root:  python3 reproduce_stored.py
Checks manifest hashes for files present, aggregates the primary
stored run (exec/results/full_c0.json), and aggregates the exact10
stored results (fix2/results/exact10.json). It does not rerun the
experiments. A full rerun needs the Iwasaki et al. companion code,
which is not redistributed here, and the exact10 driver command was
not recorded when that run was made.
"""
import hashlib
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent


def check_manifest():
    manifest = ROOT / "MANIFEST.sha256"
    if not manifest.is_file():
        print("manifest: MISSING")
        return False
    ok = missing = bad = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        path = ROOT / rel.strip()
        if not path.is_file():
            missing += 1
        elif hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            ok += 1
        else:
            bad += 1
    print(f"manifest: {ok} ok, {missing} missing, {bad} mismatch")
    return bad == 0


def primary():
    rows = json.loads((ROOT / "exec/results/full_c0.json").read_text())
    for arm in ("skf0", "skf3"):
        sel = [r for r in rows if r["cond"] == "C0" and r["arm"] == arm]
        cov = statistics.mean(r["cov90"] for r in sel)
        rmse = statistics.mean(r["rmse"] for r in sel)
        print(f"primary C0 {arm}: n={len(sel)} cov90={cov:.3f} rmse={rmse:.4f}")


def exact10():
    rows = json.loads((ROOT / "fix2/results/exact10.json").read_text())
    for refine in (0, 3):
        sel = [r["rmse_skf"] for r in rows if r["n_refine"] == refine]
        print(f"exact10 refine{refine}: n={len(sel)} "
              f"mean_rmse={statistics.mean(sel):.6f}")


if __name__ == "__main__":
    good = check_manifest()
    primary()
    exact10()
    sys.exit(0 if good else 1)
