#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def _read_structure_ids(data_root: Path, splits: list[str]) -> list[str]:
    ids: list[str] = []
    sdir = data_root / "Structure_annotated proteins"
    for sp in splits:
        p = sdir / f"sturcture_annotated_{sp}.txt"
        if not p.exists():
            print(f"warning: missing {p}", file=sys.stderr)
            continue
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        i = 0
        while i < len(lines):
            if lines[i].startswith(">"):
                ids.append(lines[i][1:].strip())
            i += 1
    return sorted(set(ids))


def dssp_ss_to_3class(ss: str) -> int:
    """与 mv_dbrpred/data.py 中 priv_ss_oh（3 类 one-hot）一致。"""
    c = ss if ss != "-" else " "
    if c in ("H", "G", "I"):
        return 0
    if c in ("E", "B"):
        return 1
    # P(PII), T, S, 空格, - 等 → coil
    return 2


def _find_structure_file(pdb_dir: Path, pid: str) -> Path | None:
    for ext in (".pdb", ".cif", ".mmcif"):
        p = pdb_dir / f"{pid}{ext}"
        if p.exists():
            return p
    gz = pdb_dir / f"{pid}.cif.gz"
    if gz.exists():
        return gz
    return None


def _pdb_ids_in_dir(pdb_dir: Path) -> list[str]:
    ids: set[str] = set()
    for p in pdb_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix == ".pdb":
            ids.add(p.stem)
        elif p.suffix in (".cif", ".mmcif"):
            ids.add(p.stem)
        elif p.name.endswith(".cif.gz"):
            ids.add(p.name[: -len(".cif.gz")])
    return sorted(ids)


def _run_mkdssp(
    pdb_path: Path,
    mkdssp: str,
    chain_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    from Bio.PDB.DSSP import dssp_dict_from_pdb_file

    dssp_dict, keys = dssp_dict_from_pdb_file(str(pdb_path), DSSP=mkdssp, dssp_version="4.0.0")
    chain_keys = [k for k in keys if k[0] == chain_id]
    chain_keys.sort(key=lambda k: (k[1][1], k[1][2]))  # residue seq, insertion code

    rows: list[tuple[int, float]] = []
    for k in chain_keys:
        aa, ss, acc, *_rest = dssp_dict[k]
        rows.append((dssp_ss_to_3class(ss), float(acc)))

    if not rows:
        raise RuntimeError(f"no DSSP rows for chain {chain_id!r} in {pdb_path}")

    ss_arr = np.array([r[0] for r in rows], dtype=np.int64)
    rsa = np.array([[r[1]] for r in rows], dtype=np.float32)
    return ss_arr, rsa


def main() -> None:
    ap = argparse.ArgumentParser(description="mkdssp → ss/sasa npy for Multi-view_DBRpred")
    ap.add_argument(
        "--mkdssp",
        type=str,
        default=os.environ.get("MKDSSP", ""),
        help="mkdssp 可执行文件路径；默认环境变量 MKDSSP，否则尝试 PATH 中的 mkdssp",
    )
    ap.add_argument("--pdb_dir", type=str, required=True, help="结构文件目录，{pid}.pdb / .cif / .cif.gz")
    ap.add_argument("--out_ss_dir", type=str, required=True, help="写入 {pid}.npy 二级结构（int64）")
    ap.add_argument("--out_sasa_dir", type=str, required=True, help="写入 {pid}.npy SASA（float32 [L,1]）")
    ap.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="若指定，从 Structure_annotated .../sturcture_annotated_{split}.txt 收集 UniProt ID",
    )
    ap.add_argument(
        "--splits",
        type=str,
        default="train,validation,test",
        help="与 --data_root 联用，逗号分隔",
    )
    ap.add_argument("--chain", type=str, default="A", help="mmCIF/PDB 链 ID（AlphaFold 单链多为 A）")
    args = ap.parse_args()

    pdb_dir = Path(args.pdb_dir)
    out_ss = Path(args.out_ss_dir)
    out_sa = Path(args.out_sasa_dir)
    out_ss.mkdir(parents=True, exist_ok=True)
    out_sa.mkdir(parents=True, exist_ok=True)

    mkdssp = args.mkdssp.strip()
    if not mkdssp:
        cand = Path("/home/liusicen/Gitclone_code/dssp/build/mkdssp")
        if cand.is_file():
            mkdssp = str(cand)
        else:
            mkdssp = "mkdssp"

    if args.data_root:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        pids = _read_structure_ids(Path(args.data_root), splits)
    else:
        pids = _pdb_ids_in_dir(pdb_dir)

    ok, fail = 0, 0
    for pid in pids:
        sf = _find_structure_file(pdb_dir, pid)
        if sf is None:
            print(f"skip {pid}: no structure file in {pdb_dir}", file=sys.stderr)
            fail += 1
            continue
        try:
            ss_arr, rsa = _run_mkdssp(sf, mkdssp, args.chain)
        except Exception as e:
            print(f"fail {pid} ({sf}): {e}", file=sys.stderr)
            fail += 1
            continue
        np.save(out_ss / f"{pid}.npy", ss_arr)
        np.save(out_sa / f"{pid}.npy", rsa)
        ok += 1
        print(f"ok {pid} L={len(ss_arr)}")

    print(f"done: {ok} written, {fail} skipped/failed → {out_ss} , {out_sa}")


if __name__ == "__main__":
    main()
