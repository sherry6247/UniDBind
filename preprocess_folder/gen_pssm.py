from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path


@dataclass(frozen=True)
class FastaEx:
    pid: str
    seq: str


def parse_3line(path: Path) -> list[FastaEx]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[FastaEx] = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith(">"):
            i += 1
            continue
        pid = lines[i][1:].strip()
        if i + 1 >= len(lines):
            break
        seq = lines[i + 1].strip()
        out.append(FastaEx(pid=pid, seq=seq))
        i += 3
    return out


def read_blosum62(blosum_path: Path) -> dict[str, list[float]]:
    rows = blosum_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header = None
    mat: dict[str, list[float]] = {}
    for ln in rows:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if header is None:
            header = parts
            continue
        aa = parts[0]
        vals = [float(x) for x in parts[1:21]]
        mat[aa] = vals
    return mat


def write_pssm_like_fusionencoder(seq: str, blosum: dict[str, list[float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for _ in range(3):
            f.write("\n")
        for i, aa in enumerate(seq):
            vec = blosum.get(aa, [0.0] * 20)
            f.write(f" {i} {aa} " + " ".join(str(v) for v in vec) + "\n")


def _psiblast_cmd(psiblast: str, db: str, fasta: Path, xml: Path, pssm: Path, num_threads: int, num_iter: int, evalue: float) -> list[str]:
    return [
        psiblast,
        "-query",
        str(fasta),
        "-db",
        db,
        "-out",
        str(xml),
        "-evalue",
        str(evalue),
        "-num_iterations",
        str(num_iter),
        "-outfmt",
        "5",
        "-out_ascii_pssm",
        str(pssm),
        "-num_threads",
        str(num_threads),
    ]


def _run_one(args_tuple: tuple[str, str | None, Path, Path, Path, str, dict[str, list[float]], int, int, float]) -> None:
    pid, seq, fasta_path, xml_path, pssm_path, mode, blosum, num_threads, num_iter, evalue = args_tuple

    if pssm_path.exists():
        return

    if mode == "psiblast":
        psiblast, db = os.environ.get("PSIBLAST", ""), os.environ.get("PSIBLAST_DB", "")
        if not psiblast or not db:
            mode = "blosum"
        else:
            cmd = _psiblast_cmd(psiblast, db, fasta_path, xml_path, pssm_path, num_threads, num_iter, evalue)
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if pssm_path.exists():
                    return
            except Exception:
                mode = "blosum"

    if mode == "blosum":
        write_pssm_like_fusionencoder(seq, blosum, pssm_path)


def locate_psiblast(user_path: str | None) -> str | None:
    if user_path:
        p = Path(user_path)
        if p.exists():
            return str(p)
    which = shutil.which("psiblast")
    if which:
        return which
    for cand in [
        "/home/liusicen/apps/ncbi-blast-2.16.0+/bin/psiblast",
        "/usr/bin/psiblast",
        "/usr/local/bin/psiblast",
    ]:
        if Path(cand).exists():
            return cand
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--out_root", type=str, required=True)
    ap.add_argument("--mode", choices=["psiblast", "blosum"], default="psiblast")
    ap.add_argument("--psiblast", type=str, default=None)
    ap.add_argument("--db", type=str, default=None)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--num_threads", type=int, default=4)
    ap.add_argument("--num_iter", type=int, default=3)
    ap.add_argument("--evalue", type=float, default=1e-3)
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    psiblast_path = locate_psiblast(args.psiblast)
    db = args.db

    if args.mode == "psiblast":
        if psiblast_path is None or not db or not Path(db).exists():
            print("[WARN] psiblast/db not found; falling back to BLOSUM mode for all.")
            mode = "blosum"
        else:
            os.environ["PSIBLAST"] = psiblast_path
            os.environ["PSIBLAST_DB"] = db
            mode = "psiblast"
    else:
        mode = "blosum"

    blosum_path = Path(__file__).resolve().parent.parent / "mv_dbrpred" / "blosum62.txt"
    blosum = read_blosum62(blosum_path)

    input_files = [
        dataset_root / "Structure_annotated proteins" / "sturcture_annotated_train.txt",
        dataset_root / "Structure_annotated proteins" / "sturcture_annotated_validation.txt",
        dataset_root / "Structure_annotated proteins" / "sturcture_annotated_test.txt",
        dataset_root / "Disorder_annotatred proteins" / "disorder_annotated_train.txt",
        dataset_root / "Disorder_annotatred proteins" / "disorder_annotated_validation.txt",
        dataset_root / "Disorder_annotatred proteins" / "disorder_annotated_test.txt",
    ]

    tasks = []
    for src in input_files:
        rel = src.relative_to(dataset_root)
        # keep dataset hierarchy; create a folder named after the file (without .txt)
        dst_home = out_root / rel.parent / src.stem
        fasta_dir = dst_home / "fasta"
        xml_dir = dst_home / "xml"
        pssm_dir = dst_home / "pssm"
        fasta_dir.mkdir(parents=True, exist_ok=True)
        xml_dir.mkdir(parents=True, exist_ok=True)
        pssm_dir.mkdir(parents=True, exist_ok=True)

        prots = parse_3line(src)
        (dst_home / "id_list.txt").write_text("\n".join(p.pid for p in prots) + "\n", encoding="utf-8")

        for p in prots:
            fasta_path = fasta_dir / f"{p.pid}.fasta"
            xml_path = xml_dir / f"{p.pid}.xml"
            pssm_path = pssm_dir / f"{p.pid}.pssm"
            if not fasta_path.exists():
                fasta_path.write_text(f">{p.pid}\n{p.seq}\n", encoding="utf-8")
            tasks.append((p.pid, p.seq, fasta_path, xml_path, pssm_path, mode, blosum, args.num_threads, args.num_iter, args.evalue))

        print(f"[INFO] {src.name}: proteins={len(prots)} -> {pssm_dir}")

    if args.num_workers <= 1:
        for t in tasks:
            _run_one(t)
    else:
        with Pool(processes=args.num_workers) as pool:
            pool.map(_run_one, tasks)

    print("[DONE] PSSM generation finished.")


if __name__ == "__main__":
    main()

