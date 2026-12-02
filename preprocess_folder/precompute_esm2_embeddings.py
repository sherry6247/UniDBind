#!/usr/bin/env python3


from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

# 本机已下载的 facebook/esm2_t33_650M_UR50D 快照（可用环境变量 HF_ESM2_MODEL 覆盖）
DEFAULT_HF_ESM2 = Path(
    os.environ.get("HF_ESM2_MODEL", "/home/liusicen/HuggingFace_download/esm2_t33_650M_UR50D")
)


def read_fasta_records(path: Path) -> list[tuple[str, str]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    recs: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(">"):
            pid = line[1:].strip().split()[0]
            if i + 1 < len(lines):
                seq = lines[i + 1].strip()
                recs.append((pid, seq))
                i += 2
                continue
        i += 1
    return recs


def parse_three_line(path: Path) -> list[tuple[str, str]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    records: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith(">"):
            pid = lines[i][1:].strip().split()[0]
            if i + 2 < len(lines):
                seq = lines[i + 1].strip()
                records.append((pid, seq))
                i += 3
                continue
        i += 1
    return records


def hybrid_annotated_files(data_root: Path) -> list[tuple[str, Path, str]]:
    """Returns list of (split_name, path_to_txt, track).

    track: \"structure\" = 结构/有序标注来源；\"disorder\" = 无序/Disorder 标注来源（与 hybridDBRpred2024 目录一致）。
    """
    triples: list[tuple[str, Path, str]] = []
    for split in ("train", "validation", "test"):
        sdir = data_root / "Structure_annotated proteins"
        ddir = data_root / "Disorder_annotatred proteins"
        sf = sdir / f"sturcture_annotated_{split}.txt"
        df = ddir / f"disorder_annotated_{split}.txt"
        if sf.is_file():
            triples.append((split, sf, "structure"))
        else:
            print(f"  [skip] missing {sf}")
        if df.is_file():
            triples.append((split, df, "disorder"))
        else:
            print(f"  [skip] missing {df}")
    return triples


def export_one_fair_esm(
    model: torch.nn.Module,
    batch_converter,
    device: torch.device,
    layer: int,
    pid: str,
    seq: str,
    out_path: Path,
    skip_existing: bool,
) -> bool:
    if not seq:
        return False
    if skip_existing and out_path.is_file():
        print(f"  [skip exists] {out_path.name}")
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = [(pid, seq)]
    with torch.no_grad():
        _, _, batch_tokens = batch_converter(data)
        batch_tokens = batch_tokens.to(device)
        results = model(batch_tokens, repr_layers=[layer], return_contacts=False)
        tok = results["representations"][layer][0]
        rep = tok[1:-1].float().cpu().numpy()
        if rep.shape[0] != len(seq):
            m = min(rep.shape[0], len(seq))
            rep = rep[:m]
    np.save(out_path, rep.astype(np.float32))
    print(f"  {pid}  L={rep.shape[0]}  D={rep.shape[1]}  -> {out_path}")
    return True


def export_one_transformers(
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    pid: str,
    seq: str,
    out_path: Path,
    skip_existing: bool,
) -> bool:
    if not seq:
        return False
    if skip_existing and out_path.is_file():
        print(f"  [skip exists] {out_path.name}")
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # HF EsmTokenizer 按空格分词，氨基酸需 "A C D E ..."
    text = " ".join(list(seq))
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    # last_hidden_state: (1, T, D)，含 <cls> 与 <eos>
    h = outputs.last_hidden_state[0, 1:-1].float().cpu().numpy()
    if h.shape[0] != len(seq):
        m = min(h.shape[0], len(seq))
        h = h[:m]
    np.save(out_path, h.astype(np.float32))
    print(f"  {pid}  L={h.shape[0]}  D={h.shape[1]}  -> {out_path}")
    return True


def load_fair_esm(
    model_name: str,
    checkpoint: str | None,
    device: torch.device,
) -> tuple[torch.nn.Module, object]:
    import esm  # noqa: WPS433

    if checkpoint:
        ckpt = str(Path(checkpoint).expanduser().resolve())
        if not ckpt.endswith(".pt"):
            raise SystemExit("--checkpoint must be a path ending in .pt (fair-esm checkpoint).")
        if not Path(ckpt).is_file():
            raise SystemExit(f"Checkpoint not found: {ckpt}")
        model, alphabet = esm.pretrained.load_model_and_alphabet(ckpt)
    else:
        model, alphabet = getattr(esm.pretrained, model_name)()
    model = model.to(device)
    model.eval()
    return model, alphabet


def load_transformers(hf_model: str | Path, device: torch.device) -> tuple[torch.nn.Module, object]:
    try:
        from transformers import EsmModel, EsmTokenizer
    except ImportError as e:
        raise SystemExit(
            "Backend transformers requires: pip install transformers\n" f"Import error: {e}"
        ) from e

    root = Path(hf_model).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"--hf_model must be a directory with HF ESM files: {root}")
    if not (root / "config.json").is_file():
        raise SystemExit(f"Missing config.json under {root}")
    use_safetensors = (root / "model.safetensors").is_file()
    tokenizer = EsmTokenizer.from_pretrained(str(root), local_files_only=True)
    model = EsmModel.from_pretrained(
        str(root),
        local_files_only=True,
        use_safetensors=use_safetensors,
    )
    model = model.to(device)
    model.eval()
    return model, tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=None, help="hybridDBRpred2024 root: batch all splits")
    ap.add_argument("--fasta", type=str, default=None, help="Single fasta path (use with --out_dir)")
    ap.add_argument("--out_dir", type=str, required=True, help="Output root (batch: subdirs train|validation|test)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--three_line",
        action="store_true",
        help="Single-file mode: hybridDBRpred 3-line blocks (>id, seq, labels)",
    )
    ap.add_argument(
        "--backend",
        type=str,
        choices=("fair_esm", "transformers"),
        default="transformers",
        help="transformers: 本地 HF 目录（默认）；fair_esm: 需 fair-esm + .pt",
    )
    ap.add_argument("--model_name", type=str, default="esm2_t33_650M_UR50D")
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Local fair-esm .pt (e.g. .../esm2_t33_650M_UR50D.pt). Skips hub download. Requires --backend fair_esm.",
    )
    ap.add_argument(
        "--hf_model",
        type=str,
        default=str(DEFAULT_HF_ESM2),
        help=f"Local Hugging Face ESM-2 目录（默认: {DEFAULT_HF_ESM2}）。可用环境变量 HF_ESM2_MODEL 覆盖。",
    )
    ap.add_argument("--layer", type=int, default=33, help="fair_esm only: representation layer index")
    ap.add_argument("--skip_existing", action="store_true", help="Skip if {pid}.npy already exists")
    args = ap.parse_args()

    if (args.data_root is None) == (args.fasta is None):
        raise SystemExit("Specify exactly one of: --data_root (batch) OR --fasta (single file).")

    if args.backend == "transformers":
        if args.checkpoint:
            raise SystemExit("Use --hf_model with --backend transformers, not --checkpoint.")
        hf_path = Path(args.hf_model).expanduser().resolve()
        if not hf_path.is_dir():
            raise SystemExit(
                f"Hugging Face 模型目录不存在: {hf_path}\n"
                "请设置 --hf_model 或环境变量 HF_ESM2_MODEL 指向含 config.json / model.safetensors 的目录。"
            )

    device = torch.device(args.device)

    if args.backend == "fair_esm":
        try:
            model, alphabet = load_fair_esm(args.model_name, args.checkpoint, device)
        except ImportError as e:
            raise SystemExit(
                "fair_esm backend needs: pip install fair-esm\n"
                "若无法联网安装，可在有网机器下载 wheel 后 pip install fair_esm-*.whl\n"
                f"Import error: {e}"
            ) from e
        batch_converter = alphabet.get_batch_converter()
        print(
            f"Backend fair_esm, model={args.model_name}, "
            f"checkpoint={args.checkpoint or 'hub/torch cache'}, layer={args.layer}, device={device}"
        )

        def run_export(pid: str, seq: str, out_path: Path) -> None:
            export_one_fair_esm(
                model, batch_converter, device, args.layer, pid, seq, out_path, args.skip_existing
            )

    else:
        model, tokenizer = load_transformers(args.hf_model, device)
        print(f"Backend transformers, hf_model={Path(args.hf_model).resolve()}, device={device}")

        def run_export(pid: str, seq: str, out_path: Path) -> None:
            export_one_transformers(model, tokenizer, device, pid, seq, out_path, args.skip_existing)

    if args.data_root:
        data_root = Path(args.data_root)
        out_root = Path(args.out_dir)
        files = hybrid_annotated_files(data_root)
        if not files:
            raise SystemExit("No sturcture_annotated_*.txt / disorder_annotated_*.txt found under data_root.")
        seen: set[tuple[str, str, str]] = set()
        for split, fpath, track in files:
            records = parse_three_line(fpath)
            print(f"{track}/{split}  {fpath.name}: {len(records)} proteins")
            out_split = out_root / track / split
            for pid, seq in records:
                key = (track, split, pid)
                if key in seen:
                    print(f"  [warn] duplicate {track}/{split}/{pid}, overwrite")
                seen.add(key)
                run_export(pid, seq, out_split / f"{pid}.npy")
        print(f"Done. Point --esm2_root to: {out_root.resolve()}")
        return

    fasta_path = Path(args.fasta)
    out_dir = Path(args.out_dir)
    if args.three_line:
        records = parse_three_line(fasta_path)
    else:
        records = read_fasta_records(fasta_path)
    if not records:
        raise SystemExit("No sequences found.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid, seq in records:
        run_export(pid, seq, out_dir / f"{pid}.npy")


if __name__ == "__main__":
    main()
