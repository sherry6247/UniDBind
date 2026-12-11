<!--
 * @Author: Sicen Liu
 * @Date: 2026-05-11 17:44:01
 * @LastEditTime: 2026-12-02 17:04:31
 * @FilePath: /liusicen/mygithub/UniDBind/README.md
 * @Description: 
 * 
 * Copyright (c) 2026 by ${liusicen_cs@outlook.com}, All Rights Reserved. 
-->

# UniDBind

**“Unified sequence-based prediction of DNA-binding across structured and disordered proteins”**

## Introduction

This is the official repository of UniDBind, a sequence-based computational method for the unified prediction of DNA-binding proteins, covering both structured proteins and intrinsically disordered proteins (IDPs).

## Environment Requirements

All software dependencies and runtime environments are listed in the YAML configuration file. You can build the conda environment with the following command:

```bash
conda env create -f environment.yml
```

## Datasets

The [`datasets/`](datasets/) directory contains the training, validation, and test splits for two annotation tracks.

| Directory | Protein identifiers | Per-residue labels |
| --- | --- | --- |
| [`structure_annotated_datasets/`](datasets/structure_annotated_datasets/) | UniProt IDs with annotation evidence traceable through BioLiP | `0` non-binding, `1` DNA-binding, `2` binds a non-DNA ligand |
| [`disorder_annoted_datasets/`](datasets/disorder_annoted_datasets/) | DisProt IDs | `0` non-disordered, `1` disordered and DNA-binding, `2` disordered and binds a non-DNA ligand, `3` disordered with a non-binding function, `4` disordered with no function annotation |

Each record has three lines: a header beginning with `>` and the protein ID, the amino acid sequence, and a label string with one digit per residue. UniDBind treats only label `1` as positive for DNA binding in both tracks. See the [dataset notes](datasets/readme.txt) for the annotation definitions and the [UniDBind web server](http://bliulab.net/UniDBind/) for additional dataset information.

## Data Preprocessing

The bundled splits are RTF documents. Export each split as plain text, preserving the three-line records and keeping each sequence and label string on a single line. Use the following layout for batch feature extraction and training. The directory and file spellings match the paths expected by the scripts.

```text
<data_root>/
├── Structure_annotated proteins/
│   └── sturcture_annotated_{train,validation,test}.txt
└── Disorder_annotatred proteins/
    └── disorder_annotated_{train,validation,test}.txt
```

| Feature | Preparation |
| --- | --- |
| ESM-2 embeddings | Run `preprocess_folder/precompute_esm2_embeddings.py` to export 1280-dimensional vectors per residue. Set `--esm2_root` to the output directory. |
| Evolutionary scores | Run `preprocess_folder/gen_pssm.py` to generate PSI-BLAST PSSMs or reproduce the reference BLOSUM62 scores. Set `--pssm_root` to the output directory. |
| Physicochemical descriptors | UniDBind computes seven descriptors per residue when loading sequences. |
| Secondary structure and solvent-accessible surface area | When structure files are available, run `preprocess_folder/precompute_ss_sasa_from_pdb.py` with `mkdssp`. Pass the output directories to `--ss_root` and `--sasa_root`. |

Set `--data_root` in the training and evaluation scripts to the plain-text dataset root. See the [preprocessing guide](preprocess_folder/readme.md) for commands, model settings, long-sequence handling, and feature formats.

## Model Usage

All training and evaluation scripts are placed in the `./scripts` folder.

### 1. Model Training

To train the UniDBind model from scratch, please execute the training script:

```bash
bash scripts/run_train.sh
```

### 2. Model Evaluation

To evaluate the trained model on test datasets, run the evaluation script as follows:

```bash
bash scripts/run_evaluate_hybrid.sh
```

### 3. Prediction on new protein sequences

UniDBind predicts DNA binding at the protein and residue levels from sequence-derived features. Use `best.pt` from the training output directory and prepare a FASTA file named `query.fasta` with one sequence on a single line:

```fasta
>query
ACDEFGHIKLMNPQRSTVWY
```

From the repository root, generate the per-residue ESM-2 embedding. Set `HF_ESM2_MODEL` to the path of the local ESM-2 snapshot. Install the default backend with `python -m pip install transformers` in the `dbrpred` environment if needed. See the [preprocessing guide](preprocess_folder/readme.md) for the reference ESM-2 model.

```bash
conda activate dbrpred
python preprocess_folder/precompute_esm2_embeddings.py \
  --fasta query.fasta --out_dir query_features --hf_model "$HF_ESM2_MODEL"
```

Prepare `query.pssm` for the same sequence using the same scoring method as training. For the reference BLOSUM62 features, point this command to a BLOSUM62 text matrix whose first 20 score columns are in the order `ARNDCQEGHILKMFPSTWYV`.

```bash
python - /path/to/BLOSUM62 <<'PY'
import sys
from pathlib import Path

from preprocess_folder.gen_pssm import read_blosum62, write_pssm_like_fusionencoder
from preprocess_folder.precompute_esm2_embeddings import read_fasta_records

[(_, sequence)] = read_fasta_records(Path("query.fasta"))
matrix = read_blosum62(Path(sys.argv[1]))
write_pssm_like_fusionencoder(sequence, matrix, Path("query.pssm"))
PY
```

Run inference with the trained checkpoint. The example uses UniDBind's training loader to normalize raw scores. You can also pass a raw `.npy` matrix of shape `(L, 20)`, where `L` is the sequence length, as the third argument.

```bash
python - /path/to/best.pt query_features/query.npy query.pssm <<'PY'
import sys
from pathlib import Path

import numpy as np
import torch

from mv_dbrpred.aa import encode_sequence, physchem_features
from mv_dbrpred.data import _load_pssm
from mv_dbrpred.model import MultiViewMoEModel
from mv_dbrpred.utils import Batch
from preprocess_folder.precompute_esm2_embeddings import read_fasta_records

checkpoint_path, embedding_path, pssm_path = map(Path, sys.argv[1:])
[(_, sequence)] = read_fasta_records(Path("query.fasta"))
length = len(sequence)
embedding = torch.from_numpy(np.load(embedding_path).astype(np.float32))
if embedding.ndim != 2 or embedding.shape[0] != length:
    raise ValueError("The ESM-2 embedding must have one row per residue.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
args = checkpoint["args"]
model = MultiViewMoEModel(
    esm_dim=embedding.shape[1],
    hidden_dim=args["hidden_dim"],
    pssm_dim=args["pssm_dim"],
    phys_dim=args["phys_dim"],
    ss_dim=args["ss_dim"],
    sasa_dim=args["sasa_dim"],
    disorder_dim=args["disorder_dim"],
    num_experts=args["num_experts"],
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

sequence_ids = torch.tensor(encode_sequence(sequence), dtype=torch.long)
batch = Batch(
    seq_idx=sequence_ids.unsqueeze(0),
    pssm=_load_pssm(pssm_path, length).unsqueeze(0),
    phys=physchem_features(sequence_ids).unsqueeze(0),
    esm2=embedding.unsqueeze(0),
    mask=torch.ones(1, length, dtype=torch.bool),
    y_res=torch.zeros(1, length),
    y_prot=torch.zeros(1),
    lengths=torch.tensor([length]),
).to(device)

with torch.inference_mode():
    output, _ = model(batch)
    protein_probability = output["prot_logits"].sigmoid().item()
    residue_probabilities = output["res_logits"][0].sigmoid().tolist()

print(f"Protein DNA-binding probability\t{protein_probability:.6f}")
print("Position\tResidue\tDNA-binding probability")
for position, (residue, probability) in enumerate(zip(sequence, residue_probabilities), 1):
    print(f"{position}\t{residue}\t{probability:.6f}")
PY
```

The output contains one probability for the whole protein, followed by a probability for each residue at its 1-based position in the input sequence.

## Contact

If you have any questions or suggestions, please feel free to contact us or raise an issue in this repository.
