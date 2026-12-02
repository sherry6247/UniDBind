<!--
 * @Author: Sicen Liu
 * @Date: 2026-05-11 17:57:00
 * @LastEditTime: 2026-12-02 17:00:44
 * @FilePath: /liusicen/mygithub/UniDBind/preprocess_folder/readme.md
 * @Description:
 *
 * Copyright (c) 2026 by ${liusicen_cs@outlook.com}, All Rights Reserved.
-->
# UniDBind Preprocessing


## ESM-2 Residue Embeddings

| Setting | Reference configuration |
| --- | --- |
| Pretrained weights | `facebook/esm2_t33_650M_UR50D` (650M parameters) |
| Architecture | 33 Transformer layers, 20 attention heads, hidden size of 1280, feed-forward dimension of 5120, and rotary position embeddings (RoPE) |
| Backend | Defaults to Hugging Face `transformers` and loads a local model snapshot via `--hf_model` |
| Extraction layer | Uses `last_hidden_state` from the final layer (layer 33) of `EsmModel`. The optional `fair_esm` backend defaults to `--layer 33` |
| Inference and output | Processes one protein sequence at a time using `model.eval()` and `torch.no_grad()`. After removing the leading and trailing special tokens, it saves the per-residue embeddings as a `float32` array of shape `(L, 1280)`, where `L` is the original sequence length |

```bash
python preprocess_folder/precompute_esm2_embeddings.py \
  --backend transformers --hf_model "$HF_ESM2_MODEL" \
  --data_root "$DATA_ROOT" --out_dir preprocess_folder/esm2_cache \
  --device cuda --skip_existing
```

The output path is `esm2_cache/{structure,disorder}/{train,validation,test}/<ID>.npy`.

### Handling Long Sequences

The reference script tokenizes the full sequence one residue at a time, adds the leading and trailing special tokens, and passes the entire sequence to the model in one forward pass. The script leaves tokenizer truncation, sliding windows, chunking, and overlap merging disabled. Sequences can therefore exceed 1022 residues. In the reference cache, 71 embeddings have more than 1022 rows, and the longest has 3418 rows. If a full-sequence pass runs out of GPU memory, the script does not automatically retry with shorter chunks.

After loading cached embeddings, UniDBind aligns the array to the original sequence length `L` by dropping extra rows from the end or appending zero rows. During batching, it pads sequences to the length of the longest sequence in the batch and uses a residue mask to mark valid positions.

## PSSM (Position-Specific Scoring Matrix)

The reference script `preprocess_folder/gen_pssm.py` writes a FASTA query file for each sequence and organizes the results by annotation source and dataset split. For example, it writes PSSMs for the structure-annotated training set to `Evo_features/Structure_annotated proteins/sturcture_annotated_train/pssm/<ID>.pssm`. When running UniDBind, point `--pssm_root` to `Evo_features`.

- **Encoding used in the existing cache.** In all 1,293 `.pssm` files in the reference directory, the first residue row starts at position 0 and contains 22 columns, consistent with the script's BLOSUM62 fallback format. For each residue, the script looks up the corresponding BLOSUM62 row and takes the first 20 substitution scores in the order `A R N D C Q E G H I L K M F P S T W Y V`. A residue absent from the lookup table receives 20 raw scores of zero. The same amino acid receives the same vector at every position. Use `--mode blosum` to reproduce the existing cache.
- **Generating a PSSM from a homology search.** Use `--mode psiblast --psiblast /path/to/psiblast --db /path/to/database` to specify the PSI-BLAST executable and an indexed protein database. By default, the script runs three iterations (`--num_iter 3`) with a search E-value threshold of `1e-3` (`--evalue 1e-3`) and four threads per query. It writes a text matrix via `-out_ascii_pssm` and saves the alignment results separately in XML. The database name and version are configurable. The script checks whether the `--db` path itself exists. If only the index files with extensions exist, the script falls back to BLOSUM62. It also falls back for individual sequences if the PSI-BLAST invocation raises an exception. The script skips existing `.pssm` files, so use a new output directory when switching modes.

```bash
python preprocess_folder/gen_pssm.py \
  --dataset_root "$DATA_ROOT" --out_root preprocess_folder/Evo_features \
  --mode blosum
```

UniDBind reads the first 20 scores after the position and residue symbol on each data line and stacks them in file order to form a matrix of shape `(L, 20)`. It applies `sigmoid(x) = 1 / (1 + exp(-x))` element-wise to the raw scores on load, so a raw score of zero becomes 0.5. If the file is missing, UniDBind uses an all-zero matrix. If the matrix has fewer than `L` rows, it appends zero rows after normalization. If it has more than `L` rows, it keeps the first `L`.

## Physicochemical Feature Encoding

When loading a sample, UniDBind uses the lookup table in [`preprocess/aa.py`](../preprocess/aa.py) to generate a `float32` feature array of shape `(L, 7)` on the fly.

1. Convert the sequence to uppercase and map the standard amino acids to indices 0–19 in the order `ACDEFGHIKLMNPQRSTVWY`. Use index 20 for other characters and index 21 for batch padding.
2. For each residue, look up charge, hydrophobicity (Kyte–Doolittle), polarity (Grantham), flexibility (Vihinen), volume (Zamyatnin), molecular weight, and isoelectric point (pI), in that order.
3. Standardize each column using its mean (`mean`) and population standard deviation (`std`) across the 20 standard amino acids in the lookup table. The formula is `(x - mean) / (std + 1e-8)`. Unknown residues and padding positions use seven-dimensional zero vectors.

## Secondary Structure and Solvent-Accessible Surface Area

The reference script `preprocess_folder/precompute_ss_sasa_from_pdb.py` uses `mkdssp` to extract per-residue annotations for the specified chain and sorts them by residue number and insertion code. It maps DSSP secondary structure codes H/G/I to 0, E/B to 1, and all other states to 2, then saves the result to `SS_npy/<ID>.npy`. It saves the DSSP accessibility field directly as a `float32` array of shape `(L, 1)` in `SASA_npy/<ID>.npy`. Use `--ss_root` and `--sasa_root` to specify these directories during training.
