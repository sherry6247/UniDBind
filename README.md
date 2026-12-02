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

## Contact

If you have any questions or suggestions, please feel free to contact us or raise an issue in this repository.
