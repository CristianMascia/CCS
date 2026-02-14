# Replication Package

This repository contains all the materials necessary to replicate the experiments and results presented in the paper "Assessing the Plausibility of Potential Aviation Hazards Using Causal Models".

The project is organized into three main directories:

- `code/`
- `data/`
- `results/`

Each directory is described in detail below.

---

## 📁 `code/`

This folder contains all the code used throughout the study. Specifically, it includes scripts and modules for:

- **Dataset preprocessing**  
  Cleaning, transforming, and preparing the original dataset for subsequent analysis and modeling.

- **Causal model construction**  
  Building the causal model used in the study.

- **CCS score computation**  
  Implementation of the CCS score calculation.

- **LLM fine-tuning and generation**  
  Scripts for:
  - Fine-tuning Large Language Models (LLMs)
  - Generating events using the fine-tuned and/or base models

All experiments can be reproduced by running the scripts in this directory in the appropriate order.

---

## 📁 `data/`

This folder contains all datasets and intermediate artifacts required to reproduce the experiments.

### `causal_model/`
- The final causal model produced in our study.

### `datasets/`
- The **original dataset**
- The **processed dataset**
- The datasets used for **fine-tuning**

### `events/`
- Events generated using LLMs
- Events generated randomly

### `prompts/`
- All prompts used during LLM-based generation

---

## 📁 `results/`

This folder contains all outputs produced during the experimental evaluation.

It includes:

- Results for each Research Question (RQ)
- Files used to generate plots
- Statistical analysis outputs

These files allow full verification and reproduction of the results reported in the paper.

---

## Reproducibility

To reproduce the experiments:

1. Install the required dependencies (see requirements.txt).
2. Preprocess the dataset using the scripts in `code/`.
3. Build or load the causal model.
4. Run the evaluation scripts to reproduce the results for each research question.

---
