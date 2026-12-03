# Reproducing *LLM-Generated Passphrases That Are Secure and Easy to Remember* + small-model extension

Tuan Minh Duong, Duc Long Nguyen

Reproduction of Li, Geiping, Goldblum, Saha & Goldstein, *LLM-Generated Passphrases That Are Secure and Easy to Remember*, Findings of NAACL 2025 ([paper](https://aclanthology.org/2025.findings-naacl.290/), [authors' code](https://github.com/JieSLi/LLM-passphrase)), extended to three models under 4B parameters (Llama-3.2-1B, Llama-3.2-3B, Qwen2.5-3B).

The authors' repository is the reference implementation. This repo contains our own batched, KV-cached re-implementation of their sampler (prompts, red list, top-q/top-p order and bit accounting are ported from `prompt_manager.py`, `pw_utils.py`, `main_create_red_list.py` and `main_sample.py`), the experiment driver, the analysis code and our raw outputs.

## Repository layout

| Path | Contents |
| --- | --- |
| `notebook/passphrase_reproduction.ipynb` | Kaggle notebook that runs **every** experiment (R1, R2, R3, extension, uniform baseline) and the summary analysis |
| `notebook/build_nb.py` | Script that generates the notebook |
| `analysis/make_report_figures.py` | Regenerates all report figures from `results/` (CPU only) |
| `analysis/report_stats.py` | Lexical statistics used in the report (bits/word, type-token ratio, word-initial bit share, exemplar copy rate) |
| `results/` | Our full run: one `.jsonl` per model × condition (per-token bits, seeds, timing, memory), `summary_full.csv`, `generations_flat_full.csv`, `manual_audit.csv`, `run_meta_full.json` |
| `report/` | LaTeX source of the final report (ACL template) |

## 1. Run the experiments (Kaggle, GPU)

1. Create a Kaggle notebook and upload `notebook/passphrase_reproduction.ipynb` (*File → Import Notebook*).
2. *Settings*: **Accelerator → GPU T4 x2**, **Internet → On**.
3. *Add-ons → Secrets*: add `HF_TOKEN`, a Hugging Face token from an account that has accepted the **Meta Llama 3** and **Llama 3.2** licences (Mistral and Qwen are ungated).
4. **Pilot** (≈ a few minutes): leave `RUN_MODE = "pilot"` (32 samples per condition) and *Run All*. Check the throughput printout and the top-q unit test.
5. **Full run**: set `RUN_MODE = "full"` and `SMOKE = False`, restart the kernel, then *Save Version → Save & Run All (Commit)*. Outputs appear under `/kaggle/working/results/`.
6. **If one session is not enough** (12-hour limit): set `MODELS_TO_RUN` to a subset, attach the previous version's output as a dataset and set `PREVIOUS_RESULTS_DIR` to its `results` folder. Finished conditions are skipped automatically (one `.jsonl` per condition).

Configuration used in the report: fp16, batch size 32, ≤ 50 new tokens, base seed 100, vocabulary restriction on, 128 samples per condition. Model revisions are pinned in the notebook:

| Model | Commit |
| --- | --- |
| mistralai/Mistral-7B-Instruct-v0.2 | `63a8b081895390a26e140280378bc85ec8bce07a` |
| meta-llama/Meta-Llama-3-8B-Instruct | `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |
| meta-llama/Llama-3.2-1B-Instruct | `9213176726f574b556790deb65791e0c5aa438b6` |
| meta-llama/Llama-3.2-3B-Instruct | `0cb88a4f764b7a12671c53f0838cd831a0843b95` |
| Qwen/Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |

Troubleshooting: a CUDA *device-side assert* leaves the kernel unusable — restart it. (The notebook clamps truncated probabilities to ≥ 0, which fixed the assert we hit in `torch.multinomial`.)

## 2. Reproduce the report's figures and tables (CPU)

```bash
pip install pandas numpy matplotlib
python analysis/make_report_figures.py --results results --out report/figures
python analysis/report_stats.py --results results
```

To use a fresh Kaggle run instead of ours, download `/kaggle/working/results/` and pass it as `--results`.

## 3. Build the report

Upload `report/` to Overleaf (or run `latexmk -pdf main.tex` in `report/`). `acl.sty` and `acl_natbib.bst` are from [acl-org/acl-style-files](https://github.com/acl-org/acl-style-files).

## Experiments

| ID | Models | Prompt | T | top-p | q |
| --- | --- | --- | --- | --- | --- |
| R1 | Mistral-7B, Llama-3-8B | direct vs. 6 base examples | 1.0 | 1.0 | 0 |
| R2 | Mistral-7B, Llama-3-8B | 6 low- vs. 6 high-entropy examples | 1.0 | 1.0 | 0 |
| R3 | all five | 6 base examples | 1.2 | 0.95 | 0, 0.20, 0.35 |
| Baseline | — | 4 uniform dictionary words (59.4 bits) | — | — | — |

## Deviations from the original code

KV-cache decoding; softmax/truncation in fp32; Llama-3-8B in fp16 (T4 has no fast bf16); added special tokens red-listed; NLTK `words` ∪ WordNet as the dictionary (the original ships none); vocabulary restriction on for all conditions. See Section 3 of the report.

## Licence and credit

Prompts, exemplars and the decoding rules come from the authors' MIT-licensed code. Model weights are subject to their own licences.
