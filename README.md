# Plan B: aligning a SMILES encoder with a sequence encoder

PeptideCLM-2 (`aaronfeller/peptideclm-2-mlm-small`, SMILES) is trained so that its vector of a natural peptide points to the vector that the
frozen PepBERT-large (`dzjxzyd/PepBERT-large-UniParc`, letters) gives for the same peptide. Specification: `spec/peptide-lm-v3-plan-b.md` and
`spec/peptide-lm-v3-eval.md` (28 December 2026). Everything that was measured is in `results/`; the reports are in Chinese:
`results/final_report.md` (one to two pages), `results/premise_check.md` (was the idea right?), `results/residue_experiment.md` (the better way), `results/G1_report.md` (half-way report).

## Results

PepBenchmark (ICLR 2026, arXiv 2604.10531), 31 data sets, five splits each, 595 fine-tuning runs. ROC-AUC times 100, higher is better; MAE, lower is better.
Rows marked "paper" are copied from the paper.

| model | input | 22 natural classification sets, AUC | 4 natural regression sets, MAE | 4 modified-peptide classification sets, AUC | nc-cpp_pampa, MAE |
|---|---|---|---|---|---|
| B0: PeptideCLM-2 as published | SMILES | 77.3 | 0.530 | 95.3 | 0.658 |
| **B1: aligned with PepBERT** | SMILES | 79.1 | 0.525 | 95.6 | 0.653 |
| B1-noRet: aligned, without the retention loss | SMILES | 79.4 | 0.522 | 96.0 | 0.628 |
| P: PepBERT-large | letters | 80.8 | 0.512 | | |
| random forest on ECFP6 (paper) | fingerprint | 79.2 | 0.555 | 95.9 | 0.649 |
| ESM2-8M (paper) | letters | 80.3 | 0.503 | | |
| ChemBERTa (paper) | SMILES | 73.2 | 0.562 | 89.1 | 0.712 |

1. **Alignment closes about half of the gap** between the SMILES model and PepBERT on natural peptides (+1.8±0.4 AUC, 19 of 22 data sets), mostly on small data sets.
2. **Modified peptides neither lose nor clearly gain**, and the vectors of the two encoders are not interchangeable (a probe loses 7 to 8 AUC when it is moved to the other encoder).
3. **The knowledge is useful for modified peptides, but SMILES is the wrong way to pass it on.** PepBERT that simply reads the natural-analogue sequence of a modified peptide
   reaches MAE 0.606 on `nc-cpp_pampa` (three seeds per split), better than the random forest (0.647), B0 (0.671), B1 (0.658) and B1-noRet (0.630), all of which see the modifications.
   Without pretraining the same network gets 0.655. Any new model for modified peptides should beat 0.606 first.
4. **The four modified-peptide classification sets cannot rank models.** A C-terminal amide alone gives an AUC of about 85 to 90, and `fasta.csv` of these sets gives the label away
   (the amide is written as a final `X` for positives only).

5. **PepBERT with one extra vector per residue that describes the real monomer** (D, N-methyl, ring closure, chemistry) is the only single model that is near the top in both tests
   on `nc-cpp_pampa`. It does not beat letters alone on the benchmark's split, but it does where the same sequence carries other modifications:

   | model | `ecfp_split`, MAE (new sequences) | `random_split`, MAE (known sequences, other modifications) |
   |---|---|---|
   | **PepBERT + residue vectors** | 0.601±0.012 | 0.298±0.018 |
   | PepBERT, letters only | 0.606±0.030 | 0.452±0.010 |
   | B1-noRet | 0.630±0.019 | 0.311±0.023 |
   | random forest on ECFP6 | 0.647±0.004 | 0.358±0.006 |

## Folders

| folder | content |
|---|---|
| `data/` | `fetch_columns.py` (SMILES column of the PeptideCLM-2 pretraining data), `prepare_pairs.py`, `embed_pairs.py`, `prepare_retention.py`, `overlap.py`, checks |
| `model/` | `clm2.py` (PeptideCLM-2, same weights and maths as published, faster), `pepbert.py`, `align.py` (projection heads, temperature, loss) |
| `train/` | `batches.py` (CPU side of a step), `train_align.py` |
| `diag/` | `prepare_diag.py`, `diagnostics.py` (E1 to E4), `modification_probe.py`, and the extra analyses named under "Result files" |
| `eval/` | `run_bench.py` (fine-tuning), `probe.py` (row B-X), `collect.py` (long table, summary, paired comparisons), `final_tables.py` (tables in the paper's layout; `paper_baselines.csv` holds the paper's numbers), `check_*.py` (alignment checks) |
| `configs/` | one file per run: `B1`, `B1-noRet`, `B1-noHard` |
| `scripts/` | `chain.sh` (everything up to decision point G1), `bench.sh`, `env.sh` (switches TF32 off), `fp32_checks.sh` (alignment checks and P row in real FP32), `repeats.sh`, `premise.sh` (controls for modified peptides), `pull_results.sh` and `collect_for_git.sh` (run on Sonic) |
| `tests/` | encoders against the published models, mutants and modified peptides, the rule that keeps benchmark molecules out of training |

## Rebuild from nothing

The machine needs `/workspace/planb` with `third_party/` (PepBenchmark `2fdb732`, PepBERT-large `9a64450`, PeptideCLM-2 `6b9708d`, HELM-BERT `790c35e`),
`hf/` (the three published models; PeptideCLM-2 at Hugging Face revision `7fe899df4d9753224aefa955ed0cf859d181e693`), `data/PepBenchData`, `data/pairs_raw`, `data/uniparc` and a Python 3.11 environment `venv/`
(versions in `results/logs/pip_freeze.txt`). Another root folder can be set with `PLANB_ROOT`. Then, inside `code/`:

```
python data/fetch_columns.py lipids; python data/fetch_columns.py small_molecules; python data/fetch_columns.py peptides
python data/prepare_pairs.py; python data/embed_pairs.py; python data/prepare_retention.py; python diag/prepare_diag.py
python -m pytest tests
scripts/run_official_checks.sh; scripts/fp32_checks.sh; python eval/check_alignment.py   # check_alignment.py also reads the first round, which ran with TF32
scripts/chain.sh                                                                         # up to decision point G1
scripts/bench.sh s2 3 --models B0 B1 B1-noRet --datasets all --precision bf16; DET=1 scripts/bench.sh p2 2 --models P --datasets natural --precision fp32   # stage 2
python eval/collect.py; python -m eval.final_tables
```

A training run that was interrupted continues from its last checkpoint when the same command is given again. The content of a batch depends only on
the seed and the step number.

## Result files

`results/pepbench_long.csv` has the columns agreed in the evaluation rules: one row per run and metric. `roc-auc` and `pr-auc` are multiplied by 100.
`model_tag`: `P`, `B0`, `B1`, `B1-noRet`, `B-X` (probes on frozen vectors, `input_mode` says fitted on what and tested on what, `protocol` is `probe`)
and `rule` (any modification means positive; `input_mode` `rule`). `results/runs/<model>/<data set>__<split>.npz` keeps labels and predictions of every run.

`final_report.md` (Chinese) answers the plan's questions Q1 to Q3; `final_tables.md` has every data set in the layout of the paper's tables 2, 3 and 4, the
paired comparisons and B-X; `G1_report.md` has the diagnostics E1 to E4 and the overlap with pretraining data. Extra analyses: `diag/gain_vs_gap.py` (which data
sets gain), `diag/gain_by_overlap.py` (test peptides inside and outside the alignment data), `eval/repeats.py` (three runs per split on the quick subset),
`diag/modified_premise.py` and `diag/modified_retrieval.py` (`premise_check.md`),
`eval/run_residue.py`, `data/monomers.py` and `diag/residue_report.py` (`residue_experiment.md`; started with `scripts/residue_final.sh 1e-2`).

**Not in this repository:** the weights (127 MB per model, more than GitHub takes in one file) and the prepared alignment data (can be rebuilt).
PepBenchmark has no licence, and the `.npz` files hold its labels, so keep the repository private or remove them before making it public.

## Things to know

- The NVIDIA container sets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, so "FP32" is silently reduced precision unless `scripts/env.sh` is sourced. `run_bench.py` and
  `check_official.py` now stop in that case. The runs of B0, B1 and B1-noRet in Q10 are bf16 with a TF32 head, those of the other 21 data sets bf16 with an FP32 head; the effect of TF32 was at most 0.014 AUC in 25 runs of P.
- Random SMILES must be written from a molecule that was read from SMILES. Straight from `Chem.MolFromSequence`, RDKit 2025.9.6 gets a stereocentre
  wrong in more than 10 % of the random spellings; the canonical spelling is right.
- In the PeptideCLM-2 pretraining data two file names are swapped: `peptides` holds PubChem small molecules, `small_molecules` natural peptides.
- The published tokenizer turns `12` (two ring digits in a row, in every tryptophan) into `[UNK]`. It did so in pretraining too, so it is left as it is.
- One fine-tuning run on the GPU does not repeat exactly: the same code and seed moved one split by almost 6 AUC points. With
  `PLANB_DETERMINISTIC=1` most runs repeat to the last digit; the P row is run that way. Compare averages over the five splits.
