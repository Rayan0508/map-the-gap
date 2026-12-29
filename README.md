# Map-the-Gap: Selecting Synthetic Training Images with Fixed Real Centres

Official implementation for reproducing all experiments, ablations, controlled follow-up studies, tables (Tables 1–3 and Supplementary Tables S2–S19), and figures (Figures 1–2 and Graphical Abstract) in **"Map-the-Gap: Selecting synthetic training images with fixed real centres"**.

---

## 1. Repository Layout

- `src/`: Core selector library (`select_lib.py`, `baselines.py`, `clf.py`, `common.py`), dataset preparation (`prepare_datasets.py`), diffusion pool synthesis (`generate.py`, `gen_real.py`, `merge_gen.py`), feature and CLIP score extraction (`features.py`, `clip_gen.py`, `clip_zeroshot.py`), main evaluation drivers (`run_syn.py`, `run_text.py`, `finetune.py`, `mechanism_r.py`), statistical aggregation (`analyze_syn.py`, `analyze_abl_syn.py`, `bootstrap_regret.py`), and automated LaTeX table builders (`make_tables_prl.py`, `make_supp_tables.py`).
- `experiments/text/`: One-step SD-Turbo text-only pool generation (`generate_text.py`).
- `experiments/roles_and_overlap/`: Real-image role controls (`role_inputs.py`, `role_methods.py`, `role_archive.py`, `role_select.py`, `role_score.py`, `role_report.py`, `bootstrap_roles.py`) and exact/pHash/DINOv2 overlap screening (`audit_reserve.py`, `exact_sensitivity.py`, `reserve_screen.py`, `screen_candidates.py`, `refit.py`, `summarize_overlap.py`).
- `experiments/transfer_and_source/`: Frozen DINOv2 ViT-S/14 transfer (`extract.py`, `choose.py`, `evaluate.py`, `shards.py`, `bootstrap_transfer.py`), DINOv2 five-real classifier agreement (`agreement.py`), ten-start $k$-means checks (`restarts.py`, `assess_starts.py`), matched two-way Same/Other source controls (`crossover.py`, `assess_source.py`, `check_pixels.py`, `dtd_sensitivity.py`, `assess_extra.py`), and text-only CLIP gate sensitivity (`gate.py`, `assess.py`).
- `experiments/paired_and_external/`: Paired unedited source originals versus selected edits (`diagnostic.py`, `matched.py`, `paired.py`), CIFAR-10.1 v6 evaluation (`external_feat.py`, `external.py`, `evaluate_external.py`), and single-thread CPU timing (`time_mtg.py`).
- `experiments/aircraft/`: Separate 100-class FGVC-Aircraft 2013b evaluation (`air_config.py`, `prepare_air.py`, `duplicates.py`, `choose_air.py`, `audit_choices.py`, `score_air.py`, `summarize_air.py`, `metric_sensitivity.py`).
- `figures/`: Reproducible scripts for Figure 1 (`extract_fig1_case.py`, `make_fig1.py`, plus `archived_case/case10.npz` 50D coordinates for instant CPU geometry verification), Figure 2 (`make_fig2.py`), and the Graphical Abstract (`make_graphical_abstract.py`).
- `scripts/download_models.py`: Downloads the upstream pretrained weight snapshots into `models/`, pre-caches the pinned `timm` vision backbone revisions, and verifies all 23 recorded model SHA-256 digests against `environment_versions.json` plus complete SD-Turbo fp16 component presence.
- `environment_versions.json`: Reference Python/CUDA runtime versions, 14 core ML/scientific package versions, and 27 SHA-256 file digests recorded on the RTX 4090 Linux workstation (8 files under `models/clip-b16/`, 13 files under `models/sd15/` including `feature_extractor/preprocessor_config.json`, 2 pinned `timm` backbone snapshots, and 4 FGVC-Aircraft archive/manifest files; `models/sd-turbo` fp16 components are checked for file completeness by `download_models.py`).

---

## 2. Environment and Pretrained Models

Python 3.11 with PyTorch 2.6.0 (CUDA 12.4) and NumPy 2.0+ is required. Install dependencies with `uv` (activating `.venv` afterwards or prefixing commands with `uv run`) or `pip`:

```bash
uv sync
source .venv/bin/activate
```

or

```bash
pip install -r requirements.txt
```

Download the pretrained weights (`openai/clip-vit-base-patch16` to `models/clip-b16`, `stable-diffusion-v1-5/stable-diffusion-v1-5` fp16 to `models/sd15`, `stabilityai/sd-turbo` fp16 to `models/sd-turbo`, plus `timm` `resnet50` and `vit_small_patch14_dinov2.lvd142m`) without re-serialising upstream weight files:

```bash
python scripts/download_models.py --verify-checksums
```

---

## 3. Dataset Preparation

Prepare the six exploratory benchmarks (`cifar10`, `cifar100`, `pets`, `eurosat`, `dtd`, `food101`) and `cifar101` (CIFAR-10.1 v6) into `data/`. Raw archives placed under `data/raw/` are used automatically; if absent, `torchvision.datasets` and official mirrors download them automatically:

```bash
PYTHONPATH=src python src/prepare_datasets.py cifar10 cifar100 pets eurosat dtd food101 cifar101
```

For FGVC-Aircraft 2013b, place `fgvc-aircraft-2013b.tar.gz` under `data/raw/` and run:

```bash
python experiments/aircraft/prepare_air.py
```

---

## 4. Pool Generation, Features, and CLIP Scores

Extract frozen ResNet-50 features for the real datasets:

```bash
PYTHONPATH=src python src/features.py real
for task in eurosat pets dtd food101 cifar100; do
  PYTHONPATH=src python src/features.py realtask "$task"
done
```

Generate the two Stable Diffusion v1-5 edited pools (`strength=0.35`, `guidance=6.0`, 30 steps) and extract their ResNet-50 features and zero-shot CLIP ViT-B/16 probabilities:

```bash
for task in cifar10 eurosat pets dtd food101 cifar100; do
  PYTHONPATH=src python src/generate.py "$task" --variants 2 --shard 0/1
  PYTHONPATH=src python src/merge_gen.py "$task" gen 1
  PYTHONPATH=src python src/features.py gen "$task" gen
  PYTHONPATH=src python src/clip_gen.py "$task" --dirs gen
  PYTHONPATH=src python src/clip_zeroshot.py "$task"
done
```

Generate the single SD-Turbo edited pool (`--variants 1`, evaluated on `eurosat`, `pets`, `dtd` in Section 4.4 and Table S9):

```bash
for task in eurosat pets dtd; do
  PYTHONPATH=src python src/generate.py "$task" --model turbo --variants 1 --shard 0/1
  PYTHONPATH=src python src/merge_gen.py "$task" gen_turbo 1
  PYTHONPATH=src python src/features.py gen "$task" gen_turbo
  PYTHONPATH=src python src/clip_gen.py "$task" --dirs gen_turbo
done
```

Generate self-edited real training image pools on `pets` and `dtd` (`strength=0.5`, 10 edits per image, Section 4.5 and Table S13):

```bash
for task in pets dtd; do
  PYTHONPATH=src python src/gen_real.py "$task" --seeds 0-19 --k 10 --strength 0.5 --shard 0/1
  PYTHONPATH=src python src/merge_gen.py "$task" genreal_s0.5 1
  PYTHONPATH=src python src/features.py gen "$task" genreal_s0.5
  PYTHONPATH=src python src/clip_gen.py "$task" --dirs genreal_s0.5
done
```

Generate one-step SD-Turbo text-only pools on `pets` and `dtd` (stored under `cache/<task>/gen_text`, Section 4.5 and Table S13 note):

```bash
python experiments/text/generate_text.py
for task in pets dtd; do
  PYTHONPATH=src python src/features.py gen "$task" gen_text
  PYTHONPATH=src python src/clip_gen.py "$task" --dirs gen_text
done
```

---

## 5. Main Six-Task Experiments, Ablations, and Generalisation Checks

Method identifiers in the codebase correspond to paper names as follows:

| Code Identifier | Paper Method Name |
| --- | --- |
| `mtg_k` | **Map-the-Gap (MtG)** |
| `mtg_r` | MtG-max (farthest-first with CLIP + density filters) |
| `mtg` | Farthest-first $k$-centre (unfiltered) |
| `clipfilter` | CLIP ranking |
| `conf` | Classifier confidence |
| `erm` | Real images only |
| `all` | All edits + real images |
| `kmed_nogap` | Greedy $k$-median without fixed real centres (same PCA and CLIP filter) |
| `kmed_notrim` | No CLIP filter (fixed real centres retained) |
| `kmed_c05` / `kmed_c20` | Exclude 5% / Exclude 20% |
| `kmed_r` | CLIP + density filters (under greedy $k$-median) |

Note on reruns and sharding: `run_syn.py`, `run_text.py`, and `finetune.py` atomically update records per completed `(seed, pool, method, budget)` key in the target JSONL file, so serial reruns (including partial `--only` or `--methods` updates) do not duplicate records or delete unrelated methods. Do not point concurrent processes at the same output JSONL file simultaneously (parallelise across tasks or distinct `--tag` values instead). When changing pool generation settings, remove stale `cache/<task>/` subdirectories as well as `results/`.

Run the primary five-real-images-per-class benchmark (Table 1, Table S2, Figure 2, Graphical Abstract) and the default-support benchmark (Table S18, Table S2):

```bash
for task in cifar10 eurosat pets dtd food101 cifar100; do
  PYTHONPATH=src python src/run_syn.py "$task" --n_real 5 --no_cv --seeds 0-19 --tag syn5_p0
  PYTHONPATH=src python src/run_syn.py "$task" --seeds 0-19 --tag syn_p0
done
```

Run the objective and gate ablations (Table 2, Table S19):

```bash
for task in cifar10 eurosat pets dtd food101 cifar100; do
  PYTHONPATH=src python src/run_syn.py "$task" --n_real 5 --no_cv --only mtg_k,kmed_nogap,kmed_notrim --seeds 0-19 --tag synabl5
  PYTHONPATH=src python src/run_syn.py "$task" --no_cv --only kmed_nogap,kmed_notrim,kmed_r,kmed_c05,kmed_c20 --seeds 0-19 --tag synabl
done
```

Run SD-Turbo editing evaluation (Table S9), 30-epoch ResNet-50 fine-tuning across all eight ranked selectors plus `mtg_r` and `erm` (Tables S9–S10), text-only SD-Turbo evaluation (Table S13 note), and candidate diagnostics (Table S11):

```bash
for task in eurosat pets dtd; do
  PYTHONPATH=src python src/run_syn.py "$task" --gen gen_turbo --seeds 0-19 --tag synturbo_p0
done

for task in pets dtd food101; do
  PYTHONPATH=src python src/finetune.py "$task" --budget 10 --syn --seeds 0-9 --tag ftsyn_p0
  PYTHONPATH=src python src/finetune.py "$task" --budget 10 --syn --n_real 5 --seeds 0-9 --tag ftsyn5_p0
done
PYTHONPATH=src python src/finetune.py eurosat --budget 25 --syn --seeds 0-9 --tag ftsyn_p0
PYTHONPATH=src python src/finetune.py eurosat --budget 25 --syn --n_real 5 --seeds 0-9 --tag ftsyn5_p0

for task in pets dtd; do
  PYTHONPATH=src python src/run_text.py "$task" --n_real 5 --seeds 0-19 --tag prompt5 --only random,kmeans,herding,mtg_k,kmed_nogap,kmed_notrim,clipfilter,all --no_cv
done

PYTHONPATH=src python src/mechanism_r.py cifar10 eurosat pets dtd food101 cifar100 --syn
```

Aggregate summary JSONs:

```bash
PYTHONPATH=src python src/analyze_syn.py --tag syn_p0 --out syn_analysis.json
PYTHONPATH=src python src/analyze_syn.py --tag syn5_p0 --out syn5_analysis.json
PYTHONPATH=src python src/analyze_abl_syn.py
PYTHONPATH=src python src/bootstrap_regret.py
```

---

## 6. Controlled Follow-Up Studies

### 6.1 Exact Pixel Overlap Audit and Real-Image Role Controls (Table 2A, Tables S5–S6)

Run `audit_reserve.py` first to record exact pixel-overlap metadata (`reserve_overlap.json`) and exact duplicate-free test masks (`keep_<task>.npy`), followed by the five real-image role controls:

```bash
python experiments/roles_and_overlap/audit_reserve.py
for task in cifar10 eurosat pets dtd food101 cifar100; do
  python experiments/roles_and_overlap/role_select.py "$task" 0 20
done
for task in cifar10 eurosat pets dtd food101 cifar100; do
  python experiments/roles_and_overlap/role_score.py "$task" 0 20
done
python experiments/roles_and_overlap/role_report.py
```

### 6.2 DINOv2 Transfer, Ten-Start k-Means, and Two-Way Source Controls (Tables S4, S5, S7, S13)

```bash
python experiments/transfer_and_source/extract.py cifar10 eurosat pets dtd food101 cifar100
for task in cifar10 eurosat pets dtd food101 cifar100; do
  python experiments/transfer_and_source/choose.py "$task"
  python experiments/transfer_and_source/evaluate.py "$task"
  python experiments/transfer_and_source/agreement.py "$task"
  python experiments/transfer_and_source/restarts.py "$task" 0
  python experiments/transfer_and_source/restarts.py "$task" 10
done
for task in pets dtd; do
  for start in 0 5 10 15; do
    python experiments/transfer_and_source/crossover.py "$task" "$start"
    python experiments/transfer_and_source/gate.py "$task" "$start"
  done
done
for start in 0 5 10 15; do
  python experiments/transfer_and_source/dtd_sensitivity.py dtd "$start"
done
python experiments/transfer_and_source/check_pixels.py
python experiments/transfer_and_source/assess.py
python experiments/transfer_and_source/bootstrap_transfer.py
python experiments/transfer_and_source/assess_starts.py
python experiments/transfer_and_source/assess_source.py
python experiments/transfer_and_source/assess_extra.py
python experiments/roles_and_overlap/bootstrap_roles.py
```

### 6.3 Paired Source Originals, CIFAR-10.1 v6, and Single-Thread CPU Timing (Tables S8, S12, S19, Section 3)

```bash
for task in cifar10 eurosat pets dtd food101 cifar100; do
  python experiments/paired_and_external/diagnostic.py "$task"
  python experiments/paired_and_external/matched.py "$task"
done
python experiments/paired_and_external/paired.py

python experiments/paired_and_external/external_feat.py
for start in 0 5 10 15; do
  python experiments/paired_and_external/external.py "$start" "$((start + 4))"
done
python experiments/paired_and_external/evaluate_external.py
python experiments/paired_and_external/time_mtg.py
```

### 6.4 Exact-Duplicate and Perceptual-Hash / DINOv2 Near-Duplicate Screening (Section S7, Tables S16–S17)

Reproduce the Section S7 exact-match test-set and shared-source sensitivity checks (`clean_<task>.jsonl` and `reserve_screen.csv`) as well as the broader perceptual-hash and DINOv2 near-duplicate screening (`near_screen.csv` for Tables S16–S17):

```bash
for task in cifar10 eurosat pets dtd food101 cifar100; do
  python experiments/roles_and_overlap/exact_sensitivity.py "$task"
  python experiments/roles_and_overlap/screen_candidates.py "$task"
  python experiments/roles_and_overlap/refit.py select "$task" 0 20
  python experiments/roles_and_overlap/refit.py score "$task" 0 20
done
python experiments/roles_and_overlap/reserve_screen.py
python experiments/roles_and_overlap/summarize_overlap.py
```

---

## 7. Separate 100-Class FGVC-Aircraft Test (Section 4.6, Section S6, Table 3, Tables S14–S15)

```bash
for k in 0 1 2 3 4; do
  python experiments/aircraft/air_config.py generate aircraft --variants 2 --shard "$k/5" --strength 0.35 --bs 8
done
python experiments/aircraft/air_config.py merge_gen aircraft gen 5
python experiments/aircraft/air_config.py features realtask aircraft
python experiments/aircraft/air_config.py features gen aircraft gen
python experiments/aircraft/air_config.py clip_gen aircraft --dirs gen
python experiments/aircraft/duplicates.py
python experiments/aircraft/choose_air.py $(seq 0 19)
python experiments/aircraft/audit_choices.py $(seq 0 19)
python experiments/aircraft/score_air.py $(seq 0 19)
python experiments/aircraft/summarize_air.py
python experiments/aircraft/metric_sensitivity.py
```

---

## 8. Reproducing Paper Tables and Figures

Generate all 21 numerical LaTeX table bodies—writing `prl_main.tex` (Table 1), `prl_abl.tex` (Table 2), `prl_air.tex` (Table 3), and `full_default.tex` (Supplementary Table S18) into `results/tables/`, and the remaining 17 supplementary tables (Tables S2–S17 and S19) into `results/tables_supplement/`—with automatic completeness checks across draws, pools, budgets, and methods:

```bash
PYTHONPATH=src python src/make_tables_prl.py
```

Extract the Figure 1 Food-101 (`dumplings`, draw 0, pool 0) case from `data/food101.npz` and `cache/food101/gen` and render `Figure_1.pdf`, `Figure_2.pdf`, and `GraphicalAbstract.pdf` into `figures/output/` (if GPU diffusion outputs are not yet generated locally, `python figures/make_fig1.py --archived-geometry` verifies the archived 50D geometry from `figures/archived_case/case10.npz` on CPU and renders a placeholder-thumbnail check diagram):

```bash
python figures/extract_fig1_case.py
python figures/make_fig1.py
python figures/make_fig2.py
python figures/make_graphical_abstract.py
```
