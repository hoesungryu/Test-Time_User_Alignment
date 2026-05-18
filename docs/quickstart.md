# Quickstart

The public release ships the **core PGBC method** (`pgbc/calibration.py`) and a **self-contained demo** that reproduces a 7-method × 5-K comparison on a bundled MHS slice (CC-BY-4.0) without a GPU. The full data-loading + foundation-model sweep that produced Tables 1–3 of the paper is available from the corresponding author on request.

> **Note on iNews.** iNews (`pitehu/inews`) is gated and its license explicitly prohibits re-identification, commercial use, political profiling, and sharing data with third parties. We therefore do **not** redistribute any iNews data in this release; to reproduce iNews results, obtain access yourself via HuggingFace and run the full pipeline.

## 1. Install

```bash
git clone https://github.com/your-org/pgbc.git
cd pgbc/release
pip install -r requirements.txt
```

CPU is sufficient for the demo. A GPU is only required if you re-run foundation-model inference yourself.

## 2. Run the demo

```bash
python -m examples.compare_methods                   # all K ∈ {1,3,5,7,9}
python -m examples.compare_methods --K 1 5 9         # subset
```

Expected output: see [`../examples/README.md`](../examples/README.md).

## 3. Reproducing the full grid

The full pipeline (download → preprocess → FM-stats → train → aggregate) covers 3 datasets × 4 foundation models × 5 K values and takes ~5–7 h on a single 80 GB GPU. Source available on request — contact hoesungryu@gmail.com.

For each dataset the following data access is required:

- **DICES** (Google Research, public, CC-BY-4.0)
- **iNews** (HuggingFace `pitehu/inews`, **gated** — requires `INEWS_TOKEN`)
- **MHS** (HuggingFace `ucberkeley-dlab/measuring-hate-speech`, CC-BY-4.0)

Split parameters (seed = 42, 64/16/20 by item or annotator) are documented in [`data_splits.md`](data_splits.md).
