# Retrieval-Augmented Generation for Evidence-Based Scientific Claim Verification

CSI4900 Honours Project, University of Ottawa, Fall 2026
Zixin Fan · Supervisor: Prof. Diana Inkpen

A two-stage pipeline on the [SciFact](https://github.com/allenai/scifact) dataset. A retriever selects the top-k abstracts from a corpus of 5,183 biomedical papers, and a large language model (LLM) returns a label (SUPPORT / CONTRADICT, or NOT ENOUGH INFO in the three-class setting) with a short explanation. All design choices were made on a validation set; the final pipeline was evaluated once on a held-out test set.

## Main results (held-out test set)

| Setting | Metric | Score |
| --- | --- | --- |
| BGE-base retrieval | Recall@3 | 0.8916 (BM25: 0.8515) |
| Claude Haiku 5.5 + BGE-base top-3 | Accuracy | 0.9194 (same as with gold evidence) |
| Llama 3.1 8B + BGE-base top-3 | Accuracy | 0.7979 |
| Three-class, Claude + BGE-base top-3 | Accuracy | 0.8176 |

With a good dense retriever, retrieval is no longer the main bottleneck; the choice of LLM matters more.

## Repository structure

```
notebooks/   six notebooks, run in the order below
src/         retrieval_eval.py: shared evaluation module used by every notebook
results/     saved rankings, metrics and every LLM output (CSV/JSON)
data/        SciFact data (see "Data")
docs/        final report and presentation slides (PDF)
```

| # | Notebook | What it does |
| --- | --- | --- |
| 1 | `scifact_exploration.ipynb` | Data split, label distribution, relevance definitions |
| 2 | `bm25_retrieval.ipynb` | BM25, parameter grid, preprocessing ablation |
| 3 | `embedding_retrieval.ipynb` | MiniLM vs BGE-base bi-encoders |
| 4 | `hybrid_retrieval.ipynb` | Reciprocal Rank Fusion of the saved rankings |
| 5 | `llm_verification.ipynb` | Claude and Llama, k = 1/3/5, gold vs retrieved evidence, three-class |
| 6 | `final_evaluation.ipynb` | Test-set protocol, run once, McNemar tests and confidence intervals |

## Setup

Tested with Python 3.13.1.

```bash
python -m venv csi4900-env
source csi4900-env/bin/activate
pip install -r requirements.txt
```

**Data.** Download the SciFact release from the [SciFact repository](https://github.com/allenai/scifact) and place `corpus.jsonl`, `claims_train.jsonl`, `claims_dev.jsonl` and `claims_test.jsonl` in `data/scifact/`. SciFact is by Wadden et al. (EMNLP 2020) and is released under CC BY-NC 2.0.

**Claude (optional).** Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your-key-here
```

**Llama (optional).** Install [Ollama](https://ollama.com), then run `ollama pull llama3.1:8b`. The model runs locally (4-bit quantized, temperature 0).

## Re-running without API calls

Every LLM answer, ranking and metric is saved in `results/`. The notebooks load these cached results when they exist, so re-running them makes **no API calls** and reproduces the reported numbers. Only a missing result file triggers a new API call.

Long runs save progress every 25 claims and resume from the last saved batch if they are interrupted.

Document embeddings (`results/embeddings/`) are not included because of their size; `embedding_retrieval.ipynb` recomputes them locally (no API cost).

## Report and slides

- Final report: [`docs/report.pdf`](docs/report.pdf)
- Presentation slides: [`docs/slides.pdf`](docs/slides.pdf)

## Acknowledgments

Thanks to Prof. Diana Inkpen for supervising this project. SciFact is by Wadden et al. (2020). Claude (Anthropic) was used as a writing and coding assistant; see the report's Acknowledgment for details.