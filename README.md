# Financial Sentiment and LLM Evaluation

**Status: in progress (Dec 2026).** Data loading, fixed splits, shared metrics
and Track A (fine-tuned transformers) are done. The LLM tracks are next.

## Question

For a narrow financial classification task, which works better: a small
transformer fine-tuned on labeled data, or a general open-source LLM whose
prompt is optimized automatically? And what does each cost per prediction?

## Benchmark

- **Data:** Financial PhraseBank (Malo et al., 2014). Sentences from financial
  news labeled negative, neutral or positive by annotators. Starts with the
  `AllAgree` subset (about 2.3K sentences).
- **Splits:** one fixed, stratified 70/15/15 train/dev/test split
  (`scripts/prepare_data.py`). Prompt optimization may only see train and dev.
  Test is used once per final model.
- **Metrics** (`src/fineval/metrics.py`): accuracy, macro F1, invalid-output
  rate, p50 and p95 latency, and tokens per example.

## Models

| track | model | how it's adapted |
|---|---|---|
| A | small transformer (DistilBERT, FinBERT) | fine-tuned in PyTorch with Hugging Face Transformers |
| B0 | open-source instruction-tuned LLM | hand-written zero-shot prompt (baseline) |
| B1 | same LLM | prompt optimized with GEPA in DSPy, using train and dev only |

## Plan

- [x] Data loader, fixed splits, shared metrics, tests
- [x] Track A: fine-tuning script and evaluation (`scripts/train_finetune.py`)
- [ ] Track B0: zero-shot LLM baseline
- [ ] Track B1: DSPy program and GEPA optimization
- [ ] Results table and short write-up: accuracy and F1 vs. latency and cost

## Results so far: Track A

Test split of `AllAgree` (339 sentences), mean ± std over 3 seeds. Each seed
keeps the epoch with the best dev macro F1, then scores test once. Latency is
one sentence at a time on a GTX 1080.

| model | accuracy | macro F1 | p50 latency | p95 latency | train time |
|---|---|---|---|---|---|
| DistilBERT (`distilbert-base-uncased`, 66M params) | 94.8 ± 0.2% | 0.939 ± 0.004 | 6.0 ms | 7.3 ms | 42 s |
| FinBERT (`yiyanghkust/finbert-pretrain`, 110M params) | 95.6 ± 0.6% | 0.946 ± 0.004 | 9.1 ms | 10.8 ms | 71 s |

Settings: 4 epochs, AdamW, lr 3e-5, batch 16, linear warmup over 10% of steps.

FinBERT here is BERT pretrained on financial text but **not** fine-tuned on
Financial PhraseBank. The more common `ProsusAI/finbert` was trained on this
dataset, so its test scores would be inflated, and it isn't used.

The FinBERT edge is small: 0.8 points of accuracy is about 3 of 339 test
sentences. With this few test sentences it is suggestive, not conclusive.

## Setup

The Financial PhraseBank download is not committed (license: CC BY-NC-SA 3.0).
Put the original release folder in `data/`, then:

```bash
pip install -r requirements.txt
python scripts/prepare_data.py data/FinancialPhraseBank-v1.0/Sentences_AllAgree.txt
pytest -q
python scripts/train_finetune.py                                      # DistilBERT, seeds 0 1 2
python scripts/train_finetune.py --model yiyanghkust/finbert-pretrain  # FinBERT
```

Per-seed metrics, test predictions and a summary go to `results/track_a/<model>/`.
For an NVIDIA GPU, install the CUDA build of PyTorch first (see pytorch.org);
otherwise training runs on CPU, more slowly.
