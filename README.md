# Financial Sentiment and LLM Evaluation

**Status: in progress (Dec 2026).** Data loading, fixed splits and shared metrics
are done. The two model tracks are next.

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
| A | small transformer (DistilBERT or FinBERT) | fine-tuned in PyTorch with Hugging Face Transformers |
| B0 | open-source instruction-tuned LLM | hand-written zero-shot prompt (baseline) |
| B1 | same LLM | prompt optimized with GEPA in DSPy, using train and dev only |

## Plan

- [x] Data loader, fixed splits, shared metrics, tests
- [ ] Track A: fine-tuning script and evaluation
- [ ] Track B0: zero-shot LLM baseline
- [ ] Track B1: DSPy program and GEPA optimization
- [ ] Results table and short write-up: accuracy and F1 vs. latency and cost

## Setup

The Financial PhraseBank download is not committed (license: CC BY-NC-SA 3.0).
Put the original release folder in `data/`, then:

```bash
pip install -r requirements.txt
python scripts/prepare_data.py data/FinancialPhraseBank-v1.0/Sentences_AllAgree.txt
pytest -q
```
