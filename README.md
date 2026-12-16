# Financial Sentiment and LLM Evaluation

**Status: done (Dec 2026).** Both tracks are run. Results and caveats are below.

## Main result

Fine-tuning a small transformer still wins on this task: FinBERT reaches 95.6%
test accuracy at about 9 ms per sentence. A 3B open-source LLM gets 79.4%
zero-shot. Optimizing its prompt with GEPA raises it to 91.2%, closing about
three quarters of the gap, but each prediction takes about 60× longer than
FinBERT and uses 2.7× more tokens than the zero-shot prompt.

| model | how it's adapted | test accuracy | macro F1 | p50 latency | tokens / sentence |
|---|---|---|---|---|---|
| FinBERT (110M) | fine-tuned on 1,581 labeled sentences | **95.6%** | **0.946** | 9 ms | — |
| DistilBERT (66M) | fine-tuned on 1,581 labeled sentences | 94.8% | 0.939 | 6 ms | — |
| Qwen2.5-3B-Instruct | prompt optimized with GEPA (B1) | 91.2% | 0.890 | 533 ms | 656 |
| Qwen2.5-3B-Instruct | hand-written zero-shot prompt (B0) | 79.4% | 0.773 | 272 ms | 239 |

Same 339-sentence test split for every row, scored once. All models run on one
GTX 1080. Track A numbers are means over 3 seeds. Details for each track follow.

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
| B0 | open-source instruction-tuned LLM (Qwen2.5-3B-Instruct) | hand-written zero-shot prompt (baseline) |
| B1 | same LLM | prompt optimized with GEPA in DSPy, using train and dev only |

## Plan

- [x] Data loader, fixed splits, shared metrics, tests
- [x] Track A: fine-tuning script and evaluation (`scripts/train_finetune.py`)
- [x] Track B0: zero-shot LLM baseline (`scripts/run_llm.py b0`)
- [x] Track B1: DSPy program and GEPA optimization (`scripts/run_llm.py b1`)
- [x] Results table and short write-up: accuracy and F1 vs. latency and cost

## Track A: fine-tuned transformers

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

## Track B: prompted LLM

The LLM is Qwen2.5-3B-Instruct served locally by Ollama, at temperature 0. B0
and B1 are the same DSPy program (`src/fineval/llm.py`). B0 uses a one-line
hand-written instruction. B1 is that program after GEPA rewrote the
instruction. So the gap between them comes from prompt optimization alone.

| track | dev accuracy | test accuracy | test macro F1 | invalid outputs | p50 / p95 latency | tokens / sentence |
|---|---|---|---|---|---|---|
| B0 zero-shot | 76.4% | 79.4% | 0.773 | 0% | 272 / 502 ms | 239 |
| B1 GEPA | 91.7% | 91.2% | 0.890 | 0% | 533 / 618 ms | 656 |

How B1 was optimized:

- **GEPA** proposes new instructions by having a "reflection" model read
  mistakes on small batches of train sentences. It keeps the candidates that
  score best on dev.
- **Reflection model:** the same Qwen2.5-3B, so the run was free and fully local.
- **Budget:** 4,000 scored predictions, 65 iterations, 56 minutes on the GTX 1080.
- **Result:** dev accuracy went from 76.4% to 91.7%. The final instruction is saved in
  `results/track_b/b1/program.json`.

Caveats:

- **One GEPA run.** It used one seed, so there is no spread across runs as there is for
  Track A. A second run could land a few points higher or lower.
- **The dev score is optimistic.** GEPA picked the prompt on dev. The test score is the
  clean one, and it is close (91.2% vs. 91.7%).
- **The prompt quotes training sentences.** The optimized instruction includes two example
  sentences, and both come from train. None are from test.
- **A weak reflection model.** The instruction it wrote is long and includes some irrelevant
  advice (for example about EUR vs. USD). A stronger reflection model would likely write a
  tighter prompt, and might score higher.
- **Latency isn't measured the same way.** LLM latency includes Ollama's HTTP round trip.
  Track A runs in the same process. The order of magnitude still holds.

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

Track B needs [Ollama](https://ollama.com) running locally:

```bash
ollama pull qwen2.5:3b-instruct
python scripts/run_llm.py b0                           # zero-shot, a few minutes
python scripts/run_llm.py b1 --max-metric-calls 4000   # GEPA, about an hour on a GTX 1080
```

Results go to `results/track_b/<track>/`. For B1 that includes the optimized
program and the GEPA logs.
