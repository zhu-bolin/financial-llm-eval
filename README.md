# Financial Sentiment and LLM Evaluation

**Status: done (Dec 2026).** Both tracks are run. Results and caveats are below.

## Main result

Among models that run locally, fine-tuning a small transformer still wins on
this task: FinBERT reaches 95.6% test accuracy at about 9 ms per sentence. A 3B
open-source LLM gets 79.4% zero-shot. Optimizing its prompt with GEPA raises it
to 91.2%, closing about three quarters of the gap, but each prediction takes
about 62× longer than FinBERT and uses 3.5× more tokens than the zero-shot
prompt. Asking for JSON from the first call (B1-json) cuts that to about 28× and
2.0×. The change came from the retry analysis, where 80.8% of B1's test
sentences needed a second LM call, and its accuracy holds on dev (the same label
as B1 for every sentence) and on test (90.9%, one sentence fewer correct). On
OpenAI's API, gpt-5.4-mini with the one-line prompt scores highest (97.6% test)
at about $0.23 per 1,000 predictions, but its score may be inflated if
PhraseBank was in its training data, which can't be checked. The GEPA prompt
optimized for Qwen doesn't transfer to it (96.2%, below the one-line prompt).

| model | how it's adapted | test accuracy | macro F1 | p50 latency | tokens / sentence |
|---|---|---|---|---|---|
| gpt-5.4-mini (OpenAI API) | hand-written zero-shot prompt (B2, B0 prompt) | **97.6%** | **0.975** | 700 ms | 235 |
| FinBERT (110M) | fine-tuned on 1,581 labeled sentences | 95.6% | 0.946 | 9 ms | — |
| DistilBERT (66M) | fine-tuned on 1,581 labeled sentences | 94.8% | 0.939 | 6 ms | — |
| Qwen2.5-3B-Instruct | prompt optimized with GEPA (B1) | 91.2% | 0.890 | 560 ms | 1,182 |
| Qwen2.5-3B-Instruct | B1 prompt, JSON from the first call (B1-json) | 90.9% | 0.887 | 254 ms | 656 |
| Qwen2.5-3B-Instruct | hand-written zero-shot prompt (B0) | 79.4% | 0.773 | 284 ms | 334 |

Same 339-sentence test split for every row. B0 and B1 were scored on it twice, because
the first run counted tokens wrong. Their accuracy was the same both times. The local
models run on one GTX 1080. gpt-5.4-mini runs on OpenAI's API, so its latency includes
network time. Track A numbers are means over 3 seeds. Details for each track follow.

### What can be compared

- **Accuracy:** every row, because every setup answers the same 339 sentences. The exception
  is gpt-5.4-mini, which may have seen them in training.
- **Latency:** FinBERT with DistilBERT, and the three Qwen rows with each other. Qwen's
  times include a local HTTP call to Ollama, so "62×" is a rough size, not an exact ratio.
  gpt-5.4-mini's times include the network.
- **Tokens:** the three Qwen rows. gpt-5.4-mini counts tokens differently.

### How sure are these differences?

One test sentence is 0.3 points, so small gaps mean little. This table counts the sentences
where only one of the two setups is right, and tests whether that split could be chance
(exact McNemar test, worked out from the `*_preds.csv` files in `results/`). Ranges cover
the training seeds.

| comparison | only the first is right | only the second is right | p |
|---|---|---|---|
| Qwen: GEPA prompt vs. one-line prompt | 50 | 10 | < 0.001 |
| FinBERT vs. Qwen with the GEPA prompt | 19 to 25 | 6 to 8 | 0.005 to 0.015 |
| DistilBERT vs. Qwen with the GEPA prompt | 19 to 21 | 7 to 8 | 0.024 to 0.036 |
| gpt-5.4-mini vs. FinBERT | 10 to 15 | 5 to 6 | 0.08 to 0.30 |
| gpt-5.4-mini: one-line prompt vs. GEPA prompt | 7 | 2 | 0.18 |
| FinBERT vs. DistilBERT | 7 to 11 | 4 to 8 | 0.30 to 1 |

The first two gaps are clear on this test set and the third is likely. The last three could
be chance. There's no correction for making six comparisons.

## Question

For a narrow financial classification task, which works better: a small
transformer fine-tuned on labeled data, or a general open-source LLM whose
prompt is optimized automatically? And what does each cost per prediction?

## Benchmark

- **Data:** Financial PhraseBank (Malo et al., 2014). Sentences from financial
  news labeled negative, neutral or positive by annotators. This project uses `AllAgree`,
  the sentences every annotator labeled the same way: 2,259 after exact duplicates are
  removed. It's the easiest subset, so expect lower scores on the full set. Near-duplicates
  aren't removed, so some test sentences may be close to training ones.
- **Splits:** one fixed, stratified 70/15/15 train/dev/test split
  (`scripts/prepare_data.py`). Epochs and prompts are picked on dev, never on test.
- **Metrics** (`src/fineval/metrics.py`): accuracy, macro F1, invalid-output
  rate, p50 and p95 latency, and tokens per example.

## Models

| track | model | how it's adapted |
|---|---|---|
| A | small transformer (DistilBERT, FinBERT) | fine-tuned in PyTorch with Hugging Face Transformers |
| B0 | open-source instruction-tuned LLM (Qwen2.5-3B-Instruct) | hand-written zero-shot prompt (baseline) |
| B1 | same LLM | prompt optimized with GEPA in DSPy, using train and dev only |
| B2 | hosted LLM (OpenAI `gpt-5.4-mini`) | the B0 and B1 prompts, with no new optimization |

## Plan

- [x] Data loader, fixed splits, shared metrics, tests
- [x] Track A: fine-tuning script and evaluation (`scripts/train_finetune.py`)
- [x] Track B0: zero-shot LLM baseline (`scripts/run_llm.py b0`)
- [x] Track B1: DSPy program and GEPA optimization (`scripts/run_llm.py b1`)
- [x] Track B1-json: the saved B1 prompt with DSPy's JSONAdapter (`scripts/run_llm.py b1-json`)
- [x] Track B2: the B0, B1 and B1-json setups on a hosted model (`scripts/costs_b2.py` for costs)
- [x] Results table and short write-up: accuracy and F1 vs. latency and cost
- [x] Failure-mode analysis (`scripts/analyze_errors.py`)
- [x] Results files committed without sentence text (`scripts/export_results.py`)
- [x] Tests that need no GPU or LLM server, run in CI on Python 3.12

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
instruction. Nothing else was changed, but the new instruction also made the model miss
DSPy's first format more often, so more of B1's answers came from the JSON retry (80.8% of
sentences vs. 39.5%). I didn't run the one-line instruction with JSON from the first call,
so I can't say how much of the gain comes from the format.
B1's scores come from loading the saved program (`results/track_b/b1/program.json`).

| track | dev accuracy | test accuracy | test macro F1 | invalid outputs | retry rate | p50 / p95 latency | tokens / sentence |
|---|---|---|---|---|---|---|---|
| B0 zero-shot | 76.1% | 79.4% | 0.773 | 0% | 39.5% | 284 / 514 ms | 334 |
| B1 GEPA | 91.7% | 91.2% | 0.890 | 0% | 80.8% | 560 / 649 ms | 1,182 |
| B1-json (B1 prompt, JSONAdapter) | 91.7% | 90.9% | 0.887 | 0% | 0% | 254 / 282 ms | 656 |

Retry rate is the share of test sentences that needed a second LM call (below).
The other columns are test-set values except dev accuracy.

Where the latency and tokens go:

When the model's first answer can't be parsed, DSPy asks again in JSON format, so the
sentence costs a second LM call. Per-sentence calls, latency and tokens are in the
prediction files. Test-set means per sentence (`summary.json`):

| | B0 | B1 |
|---|---|---|
| sentences that needed a retry | 134 of 339 (39.5%) | 274 of 339 (80.8%) |
| latency: first attempt | 254 ms | 298 ms |
| latency: retries | 103 ms | 239 ms |
| latency: total (mean) | 357 ms | 537 ms |
| share of latency from retries | 28.8% | 44.4% |
| tokens: first attempt | 238 | 654 |
| tokens: retries | 97 | 528 |
| tokens: total | 334 | 1,182 |
| share of tokens from retries | 28.9% | 44.7% |

For B1, retries account for 44.4% of latency and 44.7% of tokens. Its first
attempt alone uses 654 tokens, 2.8× B0's first attempt, because the optimized
instruction is longer. Latency here is a mean. The tables above use p50 and p95.

B1-json: asking for JSON from the first call:

B1-json loads the same saved B1 program but sets DSPy's JSONAdapter from the start,
so the model is asked for JSON on the first call instead of after a failed parse.
There was no new GEPA run, and dev and test were each scored once. GEPA optimized the
instruction under DSPy's default adapter, so the instruction was not tuned for this
format. In DSPy 3.5 that default is XMLAdapter, a ChatAdapter subclass that asks again
in JSON when it can't parse a reply. B0 and B1 use it too.

On test, no sentence needed a retry (B1: 80.8%). Tokens per sentence fell from 1,182
to 656, about the size of B1's first attempt alone (654). p50 latency fell from 560 ms
to 254 ms and p95 from 649 ms to 282 ms, which puts B1-json's p50 below B0's (284 ms).
Dev accuracy stayed at 91.7%, with the same label for every dev sentence. Test accuracy
went from 91.2% to 90.9%, one sentence fewer correct (308 vs. 309 of 339). Three test
sentences got a different label: B1-json got one right that B1 missed, and missed two
that B1 got right.

How B1 was optimized:

- **GEPA** proposes new instructions by having a "reflection" model read
  mistakes on small batches of train sentences. It keeps the candidates that
  score best on dev.
- **Reflection model:** the same Qwen2.5-3B, so the run was free and fully local.
- **Budget:** 4,000 scored predictions, 65 iterations, 56 minutes on the GTX 1080.
- **Result:** dev accuracy went from 76.1% to 91.7%. The final instruction is saved in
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
- **Temperature 0 is not fully deterministic here.** Across repeated B0 runs the test
  predictions matched, but one dev sentence got a different label.

## Track B2: hosted model

The same three setups on a hosted model, OpenAI's `gpt-5.4-mini` (snapshot
`gpt-5.4-mini-2026-03-17`), with no new GEPA run: B0's hand-written instruction, B1's
saved instruction, and B1 with the JSONAdapter. Dev and test were each scored once, one
sentence at a time, with reasoning effort "none". GPT-5-family models accept only their
default temperature, so unlike the Qwen runs these are not at temperature 0. Prices are
OpenAI's Standard tier, checked on 2026-12-18 (`results/track_b2/pricing.json`): $0.75
per 1M input tokens and $4.50 per 1M output tokens.

| setup | dev accuracy | test accuracy | test macro F1 | retry rate | p50 / p95 latency | tokens / sentence | $ / 1,000 predictions |
|---|---|---|---|---|---|---|---|
| B0 instruction | 96.2% | 97.6% | 0.975 | 0% | 700 / 986 ms | 235 | $0.23 |
| B1 instruction (GEPA, optimized for Qwen) | 95.9% | 96.2% | 0.962 | 0% | 717 / 902 ms | 636 | $0.53 |
| B1 instruction, JSONAdapter | 95.9% | 95.9% | 0.959 | 0% | 717 / 926 ms | 685 | $0.57 |

Test-set values except dev accuracy. Latency includes the network round trip to
OpenAI's API, so it is not comparable with the local runs.

The GEPA prompt gave no gain here. On this model the B1 instruction scores a little below
the one-line B0 instruction: 96.2% vs. 97.6% on test (326 vs. 331 of 339) and 95.9% vs.
96.2% on dev (one sentence). On test it fixed 2 of B0's errors and added 7, mostly
neutral sentences labeled positive (9 vs. 4). That's too few to call it worse, but it does
cost more than twice as much. No setup needed a retry, so the
JSONAdapter has nothing to remove here: it uses 685 tokens per sentence instead of 636
and scores one test sentence lower.

Cost follows prompt length. The B1 instruction costs $0.53 per 1,000 predictions against
$0.23 for B0. At the same prices, Qwen's token counts would cost $0.30 (B0), $0.96 (B1)
and $0.53 (B1-json) per 1,000 predictions; B1's figure is the highest because of Qwen's
retries. Qwen's tokenizer is not OpenAI's, so those figures are approximate
(`results/track_b2/costs.csv`, from `scripts/costs_b2.py`).

Caveats: B0 on this model scores above FinBERT's 95.6%, but the gap is within noise on this
test set. Financial PhraseBank has also been public since 2014 and may be in the model's
training data, which can't be checked from outside. It is one run per setup at the default
temperature.

## Failure modes

Errors on the 339 test sentences for three models: FinBERT, the zero-shot LLM (B0)
and the GEPA-optimized LLM (B1). FinBERT is seed 2. Its test accuracy (95.6%) is the
median of the three seeds and equals the 3-seed mean. Output files are in
`results/analysis/` (`scripts/analyze_errors.py`).

![Confusion matrices for FinBERT, B0 and B1 on the test split](results/analysis/confusion_matrices.png)

Errors by gold and predicted label (`confusions.csv`):

| gold → predicted | FinBERT | B0 | B1 |
|---|---|---|---|
| neutral → positive | 7 | 30 | 3 |
| positive → neutral | 2 | 13 | 14 |
| neutral → negative | 3 | 17 | 7 |
| positive → negative | 3 | 6 | 5 |
| negative → neutral | 0 | 4 | 1 |
| **all errors** | **15** | **70** | **30** |

No model labeled a negative sentence positive.

What the counts show:

- **B0 errs mostly on neutral sentences.** 47 of its 70 errors are neutral sentences
  labeled positive (30) or negative (17). Its neutral recall is 77.4%.
- **The GEPA prompt fixes most of those.** Neutral → positive falls from 30 to 3, and
  neutral → negative from 17 to 7. Neutral recall rises to 95.2%. B1 gets right 50
  sentences that B0 got wrong, and gets wrong 10 that B0 got right.
- **Positive → neutral did not improve.** It is 13 for B0 and 14 for B1, and positive
  recall is 77.9% for both. It is now B1's largest error type, 14 of its 30 errors.
- **Both LLM prompts over-predict negative.** Negative recall is high (91.1% for B0,
  97.8% for B1), but negative precision is lower (64.1% and 78.6%).
- **FinBERT's errors vary by seed.** Its largest error type is also neutral → positive
  (7 of 15). Only 5 of seed 2's 15 errors are also wrong in seeds 0 and 1
  (`finbert_seeds.csv`).

How the errors overlap (`error_overlap.csv`):

| sentences that are… | count |
|---|---|
| wrong for FinBERT, B0 and B1 | 7 |
| wrong for both B0 and B1, right for FinBERT | 13 |
| wrong for B0, right for B1 | 50 |
| wrong for B1, right for B0 | 10 |
| wrong for FinBERT, right for both B0 and B1 | 7 |

Retries by outcome (`retries.csv`): test sentences that needed a second LM call.

| model | right label | wrong label | all |
|---|---|---|---|
| B0 | 120 of 269 (44.6%) | 14 of 70 (20.0%) | 134 of 339 (39.5%) |
| B1 | 248 of 309 (80.3%) | 26 of 30 (86.7%) | 274 of 339 (80.8%) |

For B0, sentences it got wrong needed a retry less often (20.0%) than ones it got
right (44.6%). For B1 the rates are close (86.7% and 80.3%).

Examples: the two shortest sentences in each group, as tokenized in the dataset.

| group | sentence | gold | FinBERT | B0 | B1 |
|---|---|---|---|---|---|
| all wrong | It is necessary to strengthen the company 's operations , however . | neutral | positive | negative | negative |
| all wrong | The mill 's raw material need will increase by 100,000 m3 of wood . | neutral | positive | negative | negative |
| both LLMs wrong | \` Nordic infrastructure construction is one of our strategic growth areas . | neutral | neutral | positive | positive |
| both LLMs wrong | A total of $ 78 million will be invested in the project . | neutral | neutral | positive | positive |
| fixed by GEPA | \`\` This could be us . | neutral | neutral | positive | neutral |
| fixed by GEPA | The contract is worth some EUR 1 million . | neutral | neutral | positive | neutral |
| broken by GEPA | Viking Line manages well with its current ferries . | positive | neutral | positive | neutral |
| broken by GEPA | The company is well positioned in Brazil and Uruguay . | positive | positive | positive | neutral |
| FinBERT only | Okmetic revised its 2010 financial outlook based on its order book . | neutral | negative | neutral | neutral |
| FinBERT only | The optimization of the steel components heating process will reduce the energy consumption . | positive | negative | positive | positive |

Example sentences are from Financial PhraseBank (Malo et al., 2014), CC BY-NC-SA 3.0.

## Results files

The README's numbers come from these files in `results/`:

- `track_a/<model>/seed<k>.json` and `summary.json`: metrics per seed and the 3-seed summary.
- `track_b/<track>/summary.json`: B0, B1 and B1-json metrics on dev and test, and
  the instruction each one used.
- `track_b/b1/program.json`: the saved DSPy program with the optimized instruction.
- `track_b2/<setup>/summary.json`: the hosted-model runs. `track_b2/pricing.json` holds
  the prices and the date they were checked; `track_b2/costs.csv` the cost per 1,000 predictions.
- `*_preds.csv`: one prediction per row of the split. LLM files also hold the
  sentence's LM calls, latency and tokens, for the first attempt and in total.
- `analysis/`: the failure-mode files above.

Prediction files hold `test_idx` (or `dev_idx`), `label` and `pred`, without the
sentence text, because Financial PhraseBank is CC BY-NC-SA 3.0. The index is a row
number in `data/splits/test.csv` (or `dev.csv`), which `scripts/prepare_data.py`
rebuilds from the original release. The training and LLM scripts write the text
too, so run `python scripts/export_results.py` before committing new results. A
test fails if a prediction file still contains text. GEPA logs and run logs are not
committed.

## Setup

The Financial PhraseBank download is not committed (license: CC BY-NC-SA 3.0).
Put the original release folder in `data/`, then:

```bash
pip install -e ".[all]"
python scripts/prepare_data.py data/FinancialPhraseBank-v1.0/Sentences_AllAgree.txt
pytest -q
python scripts/train_finetune.py                                      # DistilBERT, seeds 0 1 2
python scripts/train_finetune.py --model yiyanghkust/finbert-pretrain  # FinBERT
```

`.[all]` installs every extra. To install only some, list them, for example
`pip install -e ".[llm,dev]"`. The extras are `train` (torch, transformers), `llm`
(dspy), `analysis` (matplotlib) and `dev` (pytest). `pip install -r requirements.txt`
does the same as `.[all]`. The tests need no GPU, LLM server or data download. CI
runs them on Python 3.12 without torch (`.github/workflows/tests.yml`).

Per-seed metrics, test predictions and a summary go to `results/track_a/<model>/`.
For an NVIDIA GPU, install the CUDA build of PyTorch first (see pytorch.org);
otherwise training runs on CPU, more slowly.

Track B needs [Ollama](https://ollama.com) running locally:

```bash
ollama pull qwen2.5:3b-instruct
python scripts/run_llm.py b0                           # zero-shot, a few minutes
python scripts/run_llm.py b1 --max-metric-calls 4000   # GEPA, about an hour on a GTX 1080
python scripts/run_llm.py b1-json                      # saved B1 program with JSONAdapter, a few minutes
```

Track B2 needs an OpenAI API key in the `OPENAI_API_KEY` environment variable. The three
runs cost about $1 and take about 25 minutes:

```bash
python scripts/run_llm.py b0      --model openai/gpt-5.4-mini --out results/track_b2
python scripts/run_llm.py b1      --model openai/gpt-5.4-mini --out results/track_b2 --program results/track_b/b1/program.json
python scripts/run_llm.py b1-json --model openai/gpt-5.4-mini --out results/track_b2
python scripts/costs_b2.py
```

Results go to `results/track_b/<track>/`. For B1 that includes the optimized
program and the GEPA logs.

After a run, strip the sentence text and redo the analysis:

```bash
python scripts/export_results.py
python scripts/analyze_errors.py   # prints the example sentences; needs data/splits/
```

### Demo

`scripts/demo.py` classifies sentences you type, with the same program and LM settings
as the evaluation. For each sentence it prints the label, the number of LM calls (marked
"(retried)" when DSPy had to ask again), latency and tokens. An empty line quits.

```bash
python scripts/demo.py                 # B0 prompt, local Qwen via Ollama
python scripts/demo.py --b1            # B1 prompt from results/track_b/b1/program.json
python scripts/demo.py --b1 --json     # B1 prompt with the JSONAdapter (B1-json)
python scripts/demo.py --openai        # gpt-5.4-mini as in track B2; needs OPENAI_API_KEY
python scripts/demo.py --b1 --show     # also print the prompt and reply of every LM call
```

The flags combine, for example `--openai --b1 --json`. Without `--openai` the demo needs
Ollama running with `qwen2.5:3b-instruct` pulled.
