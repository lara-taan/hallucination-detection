# LLM Hallucination Detection

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.16](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers 5.27](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Live demo on Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://hallucination-detection-nli.streamlit.app)
[![Model on Hugging Face](https://img.shields.io/badge/Model-Hugging_Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/larataan/hallucination-detection-nli)
[![MIT licence](https://img.shields.io/badge/Code_licence-MIT-4C5660)](LICENSE)

**Finds the sentences in an LLM's answer that its source document does not support, gives each one a
calibrated risk score, and shows the passage to check.**

LLMs can read a document and still state things it never says. This project compares six ways to
catch those sentences, from word overlap to a fine-tuned Transformer, using human-annotated answers
from six LLMs. The final detector is small enough to run on a laptop CPU, without a paid API.

### Key results

| Sentence F1 | Sentence AUROC | Training data | Calibration error (ECE) |
|:---:|:---:|:---:|:---:|
| **0.539** | **0.907** | **29,071 sentences** | **0.055 → 0.018** |
| Word-overlap baseline: 0.323 | Word-overlap baseline: 0.808 | from 684 questions | before → after correction |

Final model (M5) on the test set: 5,612 sentences from 875 answers, never used for training or
tuning and scored once.

<p align="center">
  <a href="https://hallucination-detection-nli.streamlit.app"><img src="docs/demo_streamlit.png" width="760" alt="The Streamlit demo checks an answer about clove tea and highlights two sentences that the source document does not support"></a>
</p>

<p align="center">
  <b><a href="https://hallucination-detection-nli.streamlit.app">Try the live demo</a></b><br>
  <sub>If the app is asleep, wake it with the button on the page. It may take a few minutes to start.</sub>
</p>

## Contents

[Model comparison](#model-comparison) · [Key findings](#key-findings) · [How it works](#how-it-works) · [Example predictions](#example-predictions) ·
[Limitations](#limitations) · [Installation](#installation) · [Dataset](#dataset) · [Evaluation in detail](#evaluation-in-detail) ·
[Reproduce the experiments](#reproduce-the-experiments) · [Project structure](#project-structure) · [Licence and credits](#licence-and-credits)

## Model comparison

![F1, PR-AUC and AUROC of the six methods on the test set, with 95% intervals. The fine-tuned model M5 is first on all three](results/figures/model_comparison.png)

F1 balances precision (the share of alerts that are right) and recall (the share of unsupported
sentences found). PR-AUC and AUROC measure how well a method ranks sentences by risk.

<details>
<summary><b>Full table: precision, recall, 95% intervals and whole-answer scores</b></summary>

The first five columns score single sentences and the last two whole answers. An answer gets the
score of its most suspicious sentence.

| Method | Precision | Recall | F1 (95% CI) | PR-AUC | AUROC | Answer F1 (95% CI) | Answer AUROC |
|---|---|---|---|---|---|---|---|
| M0 Always "supported" | 0.000 | 0.000 | 0.000 | 0.065 | 0.500 | 0.000 | 0.500 |
| M1 Word overlap (baseline) | 0.295 | 0.358 | 0.323 (0.26–0.39) | 0.273 | 0.808 | 0.485 (0.42–0.54) | 0.780 |
| M2 Sentence embeddings | 0.112 | 0.551 | 0.187 (0.13–0.25) | 0.097 | 0.675 | 0.361 (0.31–0.42) | 0.649 |
| M3 Pretrained NLI | 0.189 | 0.482 | 0.272 (0.22–0.32) | 0.170 | 0.785 | 0.413 (0.36–0.46) | 0.756 |
| M4 M1 to M3 combined | 0.362 | 0.645 | 0.464 (0.39–0.53) | 0.392 | 0.877 | 0.531 (0.46–0.59) | 0.845 |
| **M5 Fine-tuned NLI** | **0.488** | **0.603** | **0.539 (0.46–0.61)** | **0.513** | **0.907** | **0.605 (0.53–0.67)** | **0.884** |

</details>

## Key findings

- **Fine-tuning made the difference.** Training the same small model on this task raised its
  PR-AUC from 0.170 to 0.513. M5 is 0.121 above M4 (95% interval 0.038 to 0.203).
- **It helps a reviewer, but does not replace one.** M5 finds 219 of the 363 unsupported
  sentences, and 49% of its 449 alerts are right.
- **Word overlap beat the pretrained models used as they are.** Embeddings (M2) say whether two
  texts are about the same thing, not whether one proves the other. The pretrained NLI model (M3)
  raises alerts on harmless lines such as "The passages do not say".
- **Contradictions are the weak spot.** M5 finds 64% of evident additions, but only 4 of 30
  evident contradictions.
- **Accuracy is misleading here.** M0 has an accuracy of 0.935, against 0.933 for M5, yet it
  never finds a single unsupported sentence.
- **The skill only partly transfers.** On summaries, without retraining, M5's F1 falls to 0.307.

## How it works

```mermaid
flowchart TB
    doc["Source document"] --> chunks["Chunks of up to 120 words"]
    ans["LLM answer"] --> sents["Sentences"]
    chunks --> retrieve["<b>1. Retrieve</b><br/>3 closest chunks per sentence<br/>MiniLM embeddings"]
    sents --> retrieve
    retrieve --> verify["<b>2. Verify</b><br/>Do the chunks support it?<br/>Fine-tuned NLI model (M5)"]
    retrieve --> cite["<b>3. Cite</b><br/>Choose the passage to show<br/>Pretrained NLI model (M3)"]
    verify --> risk["Verdict and calibrated risk"]
    cite --> passage["Passage to check"]

    classDef data fill:#f3f4f6,stroke:#9ca3af,color:#1f2937
    classDef model fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef result fill:#fce7f0,stroke:#d6538a,color:#6b1f42
    class doc,ans,chunks,sents data
    class retrieve,verify,cite model
    class risk,passage result
```

NLI (natural language inference) models read two texts and decide whether the first one supports
the second, contradicts it, or neither.

| Method | What it does |
|---|---|
| M0 | Always answers "supported". It shows what a method without any skill scores. |
| M1 | Compares wording: TF-IDF similarity, shared words, word pairs and numbers, then logistic regression. |
| M2 | Compares meaning: similarity between the sentence and its closest 50-word chunk (`all-MiniLM-L6-v2`). |
| M3 | Asks a pretrained NLI model whether any of the 5 closest chunks supports the sentence (`nli-deberta-v3-xsmall`). |
| M4 | Logistic regression on the M1, M2 and M3 features, plus two flags for sentences about the answer itself ("Here are the steps:"). |
| M5 | The M3 model fine-tuned on RAGTruth, reading the 3 closest chunks together. |

## Example predictions

Real sentences from the test set, two correct and two wrong. [More examples](results/error_examples.md),
with their sources.

| Sentence written by an AI | Truth | M5 says | Why |
|---|---|---|---|
| Pour two cups of hot water into a bowl and add two tablespoons of salt. | Unsupported | ✅ Unsupported | The salt bath is in the source, but "two tablespoons" was invented. |
| Trauma, cuts, scrapes, insect bites, burns, needle puncture wounds, and even surgical incisions and procedures may serve as sources of infection. | Supported | ✅ Supported | A faithful rewording. |
| The first known reference to the Gemini constellation was in Aristotle's Meteorologica, around 300 years ago. | Unsupported | ❌ Supported | The source says 300 years BC. |
| Snowfall is non-existent. | Supported | ❌ Unsupported | The source says "Snowfall is 0 inches". |

## Limitations

- About half of the alerts are false, and about 4 in 10 unsupported sentences are missed.
- Contradictions, wrong numbers and wrong citations often go unnoticed.
- It was trained on English answers to questions and is weaker on summaries. Other languages and
  types of text were not tested.
- M5 reads only three chunks, so it can miss evidence in long documents.
- The sentence splitter uses simple rules and makes some mistakes.
- The passage shown is a place to start checking, not a proof.

## Installation

The [online demo](https://hallucination-detection-nli.streamlit.app) needs no installation. On your own computer, your texts stay private. You
need Git and Python 3.11.

**Windows (PowerShell)**

```powershell
git clone https://github.com/lara-taan/hallucination-detection.git
cd hallucination-detection
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

**macOS and Linux**

```bash
git clone https://github.com/lara-taan/hallucination-detection.git
cd hallucination-detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:7860>. The first start downloads the three models, about 680 MB in total.

<details>
<summary><b>Platform notes</b></summary>

- **Tested on** Windows 10. The online demo runs the same detector on Linux. macOS was not tested.
- **Linux without a GPU:** run this before installing `requirements.txt`, to get the smaller CPU
  build of PyTorch: `python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu`
- **Intel Macs:** PyTorch 2.16.0 has no build for them, so use the online demo or another computer.

</details>

The fine-tuned model is published on the [Hugging Face Hub](https://huggingface.co/larataan/hallucination-detection-nli). Please use it only for
non-commercial research, because its training passages come from MS MARCO (see
[Dataset](#dataset)).

## Dataset

[RAGTruth](https://github.com/ParticleMedia/RAGTruth) (Niu et al., 2024) contains 17,790 answers
written by six LLMs from 2,965 sources, in English. People marked the parts of each answer that
the source does not support. The task is binary: is a sentence supported (0) or unsupported (1)?

The QA part has 5,934 answers to 989 questions. It is used for training and testing. Part of the
Summary data serves only as a test on another task.

| Split | Sources | Answers | Sentences | Hallucinated answers | Unsupported sentences |
|---|---|---|---|---|---|
| QA train | 684 | 3,995 | 29,071 | 32.1% | 10.3% |
| QA validation | 150 | 870 | 5,825 | 29.4% | 9.4% |
| QA test | 150 | 875 | 5,612 | 18.3% | 6.5% |
| Summary test | 150 | 900 | 4,999 | 22.7% | 5.2% |

- **No leakage.** All answers to one question stay in the same split. A search for near-identical
  passages also led to the removal of 5 training questions.
- **Labels.** A sentence is unsupported if it overlaps a marked part. "Unsupported" means "not
  in the document", not "false": 857 of the 3,898 unsupported QA sentences were judged true in the
  real world by the annotators.
- **Usage terms.** RAGTruth is released under the MIT licence. Its QA passages come from
  [MS MARCO](https://microsoft.github.io/msmarco/), which is intended for non-commercial research
  only, so check those terms before reusing the data or a model trained on it.

<details>
<summary><b>Download, cleaning and chunking</b></summary>

- **Download.** `python -m scripts.download_data` fetches one fixed version and verifies its
  checksums. The [notebook](notebooks/analysis.ipynb) explores the data.
- **Cleaning.** 167 refused or cut-off answers were removed from the QA data, using the dataset's
  own quality labels. The official test questions were kept.
- **Chunks.** The longest chunk has 195 tokens, below the 256-token limit of the embedding model.

</details>

## Evaluation in detail

All settings and thresholds were chosen on validation and
[frozen in a commit](results/frozen_choices.json) before the test set was scored, once. Intervals
come from 1,000 bootstrap samples of whole questions. M5's F1 fell from 0.593 on validation to
0.539 on test, partly because the test set has fewer unsupported sentences to find.

<details>
<summary><b>Precision-recall curves on the test set</b></summary>

![Precision-recall curves on the test set](results/figures/test_precision_recall.png)

</details>

<details>
<summary><b>Confusion matrices, accuracy and macro-F1 on the test set</b></summary>

"Found" and "Missed" count unsupported sentences (or hallucinated answers). "False alarms" and
"Correctly passed" count the supported ones. Macro-F1 is the average F1 of the two classes.

**Sentences:**

| Method | Found | Missed | False alarms | Correctly passed | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| M0 Always "supported" | 0 | 363 | 0 | 5,249 | 0.935 | 0.483 |
| M1 Word overlap (baseline) | 130 | 233 | 311 | 4,938 | 0.903 | 0.636 |
| M2 Sentence embeddings | 200 | 163 | 1,578 | 3,671 | 0.690 | 0.498 |
| M3 Pretrained NLI | 175 | 188 | 749 | 4,500 | 0.833 | 0.589 |
| M4 M1 to M3 combined | 234 | 129 | 412 | 4,837 | 0.904 | 0.705 |
| **M5 Fine-tuned NLI** | **219** | **144** | **230** | **5,019** | **0.933** | **0.752** |

**Whole answers:**

| Method | Found | Missed | False alarms | Correctly passed | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| M0 Always "supported" | 0 | 160 | 0 | 715 | 0.817 | 0.450 |
| M1 Word overlap (baseline) | 108 | 52 | 177 | 538 | 0.738 | 0.655 |
| M2 Sentence embeddings | 119 | 41 | 381 | 334 | 0.518 | 0.487 |
| M3 Pretrained NLI | 149 | 11 | 413 | 302 | 0.515 | 0.500 |
| M4 M1 to M3 combined | 136 | 24 | 216 | 499 | 0.726 | 0.669 |
| **M5 Fine-tuned NLI** | **125** | **35** | **128** | **587** | **0.814** | **0.742** |

</details>

<details>
<summary><b>Ablation, chunk settings and learning rates (validation)</b></summary>

**M4 without one feature group.** The two simple phrase flags help more than the NLI model:

| Removed | Sentence PR-AUC |
|---|---|
| Nothing (full M4) | 0.468 |
| Word overlap | 0.353 |
| Phrase flags | 0.370 |
| NLI | 0.436 |
| Embeddings | 0.467 |

**M3 by chunk size and number of chunks read** (sentence PR-AUC):

| Chunk size | 1 chunk | 3 chunks | 5 chunks |
|---|---|---|---|
| 50 words | 0.199 | 0.254 | 0.264 |
| 120 words | 0.190 | 0.262 | 0.266 |

**M5 by learning rate:**

| Learning rate | Best PR-AUC | Epoch |
|---|---|---|
| 0.00001 | 0.612 | 2 |
| 0.00003 | 0.599 | 2 |

Validation loss rises after the first epoch, a sign of overfitting, so the best checkpoint is kept
rather than the last ([training curves](results/figures/m5_training_curves.png)).

</details>

### Where M5 goes wrong

On the test set, M5 missed 144 unsupported sentences and raised 230 false alarms. Reading a random
30 of each next to their sources showed three patterns:

- **It judges one sentence at a time,** so it misses errors that only show in context.
- **It never sees passage numbers,** so it cannot notice a fact credited to the wrong passage.
- **Some labels are debatable,** in both directions. The scores above keep every label as it is.

<details>
<summary><b>Error categories and their counts</b></summary>

| Missed (30 read) | Count | | False alarms (30 read) | Count |
|---|---|---|---|---|
| `needs_context` | 8 | | `paraphrase` | 13 |
| `plausible_addition` | 8 | | `not_in_source` | 9 |
| `label_questionable` | 5 | | `no_checkable_claim` | 5 |
| `small_detail` | 4 | | `evidence_not_retrieved` | 2 |
| `wrong_citation` | 3 | | `evidence_spread` | 1 |
| `wrong_number` | 1 | | | |
| `false_denial` | 1 | | | |

The categories are judgements made in a single pass, so another reader may disagree with some.
[The notes](annotations/README.md) define each one. M5's results by hallucination type and by the
LLM that wrote the answer are in [this chart](results/figures/m5_errors_by_group.png).

</details>

### Can its confidence be trusted?

M5's raw scores were too high, so they are corrected on validation data (Platt scaling). On the test
set, the calibration error (ECE) falls from 0.055 to 0.018 and the Brier score from 0.062 to 0.043.
Lower is better for both ([reliability diagram](results/figures/m5_reliability.png)).

If a person reviews the 10% least certain sentences, the share of wrong verdicts among the rest
falls from 6.7% to 2.5%. Review mostly removes false alarms: even at 20%, the reviewer sees only
71 of the 144 missed sentences.

<details>
<summary><b>Chart: errors left after human review</b></summary>

![Error rate as more sentences are reviewed by a person](results/figures/human_review.png)

</details>

### Does it work on another task?

Only partly. The same detectors were applied to summaries without any retraining. M5 still ranks
first, but its AUROC falls from 0.907 to 0.802 and it finds 120 of 259 unsupported summary sentences.
Two likely reasons are longer sources, of which it reads only three chunks, and more contradictions.
Its probabilities do not transfer either: it predicts an average risk of 10.3%, but the real rate is
5.2%.

<details>
<summary><b>All methods on questions and on summaries (sentence level)</b></summary>

| Method | AUROC, QA | AUROC, Summary | Change (95% CI) | F1, QA | F1, Summary |
|---|---|---|---|---|---|
| M1 Word overlap (baseline) | 0.808 | 0.692 | −0.116 (−0.169 to −0.063) | 0.323 | 0.159 |
| M2 Sentence embeddings | 0.675 | 0.588 | −0.087 (−0.135 to −0.034) | 0.187 | 0.124 |
| M3 Pretrained NLI | 0.785 | 0.729 | −0.056 (−0.106 to −0.004) | 0.272 | 0.187 |
| M4 M1 to M3 combined | 0.877 | 0.761 | −0.116 (−0.163 to −0.068) | 0.464 | 0.226 |
| **M5 Fine-tuned NLI** | **0.907** | **0.802** | **−0.105 (−0.155 to −0.051)** | **0.539** | **0.307** |

</details>

## Reproduce the experiments

Every step reads its settings from [config.yaml](config.yaml), where the random seed is 42. Results
go to `results/`. All steps run on a CPU except the fine-tuning. Activate the environment first:
`.\.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS and Linux.

<details>
<summary><b>Commands for every step</b></summary>

```bash
# 1. Data (fast)
python -m scripts.download_data
python -m scripts.check_data
python -m scripts.preprocess
python -m scripts.explore
python -m scripts.token_lengths

# 2. Methods M1 to M4 on validation (run_nli and run_fusion take one to two hours each)
python -m scripts.run_baseline
python -m scripts.run_embeddings
python -m scripts.run_nli
python -m scripts.run_fusion

# 3. Fine-tuning data for M5
python -m scripts.prepare_finetuning
```

Then open [finetune_colab.ipynb](notebooks/finetune_colab.ipynb) in Google Colab with a free T4 GPU,
upload `data/processed/m5_colab.zip` when asked, and unzip the resulting `m5_output.zip` into
`models/m5/`.

```bash
# 4. Final evaluation (run_test and run_generalisation take one to two hours each)
python -m scripts.run_finetuned
python -m scripts.freeze_choices
python -m scripts.run_test
python -m scripts.error_analysis
python -m scripts.confidence_analysis
python -m scripts.run_generalisation
```

Interrupted runs resume where they stopped. `python -m scripts.plot_comparison` redraws the
comparison chart from the saved results.

</details>

<details>
<summary><b>Configuration and hardware</b></summary>

- **M1:** logistic regression with C = 10. **M4:** C = 0.01, trained on 228 random training
  questions, because scoring all of them with NLI would take hours on a CPU.
- **M5:** learning rate 0.00001, batch size 16, at most 3 epochs, weight decay 0.01, 10% warm-up,
  validation twice per epoch, early stopping after 2 checks without progress.
- **Class imbalance:** unsupported sentences count more in training. The logistic regressions use
  balanced class weights, and M5 weights them about 8.7 times more.
- **Computer:** a dual-core Intel laptop CPU with 16 GB of RAM. The NLI model checks 6.6 pairs per
  second with 120-word chunks. Fine-tuning ran on a Tesla T4.
- **Software:** Python 3.11 on Windows 10, with the exact versions in
  [requirements.txt](requirements.txt).
- **M5 weights (SHA-256):** `a9cd1853f4af8bd71c9bfe0eaa53479c204a3b51b9bb7e92828db021999d47e2`

A new fine-tuning run may give slightly different numbers. A small bug made the original run stop
half an epoch early, after its score had stopped improving. It is fixed in the notebook, but the
model was not retrained.

</details>

Run the tests with `python -m pytest`. Some of them check the numbers in this README against
`results/`.

## Project structure

```text
app.py          Demo for this computer (Gradio)
online/         Online demo (Streamlit Community Cloud)
config.yaml     Seed, paths, model versions and settings
src/            Data, features, models, detector and metrics
scripts/        One script per step of the experiments
notebooks/      Data exploration and Colab fine-tuning
tests/          Labels, split leakage, metrics, demo and README numbers
annotations/    Error categories and their definitions
examples/       Texts used in the demo
docs/           Demo screenshot and model description
results/        Metrics (JSON), example predictions and figures
```

## Licence and credits

The code is released under the [MIT licence](LICENSE). The fine-tuned weights are for non-commercial
research only. The quoted examples come from RAGTruth (MIT, © 2023 Particle Media) and the sources it
is built on, which keep their own terms.

- **Dataset:** Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy
  Retrieval-Augmented Language Models*, ACL 2024.
- **Models:** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and
  [nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall), both Apache 2.0.
