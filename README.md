# LLM Hallucination Detection

**Finds the sentences in an AI-generated answer that its source document does not support, and
shows the passage to check.** It runs on an ordinary laptop, without a GPU or a paid API.

**[Try the demo online](https://hallucination-detection-nli.streamlit.app)**. If the app is asleep, wake it with the button on the page; it may then
take a few minutes to start.

An AI assistant can read a document and still add things that the document never says. This
project compares six ways to catch those sentences, from simple word overlap to a fine-tuned
Transformer. Results on 5,612 sentences from 875 answers that were never used for training or
tuning:

| Method | Precision | Recall | F1 (95% CI) | PR-AUC | AUROC | Answer F1 (95% CI) | Answer AUROC |
|---|---|---|---|---|---|---|---|
| M0 Always "supported" | 0.000 | 0.000 | 0.000 | 0.065 | 0.500 | 0.000 | 0.500 |
| M1 Word overlap (baseline) | 0.295 | 0.358 | 0.323 (0.26–0.39) | 0.273 | 0.808 | 0.485 (0.42–0.54) | 0.780 |
| M2 Sentence embeddings | 0.112 | 0.551 | 0.187 (0.13–0.25) | 0.097 | 0.675 | 0.361 (0.31–0.42) | 0.649 |
| M3 Pretrained NLI | 0.189 | 0.482 | 0.272 (0.22–0.32) | 0.170 | 0.785 | 0.413 (0.36–0.46) | 0.756 |
| M4 M1 to M3 combined | 0.362 | 0.645 | 0.464 (0.39–0.53) | 0.392 | 0.877 | 0.531 (0.46–0.59) | 0.845 |
| **M5 Fine-tuned NLI** | **0.488** | **0.603** | **0.539 (0.46–0.61)** | **0.513** | **0.907** | **0.605 (0.53–0.67)** | **0.884** |

The first five columns score single sentences and the last two whole answers. Precision is the
share of alerts that are right, recall is the share of unsupported sentences found, and F1
combines the two. PR-AUC and AUROC measure how well a method ranks sentences by risk.

<p align="center">
  <img src="docs/demo.png" width="640" alt="The demo marks two invented claims in an answer about clove tea and shows the risk and source passage of each sentence">
</p>

## Key findings

- **Fine-tuning made the difference.** Training the same small model on this task raised its
  PR-AUC from 0.170 to 0.513. M5 is 0.121 above M4 (95% interval 0.038 to 0.203).
- **It helps a reviewer, but does not replace one.** M5 finds 219 of the 363 unsupported
  sentences, and 49% of its 449 alerts are right.
- **Simple word overlap beat the pretrained models used as they are.** Embeddings (M2) say whether two texts are
  about the same thing, not whether one proves the other. The pretrained NLI model (M3) raises
  alerts on harmless lines such as "The passages do not say".
- **Contradictions are the weak spot.** M5 finds 64% of evident additions, but only 4 of 30
  evident contradictions.
- **Accuracy is misleading here.** M0 has an accuracy of 0.935, against 0.933 for M5, yet it
  never finds a single unsupported sentence.
- **The skill only partly transfers.** On summaries, without retraining, M5's F1 falls to 0.307.

## How it works

```mermaid
flowchart LR
    A[Source document] --> B[Chunks of up to<br>120 words]
    C[AI answer] --> D[Sentences]
    B --> E[Find the 3 closest chunks<br>MiniLM embeddings]
    D --> E
    E --> F[Do they support the sentence?<br>Fine-tuned NLI model]
    F --> G[Calibrated risk<br>and verdict]
    E --> H[Pick the passage to show<br>Original NLI model]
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

The models were chosen to be small enough for a laptop CPU. An answer gets the score of its most
suspicious sentence.

## Example predictions

Real sentences from the test set. [More examples](results/error_examples.md), with their sources.

| Sentence written by an AI | Truth | M5 says | Why |
|---|---|---|---|
| Pour two cups of hot water into a bowl and add two tablespoons of salt. | Unsupported | ✅ Unsupported | The salt bath is in the source, but "two tablespoons" was invented. |
| Trauma, cuts, scrapes, insect bites, burns, needle puncture wounds, and even surgical incisions and procedures may serve as sources of infection. | Supported | ✅ Supported | A faithful rewording. |
| The first known reference to the Gemini constellation was in Aristotle's Meteorologica, around 300 years ago. | Unsupported | ❌ Supported | The source says 300 years BC. |
| Snowfall is non-existent. | Supported | ❌ Unsupported | The source says "Snowfall is 0 inches". |

## Try the demo

Use it [online](https://hallucination-detection-nli.streamlit.app), or run it on your own computer, where your texts stay private. You need
Python 3.11.

```bash
git clone https://github.com/lara-taan/hallucination-detection.git
cd hallucination-detection
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:7860>. The first start downloads the three models, about 680 MB in
total. The page runs only on your computer, and the texts you paste are not kept.

The fine-tuned model (M5) is published on the
[Hugging Face Hub](https://huggingface.co/larataan/hallucination-detection-nli). Please use it only
for non-commercial research, because its training passages come from MS MARCO.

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
- **Cleaning.** 167 refused or cut-off answers were removed from the QA data, using the dataset's
  own quality labels. The official test questions were kept.
- **Labels.** A sentence is unsupported if it overlaps a marked part. "Unsupported" means "not
  in the document", not "false": 857 of the 3,898 unsupported QA sentences were judged true in the
  real world by the annotators.
- **Chunks.** The longest chunk has 195 tokens, below the 256-token limit of the embedding model.
- **Usage terms.** RAGTruth is released under the MIT licence. Its QA passages come from
  [MS MARCO](https://microsoft.github.io/msmarco/), which is intended for non-commercial research
  only, so check those terms before reusing the data or a model trained on it.

`python -m scripts.download_data` downloads one fixed version and verifies its checksums. The
[notebook](notebooks/analysis.ipynb) explores the data.

## Results in detail

All settings and thresholds were chosen on validation and
[frozen in a commit](results/frozen_choices.json) before the test set was scored, once. Intervals
come from 1,000 bootstrap samples of whole questions. M5's F1 fell from 0.593 on validation to
0.539 on test, partly because the test set has fewer unsupported sentences to find.

![Precision-recall curves on the test set](results/figures/test_precision_recall.png)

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

### What each choice contributes (validation)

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

### Where M5 goes wrong

On the test set, M5 missed 144 unsupported sentences and raised 230 false alarms. A random 30 of each were read
and sorted by hand:

| Missed (30 read) | Count | | False alarms (30 read) | Count |
|---|---|---|---|---|
| `needs_context` | 8 | | `paraphrase` | 13 |
| `plausible_addition` | 8 | | `not_in_source` | 9 |
| `label_questionable` | 5 | | `no_checkable_claim` | 5 |
| `small_detail` | 4 | | `evidence_not_retrieved` | 2 |
| `wrong_citation` | 3 | | `evidence_spread` | 1 |
| `wrong_number` | 1 | | | |
| `false_denial` | 1 | | | |

- **It judges one sentence at a time,** so it misses errors that only show in context.
- **It never sees passage numbers,** so it cannot notice a fact credited to the wrong passage.
- **Some labels are debatable,** in both directions. The scores above keep every label as it is.

An AI assistant assigned these categories; [the notes](annotations/README.md) define each one.
M5's results by hallucination type and by the LLM that wrote the answer are in
[this chart](results/figures/m5_errors_by_group.png).

### Can its confidence be trusted?

M5's raw scores were too high, so they are corrected on validation data (Platt scaling). On the test
set, the calibration error (ECE) falls from 0.055 to 0.018 and the Brier score from 0.062 to 0.043.
Lower is better for both.

If a person reviews the 10% least certain sentences, the share of wrong verdicts among the rest
falls from 6.7% to 2.5%. Review mostly removes false alarms: even at 20%, the reviewer sees only
71 of the 144 missed sentences.

![Error rate as more sentences are reviewed by a person](results/figures/human_review.png)

### Does it work on another task?

The same detectors, without any retraining, on summaries (sentence level):

| Method | AUROC, QA | AUROC, Summary | Change (95% CI) | F1, QA | F1, Summary |
|---|---|---|---|---|---|
| M1 Word overlap (baseline) | 0.808 | 0.692 | −0.116 (−0.169 to −0.063) | 0.323 | 0.159 |
| M2 Sentence embeddings | 0.675 | 0.588 | −0.087 (−0.135 to −0.034) | 0.187 | 0.124 |
| M3 Pretrained NLI | 0.785 | 0.729 | −0.056 (−0.106 to −0.004) | 0.272 | 0.187 |
| M4 M1 to M3 combined | 0.877 | 0.761 | −0.116 (−0.163 to −0.068) | 0.464 | 0.226 |
| **M5 Fine-tuned NLI** | **0.907** | **0.802** | **−0.105 (−0.155 to −0.051)** | **0.539** | **0.307** |

Only partly. M5 finds 120 of 259 unsupported summary sentences. Two likely reasons are longer
sources, of which it reads only three chunks, and more contradictions. Its probabilities do not
transfer either: it predicts an average risk of 10.3%, but the real rate is 5.2%.

## Reproduce the experiments

Every step reads its settings from [config.yaml](config.yaml), where the random seed is 42. Results
go to `results/`. All steps run on a CPU except the fine-tuning.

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

Interrupted runs resume where they stopped. Run the tests with `python -m pytest`; one of them
checks the numbers in this README against `results/`.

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

## Project structure

```
app.py          Demo for this computer (Gradio)
online/         Online demo (Streamlit Community Cloud)
config.yaml     Seed, paths, model versions and settings
src/            Data, features, models, detector and metrics
scripts/        One script per step of the experiments
notebooks/      Data exploration and Colab fine-tuning
tests/          Labels, split leakage, metrics, demo and README numbers
annotations/    Error categories assigned by reading
examples/       Texts used in the demo
docs/           Demo screenshot and model description
results/        Metrics (JSON), example predictions and figures
```

## Limitations

- About half of the alerts are false, and about 4 in 10 unsupported sentences are missed.
- Contradictions, wrong numbers and wrong citations often go unnoticed.
- It was trained on English answers to questions and is weaker on summaries. Other languages and
  types of text were not tested.
- M5 reads only three chunks, so it can miss evidence in long documents.
- The sentence splitter uses simple rules and makes some mistakes.
- The passage shown is a place to start checking, not a proof.

## AI assistance

This project was built with substantial help from an AI assistant, Claude (Anthropic), through Claude
Code. Claude wrote most of the code and text, ran the experiments and assigned the error categories.
The author set the requirements and approved each step. All reported metrics were computed by the code
in this repository.

## Licence and credits

The code is released under the [MIT licence](LICENSE). The quoted examples come from RAGTruth (MIT,
© 2023 Particle Media) and the sources it is built on, which keep their own terms.

- **Dataset:** Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy
  Retrieval-Augmented Language Models*, ACL 2024.
- **Models:** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and
  [nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall), both Apache 2.0.