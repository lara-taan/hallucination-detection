---
license: other
license_name: non-commercial-training-data
license_link: https://microsoft.github.io/msmarco/
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: cross-encoder/nli-deberta-v3-xsmall
tags:
  - hallucination-detection
  - natural-language-inference
  - rag
---

# Hallucination detection NLI

A small model that checks whether a source text supports a sentence written by an AI. It is
[nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall), fine-tuned on
the question-answering part of [RAGTruth](https://github.com/ParticleMedia/RAGTruth). It is small
enough to run on a laptop CPU.

"Unsupported" means that the source does not say it, not that it is false.

## How to use it

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "larataan/hallucination-detection-nli"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()

source = "Cloves are a spice. For centuries, clove tea has been used to soothe abdominal pain."
sentences = ["Clove tea has long been used against stomach pain.",
             "Clove tea should not be consumed by pregnant women."]

inputs = tokenizer([source] * 2, sentences, padding=True, truncation=True, return_tensors="pt")
with torch.no_grad():
    probabilities = model(**inputs).logits.softmax(dim=1)
risk = 1 - probabilities[:, model.config.label2id["entailment"]]
print([f"{r:.3f}" for r in risk.tolist()])  # ['0.007', '0.967']
```

A sentence counts as unsupported from a risk of 0.712, the threshold chosen on validation data. The
risk ranks sentences well, but it is too high to be read as a probability. For long sources, select
the relevant passages first: the model was trained on the three chunks of up to 120 words closest to
each sentence, and reads at most 512 tokens.

## Results

On the RAGTruth QA test set (5,612 sentences from 875 answers), scored once:

| Precision | Recall | F1 (95% CI) | PR-AUC | AUROC |
|---|---|---|---|---|
| 0.488 | 0.603 | 0.539 (0.46–0.61) | 0.513 | 0.907 |

These results include the retrieval of the three closest chunks. The original model scored an F1 of
0.272 and a PR-AUC of 0.170 on the same sentences, checking up to five chunks one at a time.

## Training

29,071 sentences from 684 questions, labelled supported or unsupported. Learning rate 0.00001, batch
size 16, best checkpoint at epoch 2, with a higher weight on the rare unsupported sentences. All
choices were made on a separate validation set.

During training, supported sentences were mapped to "entailment" and the others to "not entailment",
so do not rely on the difference between "neutral" and "contradiction".

## Limits

- About half of its alerts are false, and it misses about 4 in 10 unsupported sentences.
- It misses most contradictions: it found only 4 of the 30 evident ones in the test set.
- It was trained on English answers to questions. On summaries, its F1 falls to 0.307.
- It should help a person check a text, not replace them.

## Terms of use

The original model is released under Apache 2.0 and RAGTruth under MIT. The training passages come
from MS MARCO, which is intended for non-commercial research only, so please use this model only for
non-commercial research.

This model was built with substantial help from an AI assistant, Claude (Anthropic).
