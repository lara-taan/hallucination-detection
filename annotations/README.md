# Hand-assigned error categories

These files hold judgements, not model output. An AI assistant (Claude) read each
sentence next to its source document and assigned one category. Another reader may
disagree on some of them.

- `error_categories.csv`: a random sample of 30 missed and 30 falsely flagged test sentences
- `missed_contradictions.csv`: every contradiction that M5 missed on test
- `examples.csv`: the sentences shown in `results/error_examples.md`, picked for clarity

`scripts/error_analysis.py` checks the sentence IDs and counts the categories.

| Error | Category | Meaning |
|---|---|---|
| missed | `plausible_addition` | A whole new claim that fits the topic |
| missed | `needs_context` | Looks fine alone; wrong only because of the question or the lines around it |
| missed | `small_detail` | Mostly supported, with a few invented words |
| missed | `wrong_number` | A number or date that differs from the source |
| missed | `wrong_citation` | Right content, credited to the wrong passage |
| missed | `false_denial` | Says the source lacks something that it contains |
| missed | `wrong_fact` | Another conflict with the source (contradictions file only) |
| missed | `label_questionable` | The source seems to support the sentence |
| false alarm | `paraphrase` | Supported, in different words |
| false alarm | `not_in_source` | Labelled supported, but the source does not seem to say it |
| false alarm | `no_checkable_claim` | Heading, introduction or general advice |
| false alarm | `evidence_not_retrieved` | The support is in a chunk that M5 was not given |
| false alarm | `evidence_spread` | The support must be pieced together from several passages |
