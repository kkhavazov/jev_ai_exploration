# Benchmark protocol

## Data and annotation

- Start with 30–50 reviews in one language for the pilot. Manually label against the taxonomy and note short supporting excerpts. Have a second reader independently label a subset if available. Resolve disagreements and document rule changes.
- Deduplicate reviews before splitting. Group by book so all editions and reviews of the same book stay in one split. Use a recorded seed and save the split manifest. Train an optional TF-IDF plus one-versus-rest logistic regression baseline on the training set. Tune prompts, thresholds, or classifier settings on development data. Freeze the taxonomy and settings before scoring the held-out test set.
- Keep human labels separate from model inputs. Pass the same review text to all methods. Reserve synthetic examples for smoke tests.

## Tagging conditions

| Mode | Prompt ending | Illustrative result for a three-tag taxonomy |
|---|---|---|
| selection | Select every tag supported by the review. Return a JSON array of tag IDs. | ["first_contact","space_colonization"] |
| binary | Evaluate every tag independently. Return a JSON object with one boolean per tag. | {"first_contact":true,"time_travel":false,"space_colonization":true} |
| scored | Rate the strength of evidence for each tag. Return a JSON object with one number from 0 to 1 per tag. | {"first_contact":0.95,"time_travel":0.15,"space_colonization":0.86} |

Give each condition the same tag IDs, definitions, examples if used, and review text. Request tags alone for this comparison. Test pacing and sentiment separately if requested. Within a provider, hold the exact model and shared inference settings fixed. Distinguish comparisons of prompting methods within a model from comparisons of whole systems.

For scored mode, evaluate thresholds 0.05, 0.10, …, 0.95 on development micro-F1. Break ties in favor of the higher threshold. Freeze the selected global threshold per tested system and include scores at or above it. Keep raw scores. Interpret them as judgments about evidence strength.

## Validate and report

- Reject unknown or duplicate tag IDs in list outputs. Require exactly one value per expected tag in object outputs and validate value types and score bounds. Convert valid predictions into sets before evaluation.
- Report micro precision, recall and F1, plus per-tag precision, recall, F1 and positive support. Report macro-F1 with the averaging policy stated. Use the same held-out reviews throughout and report invalid or failed predictions separately. For end-to-end F1, count failed outputs as yielding zero predicted tags and also report coverage so failures remain visible.
- Record review ID, provider, exact model/version, mode, taxonomy and prompt versions, status, predictions, raw scores where applicable, latency, retries, token counts, and cost when available. Keep unreported values as null. Use the same concurrency and retry policy. Report median and p95 end-to-end latency and cost per 1,000 attempted reviews, including retries. State the currency, pricing basis, sample size, and timing conditions. Report local runtime and training costs separately if measurable.
