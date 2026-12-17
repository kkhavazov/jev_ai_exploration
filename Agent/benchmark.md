# Benchmark protocol

## Select inputs and report scope

- Use the catalogue, review archive, or completed collection selected by the
  user. Script defaults are implementation defaults, not evidence that a
  dataset is appropriate for the task. Pass explicit input paths when needed;
  never silently fall back to an older or narrower collection.
- Distinguish full collection, exploratory sampling, and classifier evaluation.
  Full collection covers every listed work with the requested edition scope;
  pilot sample-size and word-count limits apply only to the pilot. Exploratory
  frequency analysis need not use the old development subset; use the requested
  scope while preserving applicable held-out reservations. Classifier tuning
  and evaluation follow the development/test rules below.
- Before inference, report the actual source paths, known eligible review and
  distinct-work counts, selected review/work counts, sampling method and seed,
  word/language filters, and split restrictions or held-out exclusions. Mark
  counts not measured as unknown; random-order English screening does not
  establish the entire English pool size. Report book concentration so a narrow
  sample is not presented as representative of the whole catalogue.
- Resolve held-out works from the manifest applicable to the selected dataset,
  not a fixed work count or a historical default path. Exclude all its `test`
  works from exploratory tuning and preserve existing reservations and split
  assignments. Check recorded prior exploratory exposure before describing
  any later evaluation as unbiased held-out testing.
- Filtered candidate catalogues can contain other genres. Disclose known
  mixed-genre content and limited review evidence when interpreting tag
  frequencies; these measurements are not verified book-genre prevalence.

## Tag frequency and overlap pilot

- For an explicitly requested catalogue-wide exploratory pilot, first run
  `python sample_candidate_reviews.py --output-dir data/tag_overlap/NEW_SAMPLE`.
  Its defaults join exact edition `book_id` values in
  `data/goodreads_books_scifi_candidates_ratio.jsonl` to the full
  `data/goodreads_reviews_dedup.json` archive. It does not expand the catalogue
  to other editions or restrict sampling to the old development works. Set
  `--catalogue` and `--archive` to the requested sources and
  `--held-out-manifest` to the applicable manifest. Its implementation default
  manifest is `data/verified_work_reviews_dedup/editions_manifest.csv`; do not
  assume that historical manifest covers a newer collection's reserved works.
  Exclude all applicable `test` works. Label this sample exploratory, not
  held-out or a new split; do not rewrite existing split assignments.
- Catalogue sampling checks all matching review IDs for conflicts, filters
  lengths inclusively, then deduplicates normalized text before sampling.
  Assign each surviving review a SHA-256 priority from the recorded seed and
  review ID. Screen language in that random order until 200 English reviews
  pass the existing language settings. This rejection-sampling procedure avoids
  screening millions of texts and does not introduce a book quota. Record the
  complete pre-language pool size and the actual language-screened count; the
  full English pool size is unknown, not the screened or accepted count.
- Save `sample.json`, `selected_reviews.jsonl`, and the SQLite audit/staging
  database together. Record complete catalogue/archive hashes, exact edition
  scope, held-out exclusions, archive and duplicate counts, language decisions,
  titles, and sampled work counts. Run inference with
  `python tag_overlap.py --sample data/tag_overlap/NEW_SAMPLE/sample.json --output-dir data/tag_overlap/NEW_RUN`.
  The prepared sample must be complete, unique, and match the CLI sampling
  settings. Use the same frozen application taxonomy/model when comparing
  sample coverage; a change in prediction frequency alone is not model improvement.
- Run `python tag_overlap.py --output-dir data/tag_overlap/NEW_RUN` for a
  tags-only development pilot using the current application taxonomy. The
  default is exactly 200 reviews sampled uniformly without replacement with
  seed 42, after filtering to 30 through 500 whitespace-delimited words,
  inclusive. The implementation defaults to the historical collection
  `data/verified_work_reviews_dedup`; pass `--data-dir` for the user's selected
  completed collection, or `--sample` for a prepared exploratory sample. Reuse the
  validated manifest and global deduplication from the benchmark loader; never
  borrow held-out reviews or change work splits. Fail if too few reviews qualify.
- Use `--dry-run` to save a selection without inference. Actual runs reuse
  `analyze_tags`, the configured strict score threshold, and exact model
  `jev-latest` unless explicitly overridden. One call per review, concurrency
  one, no retries, timeout 60 seconds. Stop after three consecutive API failures;
  retain failed attempts. New runs must use new output directories.
- Save taxonomy definitions, source hashes, selected texts/IDs/word counts,
  eligible/selected work counts, raw scores, statuses, service usage and model,
  latency, and unavailable costs as null. Checkpoint after every result.
- `frequencies.csv` uses valid predictions (including valid empty sets) as its
  denominator. Below 1.5% is strict: with 200 valid results, flag counts 0, 1,
  and 2, but not 3. Report failures and coverage separately.
- `pairs.csv` reports all pairs, their supports and shared counts, Jaccard
  overlap (both/either), and both conditional rates (both/A and both/B).
  Flag Jaccard strictly above 70% as symmetric overlap; flag either conditional
  rate strictly above 70% separately as possible nesting. Undefined rates stay
  null. A rare child always occurring with its parent does not establish that
  the two tags are interchangeable. Inspect shared review evidence and existing
  inclusion/exclusion rules before tightening definitions.
- Frequency and overlap describe this sample, not classification accuracy or
  genre-wide prevalence. Record book concentration. Keep the run's taxonomy
  frozen; save any subsequent folds/definition changes with a separate mapping
  and version. Do not present recombined old predictions as fresh inference or
  claim prompt improvements without a new evaluation. Never force a rare tag
  into a semantically unrelated neighbor solely to reach a target tag count.

## Existing Jev application benchmark

- Run `python benchmark_jev_ai.py` to reuse `analyze_tags`, `analyze_sentiment`,
  and `analyze_pacing`. Tags use the configured application taxonomy in
  `tags_scifi.json`, including its genre/subgenre labels; do not substitute the
  starter taxonomy. Pacing reuses the starter definitions. Sentiment uses the versioned five-point
  scale and independent mixed flag in `sentiment_schema.py`.
- The implementation default input is the historical collection
  `data/verified_work_reviews`; pass `--data-dir` explicitly for the user's
  selected completed collection. The default split is `dev`, and the
  default sample is up to 10 reviews per book (`work_id`, across editions).
  `--reviews-per-book N` changes this cap. Sample each work independently using
  the recorded seed and work ID, sorting review IDs first; adding another work
  does not alter the sample for an unchanged work. Books with fewer eligible
  reviews contribute all available reviews; zero-review works remain in the
  JSON selection counts. Record eligible and selected counts per work and split.
  `--limit N` instead selects a total sample; `--limit 0` selects the entire
  requested split. These options are mutually exclusive. Sampling never pulls
  reviews from another split to meet the cap. Validate the edition/work/split manifest,
  exclude invalid/conflicting IDs, deduplicate normalized text globally before
  sampling, and never reassign work splits. Empty requested splits fail clearly.
- `--dry-run` saves the selection and input audit without inference. Actual runs
  make one separate call per task per review, sequentially, with no SDK retries
  and no warmup. The requested model defaults to the application's `jev-latest`;
  record both this identifier and the model returned by the service. Source
  hashes identify the classifier prompts, runner, taxonomy, and input snapshot.
- This runner measures the existing application's configured thresholds, using
  its strict `score > threshold` rule and default 0.50. It does not tune thresholds
  or claim that they were development-optimized. This application measurement is
  distinct from the scored prompting comparison and its inclusive rule below.
- Supply human references only through `--labels`, as separate JSONL objects
  with `review_id` and optional `tags`, `sentiment`, and `pacing`. Tag labels must
  use enabled application IDs. Invalid or duplicate references fail validation;
  partial reference coverage is reported. Without references, quality is null.
  Do not use star ratings or synthetic starter tags as application ground truth.
- Save one JSON report, atomically checkpointed after every review, with raw
  scores, predictions, failures, usage, latency, metadata, input audit, sample
  manifest and summaries. Existing output paths are refused. Per-task latency
  includes the classifier and network call; review latency covers the three
  tasks, excluding checkpoint writes. p95 uses nearest rank. Total runtime also
  includes client setup and per-review persistence. Missing costs remain null.
- Human-label metrics use the labeled portion of the selected split and report
  its size and coverage. Macro-F1 averages all configured labels with undefined
  values set to zero. Failed/invalid predictions yield no predicted labels for
  end-to-end F1 and count as incorrect for accuracy. Development/training runs
  are explicitly marked as such, never presented as held-out results.

## Five-point sentiment reports

- Save sentiment predictions and references as `{"score": <integer -2 to 2>,
  "mixed": <boolean>}`. Require both values; missing values, booleans as scores,
  fractional scores, and non-boolean flags are invalid. Do not default missing
  flags to false. Both decisions share one sentiment API call: a five-way Choice
  and an independent Noul. Store raw scores as `{"score": {"-2": ..., "-1": ...,
  "0": ..., "1": ..., "2": ...}, "mixed": <probability>}`.
- Snapshot the complete `ordinal-mixed-v1` definition under `taxonomy.sentiment`,
  including its fixed threshold and tie rule; hash `sentiment_schema.py` alongside
  the classifier sources. Report schema version 1 supports both the legacy label
  dictionary and this explicitly versioned sentiment definition.
- Report joint accuracy (both score and flag correct), score accuracy and
  five-class precision/recall/F1, plus mixed-flag accuracy and binary metrics.
  Failures count as incorrect in both accuracies and supply no predicted labels.
  Mean absolute score error (0 to 4) uses only valid labeled outputs; always report
  its sample count and valid coverage. With no valid outputs, MAE is null.
- Keep historical categorical predictions and human labels intact. The app and
  notebook read each report's definitions. Run a new benchmark and relabel reviews
  for the new scale; do not infer intensity or independent mixedness from old
  categories. Imports/comparisons must not mix sentiment definition versions.
- The human form requires separate explicit choices for score and mixedness;
  neither zero nor false is preselected for an unlabeled review. Notebook charts
  show score and mixed-flag distributions separately. Neither is an accuracy metric.
- The Streamlit file picker identifies the saved sentiment version. Show score
  definitions, score predictions/probabilities in ordinal order, and the independent
  mixed decision/probability separately. Its sentiment comparison table includes
  joint and component accuracy, score macro-F1, mixed-positive precision/recall/F1,
  and MAE with its valid sample count and coverage. Historical reports keep their
  categorical form; disable current-classifier runs for those reports.

## Explore saved application runs

- `results_analysis.ipynb` reads benchmark JSON without inference. Default to
  the newest completed run configuration, then the latest compatible run per
  available split; show older incompatible runs in the inventory. Allow explicit report filenames for
  historical or partial runs. Keep dry, failed, and unreadable runs visible in
  the inventory, and distinguish planned selection from recorded results.
- Check dataset/manifest hashes, saved taxonomy, prompt hashes, provider, and
  requested model before exploring multiple reports together. Use the saved
  taxonomy and thresholds rather than current files. Keep run and work IDs in
  aggregation keys, flag repeated reviews across runs, and reject work overlap
  across splits. Friendly book titles are display labels verified against local
  catalogue edition records; IDs remain the grouping keys.
- Show prediction frequencies only over valid outputs, including valid empty
  tag sets in denominators. Show failures and coverage separately. Display saved
  quality metrics only when present; never interpret frequencies or raw scores
  as accuracy. Preserve unavailable cost/usage as missing, and disclose partial
  usage totals. Use nearest-rank p95 consistently with the runner.

## Human review app

- `review_app.py` is a local Streamlit interface over finished benchmark JSON.
  Search existing benchmark reviews by ID; do not extend/reassign the sample.
  Use the report's application tag IDs, definitions, and effective thresholds.
  Human tags need explicit confirmation (including empty sets); require explicit
  sentiment and pacing. Do not prefill human labels from model predictions.
- Store current human labels in each result's `reference` and append revision
  records to `human_evaluations`, including reviewer, timestamp, previous labels,
  notes, and whether predictions were revealed in the app session. This exposure
  flag does not certify blind annotation outside the app. Refresh quality metrics
  while preserving original predictions, latency, and initial summary.
- Store new runs/imports in `additional_evaluations` with provenance, prompt
  hashes, exact requested and returned model IDs, scores, status, usage, latency,
  and review-text hash. Reuse existing classifiers for Jev, with one call per
  task, concurrency one, retries zero, and timeout 60 seconds. Never send human
  references to the classifier. Keep API failures distinct from empty tag sets.
- Compare methods using identical labeled review IDs per task and the first
  recorded attempt per method/review, not a best retry. Include failed outputs
  in end-to-end metrics and report coverage/support. Imports must match label
  definitions, IDs, original review text, work, edition and split; ignore imported
  human references. Keep different providers/models/prompts as distinct methods.
- Writes update the selected JSON with a file lock, stale-version check, atomic
  replacement, and an original-byte backup in `.history/<report-name>/`. A stale
  form must reload instead of overwriting newer work. The app adds no inferred
  price or predictions. Non-test splits and post-prediction human annotation
  must not be presented as an unbiased held-out comparison.

## Data and annotation

- Start with 30–50 reviews in one language for the pilot. Manually label against the taxonomy and note short supporting excerpts. Have a second reader independently label a subset if available. Resolve disagreements and document rule changes.
- Deduplicate reviews before splitting. Join the review archive to the selected `editions` table on `book_id`, validating that each edition maps to one nonempty `work_id`. Group splits by `work_id`, not edition `book_id`, so all editions and reviews of a work stay in one split. Use a recorded seed and save the edition-to-work-to-split manifest. Train an optional TF-IDF plus one-versus-rest logistic regression baseline on the training set. Tune prompts, thresholds, or classifier settings on development data. Freeze the taxonomy and settings before scoring the held-out test set.
- Keep human labels separate from model inputs. Pass the same review text to all methods. Reserve synthetic examples for smoke tests.

## Collect reviews for an entire book catalogue

- The active notebook uses every work in `BOOKS_FILE` (default
  `data/goodreads_books_scifi_candidates_ratio.jsonl`) instead of a fixed list
  of 16 IDs. `editions_for_books` reads and validates the whole JSONL catalogue.
  An optional `editions_catalogue` expands every listed work to other editions;
  without it, use only edition IDs present in the supplied file. The notebook
  sets `EDITIONS_SOURCE` to `data/goodreads_books.json` for expansion; `None`
  selects listed editions only. Preserve both the original `book_id` (edition)
  and `work_id` (book) in review exports, and group/split by work.
- Run `python collect_reviews.py --books-file data/goodreads_books_scifi_candidates_ratio.jsonl --editions-catalogue data/goodreads_books.json --output-dir data/scifi_catalogue_work_reviews`.
  The archive defaults to `data/goodreads_reviews_dedup.json`; `--archive`
  overrides it. No sample size or pilot word limits apply to full collection.
  `--max-archive-rows` is solely a smoke-check limit, recorded as such.
- Save book-source and expansion-catalogue path/size/mtime, listed edition/work
  counts, expansion scope, and actual joined-review counts. Refuse existing CLI
  output directories. Notebook reuse requires completed full scans, matching
  source snapshots, archive, mapping, and collection settings. Use a new
  directory when inputs/settings change; preserve previous data and provenance.
- Existing stable work split assignments remain unchanged with the same seed
  and fractions. Newly assigned test works already inspected in an exploratory
  taxonomy pilot are not unbiased held-out evaluation data; report prior exposure.

- `collect_english_reviews` still accepts an `editions` DataFrame for existing callers and streams the JSONL review archive. Do not substitute edition counts or catalogue `ratings_count`/`text_reviews_count` for actual joined review availability. Report edition counts, matched archive rows, English review IDs, and deduplicated benchmark reviews separately by `work_id`, including works with zero matches. A full scan establishes availability only within the supplied archive.
- Determine review language from review text, not the edition's `language_code`. The initial collection setting uses local `langdetect==1.0.9`, seed 42, minimum 20 alphabetic characters, and top-language score at least 0.9. These are explicit screening settings, not validated accuracy guarantees or calibrated probabilities. Inspect a sample manually; record changes. Low-confidence/short text, empty text, invalid text, and detector errors remain separate in the audit. No taxonomy labels are assigned during collection.
- Collapse repeated identical review IDs; flag and exclude conflicting IDs. Deduplicate casefolded, whitespace-normalized English review text globally before export, keeping the first eligible archive record and recording subsequent duplicate IDs in the audit. This does not detect near-duplicates. Preserve original text and IDs in exported records.
- Default split allocation is a stable SHA-256 hash of `seed:work_id`, with approximate train/dev/test fractions of 80/10/10. Fractions are configurable and are not stratified; small collections may have empty splits. Inspect per-work review support before freezing the manifest. Every selected edition receives its work's split, even with no eligible reviews. Never change assignments after held-out evaluation begins.
- Keep `editions_manifest.csv`, `work_counts.csv`, `english_reviews.jsonl`, `review_audit.jsonl`, `join_issues.jsonl`, the SQLite staging database, and `run.json` together in a new output directory. The run metadata records source path/size/mtime, settings, and completion state. Limited scans are smoke checks, never full availability counts; failed runs and language-detection failures must remain visible.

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
