# jev_ai_exploration

For a tags-only frequency and overlap pilot on 200 random development reviews
of 30–500 words, run:

```powershell
.\.venv-notebook\Scripts\python.exe tag_overlap.py --output-dir data/tag_overlap/new_pilot
```

Use a new output directory for each run. Add `--dry-run` to save the sample
without API calls. The default uses the current `tags_scifi.json` and Jev
`jev-latest`. Results include `run.json`, `frequencies.csv`, and `pairs.csv`.
Frequency uses valid outputs, including empty tag sets. Pair overlap reports
both/either (Jaccard) and both directional conditional rates. See
[the pilot protocol](Agent/benchmark.md#tag-frequency-and-overlap-pilot) for
thresholds, sampling limitations, and taxonomy revision rules.

To sample across the science-fiction candidate catalogue instead of the old
three-book development split:

```powershell
.\.venv-notebook\Scripts\python.exe sample_candidate_reviews.py --output-dir data/tag_overlap/new_catalogue_sample
.\.venv-notebook\Scripts\python.exe tag_overlap.py --sample data/tag_overlap/new_catalogue_sample/sample.json --output-dir data/tag_overlap/new_catalogue_run
```

The first command scans the full review archive and joins the exact edition IDs
in `data/goodreads_books_scifi_candidates_ratio.jsonl`. It excludes the existing
reserved test works, deduplicates, and selects 200 English reviews of 30–500
words in a seeded random order. This is exploratory sampling across the candidate
catalogue; its language screening does not count the entire English review pool.

To create a complete review collection for every book in a JSONL catalogue:

```powershell
python collect_reviews.py --books-file data/goodreads_books_scifi_candidates_ratio.jsonl --editions-catalogue data/goodreads_books.json --output-dir data/scifi_catalogue_work_reviews
```

Every `work_id` in `--books-file` is included. The optional
`--editions-catalogue` expands those works to their other editions; omit it to
collect only edition IDs present in the input file. Goodreads `book_id`
identifies an edition, while `work_id` identifies the shared book. The default
review archive is `data/goodreads_reviews_dedup.json`; use `--archive` to change it.

The notebook provides the same workflow under **Collect English reviews for
every book in a catalogue**. Set `BOOKS_FILE`, optionally `EDITIONS_SOURCE`, and
a new `COLLECTION_DIR`, then run the collection and split-availability cells.
It no longer uses a hard-coded list of 16 works or a cached selected-edition CSV.

Collection scans the full archive, screens English, and deduplicates all
matching reviews. There is no 200-review cap or 30–500-word filter at this stage.
Outputs include the combined `english_reviews.jsonl` with original edition and
work IDs, `work_counts.csv` (including books with no reviews), the edition/split
manifest, audits, SQLite staging database, and source/settings metadata. All
editions of a book keep the same split. Existing output directories are refused
by the CLI; the notebook reuses completed output only after checking provenance.

After collection finishes, inspect actual review availability and use the new
directory when running benchmarks:

```powershell
python benchmark_jev_ai.py --data-dir data/scifi_catalogue_work_reviews --split train --reviews-per-book 10
python benchmark_jev_ai.py --data-dir data/scifi_catalogue_work_reviews --split dev --reviews-per-book 10
python benchmark_jev_ai.py --data-dir data/scifi_catalogue_work_reviews --split test --reviews-per-book 10
```

Then rerun `results_analysis.ipynb`, selecting only the new reports in `RUN_FILES`
if its automatic selection includes an older run. Refresh the Streamlit app and
select a new benchmark file to annotate it. Existing human labels remain in the
old reports and are not automatically transferred to new samples. Previous run
metadata and backups retain the archive path actually used; changing them would
misrepresent the provenance of those results. Existing collection directories
must not be reused for a different source archive.

Benchmark the existing Jev tag, sentiment, and pacing classifiers:

```powershell
python -m pip install -r requirements.txt
python benchmark_jev_ai.py --dry-run
python benchmark_jev_ai.py
```

Set `JEV_AI_KEY` in `.env` before a live run. The default selects up to 10 reviews
per book reproducibly (seed 42) from the `dev` split in `data/verified_work_reviews` and
requests `jev-latest`, as the existing scripts do. Each review uses three
sequential calls, with SDK retries disabled. The exact requested model and the
model returned by the API are recorded; pass `--model` to choose another exact
Jev identifier. The current collection contains 1,243 development reviews of
one work, with no held-out test reviews or human reference labels.

```powershell
# Up to 10 reviews per book (also the default):
python benchmark_jev_ai.py --reviews-per-book 10

# All eligible development reviews, saved to a new JSON file:
python benchmark_jev_ai.py --limit 0 --output data/jev_benchmarks/full.json

# Score a held-out split when reviews and human labels are available:
python benchmark_jev_ai.py --split test --limit 0 --labels data/human_labels.jsonl
```

Books are grouped by `work_id`, so editions of the same book share the cap.
Books with fewer than 10 eligible reviews contribute all available reviews.
Sampling stays within `--split` (default `dev`); it never reassigns works or fills
shortfalls from other splits. JSON selection metadata includes per-work eligible
and selected counts, including works with zero reviews. Use `--data-dir` for an
expanded collection. `--limit N` selects a total sample instead of a per-book
sample and cannot be combined with `--reviews-per-book`.

Results default to a timestamped `.json` file in `data/jev_benchmarks`. A dry
run saves input validation and the selected review IDs without calling Jev.
Live runs save predictions, raw scores, per-task status, latency, returned token
counts, reference labels when provided, and aggregate coverage/median/p95
latency. Costs remain `null` because no pricing basis is configured. Each review
is checkpointed so completed results survive a later failure or interruption;
existing output files are never overwritten. There is no automatic resume.

Accuracy metrics require separate, manually verified JSONL references. Each line
contains `review_id` and any of `tags`, `sentiment`, or `pacing`; `tags` must be a
list of enabled **IDs from `tags_scifi.json`**, not tag names or starter-taxonomy
IDs. For example, the following illustrates the file format, not a real label:

```json
{"review_id":"replace-with-real-id","tags":["df5e719ba8c84a8f9b37c016e2d49065"],"sentiment":{"score":1,"mixed":false},"pacing":"fast"}
```

Sentiment uses an integer score from **-2 (strongly negative)** to **+2 (strongly
positive)** and an independent **mixed** flag for substantive praise and criticism.
Zero may mean neutral or balanced; it does not automatically imply mixed sentiment.
The flag can be true at any score. Both fields are required for sentiment references.
Reports retain the five score probabilities and the independent mixed probability.

Sentiment metrics include joint accuracy, score accuracy, mixed-flag accuracy,
and mean absolute score error (0 to 4, valid labeled outputs only). Top-level
sentiment F1 describes the five scores; binary flag metrics are saved separately.

Existing reports keep their original categorical sentiment labels. To use the new
scale, rerun the benchmark commands above with
`--data-dir data/verified_work_reviews_dedup` to create new reports, select a new
file in Streamlit, and annotate it with the score and flag. Old sentiment labels
cannot be reused automatically. No review collection needs rerunning. When the
notebook selects reports from different sentiment versions, set `RUN_FILES` to
compatible new reports and rerun its cells.

Without references, quality metrics are `null`; review ratings are never used
as gold labels. The runner reports micro/per-label precision, recall and F1,
macro-F1 over all configured labels (undefined values are zero), and accuracy
or tag exact-match accuracy on the labeled portion of the sample. Invalid and
failed outputs count as no predicted labels for F1, remain distinct from valid
empty tag lists, and count as incorrect for accuracy. Coverage and reference
counts accompany these metrics.

Detailed benchmark rules and this runner's workflow are in
[Agent/benchmark.md](Agent/benchmark.md).

Open [results_analysis.ipynb](results_analysis.ipynb) and run all cells to explore
saved benchmark reports. Install `requirements-benchmark.txt` in the notebook's
Python environment for pandas and plotting support. The notebook selects the
latest compatible report per split for the newest completed run configuration;
set `RUN_FILES` to inspect specific reports. Splits without a compatible run are
not included until benchmarked.
It shows per-book predictions, tag/sentiment/pacing charts, coverage and failures,
runtime, token usage, available costs, and saved human-reference metrics. Use
`BOOK_FILTER` and `REVIEW_ID` to inspect full review text and raw scores. No API
calls are made. Dry runs are excluded from analysis, incompatible reports are
rejected, and unknown prices and accuracy remain unavailable.

Run the local Streamlit app to label reviews and compare methods:

```powershell
python -m pip install -r requirements-app.txt
python -m streamlit run review_app.py --server.address 127.0.0.1
```

In this workspace, the ready environment is `.venv-notebook`: use
`.\.venv-notebook\Scripts\python.exe -m streamlit run review_app.py --server.address 127.0.0.1`.
Choose a completed/failed/interrupted benchmark in the sidebar, then find a
review by ID or choose one from the list. ID lookup also searches other finished
benchmark files and opens the matching file. This app evaluates reviews already
included in a benchmark; it does not extend the benchmark sample.

Save your tags, sentiment, and pacing as human references. Predictions start
hidden and are never prefilled as human labels. The app uses the taxonomy saved
in the benchmark, records reviewer/notes/history and whether predictions were
revealed in this session, and refreshes the original run's quality metrics for
the analysis notebook. Labels can also be downloaded as JSONL for `--labels`.

The file picker shows each report's sentiment version. Select an
`ordinal-mixed-v1` report to label **Sentiment score** (-2 to +2) and **Mixed
sentiment** (Yes/No); both require an explicit choice. The label definitions
explain each score. Revealed predictions show the score and mixed flag separately,
and the sentiment comparison table shows joint accuracy, component metrics,
and mean absolute score error with its sample count and coverage. Historical
reports retain their categorical controls and cannot run the current classifier.

**Saves update the selected benchmark JSON.** Original predictions and timing
remain intact. `human_evaluations` stores label revisions;
`additional_evaluations` stores extra method attempts; `method_comparison`
stores metrics on common labeled review IDs. The initial summary is retained in
`summary_before_human_evaluation`. Each write keeps the previous file under
`data/jev_benchmarks/.history/<report-name>/`, checks for concurrent edits, and
replaces the JSON atomically. Use **Reload file** if another session changed it.

**Run Jev and save attempt** makes three API calls using `JEV_AI_KEY` in `.env`,
the exact model ID entered, the existing classifier functions, and the saved
taxonomy/thresholds. It records current prompt hashes, reported model versions,
raw scores, failures, latency, and usage. Costs remain unknown. An attempt that
cannot be saved stays in the session for download or saving after reloading;
it does not require another API call.

For future methods, import another schema-version 1 benchmark JSON through
**Method comparison**. Labels and review text must match; imported human labels
are ignored and repeated imports are deduplicated. Methods are identified by
provider, requested/reported models, prompts, taxonomy/thresholds, and modes.
Comparison uses the same labeled review IDs for every selected method and the
first recorded attempt per method/review, including failures. It does not choose
the best retry. Train/dev comparisons remain exploratory; final accuracy needs
held-out human labels. Viewing predictions before annotation can bias labels.
