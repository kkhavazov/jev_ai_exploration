"""Run a reproducible development pilot of the configured application tags."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import combinations
import json
import os
from pathlib import Path
import random
import time

from benchmark_jev_ai import (
    ROOT, RecordingClient, file_metadata, load_reviews, read_json,
    run_task, save_report, validate_taxonomy,
)


def select_sample(rows, size=200, seed=42, minimum=30, maximum=500):
    """Filter before uniform sampling without replacement; boundaries inclusive."""
    if size < 1 or minimum < 1 or maximum < minimum:
        raise ValueError("Invalid sample size or word limits.")
    eligible = sorted(
        (dict(row, word_count=len(row['text'].split())) for row in rows
         if minimum <= len(row['text'].split()) <= maximum),
        key=lambda row: row['review_id'],
    )
    if len(eligible) < size:
        raise ValueError(f"Need {size} eligible reviews; only {len(eligible)} available.")
    return random.Random(seed).sample(eligible, size), eligible


def analyze_overlap(results, tags):
    """Use valid outputs only, including empty sets; expose nesting separately."""
    tags = [tag for tag in tags if tag['enabled']]
    vocabulary = {tag['id'] for tag in tags}
    valid = []
    statuses = Counter()
    for row in results:
        output = row['tags']
        statuses[output['status']] += 1
        if output['status'] != 'valid':
            continue
        prediction = output['prediction']
        if (not isinstance(prediction, list)
                or not all(isinstance(value, str) for value in prediction)
                or len(prediction) != len(set(prediction))
                or not set(prediction) <= vocabulary):
            raise ValueError('Malformed prediction marked valid.')
        valid.append((row['review_id'], set(prediction)))
    count = len(valid)
    members = {tag['id']: {rid for rid, labels in valid if tag['id'] in labels} for tag in tags}
    frequencies = [
        dict(id=tag['id'], name=tag['name'], count=len(members[tag['id']]),
             valid_reviews=count,
             frequency=len(members[tag['id']]) / count if count else None,
             below_1_5_percent=(1000 * len(members[tag['id']]) < 15 * count) if count else None)
        for tag in tags
    ]
    pairs = []
    for a, b in combinations(tags, 2):
        aset, bset = members[a['id']], members[b['id']]
        shared, union = len(aset & bset), len(aset | bset)
        pairs.append(dict(
            a_id=a['id'], a=a['name'], b_id=b['id'], b=b['name'],
            a_count=len(aset), b_count=len(bset), shared=shared, union=union,
            jaccard=shared / union if union else None,
            b_given_a=shared / len(aset) if aset else None,
            a_given_b=shared / len(bset) if bset else None,
            symmetric_over_70_percent=10 * shared > 7 * union if union else False,
            directional_over_70_percent=(bool(aset) and 10 * shared > 7 * len(aset))
                                       or (bool(bset) and 10 * shared > 7 * len(bset)),
            shared_review_ids=sorted(aset & bset),
        ))
    pairs.sort(key=lambda pair: (pair['jaccard'] or 0, pair['shared']), reverse=True)
    return dict(
        attempted=len(results), statuses=dict(statuses), valid=count,
        valid_empty=sum(not labels for _, labels in valid),
        coverage=count / len(results) if results else None,
        frequency_rule='count / valid outputs < 0.015; failures excluded, valid empty sets included',
        overlap_rule='Jaccard = both / either > 0.70; directional nesting flags also reported',
        quality=None, quality_note='Prediction frequencies and overlaps are not accuracy measurements.',
        frequencies=frequencies, pairs=pairs,
    )


def export_tables(output, summary):
    for name in ('frequencies', 'pairs'):
        rows = summary[name]
        fields = [key for key in rows[0] if key != 'shared_review_ids'] if rows else []
        with (output / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)


def load_prepared_sample(path, size, minimum, maximum, seed):
    prepared = read_json(path)
    if prepared.get('status') != 'complete':
        raise ValueError('Prepared sample must be complete.')
    settings = prepared['settings']
    if (settings['size'], settings['min_words'], settings['max_words'], settings['sample_seed']) != (
            size, minimum, maximum, seed):
        raise ValueError('CLI sampling settings must match the prepared sample.')
    sample = prepared['selected_reviews']
    if len(sample) != size:
        raise ValueError('Prepared sample size mismatch.')
    ids, texts = set(), set()
    excluded = set(prepared['dataset'].get('held_out_works_excluded', []))
    for row in sample:
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ('review_id', 'book_id', 'work_id', 'text')):
            raise ValueError('Invalid prepared sample record.')
        normalized = ' '.join(row['text'].casefold().split())
        if row['review_id'] in ids or normalized in texts:
            raise ValueError('Duplicate ID or text in prepared sample.')
        if row['work_id'] in excluded:
            raise ValueError('Prepared sample contains a reserved test work.')
        if not minimum <= len(row['text'].split()) <= maximum or row.get('language') != 'en':
            raise ValueError('Prepared sample violates language or word limits.')
        ids.add(row['review_id'])
        texts.add(normalized)
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/verified_work_reviews_dedup')
    parser.add_argument('--sample', type=Path, help='Completed sample.json from sample_candidate_reviews.py.')
    parser.add_argument('--taxonomy', type=Path, default=ROOT / 'tags_scifi.json')
    parser.add_argument('--output-dir', type=Path, required=True, help='Must be a new directory.')
    parser.add_argument('--size', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-words', type=int, default=30)
    parser.add_argument('--max-words', type=int, default=500)
    parser.add_argument('--model', default='jev-latest')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    from dotenv import load_dotenv
    from typesafe_sdk import RetryPolicy, TypeSafeAPIResponseValidationError, TypeSafeClient
    from jev_ai_scifi_tags import PROBABILITY_THRESHOLD, analyze_tags

    tags = read_json(args.taxonomy)
    validate_taxonomy(tags)
    if args.sample:
        prepared = load_prepared_sample(args.sample, args.size, args.min_words, args.max_words, args.seed)
        sample, audit = prepared['selected_reviews'], prepared['input_audit']
        dataset = dict(prepared['dataset'], prepared_sample=file_metadata(args.sample),
                       sampling_runner=prepared['runner_version'], sampling_settings=prepared['settings'])
        scope, split = prepared['evaluation_scope'], prepared['settings']['split']
        sampling_method = prepared['settings']['sampling']
    else:
        collection = read_json(args.data_dir / 'run.json')
        if collection.get('status') != 'complete':
            raise ValueError('Review collection must be complete.')
        rows, audit, selection = load_reviews(args.data_dir, 'dev', 0, args.seed)
        sample, eligible = select_sample(rows, args.size, args.seed, args.min_words, args.max_words)
        dataset = dict(reviews=file_metadata(args.data_dir / 'english_reviews.jsonl'),
                       manifest=file_metadata(args.data_dir / 'editions_manifest.csv'),
                       collection_run=collection, original_selection=selection,
                       word_filtered_eligible=len(eligible),
                       eligible_per_work=dict(Counter(row['work_id'] for row in eligible)),
                       selected_per_work=dict(Counter(row['work_id'] for row in sample)))
        scope, split = 'development_only', 'dev'
        sampling_method = 'uniform reviews without replacement after filtering; no per-book balancing'
    load_dotenv(ROOT / '.env')
    key = os.getenv('JEV_AI_KEY')
    if not args.dry_run and not key:
        raise ValueError('Set JEV_AI_KEY before running inference.')
    report = dict(
        schema_version=1, report_type='tag_taxonomy_pilot',
        status='dry_run' if args.dry_run else 'running',
        started_at=datetime.now(timezone.utc).isoformat(), finished_at=None,
        provider='Jev AI', model_requested=args.model, sdk_version=version('typesafe-sdk'),
        evaluation_scope=scope,
        settings=dict(split=split, sample_seed=args.seed, size=args.size,
                      min_words=args.min_words, max_words=args.max_words,
                      word_count='len(text.split()); inclusive limits',
                      sampling=sampling_method,
                      concurrency=1, sdk_max_retries=0, http_timeout_seconds=60, calls_per_review=1),
        taxonomy=dict(source=file_metadata(args.taxonomy), definitions=tags,
                      thresholds={tag['id']: tag.get('threshold') if tag.get('threshold') is not None
                                  else PROBABILITY_THRESHOLD for tag in tags if tag['enabled']},
                      selection_rule='score > threshold; existing configuration, not tuned'),
        prompt_versions={'jev_ai_scifi_tags.py': file_metadata(ROOT / 'jev_ai_scifi_tags.py')},
        runner_version=file_metadata(Path(__file__)),
        helper_version=file_metadata(ROOT / 'benchmark_jev_ai.py'),
        dataset=dataset,
        input_audit=audit, selected_reviews=sample, results=[], summary=None,
        costs=None, cost_note='Service pricing not supplied; costs are not estimated.',
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / 'run.json'
    save_report(output, report)
    print(f'Selected {len(sample)} {split} reviews; {len(tags)} configured tags; '
          f'{len(dataset["selected_per_work"])} works.', flush=True)
    if args.dry_run:
        return
    started = time.perf_counter()
    consecutive_failures = 0
    try:
        with TypeSafeClient(api_key=key, model=args.model, timeout=60,
                            retry=RetryPolicy(max_retries=0)) as sdk:
            client = RecordingClient(sdk)
            for index, review in enumerate(sample, 1):
                output_result = run_task('tags', review['text'], client, tags,
                                         {'tags': analyze_tags}, args.model,
                                         (ValueError, TypeSafeAPIResponseValidationError))
                report['results'].append(dict(review, tags=output_result))
                save_report(output, report)
                print(f'[{index}/{len(sample)}] {review["review_id"]}: {output_result["status"]}', flush=True)
                consecutive_failures = consecutive_failures + 1 if output_result['status'] == 'failed' else 0
                if consecutive_failures >= 3:
                    raise RuntimeError('Stopped after three consecutive API failures; inspect saved errors.')
        report['status'] = 'complete'
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        raise
    except Exception as error:
        report.update(status='failed', error={'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        report['runtime_seconds'] = time.perf_counter() - started
        report['summary'] = analyze_overlap(report['results'], tags)
        save_report(output, report)
        export_tables(args.output_dir, report['summary'])


if __name__ == '__main__':
    main()
