"""Sample reviews joined to a candidate catalogue, without restricting to dev works."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import time

from benchmark_jev_ai import ROOT, file_metadata, save_report
from collect_reviews import make_language_detector


def load_catalogue(path):
    mapping = {}
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for line in handle:
            digest.update(line)
            row = json.loads(line)
            book, work = str(row.get('book_id') or '').strip(), str(row.get('work_id') or '').strip()
            if not book or not work:
                raise ValueError('Every candidate needs book_id and work_id.')
            if book in mapping and mapping[book]['work_id'] != work:
                raise ValueError(f'Conflicting candidate work: {book}')
            mapping[book] = dict(work_id=work, title=row.get('title'))
    return mapping, dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=digest.hexdigest())


def stage_archive(archive, mapping, excluded, db, minimum=30, maximum=500):
    """Scan all matched IDs before sampling so later conflicting IDs are excluded."""
    db.execute('''CREATE TABLE reviews (
        ordinal INTEGER PRIMARY KEY, review_id TEXT UNIQUE, fingerprint TEXT,
        conflict INTEGER DEFAULT 0, text_hash TEXT, payload TEXT)''')
    counts = Counter()
    digest = hashlib.sha256()
    last_progress = time.monotonic()
    with archive.open('rb') as handle:
        for line in handle:
            digest.update(line)
            counts['archive_rows'] += 1
            row = json.loads(line)
            book = str(row.get('book_id') or '').strip()
            if book in mapping:
                counts['matched_rows'] += 1
                work = mapping[book]['work_id']
                if work in excluded:
                    counts['held_out_rows_excluded'] += 1
                else:
                    rid = str(row.get('review_id') or '').strip()
                    if not rid:
                        counts['missing_review_id'] += 1
                    else:
                        fingerprint = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
                        previous = db.execute('SELECT fingerprint FROM reviews WHERE review_id=?', (rid,)).fetchone()
                        if previous:
                            conflict = fingerprint != previous[0]
                            counts['conflicting_id_rows' if conflict else 'duplicate_id_rows'] += 1
                            if conflict:
                                db.execute('UPDATE reviews SET conflict=1 WHERE review_id=?', (rid,))
                        else:
                            review_text = row.get('review_text')
                            payload = text_hash = None
                            if not isinstance(review_text, str) or not review_text.strip():
                                counts['invalid_or_empty_text'] += 1
                            elif not minimum <= len(review_text.split()) <= maximum:
                                counts['outside_word_limits'] += 1
                            else:
                                counts['length_eligible_ids_before_conflict_dedup'] += 1
                                text_hash = hashlib.sha256(' '.join(review_text.casefold().split()).encode()).hexdigest()
                                payload = json.dumps(dict(review_id=rid, book_id=book, work_id=work,
                                    title=mapping[book]['title'], text=review_text,
                                    word_count=len(review_text.split()), split='exploratory'), ensure_ascii=False)
                            db.execute('INSERT INTO reviews(review_id,fingerprint,text_hash,payload) VALUES(?,?,?,?)',
                                       (rid, fingerprint, text_hash, payload))
            if counts['archive_rows'] % 100000 == 0:
                db.commit()
                if time.monotonic() - last_progress >= 15:
                    print(f"Scanned {counts['archive_rows']:,} archive rows; matched {counts['matched_rows']:,}.", flush=True)
                    last_progress = time.monotonic()
    db.commit()
    counts['conflicting_ids_excluded'] = db.execute('SELECT count(*) FROM reviews WHERE conflict=1').fetchone()[0]
    return dict(counts), dict(path=str(archive.resolve()), bytes=archive.stat().st_size, sha256=digest.hexdigest())


def select_english(db, seed, size, detector):
    """Random-priority rejection sampling: only screen language until size accepted."""
    db.create_function('sample_priority', 1,
        lambda rid: hashlib.sha256(f'{seed}:{rid}'.encode()).hexdigest())
    unique_query = '''SELECT r.review_id, r.payload FROM reviews r JOIN
        (SELECT min(ordinal) AS kept FROM reviews WHERE conflict=0 AND payload IS NOT NULL GROUP BY text_hash) d
        ON r.ordinal=d.kept'''
    eligible_count = db.execute(f'SELECT count(*) FROM ({unique_query})').fetchone()[0]
    before_dedup = db.execute('SELECT count(*) FROM reviews WHERE conflict=0 AND payload IS NOT NULL').fetchone()[0]
    selected, audit = [], []
    cursor = db.execute(f'SELECT * FROM ({unique_query}) ORDER BY sample_priority(review_id), review_id')
    for rid, payload in cursor:
        row = json.loads(payload)
        lang = score = error = None
        try:
            if sum(char.isalpha() for char in row['text']) < 20:
                status = 'language_uncertain'
            else:
                lang, score = detector(row['text'])
                if not isinstance(lang, str) or not lang or not 0 <= score <= 1:
                    raise ValueError('Invalid language detector output')
                status = 'language_uncertain' if score < 0.9 else 'english' if lang == 'en' else 'non_english'
        except Exception as exc:
            status, error = 'language_error', f'{type(exc).__name__}: {exc}'
        audit.append(dict(review_id=rid, status=status, language=lang, language_score=score, error=error))
        if status == 'english':
            selected.append(dict(row, language=lang, language_score=score))
            if len(selected) == size:
                break
    if len(selected) != size:
        raise ValueError(f'Only {len(selected)} eligible English reviews; need {size}.')
    return selected, audit, dict(length_eligible_unique_reviews=eligible_count,
        duplicate_texts_excluded=before_dedup - eligible_count,
        language_screened=len(audit), language_statuses=dict(Counter(row['status'] for row in audit)),
        total_english_eligible=None,
        language_note='Random-order screening stops after sample fills; full-pool English count is unknown.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogue', type=Path, default=ROOT / 'data/goodreads_books_scifi_candidates_ratio.jsonl')
    parser.add_argument('--archive', type=Path, default=ROOT / 'data/goodreads_reviews_dedup.json')
    parser.add_argument('--held-out-manifest', type=Path,
                        default=ROOT / 'data/verified_work_reviews_dedup/editions_manifest.csv')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--size', type=int, default=200)
    parser.add_argument('--min-words', type=int, default=30)
    parser.add_argument('--max-words', type=int, default=500)
    args = parser.parse_args()
    if args.size < 1 or args.min_words < 1 or args.max_words < args.min_words:
        parser.error('Invalid size or word limits.')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report_path = args.output_dir / 'sample.json'
    report = dict(status='running', evaluation_scope='exploratory_catalogue_pilot',
        settings=dict(sample_seed=args.seed, size=args.size, min_words=args.min_words, max_words=args.max_words,
            split='exploratory', sampling='Seeded SHA-256 random priority over unique eligible reviews; English rejection sampling',
            language_detector=f'langdetect {version("langdetect")}', language_seed=42, min_language_score=0.9),
        runner_version=file_metadata(Path(__file__)))
    save_report(report_path, report)
    started = time.perf_counter()
    try:
        mapping, catalogue_meta = load_catalogue(args.catalogue)
        with args.held_out_manifest.open(encoding='utf-8-sig', newline='') as handle:
            excluded = {row['work_id'] for row in csv.DictReader(handle) if row['split'] == 'test'}
        report['dataset'] = dict(catalogue=catalogue_meta, candidate_editions=len(mapping),
            candidate_works=len({row['work_id'] for row in mapping.values()}),
            held_out_manifest=file_metadata(args.held_out_manifest), held_out_works_excluded=sorted(excluded),
            scope='Exact catalogue edition IDs joined to archive; all other works available for exploration.')
        save_report(report_path, report)
        print(f"Catalogue: {len(mapping):,} editions, {report['dataset']['candidate_works']:,} works; excluding {len(excluded)} reserved test works.", flush=True)
        with sqlite3.connect(args.output_dir / 'sampling.sqlite') as db:
            counts, archive_meta = stage_archive(args.archive, mapping, excluded, db, args.min_words, args.max_words)
            report['dataset'].update(archive=archive_meta, archive_audit=counts)
            print('Full archive scan complete; deduplicating and screening the random sample.', flush=True)
            save_report(report_path, report)
            sample, audit, sampling_counts = select_english(db, args.seed, args.size, make_language_detector())
        report.update(status='complete', selected_reviews=sample, input_audit=audit)
        report['dataset'].update(sampling_counts,
            selected_per_work=dict(Counter(row['work_id'] for row in sample)),
            sampled_works=len({row['work_id'] for row in sample}))
        with (args.output_dir / 'selected_reviews.jsonl').open('w', encoding='utf-8') as handle:
            for row in sample:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"Selected {len(sample)} reviews across {report['dataset']['sampled_works']} works.", flush=True)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['runtime_seconds'] = time.perf_counter() - started
        save_report(report_path, report)


if __name__ == '__main__':
    main()
