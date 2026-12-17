"""Collect reviews for every book in a JSONL catalogue, grouped by work."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sqlite3

import pandas as pd


def find_editions(catalogue, work_ids=None):
    """Read all catalogue editions, or restrict to explicitly supplied works."""
    catalogue = Path(catalogue).resolve(strict=True)
    work_ids = {str(work) for work in work_ids} if work_ids is not None else None
    rows = []
    with catalogue.open(encoding='utf-8-sig') as source:
        for line_number, line in enumerate(source, 1):
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f'Expected a catalogue object in {catalogue} on line {line_number}.')
            if work_ids is None or str(record.get('work_id', '')) in work_ids:
                if not all(key in record for key in ('book_id', 'work_id')):
                    raise ValueError(f'Missing book_id/work_id in {catalogue} on line {line_number}.')
                rows.append({column: record[column] for column in ['book_id', 'work_id']})
            if line_number % 500000 == 0:
                print(f'Catalogue: scanned {line_number:,} records; found {len(rows):,} editions.', flush=True)
    if not rows:
        raise ValueError(f'No selected works found in {catalogue}')
    editions = edition_map(pd.DataFrame(rows))
    missing = work_ids - set(editions.work_id) if work_ids is not None else set()
    if missing:
        raise ValueError(f'Works absent from catalogue: {sorted(missing)}')
    editions.attrs['source'] = str(catalogue)
    return editions


def source_snapshot(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def editions_for_books(books_file, *, editions_catalogue=None):
    """Use every work in books_file; optionally include its other catalogue editions.

    Goodreads book_id identifies an edition. work_id groups editions of a book.
    With no expansion catalogue, collect the edition IDs present in books_file.
    """
    listed = find_editions(books_file)
    mapping = listed
    if editions_catalogue is not None:
        expanded = find_editions(editions_catalogue, set(listed.work_id))
        # Preserve listed editions even if absent from the expansion catalogue.
        mapping = edition_map(pd.concat([listed, expanded], ignore_index=True))
    mapping.attrs.update(
        source=str(Path(editions_catalogue or books_file).resolve()),
        books_source=source_snapshot(books_file),
        editions_catalogue=source_snapshot(editions_catalogue) if editions_catalogue else None,
        collection_scope='all works in books file; expanded editions' if editions_catalogue else 'all edition IDs in books file',
        listed_edition_count=len(listed), listed_work_count=int(listed.work_id.nunique()),
    )
    return mapping


def edition_map(editions):
    """Reject missing/ambiguous IDs instead of allowing a many-to-many join."""
    frame = editions[['book_id', 'work_id']].copy()
    for column in frame:
        frame[column] = frame[column].astype('string').str.strip()
        if not frame[column].str.fullmatch(r'[1-9][0-9]*').fillna(False).all():
            raise ValueError(f'{column} must contain nonzero Goodreads IDs; preserve IDs as strings.')
    if frame.groupby('book_id')['work_id'].nunique().gt(1).any():
        raise ValueError('An edition book_id maps to multiple work_ids.')
    return frame.drop_duplicates('book_id').reset_index(drop=True)


def work_split(work_id, seed=42, fractions=(0.8, 0.1, 0.1)):
    """Stable work-level assignment, independent of input order or edition count."""
    if len(fractions) != 3 or any(not math.isfinite(x) or x < 0 for x in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError('Supply train/dev/test fractions summing to one.')
    digest = hashlib.sha256(f'{seed}:{work_id}'.encode()).digest()
    position = int.from_bytes(digest, 'big') / (1 << 256)
    return 'train' if position < fractions[0] else 'dev' if position < sum(fractions[:2]) else 'test'


def make_language_detector(seed=42):
    # A private factory avoids changing another notebook's global detector seed.
    from langdetect.detector_factory import DetectorFactory, PROFILES_DIRECTORY
    factory = DetectorFactory()
    factory.seed = seed
    factory.load_profile(PROFILES_DIRECTORY)

    def detect(text):
        detector = factory.create()
        detector.append(text)
        result = max(detector.get_probabilities(), key=lambda item: item.prob)
        return result.lang, float(result.prob)

    return detect


def collect_english_reviews(editions, archive, output_dir, *, seed=42,
                            fractions=(0.8, 0.1, 0.1), min_language_score=0.9,
                            min_letters=20, detector=None, max_archive_rows=None):
    """Scan the archive, audit/deduplicate matches, detect language, and save splits.

    Language scores are detector scores, not calibrated correctness probabilities.
    max_archive_rows is for smoke checks only; omit it for actual availability counts.
    The output directory must be new. A failed run cannot masquerade as complete.
    """
    mapping = edition_map(editions)
    if mapping.empty:
        raise ValueError('editions is empty; provide the selected edition table.')
    if not 0 <= min_language_score <= 1 or min_letters < 1:
        raise ValueError('Invalid language filter settings.')
    if max_archive_rows is not None and max_archive_rows < 1:
        raise ValueError('max_archive_rows must be positive or None.')
    archive = Path(archive).resolve(strict=True)
    mapping['split'] = mapping['work_id'].map(lambda work: work_split(work, seed, fractions))
    book_to_work = mapping.set_index('book_id')['work_id'].to_dict()
    split_by_work = mapping.drop_duplicates('work_id').set_index('work_id')['split'].to_dict()
    language_method = 'injected detector' if detector else f'langdetect {version("langdetect")}'
    detector = detector or make_language_detector(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        'status': 'running', 'archive': str(archive), 'archive_bytes': archive.stat().st_size,
        'archive_mtime_ns': archive.stat().st_mtime_ns,
        'seed': seed, 'split_fractions': dict(zip(['train', 'dev', 'test'], fractions)),
        'split_method': 'SHA-256(seed:work_id); approximate fractions, not stratified',
        'language_detector': language_method, 'min_language_score': min_language_score,
        'min_letters': min_letters, 'max_archive_rows': max_archive_rows,
        'edition_count': len(mapping), 'work_count': mapping.work_id.nunique(),
        'editions_source': editions.attrs.get('source'),
        'books_source': editions.attrs.get('books_source'),
        'editions_catalogue': editions.attrs.get('editions_catalogue'),
        'collection_scope': editions.attrs.get('collection_scope', 'supplied editions table'),
        'listed_edition_count': editions.attrs.get('listed_edition_count'),
        'listed_work_count': editions.attrs.get('listed_work_count'),
        'deduplication': 'review_id conflicts excluded; casefolded whitespace-normalized text deduplicated globally',
    }
    def save_metadata():
        (output / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    save_metadata()
    mapping.to_csv(output / 'editions_manifest.csv', index=False)
    raw_counts, missing_ids, duplicate_ids = Counter(), Counter(), Counter()
    scanned = 0
    db = sqlite3.connect(output / 'collection.sqlite')
    try:
        db.execute('''CREATE TABLE reviews (
            review_id TEXT PRIMARY KEY, book_id TEXT, work_id TEXT, payload TEXT,
            conflict INTEGER DEFAULT 0, status TEXT, language TEXT, score REAL,
            text_hash TEXT, duplicate_of TEXT, error TEXT)''')
        db.execute('CREATE INDEX text_lookup ON reviews(text_hash, status)')
        with archive.open(encoding='utf-8') as source, (output / 'join_issues.jsonl').open('w', encoding='utf-8') as issues:
            for line_number, line in enumerate(source, 1):
                if max_archive_rows is not None and scanned >= max_archive_rows:
                    break
                row = json.loads(line)  # Malformed JSON aborts the run.
                scanned += 1
                if scanned % 500000 == 0:
                    print(f'Reviews: scanned {scanned:,} records; joined {sum(raw_counts.values()):,}.', flush=True)
                book_id = str(row.get('book_id', '')).strip()
                if book_id not in book_to_work:
                    continue
                work_id = book_to_work[book_id]
                raw_counts[work_id] += 1
                review_id = str(row.get('review_id') or '').strip()
                issue = {'line': line_number, 'book_id': book_id, 'work_id': work_id, 'review_id': review_id}
                if not review_id:
                    missing_ids[work_id] += 1
                    issues.write(json.dumps({**issue, 'status': 'missing_review_id'}) + '\n')
                    continue
                payload = json.dumps(row, sort_keys=True, ensure_ascii=False)
                previous = db.execute('SELECT payload FROM reviews WHERE review_id=?', (review_id,)).fetchone()
                if previous:
                    duplicate_ids[work_id] += 1
                    conflict = previous[0] != payload
                    if conflict:
                        db.execute('UPDATE reviews SET conflict=1 WHERE review_id=?', (review_id,))
                    issues.write(json.dumps({**issue, 'status': 'conflicting_review_id' if conflict else 'duplicate_review_id'}) + '\n')
                else:
                    db.execute('INSERT INTO reviews(review_id,book_id,work_id,payload) VALUES(?,?,?,?)',
                               (review_id, book_id, work_id, payload))
                if scanned % 10000 == 0:
                    db.commit()
        db.commit()
        print(f'Scanned {scanned:,} archive rows; joined {sum(raw_counts.values()):,} rows to {len(mapping):,} editions.')

        status_counts = {work: Counter() for work in split_by_work}
        with (output / 'english_reviews.jsonl').open('w', encoding='utf-8') as destination, \
             (output / 'review_audit.jsonl').open('w', encoding='utf-8') as audit:
            cursor = db.execute('SELECT review_id,book_id,work_id,payload,conflict FROM reviews ORDER BY rowid')
            for processed, (review_id, book_id, work_id, payload, conflict) in enumerate(cursor, 1):
                row = json.loads(payload)
                text = row.get('review_text')
                language = score = text_hash = duplicate_of = error = None
                if conflict:
                    status = 'conflicting_review_id'
                elif not isinstance(text, str):
                    status = 'invalid_text'
                elif not text.strip():
                    status = 'empty_text'
                elif sum(char.isalpha() for char in text) < min_letters:
                    status = 'language_uncertain'
                else:
                    text_hash = hashlib.sha256(' '.join(text.split()).casefold().encode()).hexdigest()
                    previous = db.execute("SELECT review_id,language,score FROM reviews WHERE text_hash=? AND status='english' LIMIT 1", (text_hash,)).fetchone()
                    if previous:
                        duplicate_of, language, score = previous
                        status = 'duplicate_english_text'
                    else:
                        try:
                            language, score = detector(text)
                            if not isinstance(language, str) or not language or not 0 <= score <= 1:
                                raise ValueError('Invalid detector output')
                            status = ('language_uncertain' if score < min_language_score else
                                      'english' if language == 'en' else 'non_english')
                        except Exception as exc:
                            status, error = 'language_error', f'{type(exc).__name__}: {exc}'
                            language = score = None
                status_counts[work_id][status] += 1
                db.execute('UPDATE reviews SET status=?,language=?,score=?,text_hash=?,duplicate_of=?,error=? WHERE review_id=?',
                           (status, language, score, text_hash, duplicate_of, error, review_id))
                audit.write(json.dumps({'review_id': review_id, 'book_id': book_id, 'work_id': work_id,
                                        'status': status, 'language': language, 'language_score': score,
                                        'duplicate_of': duplicate_of, 'error': error}) + '\n')
                if status == 'english':
                    row.update(review_id=review_id, book_id=book_id, work_id=work_id, text=text,
                               split=split_by_work[work_id], language=language, language_score=score)
                    destination.write(json.dumps(row, ensure_ascii=False) + '\n')
                if processed % 5000 == 0:
                    db.commit()
                    print(f'Language screening: processed {processed:,} matched review IDs.', flush=True)
        db.commit()
        counts = mapping.groupby('work_id').size().rename('edition_count').to_frame()
        counts['split'] = counts.index.map(split_by_work)
        for name, counter in [('archive_matches', raw_counts), ('missing_review_id_rows', missing_ids),
                              ('duplicate_review_id_rows', duplicate_ids)]:
            counts[name] = [counter[work] for work in counts.index]
        for status in ['english', 'duplicate_english_text', 'non_english', 'language_uncertain',
                       'language_error', 'empty_text', 'invalid_text', 'conflicting_review_id']:
            counts[status] = [status_counts[work][status] for work in counts.index]
        counts['english_review_ids'] = counts['english'] + counts['duplicate_english_text']
        counts = counts.rename(columns={'english': 'benchmark_english_reviews'})
        counts.to_csv(output / 'work_counts.csv')
        metadata.update(status='complete', archive_rows_scanned=scanned,
                        scan_scope='full archive' if max_archive_rows is None else 'limited smoke check',
                        archive_matches=sum(raw_counts.values()),
                        english_review_ids=int(counts.english_review_ids.sum()),
                        benchmark_english_reviews=int(counts.benchmark_english_reviews.sum()))
        save_metadata()
        return counts.reset_index()
    except Exception as exc:
        metadata.update(status='failed', error=f'{type(exc).__name__}: {exc}', archive_rows_scanned=scanned)
        save_metadata()
        raise
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--books-file', type=Path, default=Path('data/goodreads_books_scifi_candidates_ratio.jsonl'))
    parser.add_argument('--archive', type=Path, default=Path('data/goodreads_reviews_dedup.json'))
    parser.add_argument('--editions-catalogue', type=Path,
                        help='Also collect other editions of every listed work from this full catalogue.')
    parser.add_argument('--output-dir', type=Path, required=True, help='New collection directory; existing output is refused.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-archive-rows', type=int, help='Limited smoke check only; omit for full collection.')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Output directory already exists; choose a new directory.')
    editions = editions_for_books(args.books_file, editions_catalogue=args.editions_catalogue)
    print(f'Collecting {editions.work_id.nunique():,} works across {len(editions):,} editions.', flush=True)
    counts = collect_english_reviews(editions, args.archive, args.output_dir,
                                    seed=args.seed, max_archive_rows=args.max_archive_rows)
    print(f"Exported {int(counts.benchmark_english_reviews.sum()):,} English reviews to {args.output_dir}.")


if __name__ == '__main__':
    main()
