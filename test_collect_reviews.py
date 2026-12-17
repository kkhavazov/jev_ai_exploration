"""Synthetic smoke checks; these records are not benchmark evaluation data."""
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from collect_reviews import collect_english_reviews, edition_map, editions_for_books, work_split


class CollectionTests(unittest.TestCase):
    def test_entire_books_file_and_optional_edition_expansion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            books, catalogue, archive = (root / name for name in ('books.jsonl', 'catalogue.jsonl', 'reviews.jsonl'))
            def write(path, records):
                path.write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
            write(books, [dict(book_id='1', work_id='10'), dict(book_id='3', work_id='20'),
                          dict(book_id='4', work_id='30'), dict(book_id='1', work_id='10')])
            write(catalogue, [dict(book_id='1', work_id='10'), dict(book_id='2', work_id='10'),
                              dict(book_id='3', work_id='20'), dict(book_id='4', work_id='30'),
                              dict(book_id='5', work_id='40')])
            listed = editions_for_books(books)
            self.assertEqual(set(listed.book_id), {'1', '3', '4'})
            expanded = editions_for_books(books, editions_catalogue=catalogue)
            self.assertEqual(set(expanded.book_id), {'1', '2', '3', '4'})
            self.assertEqual(set(expanded.work_id), {'10', '20', '30'})
            write(archive, [dict(review_id=f'r{book}', book_id=book,
                                review_text=f'This review for edition {book} has enough English letters to pass the screen.')
                            for book in ['1', '2', '3', '5']])
            out = root / 'collection'
            counts = collect_english_reviews(expanded, archive, out, detector=lambda text: ('en', 1.0)).set_index('work_id')
            self.assertEqual(counts.loc['10', 'benchmark_english_reviews'], 2)
            self.assertEqual(counts.loc['20', 'benchmark_english_reviews'], 1)
            self.assertEqual(counts.loc['30', 'archive_matches'], 0)
            self.assertNotIn('40', counts.index)
            metadata = json.loads((out / 'run.json').read_text())
            self.assertEqual(metadata['listed_work_count'], 3)
            self.assertEqual(metadata['listed_edition_count'], 3)
            self.assertEqual(metadata['edition_count'], 4)
            self.assertEqual(metadata['books_source']['path'], str(books.resolve()))
            write(catalogue, [dict(book_id='1', work_id='20'), dict(book_id='2', work_id='10'),
                              dict(book_id='4', work_id='30')])
            with self.assertRaisesRegex(ValueError, 'multiple work_ids'):
                editions_for_books(books, editions_catalogue=catalogue)

    def test_books_file_rejects_missing_or_invalid_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'books.jsonl'
            for record in [dict(book_id='1'), dict(book_id='1', work_id=''), ['not an object']]:
                source.write_text(json.dumps(record) + '\n', encoding='utf-8')
                with self.assertRaises(ValueError):
                    editions_for_books(source)

    def test_join_dedup_language_counts_and_work_grouping(self):
        editions = pd.DataFrame({'book_id': ['1', '2', '3', '4'], 'work_id': ['10', '10', '20', '30']})
        def row(review_id, book, text):
            return dict(review_id=review_id, book_id=book, review_text=text)
        english = 'This is a sufficiently long English example review for a smoke check.'
        rows = [
            row('a', '1', english), row('a', '1', english),
            row('b', '2', 'A different English example with enough letters to be detected.'),
            row('c', '3', '  THIS IS A SUFFICIENTLY LONG ENGLISH EXAMPLE REVIEW FOR A SMOKE CHECK.  '),
            row('d', '3', 'SPANISH This synthetic marker is deliberately handled by the test detector.'),
            row('e', '1', ''), row('', '1', english),
            row('f', '2', 'short'),
            row('g', '2', 'FAIL This marker simulates a language detector exception during collection.'),
            row('h', '3', 'LOW This marker simulates a low language detection score for a review.'),
            row('conflict', '1', english), row('conflict', '2', 'Conflicting review payload'),
            row('outside', '999', english),
        ]
        def detect(text):
            if text.startswith('FAIL'):
                raise RuntimeError('synthetic failure')
            return ('es', 0.99) if text.startswith('SPANISH') else ('en', 0.6 if text.startswith('LOW') else 0.99)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'source.jsonl'
            source.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            output = Path(temp) / 'collected'
            counts = collect_english_reviews(editions, source, output, detector=detect).set_index('work_id')
            self.assertEqual(counts.loc['10', 'edition_count'], 2)
            self.assertEqual(counts.archive_matches.sum(), 12)
            self.assertEqual(counts.loc['30', 'archive_matches'], 0)
            self.assertEqual(counts.english_review_ids.sum(), 3)
            self.assertEqual(counts.benchmark_english_reviews.sum(), 2)
            self.assertEqual(counts.duplicate_english_text.sum(), 1)
            self.assertEqual(counts.language_error.sum(), 1)
            self.assertEqual(counts.language_uncertain.sum(), 2)
            self.assertEqual(counts.conflicting_review_id.sum(), 1)
            self.assertEqual(counts.duplicate_review_id_rows.sum(), 2)
            manifest = pd.read_csv(output / 'editions_manifest.csv', dtype=str)
            self.assertTrue(manifest.groupby('work_id').split.nunique().eq(1).all())
            exported = [json.loads(line) for line in (output / 'english_reviews.jsonl').read_text().splitlines()]
            self.assertEqual({r['review_id'] for r in exported}, {'a', 'b'})
            self.assertEqual(len({r['split'] for r in exported}), 1)
            self.assertEqual(json.loads((output / 'run.json').read_text())['status'], 'complete')
            with self.assertRaises(FileExistsError):
                collect_english_reviews(editions, source, output, detector=detect)

    def test_invalid_mapping_and_stable_splits(self):
        with self.assertRaises(ValueError):
            edition_map(pd.DataFrame({'book_id': ['1', '1'], 'work_id': ['10', '20']}))
        with self.assertRaises(ValueError):
            edition_map(pd.DataFrame({'book_id': ['1'], 'work_id': [None]}))
        with self.assertRaises(ValueError):
            work_split('10', fractions=(0.8, 0.2, 0.1))
        self.assertEqual(work_split('10', seed=42), work_split('10', seed=42))

    def test_project_examples_and_failed_scan_status(self):
        # Adapt the project's synthetic examples to the Goodreads archive schema.
        # Synthetic IDs become numeric fixture edition IDs; expected labels are not inputs.
        examples = [json.loads(line) for line in Path('Agent/example-reviews.jsonl').read_text(encoding='utf-8').splitlines()]
        editions = pd.DataFrame({'book_id': [str(i + 1) for i in range(len(examples))],
                                 'work_id': ['100'] * len(examples)})
        rows = [dict(review_id=example['review_id'], book_id=str(i + 1), review_text=example['text'])
                for i, example in enumerate(examples)]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'source.jsonl'
            source.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            out = Path(temp) / 'examples'
            counts = collect_english_reviews(editions, source, out, detector=lambda text: ('en', 1.0))
            self.assertEqual(counts.archive_matches.sum(), len(examples))
            exported = [json.loads(line) for line in (out / 'english_reviews.jsonl').read_text().splitlines()]
            self.assertTrue(all('expected' not in row for row in exported))
            source.write_text('{bad json}\n', encoding='utf-8')
            failed = Path(temp) / 'failed'
            with self.assertRaises(json.JSONDecodeError):
                collect_english_reviews(editions, source, failed, detector=lambda text: ('en', 1.0))
            self.assertEqual(json.loads((failed / 'run.json').read_text())['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
