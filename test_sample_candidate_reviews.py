import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from sample_candidate_reviews import stage_archive, select_english


class CandidateSampleTests(unittest.TestCase):
    def test_join_boundaries_conflicting_ids_duplicates_and_language(self):
        def row(rid, text, book='b'):
            return dict(review_id=rid, book_id=book, review_text=text)
        records = [
            row('outside', 'outside ' * 35, 'other'),
            row('heldout', 'held out ' * 35, 'held'),
            row('short', 'short ' * 29), row('long', 'long ' * 501),
            row('boundary30', 'thirty ' * 30), row('boundary500', 'fivehundred ' * 500),
            row('copy', 'THIRTY ' * 30),
            row('conflict', 'conflicting ' * 40), row('conflict', 'short'),
            row('french', 'bonjour ' * 40),
        ]
        records.append(records[4])
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'archive.jsonl'
            archive.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
            mapping = {'b': dict(work_id='w', title='Book'), 'held': dict(work_id='h', title='Held')}
            with sqlite3.connect(':memory:') as db:
                counts, _ = stage_archive(archive, mapping, {'h'}, db)
                detector = lambda text: ('fr' if text.startswith('bonjour') else 'en', 1.0)
                sample, audit, statistics = select_english(db, 42, 2, detector)
                self.assertEqual({r['review_id'] for r in sample}, {'boundary30', 'boundary500'})
                self.assertEqual(statistics['length_eligible_unique_reviews'], 3)
                self.assertEqual(statistics['duplicate_texts_excluded'], 1)
                self.assertEqual(counts['conflicting_ids_excluded'], 1)
                self.assertEqual(counts['held_out_rows_excluded'], 1)
                self.assertEqual(counts['duplicate_id_rows'], 1)
                self.assertEqual(sample, select_english(db, 42, 2, detector)[0])


if __name__ == '__main__':
    unittest.main()
