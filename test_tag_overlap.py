import json
from pathlib import Path
import tempfile
import unittest

from tag_overlap import analyze_overlap, load_prepared_sample, select_sample


class TagOverlapTests(unittest.TestCase):
    def test_filter_before_sampling_and_inclusive_bounds(self):
        rows = [dict(review_id=str(i), text='word ' * words) for i, words in
                enumerate([29, 30, 500, 501, 100])]
        sample, eligible = select_sample(rows, size=3)
        self.assertEqual({row['word_count'] for row in sample}, {30, 500, 100})
        self.assertEqual(sample, select_sample(list(reversed(rows)), size=3)[0])
        with self.assertRaises(ValueError):
            select_sample(rows, size=4)

    def test_frequency_boundary_failures_and_empty_sets(self):
        tags = [dict(id=name, name=name, enabled=True) for name in ['a', 'b', 'c']]
        rows = [dict(review_id=str(i), tags=dict(status='valid', prediction=
                ['a', 'b'] if i < 2 else ['b'] if i == 2 else [])) for i in range(200)]
        rows.append(dict(review_id='failed', tags=dict(status='failed', prediction=None)))
        summary = analyze_overlap(rows, tags)
        self.assertEqual(summary['valid'], 200)
        self.assertEqual(summary['valid_empty'], 197)
        self.assertEqual([row['below_1_5_percent'] for row in summary['frequencies']], [True, False, True])
        ab = next(pair for pair in summary['pairs'] if pair['a'] == 'a' and pair['b'] == 'b')
        self.assertEqual(ab['jaccard'], 2 / 3)
        self.assertTrue(ab['directional_over_70_percent'])
        self.assertFalse(ab['symmetric_over_70_percent'])

    def test_strict_overlap_boundary_and_no_valid_outputs(self):
        tags = [dict(id=name, name=name, enabled=True) for name in ['a', 'b']]
        rows = [dict(review_id=str(i), tags=dict(status='valid', prediction=
                ['a', 'b'] if i < 7 else ['a'])) for i in range(10)]
        self.assertFalse(analyze_overlap(rows, tags)['pairs'][0]['symmetric_over_70_percent'])
        rows[-1]['tags']['prediction'] = ['a', 'b']
        self.assertTrue(analyze_overlap(rows, tags)['pairs'][0]['symmetric_over_70_percent'])
        self.assertIsNone(analyze_overlap([], tags)['frequencies'][0]['frequency'])

    def test_prepared_sample_rejects_reserved_works_and_mismatched_settings(self):
        prepared = dict(status='complete', settings=dict(size=1, min_words=30, max_words=500, sample_seed=42),
                        dataset=dict(held_out_works_excluded=['held']),
                        selected_reviews=[dict(review_id='r', book_id='b', work_id='held',
                                               text='word ' * 30, language='en')])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.json'
            path.write_text(json.dumps(prepared), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'reserved test'):
                load_prepared_sample(path, 1, 30, 500, 42)
            prepared['selected_reviews'][0]['work_id'] = 'explored'
            path.write_text(json.dumps(prepared), encoding='utf-8')
            self.assertEqual(load_prepared_sample(path, 1, 30, 500, 42), prepared)
            with self.assertRaisesRegex(ValueError, 'settings'):
                load_prepared_sample(path, 1, 30, 500, 43)


if __name__ == '__main__':
    unittest.main()
