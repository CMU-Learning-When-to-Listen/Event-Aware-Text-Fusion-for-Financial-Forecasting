"""Past-publicness, missingness and lexical fit boundaries for train-only probes."""
import unittest
import numpy as np
from scripts.audit_fed_text_semantics import previous_public, novelty_fold, lexical_counts, classify_fold
from scripts.audit_fed_source_scope import normalize, numeric_counter


def row(event_id, minute, text='policy rate one common', kind='fomc_statement'):
    return {'event_id': event_id, 'event_type': kind, 'market_et': f'2020-01-01T14:{minute:02d}:00-05:00',
            'text_cutoff_utc': f'2020-01-01T19:{minute:02d}:00+00:00', 'model_text': text, 'text': text}


class FedTextSemanticsTests(unittest.TestCase):
    def test_source_normalization_preserves_numeric_table_lines(self):
        value = normalize('Page 12\nFederal Open Market Committee\n_____\n2\n2.0 percent')
        self.assertEqual(numeric_counter(value), {('2', ''): 1, ('2', 'pct'): 1})
        self.assertEqual(numeric_counter('2.0% 2 percent 1.2.3'), {('2', 'pct'): 2, ('nondecimal:1.2.3', ''): 1})

    def test_same_instant_and_not_ready_document_are_ineligible(self):
        rows = [row('a', 0), row('b', 0), row('c', 4), row('d', 10), row('e', 15, kind='fomc_minutes')]
        previous = previous_public(rows)
        np.testing.assert_array_equal(previous, [-1, -1, -1, 2, -1])

    def test_novelty_has_explicit_unknown_mask_and_fit_local_vocabulary(self):
        rows = [row('a', 0), row('b', 10), row('c', 20, 'uniqueheldoutword'), row('d', 30, 'uniqueheldoutword')]
        previous = previous_public(rows)
        features = {'QwenFirst2048': np.arange(8).reshape(4, 2), 'QwenFull': np.arange(8).reshape(4, 2)}
        output, audit = novelty_fold(rows, np.array([0, 1]), np.array([2, 3]), previous, features)
        self.assertEqual(audit['vocabulary_fit_event_ids'], ['a', 'b'])
        self.assertEqual(output['fit']['has_previous'][0], 0)
        self.assertEqual(output['fit']['TFIDF'][0].nnz, 0)
        np.testing.assert_array_equal(output['fit']['QwenFull'][0], [0, 0])
        # Both dev documents have only vocabulary-unknown content, so their lexical delta is zero.
        self.assertEqual(output['development']['TFIDF'][1].nnz, 0)

    def test_numeric_occurrence_check_detects_lost_source_number(self):
        r = row('a', 0, 'inflation 2 percent')
        r['text'] = 'inflation 2 percent and 3 percent'
        count = lexical_counts([r])[0]
        self.assertEqual(count['source_numeric_occurrences_missing_after_model_text'], 1)
        self.assertEqual(count['policy_phrase_counts']['inflation'], 1)

    def test_single_category_fit_is_reported_as_majority_fallback(self):
        rows = [row('a', 0), row('b', 10), row('c', 20, kind='fomc_minutes')]
        metrics, _, support = classify_fold(rows, {}, np.array([0, 1]), np.array([2]))
        self.assertTrue(support['single_class_fit_fallback'])
        self.assertEqual(support['development_types_absent_from_fit'], ['fomc_minutes'])
        self.assertEqual(metrics['QwenFull']['accuracy'], 0.)


if __name__ == '__main__':
    unittest.main()
