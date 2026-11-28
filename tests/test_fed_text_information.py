"""Scientific controls for the fixed low-capacity Fed text references."""
import tempfile
from pathlib import Path
import unittest
import numpy as np

from scripts.run_fed_text_information import (bounded_legacy_prices, date_folds,
    full_embeddings, instant_weights, weighted_median, weighted_metrics, representations)


class FedTextInformationTests(unittest.TestCase):
    def test_duplicate_documents_have_one_instant_total_weight(self):
        w = instant_weights(['a', 'a', 'b'])
        np.testing.assert_array_equal(w, [.5, .5, 1.])
        y = np.array([[0.], [0.], [10.]])
        self.assertEqual(weighted_metrics(y, np.zeros_like(y), w)['mean_mae_bp'], 5.)
        np.testing.assert_array_equal(weighted_median(y, w), [0.])

    def test_dates_stay_whole_and_shared_bar_is_purged(self):
        rows = [{'event_id': str(i), 'market_et': f'2020-01-{d:02d} 14:00:00'}
                for i, d in enumerate([1, 1, 2, 3, 4, 5, 6, 7, 8])]
        supports = [{i} for i in range(len(rows))]
        supports[2] = {2, 99}
        supports[3] = {3, 99}
        folds, report = date_folds(rows, supports)
        self.assertNotIn(2, folds[0][0])
        for fit, dev in folds:
            self.assertFalse(set().union(*(supports[i] for i in fit)) & set().union(*(supports[i] for i in dev)))
        self.assertEqual(report['date_blocks'][0], ['2020-01-01', '2020-01-02', 2])

    def test_later_invalid_price_is_never_parsed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'prices.csv'
            p.write_text('date,Open,High,Low,Close\n2020-01-01 09:30:00,1,1,1,1\n2021-01-01 09:30:00,BAD,BAD,BAD,BAD\n')
            bars, _ = bounded_legacy_prices(p, '2020-01-01 16:00:00')
            self.assertEqual(len(bars), 1)

    def test_full_pooling_respects_chunk_token_mass(self):
        z = {'doc_offsets': np.array([0, 2]), 'chunk_token_counts': np.array([3, 1]),
             'doc_token_counts': np.array([4]), 'chunk_embeddings': np.array([[1., 0.], [0., 1.]])}
        np.testing.assert_allclose(full_embeddings(z), [[3 / np.sqrt(10), 1 / np.sqrt(10)]])
        z['doc_token_counts'][0] = 5
        with self.assertRaises(ValueError):
            full_embeddings(z)

    def test_tfidf_vocabulary_is_fit_local(self):
        fit = [{'model_text': 'policy rate common'}, {'model_text': 'policy rate common'}]
        dev = [{'model_text': 'uniqueheldoutword'}]
        _, v = representations('TFIDF', fit, dev, {}, {})
        self.assertEqual(v.nnz, 0)


if __name__ == '__main__':
    unittest.main()
