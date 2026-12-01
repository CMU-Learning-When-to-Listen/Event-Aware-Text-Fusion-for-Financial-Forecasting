"""Check paired statistical orientation and the once-only outcome boundary."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scripts.run_event_distribution_score import (
    ARMS, BASES, block_interval, metrics_and_contrasts, checked_freeze,
    source_hashes, score, sha,
)


class EventDistributionScoreTest(unittest.TestCase):
    def test_date_block_interval_preserves_constant_paired_gain(self):
        result = block_interval(np.ones(4)*2, np.array([.5,.5,1.,1.]),
                                np.array(['2020-01-01T14:00']*2+['2020-01-02T14:00','2020-01-03T14:00']), 2, 50)
        self.assertEqual(result['gain_bp'], 2.)
        self.assertEqual(result['ci95_bp'], [2., 2.])

    def test_factorial_gain_and_primary_endpoint_orientation(self):
        y = np.zeros((3,6)); weights = np.ones(3)
        values = {'joint-Metadata':2., 'joint-Text':1., 'detached-Metadata':3.,
                  'detached-Text':3., 'joint-Price':4., 'detached-Price':4.}
        predictions = {k: np.full_like(y,v) for k,v in values.items()}
        quantiles = {k: np.stack([p-1,p,p+1],-1) for k,p in predictions.items()}
        with patch('scripts.run_event_distribution_score.block_interval',
                   side_effect=lambda e,w,i,b: {'gain_bp':float(np.average(e,weights=w))}):
            metrics, contrasts = metrics_and_contrasts(y,predictions,quantiles,weights,np.array(['2020-01-01']*3))
        self.assertEqual(metrics['joint-Text']['primary_20_30_mae_bp'],1.)
        self.assertEqual(contrasts['joint-Text_vs_joint-Metadata']['10']['gain_bp'],1.)
        self.assertEqual(contrasts['joint_minus_detached_text_gain']['10']['gain_bp'],1.)
        quantiles['joint-Text'][0,0,0]=10.
        with self.assertRaisesRegex(ValueError,'quantile'):
            metrics_and_contrasts(y,predictions,quantiles,weights,np.array(['2020-01-01']*3))

    def fake_freeze(self, root):
        arms={}
        for name in ARMS:
            folder=root/name;folder.mkdir()
            checkpoint=folder/'model.pt';checkpoint.write_bytes(name.encode())
            status=folder/'status.json';status.write_text(json.dumps({'status':'complete','checkpoint_sha256':sha(checkpoint)}))
            arms[name]={'checkpoint_path':str(checkpoint.relative_to(root)), 'checkpoint_sha256':sha(checkpoint),
                        'status_path':str(status.relative_to(root)),'status_sha256':sha(status)}
        path=root/'freeze.json';path.write_text(json.dumps({'schema':'event-distribution-refit-freeze-v1','status':'complete',
            'metadata_scaler':{'weighted_all_training':True,'mean':[0]*15,'scale':[1]*15},'arms':arms}))
        return path

    def test_changed_refit_or_missing_arm_rejects_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=self.fake_freeze(root)
            checked_freeze(path,sha(path))
            (root/ARMS[0]/'model.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):
                checked_freeze(path,sha(path))
            value=json.loads(path.read_text());del value['arms'][ARMS[-1]];path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'Four complete'):
                checked_freeze(path,sha(path))

    def test_existing_campaign_score_marker_prevents_any_label_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);freeze=self.fake_freeze(root);pred=root/'predictions';pred.mkdir()
            (pred/'predictions.npz').write_bytes(b'prediction-placeholder')
            receipt={'schema':'event-distribution-frozen-predictions-v1','status':'frozen',
                'freeze_sha256':sha(freeze),'source_sha256':source_hashes(),'development_labels_opened':False,
                'predictions_sha256':sha(pred/'predictions.npz')}
            (pred/'frozen-predictions.json').write_text(json.dumps(receipt))
            (root/'development-scoring-started.json').write_text('{}')
            args=SimpleNamespace(freeze=freeze,freeze_sha256=sha(freeze),predictions=pred,
                predictions_receipt_sha256=sha(pred/'frozen-predictions.json'),out=root/'score',labels=root/'does-not-exist.npz')
            with self.assertRaises(FileExistsError):
                score(args)
            self.assertFalse(args.out.exists())


if __name__ == '__main__':
    unittest.main()
