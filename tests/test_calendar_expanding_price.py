"""Expanding-fold support isolation and saved-third-fold reuse checks."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_calendar_expanding_price import make_folds,reuse_third,FOLDS


class ExpandingTests(unittest.TestCase):
    def test_boundaries_purge_whole_support(self):
        sessions=['2011-12-28','2011-12-29','2012-01-03','2012-01-04','2013-12-30','2013-12-31','2014-01-02','2014-01-03','2015-12-30','2015-12-31']
        times=np.concatenate([pd.date_range(day+' 09:30',periods=78,freq='5min').to_numpy() for day in sessions])
        close=np.arange(len(times))*.001+100
        bars=pd.DataFrame({'date':times,'Open':close,'High':close+.01,'Low':close-.01,'Close':close})
        cohorts,audit=make_folds(bars,np.arange(len(times)),FOLDS['outer2014_15'])
        self.assertEqual(audit['cross_fold_shared_bars'],{'fit_select':0,'fit_score':0,'select_score':0})
        bounds=[times[0],np.datetime64('2012-01-01'),np.datetime64('2014-01-01'),np.datetime64('2016-01-01')]
        for index,name in enumerate(('fit','select','score')):
            used=times[cohorts[name].used_bar_mask]
            self.assertTrue((used>=bounds[index]).all())
            self.assertTrue((used+np.timedelta64(5,'m')<=bounds[index+1]).all())
        self.assertLess(cohorts['fit'].times.max(),np.datetime64('2012-01-01'))
        self.assertGreaterEqual(cohorts['score'].times.min(),np.datetime64('2014-01-01'))

    def test_third_fold_reuses_forecasts_without_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)/'base';features=Path(directory)/'features';base.mkdir();features.mkdir()
            truth=np.arange(12).reshape(2,6).astype(float)
            times=np.array(['2018-01-02T12:00','2018-01-02T12:05'],dtype='datetime64[ns]')
            median=np.full_like(truth,2);ridge=truth*.1;augmented=truth*.2
            np.savez(base/'private-score-predictions.npz',truth=truth,anchor_times=times.astype(str),ridge=ridge,trainMedian=median)
            np.savez(features/'private-score-predictions.npz',truth=truth,anchor_times=times.astype(str),feature_gbdt_mae=augmented,TrainMedian=median)
            metric={'mean_mae_bp':1}
            (base/'metrics.json').write_text(json.dumps({'selected_alpha':10000,'fold_metrics':{name:{'ridge':metric,'trainMedian':metric} for name in ('fit','select')}}))
            (features/'metrics.json').write_text(json.dumps({'fold_metrics':{name:{'feature_gbdt_mae':metric} for name in ('fit','select')}}))
            folds={'score':SimpleNamespace(returns=truth,times=times)}
            with patch('sklearn.linear_model.Ridge.fit',side_effect=AssertionError('must not refit')),patch('sklearn.ensemble.HistGradientBoostingRegressor.fit',side_effect=AssertionError('must not refit')):
                predictions,metrics,alpha=reuse_third(folds,base,features)
            self.assertEqual(alpha,10000)
            np.testing.assert_array_equal(predictions['Ridge'],ridge)
            np.testing.assert_array_equal(predictions['AugmentedGBDT-MAE'],augmented)
            folds['score'].returns=truth+1
            with self.assertRaises(AssertionError):reuse_third(folds,base,features)


if __name__=='__main__':unittest.main()
