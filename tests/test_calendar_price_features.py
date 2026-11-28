"""Hand-computed observed-only features and fit-only calendar fallback checks."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_calendar_price_features import past_only_features, CalendarMedian


class FeatureTests(unittest.TestCase):
    def fixture(self):
        close=np.arange(-34,1,dtype=float)*2
        history=np.array([[close-.5,close+1,close-1,close]])
        offsets=np.arange(-170,1,5,dtype=float)[None,:]
        return history,offsets,np.array(['2018-01-02T12:00'],dtype='datetime64[m]')

    def test_manual_features_preserve_raw_prefix(self):
        history,offsets,times=self.fixture()
        features,names=past_only_features(history,offsets,times)
        self.assertEqual(features.shape,(1,167))
        np.testing.assert_array_equal(features[:,:140],history.reshape(1,140))
        values=dict(zip(names,features[0]))
        self.assertEqual(values['close_change_12_observed_intervals_bp'],24)
        self.assertEqual(values['ohlc_range_last1_bars_bp'],2)
        self.assertEqual(values['ohlc_range_last3_bars_bp'],6)
        self.assertEqual(values['mean_bar_range_35_bp'],2)
        self.assertEqual(values['intraday_close_rms_last34_intervals_bp'],2)
        self.assertEqual(values['max_observed_gap_minutes'],5)
        self.assertEqual(values['history_has_session_gap'],0)
        self.assertEqual(values['weekday_1'],1) # Tuesday
        self.assertAlmostEqual(values['decision_minute_sin'],np.sin(2*np.pi*725/1440))

    def test_overnight_jump_is_not_intraday_volatility(self):
        history,offsets,times=self.fixture()
        offsets[:,:-1]-=1000
        history[:,:,-1]+=1000
        features,names=past_only_features(history,offsets,times)
        values=dict(zip(names,features[0]))
        self.assertEqual(values['latest_observed_gap_minutes'],1005)
        self.assertEqual(values['history_has_session_gap'],1)
        self.assertEqual(values['intraday_close_rms_last1_intervals_bp'],0)
        self.assertEqual(values['intraday_close_rms_last3_intervals_bp'],2)
        self.assertEqual(values['close_change_1_observed_intervals_bp'],1002)

    def test_rejects_future_or_extra_price_tokens(self):
        history,offsets,times=self.fixture()
        future=offsets.copy();future[:,-1]=5
        with self.assertRaises(ValueError):past_only_features(history,future,times)
        with self.assertRaises(ValueError):past_only_features(np.repeat(history,2,axis=-1),np.repeat(offsets,2,axis=-1),times)

    def test_other_rows_cannot_change_a_feature(self):
        history,offsets,times=self.fixture()
        first,names=past_only_features(history,offsets,times)
        combined,_=past_only_features(np.concatenate([history,history*1e9]),np.repeat(offsets,2,axis=0),np.repeat(times,2))
        np.testing.assert_array_equal(first[0],combined[0])


class CalendarTests(unittest.TestCase):
    def test_fixed_fallback_uses_fit_counts_and_labels_only(self):
        # 50 Mon9:35 rows qualify for joint median; 20 Tue rows only qualify
        # through pooled9:35 fallback; unseen13:05 uses global median.
        fit_times=np.array(['2018-01-01T09:30']*50+['2018-01-02T09:30']*20+['2018-01-03T10:30']*100,dtype='datetime64[m]')
        fit_y=np.repeat(np.array([1.]*50+[3.]*20+[9.]*100)[:,None],6,axis=1)
        estimator=CalendarMedian().fit(fit_times,fit_y)
        query=np.array(['2018-01-08T09:30','2018-01-09T09:30','2018-01-09T13:00'],dtype='datetime64[m]')
        predicted=estimator.predict(query)
        np.testing.assert_array_equal(predicted,np.repeat(np.array([[1.],[1.],[9.]]),6,axis=1))
        self.assertEqual(estimator.fit_samples_,170)
        before=estimator.global_median_.copy()
        estimator.predict(np.repeat(query,100))
        np.testing.assert_array_equal(before,estimator.global_median_)
        with self.assertRaises(TypeError):estimator.predict(query,targets=np.full((3,6),1e99))


if __name__=='__main__':unittest.main()
