"""Synthetic-only numerical checks of paragraph-run aggregate analysis."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

PATH=Path(__file__).resolve().parents[1]/'results/event-distribution-paragraph-train-v1/analyze.py'
spec=importlib.util.spec_from_file_location('paragraph_analysis',PATH);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class ParagraphAnalysisTest(unittest.TestCase):
    def test_complete_curve_checks_schedule_exposure_and_finite_gradient(self):
        rows=[{'epoch':0,'updates':0,'dev_mae_bp':3.}]
        for epoch in range(1,201):
            row={'epoch':epoch,'updates':4*epoch,'events_seen':114*epoch,'replay_seen':8192*epoch,
                 'mean_gradient_norm':.1,'clipped_fraction':.2,'event_batch_objective_mean':1.}
            if epoch%10==0:row.update(train_mae_bp=2.,dev_mae_bp=3.)
            rows.append(row)
        module.validate_curves(rows)
        for epoch,key,value in ((5,'mean_gradient_norm',0.),(17,'event_batch_objective_mean',float('nan')),
                                (40,'events_seen',0),(10,'train_mae_bp',None)):
            changed=[dict(row) for row in rows]
            if value is None:del changed[epoch][key]
            else:changed[epoch][key]=value
            with self.subTest(epoch=epoch,key=key),self.assertRaises(ValueError):module.validate_curves(changed)

    def test_proper_pinball_coverage_width_and_weighting(self):
        truth=np.array([[0.]*6,[2.]*6]);median=np.zeros((2,6));q=np.stack([median-1,median,median+1],axis=-1)
        values=module.scoring_arrays(truth,median,q,[3,5]);weights=np.array([1.,3.])
        self.assertAlmostEqual(module.weighted(values['mae'],weights),1.5)
        self.assertAlmostEqual(module.weighted(values['coverage_80'],weights),.25)
        self.assertAlmostEqual(module.weighted(values['width_80_bp'],weights),2.)
        # q10/q50/q90 pinball means: for y=0 [0.1,0,0.1], for y=2 [0.3,1,0.9].
        np.testing.assert_allclose([module.weighted(values[k],weights) for k in ('pinball_q10','pinball_q50','pinball_q90')],[.25,.75,.7])
        self.assertAlmostEqual(module.weighted(values['pinball_mean'],weights),1.7/3)
        broken=q.copy();broken[0,0,0]=1
        with self.assertRaises(ValueError):module.scoring_arrays(truth,median,broken,[0])
        broken=q.copy();broken[0,0,1]=.1
        with self.assertRaises(ValueError):module.scoring_arrays(truth,median,broken,[0])

    def test_paired_block_sign_and_constant_interval(self):
        instants=np.array([f'2020-01-{1+i:02d}T10:00:00Z' for i in range(20)])
        delta=np.full(20,.75);weights=np.ones(20)
        for block in (5,10):
            result=module.block_gain(delta,weights,instants,block)
            self.assertAlmostEqual(result['gain_bp'],.75);np.testing.assert_allclose(result['ci95_bp'],[.75,.75])

    def test_primary_and_secondary_paired_gain_sign(self):
        n=20;truth=np.ones((n,6));w=np.ones(n);inst=np.array([f'2020-01-{1+i:02d}T10:00:00Z' for i in range(n)])
        def pred(level):
            m=np.full((n,6),level);return m,np.stack([m-1,m,m+1],axis=-1)
        predictors={'Price':pred(0.),'Metadata':pred(0.),'TextNative':pred(.25),'TextStd32':pred(.5)}
        result,pairs=module.aggregate_predictions(truth,w,inst,predictors)
        self.assertAlmostEqual(result['TextStd32']['20_30']['mae'],.5)
        self.assertAlmostEqual(pairs['TextStd32_vs_Metadata']['20_30']['mae']['5']['gain_bp'],.5)
        self.assertAlmostEqual(pairs['TextStd32_vs_TextNative']['all6']['mae']['10']['gain_bp'],.25)
        self.assertIn('pinball_mean',pairs['TextStd32_vs_Metadata']['20_30'])

if __name__=='__main__':unittest.main()
