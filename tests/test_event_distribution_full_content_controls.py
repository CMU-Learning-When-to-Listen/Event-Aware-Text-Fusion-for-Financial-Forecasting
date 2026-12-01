import unittest
import numpy as np
from scripts.event_distribution_full_content_controls import eligible, select_donors, intervene

class ContentControlsTests(unittest.TestCase):
    def setUp(self):
        self.target={'event_id':'target','event_type':'statement','market_et':'2020-01-03T14:00:00+00:00','text_cutoff_utc':'2020-01-03T14:05:00+00:00'}
        self.prior={'event_id':'prior','event_type':'statement','market_et':'2020-01-02T14:00:00+00:00','text_cutoff_utc':'2020-01-02T14:05:00+00:00'}

    def test_strict_time_kind_and_count(self):
        self.assertTrue(eligible(self.target,self.prior,2,2))
        for change in ({'event_type':'minutes'},{'market_et':self.target['market_et']},
                       {'market_et':'2020-01-04T14:00:00+00:00'},
                       {'text_cutoff_utc':self.target['text_cutoff_utc']},
                       {'market_et':'2020-01-03T14:00:00+00:00','text_cutoff_utc':'2020-01-03T13:59:00+00:00'}):
            self.assertFalse(eligible(self.target,{**self.prior,**change},2,2))
        self.assertFalse(eligible(self.target,self.prior,2,3))
        early_cutoff={**self.target,'text_cutoff_utc':'2020-01-03T14:03:00+00:00'}
        too_recent={**self.prior,'market_et':'2020-01-03T13:59:00+00:00','text_cutoff_utc':'2020-01-03T14:00:00+00:00'}
        self.assertFalse(eligible(early_cutoff,too_recent,2,2))

    def test_nearest_eligible_and_tie_break(self):
        near={**self.prior,'event_id':'z','market_et':'2020-01-03T13:50:00+00:00','text_cutoff_utc':'2020-01-03T13:55:00+00:00'}
        equal_time={**near,'event_id':'a'}
        self.assertEqual(select_donors([self.prior,near,equal_time,self.target],np.array([0,2,4,6,8]),[3]).tolist(),[1])

    def test_controls_preserve_layout_and_values(self):
        cur=np.array([[[1.,2.],[3.,4.],[0.,0.]]]); past=np.array([[[5.,6.],[0.,0.]]])
        cm=np.array([[False,False,True]]); pm=np.array([[False,True]])
        bank=np.array([[7.,8.],[9.,10.]]); offsets=np.array([0,2]); original=(cur.copy(),past.copy(),cm.copy(),pm.copy())
        c,p=intervene(cur,cm,past,pm,bank,offsets,[0],'past-only-donor')
        np.testing.assert_array_equal(c[0,:2],bank);np.testing.assert_array_equal(c[0,2],cur[0,2]);np.testing.assert_array_equal(p,past)
        c,p=intervene(cur,cm,past,pm,bank,offsets,[-1],'semantic-zero')
        self.assertTrue(np.all(c==0) and np.all(p==0))
        for x,y in zip((cur,past,cm,pm),original):np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):intervene(cur,cm,past,pm,bank,np.array([0,1]),[0],'past-only-donor')

    def test_metadata_only_discards_semantic_vectors(self):
        try:
            import torch
            from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
        except ImportError:
            self.skipTest('PyTorch unavailable')
        torch.manual_seed(0)
        model=JointEarlyFusion([1.]*6,foundation=DistributionPriceTransformer([1.]*6)).eval()
        x=torch.randn(1,4,35); t=torch.arange(-34,1).float()[None,:]; meta=torch.randn(1,15)
        c=torch.randn(1,2,1024);p=torch.randn(1,1,1024);cm=torch.tensor([[False,False]]);pm=torch.tensor([[False]]);ca=torch.zeros(1,2);pa=torch.ones(1,1)
        with torch.no_grad():
            a=model(x,t,meta,c,cm,p,pm,ca,pa,metadata_only=True)
            b=model(x,t,meta,c*3,cm,p*0,pm,ca,pa,metadata_only=True)
        self.assertTrue(torch.equal(a['median'],b['median'])); self.assertTrue(torch.equal(a['quantiles'],b['quantiles']))

    def test_date_block_interval_constant_gain(self):
        from scripts.score_event_distribution_full_content_controls import interval
        dates=np.array([f'2020-01-{i:02d}T14:00:00+00:00' for i in range(1,13)])
        result=interval(np.full(12,2.5),np.ones(12),dates,5)
        self.assertEqual(result['gain_bp'],2.5)
        self.assertEqual(result['ci95_bp'],[2.5,2.5])

if __name__=='__main__': unittest.main()
