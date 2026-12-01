import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scripts.fed_text_only_corrected_ridge import weights,validate_folds,design,fit_solver,adopt_reference_weights
from scripts.score_fed_text_only_corrected_ridge import score

class CorrectedTextReferenceTests(unittest.TestCase):
    def test_instant_weights_split_equal_instants(self):
        np.testing.assert_allclose(weights(['a','a','b']),[.5,.5,1.])

    def test_reference_weight_bytes_and_mismatch(self):
        reference=np.array([1/3,1/3,1/3,1],dtype=np.float32)
        result,difference=adopt_reference_weights(['a','a','a','b'],reference)
        self.assertEqual(result.dtype,reference.dtype);self.assertEqual(result.tobytes(),reference.tobytes())
        self.assertGreater(difference,0);self.assertFalse(np.shares_memory(result,reference))
        with self.assertRaises(ValueError):adopt_reference_weights(['a','a','a','b'],np.ones(4))

    def test_chronology_and_support_are_required(self):
        import datetime
        start=datetime.date(2000,1,1)
        rows=[{'market_et':(start+datetime.timedelta(days=i)).isoformat()+'T14:00:00-05:00'} for i in range(171)]
        folds=[(np.arange(42),np.arange(42,84)),(np.arange(84),np.arange(84,129)),(np.arange(129),np.arange(129,171))]
        audit={'folds':[{'fit_docs':len(f),'development_docs':len(v),'cross_fold_shared_bars':0} for f,v in folds]}
        validate_folds(rows,folds,audit)
        broken=[(folds[0][1],folds[0][0]),*folds[1:]]
        with self.assertRaises(ValueError):validate_folds(rows,broken,audit)
        audit['folds'][0]['cross_fold_shared_bars']=1
        with self.assertRaises(ValueError):validate_folds(rows,folds,audit)

    def test_no_guard_on_invalid_freeze(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);f=root/'frozen';f.mkdir();(f/'frozen.json').write_text('{}')
            a=SimpleNamespace(frozen=f,out=root/'score',frozen_sha256='0'*64,labels=root/'never-read.npz')
            with self.assertRaises(ValueError):score(a)
            self.assertFalse((root/'development-scoring-started.json').exists())

    def test_fold_local_metadata_and_corrected_embedding(self):
        try:import sklearn
        except ImportError:self.skipTest('scikit-learn unavailable')
        train=[{'event_type':'statement','market_et':'2020-01-06T14:00:00-05:00'}, {'event_type':'speech','market_et':'2020-01-07T14:00:00-05:00'}, {'event_type':'speech','market_et':'2020-01-07T14:00:00-05:00'}]
        val=[{'event_type':'unseen','market_et':'2020-01-08T10:00:00-05:00'}]
        avail=np.array([[1.,0,0],[2,1,3],[4,1,3]]);future=np.array([[1e9,0,0]])
        x,z,s=design(train,val,avail,future)
        x2,z2,s2=design(train,val,avail,np.array([[1.,0,0]]))
        np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(s['mean'],s2['mean']);self.assertFalse(np.array_equal(z,z2))
        self.assertEqual(x.shape[1],len(s['categories'][0])+len(s['categories'][1])+2+3)
        u=np.zeros((3,1024));v=np.zeros((1,1024));xf,zf,sf=design(train,val,avail,future,u,v)
        self.assertEqual(xf.shape[1],x.shape[1]+1024);self.assertEqual(zf.shape[1],xf.shape[1])
        self.assertNotIn('unseen',s['categories'][0])

    def test_lsqr_certificate_on_synthetic_data(self):
        try:import sklearn
        except ImportError:self.skipTest('scikit-learn unavailable')
        rng=np.random.default_rng(12);x=rng.normal(size=(40,8));y=x@rng.normal(size=(8,2));w=np.ones(40)
        pred,model,cert=fit_solver(x,x,y,w,100.)
        self.assertEqual(pred.shape,(40,2));self.assertLess(cert['normal_equation_relative_residual'],1e-5)
        self.assertLess(cert['intercept_abs_residual'],1e-5)

if __name__=='__main__':unittest.main()
