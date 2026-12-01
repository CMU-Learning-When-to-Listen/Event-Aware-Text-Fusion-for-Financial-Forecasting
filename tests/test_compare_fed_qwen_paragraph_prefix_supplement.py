"""Synthetic-only tests of the matched First2048 supplement."""
import unittest
import numpy as np
from scripts.compare_fed_qwen_paragraph_prefix_supplement import aligned_prefix,validate_original_receipts,fit_supplement,ARM,UNKNOWN
from scripts.run_fed_price_text_references import matrices,subset
from scripts.run_fed_text_information import instant_weights

class PrefixSupplementTest(unittest.TestCase):
    def rows(self):
        return [{'event_id':UNKNOWN if i==168 else f'event{i}',
                 'market_et':f'2018-01-{1+i%28:02d}T10:00:00',
                 'event_type':'statement' if i%2 else 'minutes'} for i in range(171)]

    def test_pinned_first2048_order_token_accounting_and_unit_norm(self):
        rows=self.rows();ids=np.array([r['event_id'] for r in rows])[::-1]
        vectors=np.zeros((171,1024),np.float32);vectors[np.arange(171),np.arange(171)]=1
        counts=np.arange(171)+2000;first=np.minimum(counts,2048)
        q={'event_ids':ids,'first2048_embeddings':vectors,'doc_token_counts':counts,
           'first2048_token_counts':first,'first2048_model_input_token_counts':first+1}
        aligned=aligned_prefix(rows,q)
        self.assertEqual(aligned[0,170],1);self.assertEqual(aligned[-1,0],1)
        for key in ('first2048_model_input_token_counts','first2048_token_counts'):
            bad=dict(q);bad[key]=q[key].copy();bad[key][0]+=1
            with self.assertRaises(ValueError):aligned_prefix(rows,bad)
        bad=dict(q);bad['first2048_embeddings']=vectors.copy();bad['first2048_embeddings'][0]*=2
        with self.assertRaises(ValueError):aligned_prefix(rows,bad)

    def test_rejects_changed_original_fold_receipts(self):
        rows=self.rows();folds=[(np.arange(42),np.arange(42,84)),(np.arange(84),np.arange(84,129)),(np.arange(129),np.array(list(range(129,168))+[169,170]))]
        y=np.arange(342).reshape(171,2);scalers={};oof={}
        for number,(fit,dev) in enumerate(folds,1):
            key=f'FullParagraph_fold{number}';scalers[key+'_fit_event_ids']=np.array([rows[i]['event_id'] for i in fit]);scalers[key+'_dev_event_ids']=np.array([rows[i]['event_id'] for i in dev])
            key=f'FullParagraph_a1_fold{number}';oof[key+'_event_ids']=np.array([rows[i]['event_id'] for i in dev]);oof[key+'_truth']=y[dev];oof[key+'_weights']=instant_weights([rows[i]['market_et'] for i in dev])
        validate_original_receipts(rows,folds,scalers,oof,y)
        oof['FullParagraph_a1_fold2_weights']=oof['FullParagraph_a1_fold2_weights'].copy();oof['FullParagraph_a1_fold2_weights'][0]*=2
        with self.assertRaises(ValueError):validate_original_receipts(rows,folds,scalers,oof,y)

    def test_nine_synthetic_fits_and_shared_scaler_parity(self):
        rows=self.rows();n=len(rows);rng=np.random.default_rng(123)
        features={'price':rng.normal(size=(n,12)),'availability':rng.normal(size=(n,3)),'full':np.zeros((n,1024))}
        y=rng.normal(size=(n,2));folds=[(np.arange(4),np.array([4,5])),(np.arange(6),np.array([6,7])),(np.arange(8),np.array([8,9]))]
        prefix=rng.normal(size=(n,1024));old={}
        for number,(fit,dev) in enumerate(folds,1):
            _,_,sc=matrices('PriceMetadataFull',[rows[i] for i in fit],[rows[i] for i in dev],subset(features,fit),subset(features,dev))
            old[f'FullParagraph_fold{number}_mean']=sc.mean_;old[f'FullParagraph_fold{number}_scale']=sc.scale_;old[f'FullParagraph_fold{number}_variance']=sc.var_
        result,selected,pred,scalers=fit_supplement(rows,features,y,folds,prefix,old)
        self.assertEqual(len(result),3);self.assertEqual(sum(len(x['folds']) for x in result),9)
        self.assertIn(selected,(1.,100.,10000.));self.assertEqual(pred[f'{ARM}_a1_fold1_prediction'].shape,(2,2))
        np.testing.assert_array_equal(scalers[f'{ARM}_fold1_fit_event_ids'],[r['event_id'] for r in rows[:4]])
        bad=dict(old);bad['FullParagraph_fold1_mean']=old['FullParagraph_fold1_mean'].copy();bad['FullParagraph_fold1_mean'][0]+=1
        with self.assertRaises(ValueError):fit_supplement(rows,features,y,folds,prefix,bad)

if __name__=='__main__':unittest.main()
