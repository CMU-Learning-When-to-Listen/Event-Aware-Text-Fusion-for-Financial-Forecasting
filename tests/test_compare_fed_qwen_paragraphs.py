"""Synthetic-only tests of fixed training-fold paragraph comparisons."""
import unittest
import hashlib
import numpy as np
from scripts.compare_fed_qwen_paragraphs import (UNKNOWN, align_paragraphs, restrict_folds, compare, ARMS,
    validate_paragraph_audit, verify_cache_event_ids, ENCODER_COMMIT, ENCODER_SOURCES, MAP_SHA, PINS)


class ParagraphComparisonTest(unittest.TestCase):
    def test_paragraph_audit_requires_complete_pinned_sources_and_commit(self):
        manifest={'revision':'revision','model_files_sha256':{'model':'weights'}}
        sources={key:'source-hash' for key in ENCODER_SOURCES}
        audit={'train_npz_sha256':'npz','source_train_jsonl_sha256':PINS['text'],'map_sha256':MAP_SHA,
               'documents':170,'paragraphs':5359,'excluded_unknown_id':UNKNOWN,'input_policy':'model-default-v2',
               'model_revision':'revision','model_files_sha256':{'model':'weights'},'model_manifest_sha256':'manifest',
               'code_commit':ENCODER_COMMIT,'validation_or_test_opened':False,'source_sha256':sources}
        check=lambda value:validate_paragraph_audit(value,manifest,'manifest','npz',lambda _: 'source-hash')
        check(audit)
        variants=[{**audit,'source_sha256':{}},
                  {**audit,'source_sha256':dict(list(sources.items())[:-1])},
                  {**audit,'code_commit':'0'*40},{**audit,'model_manifest_sha256':'bad'},
                  {**audit,'source_sha256':{**sources,next(iter(sources)):'wrong'}}]
        for bad in variants:
            with self.subTest(bad=bad),self.assertRaises(ValueError):check(bad)

    def test_paragraph_id_digest_uses_exact_cache_order(self):
        ids=np.array(['évent-a','event-b','event-c'])
        digest=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        verify_cache_event_ids(ids,digest)
        with self.assertRaises(ValueError):verify_cache_event_ids(ids[::-1],digest)
        with self.assertRaises(ValueError):verify_cache_event_ids(ids,'bad')

    def rows(self):
        return [{'event_id':UNKNOWN if i==168 else f'event-{i}',
                 'market_et':f'2018-01-{1+i%28:02d}T10:00:00',
                 'event_type':'statement' if i%2 else 'minutes'} for i in range(171)]

    def test_restrict_original_fold_membership_and_exclusion(self):
        rows=self.rows();eligible=[r['event_id'] for r in rows if r['event_id']!=UNKNOWN]
        original=[(np.arange(0,3),np.array([3,4])),(np.arange(0,5),np.array([5,6])),
                  (np.arange(0,7),np.array([7,168]))]
        restricted=restrict_folds(rows,original,eligible)
        self.assertEqual([list(dev) for _,dev in restricted],[[3,4],[5,6],[7]])
        self.assertEqual(list(restricted[2][0]),list(original[2][0]))
        with self.assertRaises(ValueError):restrict_folds(rows,original,eligible[:-1])

    def test_align_requires_exact_ids_and_unit_embeddings(self):
        rows=self.rows();ids=[r['event_id'] for r in rows if r['event_id']!=UNKNOWN]
        vectors=np.zeros((170,1024));vectors[:,0]=1
        aligned,_=align_paragraphs(rows,ids[::-1],vectors,vectors)
        self.assertEqual(aligned['FullParagraph'][0,0],1)
        self.assertEqual(aligned['FullParagraph'][168,0],0)
        bad=vectors.copy();bad[2,0]=2
        with self.assertRaises(ValueError):align_paragraphs(rows,ids,bad,vectors)
        with self.assertRaises(ValueError):align_paragraphs(rows,ids[:-1]+ids[:1],vectors,vectors)

    def test_zero_text_arms_match_price_and_scalers_exclude_dev(self):
        rows=self.rows();n=len(rows);rng=np.random.default_rng(5)
        features={'price':rng.normal(size=(n,12)), 'availability':rng.normal(size=(n,3)),
                  'full':np.zeros((n,1024))}
        y=rng.normal(size=(n,2));folds=[(np.arange(0,4),np.array([4,5])),
                                      (np.arange(0,6),np.array([6,7])),
                                      (np.arange(0,8),np.array([8,9]))]
        representations={name:np.zeros((n,1024)) for name in ARMS[1:]}
        result,selected,sensitivity,private,scalers=compare(rows,features,y,folds,representations)
        for arm in ARMS[1:]:
            self.assertEqual(selected[arm],selected['PriceMetadata'])
            for value in sensitivity[arm].values():
                self.assertAlmostEqual(value['pooled'],0.,places=10)
                for fold in value['folds']:self.assertAlmostEqual(fold,0.,places=10)
            np.testing.assert_allclose(private[arm+'_a1_fold1_prediction'],private['PriceMetadata_a1_fold1_prediction'],atol=1e-10)
        self.assertEqual(list(scalers['PriceMetadata_fold1_fit_event_ids']),[r['event_id'] for r in rows[:4]])
        self.assertEqual(list(scalers['PriceMetadata_fold1_dev_event_ids']),[r['event_id'] for r in rows[4:6]])
        self.assertEqual(len(result['PriceMetadata']),3)
        self.assertLess(result['PriceMetadata'][0]['folds'][0]['solver']['normal_equation_relative_residual'],1e-5)

if __name__=='__main__':unittest.main()
