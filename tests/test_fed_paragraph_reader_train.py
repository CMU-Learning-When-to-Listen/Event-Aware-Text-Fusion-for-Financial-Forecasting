from types import SimpleNamespace
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from scripts.run_fed_paragraph_reader_train import membership, unpack_paragraphs, donor_changes
from scripts import run_fed_joint_reader_pilot as pilot


def test_frozen_membership_is_intersection_not_resplit():
    ids=np.array(['a','unknown','b','c']);pids=np.array(['c','a','b'])
    keep,fit,dev=membership(ids,pids,np.array([0,2]),np.array([1,3]),unknown='unknown',expected=(2,1))
    np.testing.assert_array_equal(keep,[0,2,3]);np.testing.assert_array_equal(fit,[0,1]);np.testing.assert_array_equal(dev,[2])
    with pytest.raises(ValueError):membership(ids,['a','b','not-c'],[0,2],[1,3],unknown='unknown',expected=(2,1))


def test_paragraph_attention_excludes_prefix_partials_and_weighted_pool():
    v=np.zeros((4,1024),dtype=np.float32);v[0,0]=1;v[1,1]=1;v[2,2]=1;v[3,:]=999
    p0=np.zeros(1024,dtype=np.float32);p0[:2]=np.array([1,3])/np.sqrt(10)
    p1=np.zeros(1024,dtype=np.float32);p1[2]=1
    z={'event_ids':np.array(['a','b']),'doc_offsets':np.array([0,2,3]),'paragraph_chunk_offsets':np.arange(4),
       'paragraph_counts':np.array([2,1]),'chunk_embeddings':v,'chunk_content_token_counts':np.array([1,3,2,1]),
       'doc_content_token_counts':np.array([4,2]),'full_paragraph_embeddings':np.stack([p0,p1])}
    chunks,pooled=unpack_paragraphs(z,['b','a'],expected_full=3)
    np.testing.assert_array_equal(chunks[0],v[2:3]);np.testing.assert_array_equal(chunks[1],v[:2])
    np.testing.assert_allclose(pooled,np.stack([p1,p0]),rtol=1e-6)
    z['paragraph_chunk_offsets']=np.array([0,1,3,3])
    with pytest.raises(ValueError):unpack_paragraphs(z,['b','a'],expected_full=3)


def test_removed_donor_is_reported_and_previous_recomputed():
    def row(name,day):return {'event_id':name,'event_type':'fomc_statement','market_et':f'2017-01-{day:02}T14:00:00-05:00',
                              'text_cutoff_utc':f'2017-01-{day:02}T19:00:00+00:00'}
    rows=[row('a',1),row('excluded',2),row('c',3)]
    audit=donor_changes(rows,np.array([0,2]))
    assert audit['metadata']['changed_receivers']==1 and audit['metadata']['excluded_original_donor_receivers']==1
    assert audit['all_event_types']['changed_receivers']==1


def test_paired_metadata_preserves_slots_ages_and_order():
    rows=[{'text_cutoff_utc':'2018-01-01T19:00:00+00:00'},{'text_cutoff_utc':'2018-01-02T19:00:00+00:00'}]
    data={'metadata':np.arange(30,dtype=np.float32).reshape(2,15),'chunks':[np.ones((2,1024)),np.ones((1,1024))*2],
          'pooled':np.ones((2,1024)),'rows':rows,'ages':np.array([5.,5.])}
    scaler=StandardScaler().fit(data['metadata'])
    real=pilot.design(data,np.array([0,1]),scaler);control=pilot.design(data,np.array([0,1]),scaler,remove_language=True)
    for k in ('available','order','age'):assert np.array_equal(real[k].numpy(),control[k].numpy())
    np.testing.assert_array_equal(real['chunks'][:,:,1024:].numpy(),control['chunks'][:,:,1024:].numpy())
    assert not control['chunks'][:,:,:1024].count_nonzero() and not control['pooled'][:,:1024].count_nonzero()


def test_protocol_sha256_values_match_runner_pins():
    import re
    from pathlib import Path
    from scripts import run_fed_paragraph_reader_train as runner
    root=Path(__file__).resolve().parents[1]
    protocol=(root/'experiments/fed-paragraph-reader-train-v1/README.md').read_text()
    pins=re.findall(r'`([0-9a-f]{40,})`',protocol)
    assert pins==[runner.pilot.DEC_CHECKPOINT_SHA,runner.pilot.DEC_MANIFEST_SHA,runner.STATES_SHA,
                  runner.INITIAL_SHA,runner.PARA_SHA,runner.AGG_SHA]
    assert all(len(pin)==64 for pin in pins)


def test_formal_runtime_requires_torch_280(monkeypatch):
    from scripts import run_fed_paragraph_reader_train as runner
    monkeypatch.setattr(runner.torch, '__version__', '2.8.0+cu128')
    runner.require_original_torch_runtime()
    for version in ('2.5.1', '2.8.1', '2.9.0'):
        monkeypatch.setattr(runner.torch, '__version__', version)
        with pytest.raises(RuntimeError, match='2.8.0'):
            runner.require_original_torch_runtime()
