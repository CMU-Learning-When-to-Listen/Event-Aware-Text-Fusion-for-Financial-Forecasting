import numpy as np
import pytest
from scripts.probe_joint_policy_sensitivity import make_variants,expected_batch,replace_current,input_variants,token_check,ORIGINAL,EDIT,CONTROL


def test_joint_and_wording_controls_preserve_context():
    original='Before. '+ORIGINAL+'. After.';edited='Before. '+EDIT+'. After.'
    assert make_variants(original,edited)=='Before. '+CONTROL+'. After.'
    with pytest.raises(ValueError):make_variants(original,edited+' changed')
    with pytest.raises(ValueError):make_variants(original+' '+ORIGINAL,edited)

def test_reconstruct_original_eight_batch_and_reject_partial():
    assert expected_batch(18,100)==(16,24,2)
    with pytest.raises(ValueError):expected_batch(99,100)

def test_replace_only_unmasked_current_slot_and_do_not_mutate():
    current=np.zeros((2,3,1024),np.float32);mask=np.array([[False,False,True],[False,True,True]]);replacement=np.ones((2,1024),np.float32)
    actual=replace_current(current,mask,[1,0],replacement)
    assert not current.any() and np.array_equal(actual[0,1],replacement[0]) and np.array_equal(actual[1,0],replacement[1])
    assert not actual[0,0].any() and not actual[:,2].any()
    with pytest.raises(ValueError):replace_current(current,mask,[2,0],replacement)

def test_three_way_token_gate_and_framing():
    class Tokenizer:
        def __call__(self,x,add_special_tokens,truncation):
            ids=list(range(len(x)));return {'input_ids':ids+([151643] if add_special_tokens else [])}
    _,same=token_check(Tokenizer(),'abc','xyz','def');assert same['all_three_equal']
    _,different=token_check(Tokenizer(),'abc','xy','def');assert not different['all_three_equal']


def test_cached_and_reencoded_baselines_remain_distinct():
    current=np.zeros((1,2,1024),np.float32);original=np.ones((1,1024),np.float32);joint=original*2;keep=original*3
    outputs=input_variants(current,np.zeros((1,2),bool),[1],original,joint,keep)
    assert np.all(outputs['cached']==0)
    assert np.array_equal(outputs['original'][0,1],original[0])
    assert np.array_equal(outputs['joint'][0,1],joint[0])
    assert np.array_equal(outputs['keep'][0,1],keep[0])
    assert all(not v[0,0].any() for v in outputs.values())
