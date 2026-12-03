"""CPU checks for normalized-paragraph provenance and token accounting."""
import hashlib
import unittest

from scripts.encode_fed_qwen_paragraphs import recover_paragraphs, segment, pooled
from scripts.qwen_input_policy import MODEL_DEFAULT, frame_sequences
import numpy as np


class ParagraphEncodingTest(unittest.TestCase):
    def sample(self):
        text = '货币政策 🌐\nseñor e\u0301\n終わり'
        paras = text.split('\n')
        spans=[];offset=0
        for p in paras:
            spans.append([offset,offset+len(p)]);offset+=len(p)+1
        digest=hashlib.sha256(text.encode()).hexdigest()
        row={'event_id':'event','model_text':text,'model_text_sha256':digest}
        record={'event_id':'event','model_text_sha256':digest,'model_text_chars':len(text),
                'boundary_class':'normalized_web_paragraphs','paragraph_count':len(spans),
                'paragraph_spans':spans,'reassembly_sha256':digest}
        return row,record,paras

    def test_unicode_exact_reassembly_and_source_mismatch(self):
        row,record,paras=self.sample()
        self.assertEqual(recover_paragraphs(row,record),paras)
        with self.assertRaises(ValueError):recover_paragraphs({**row,'model_text':row['model_text']+'x'},record)
        with self.assertRaises(ValueError):recover_paragraphs(row,{**record,'model_text_sha256':'0'*64})
        bad=[p[:] for p in record['paragraph_spans']];bad[1][0]+=1
        with self.assertRaises(ValueError):recover_paragraphs(row,{**record,'paragraph_spans':bad})
        with self.assertRaises(ValueError):recover_paragraphs(row,{**record,'reassembly_sha256':'0'*64})

    def test_unknown_boundary_is_rejected(self):
        row,record,_=self.sample()
        with self.assertRaises(ValueError):recover_paragraphs(row,{**record,'boundary_class':'pdf_lines_unknown'})

    def test_paragraph_token_budget_partial_and_framing(self):
        paragraph_tokens=[list(range(700)),list(range(700,2200)),list(range(2200,3000))]
        parts,prefix=segment(paragraph_tokens)
        self.assertEqual([len(p) for p in parts],[700,1024,476,800])
        self.assertEqual([len(p) for _,p in prefix],[700,1024,324])
        self.assertEqual([i for i,_ in prefix],[0,1,2])
        self.assertEqual([t for _,p in prefix for t in p],list(range(2048)))
        self.assertEqual([len(p) for p in frame_sequences(parts,MODEL_DEFAULT,1025)],[701,1025,477,801])
        with self.assertRaises(ValueError):segment([[1]],chunk_size=1023)
        with self.assertRaises(ValueError):segment([[]])

    def test_pooled_weight_and_unit_norm(self):
        result=pooled([[1.,0.],[0.,1.]],[1,3])
        np.testing.assert_allclose(result,np.array([1,3])/np.sqrt(10),rtol=1e-6)
        with self.assertRaises(ValueError):pooled([[1.,0.],[-1.,0.]],[1,1])

if __name__=='__main__':unittest.main()
