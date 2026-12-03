from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import pytest

spec=spec_from_file_location('paragraph_preparer',Path(__file__).with_name('prepare_train_paragraphs.py'))
module=module_from_spec(spec);spec.loader.exec_module(module)


def test_unicode_spans_preserve_every_character():
    text='First paragraph—still intact.\n经济增长 stays here.\nThird paragraph.'
    spans=module.locate(text)
    assert [text[a:b] for a,b in spans]==['First paragraph—still intact.','经济增长 stays here.','Third paragraph.']
    assert '\n'.join(text[a:b] for a,b in spans)==text


def test_unknown_line_layout_is_rejected():
    for text in ('first\n\nsecond','first\r\nsecond','first\n'):
        with pytest.raises(ValueError):module.locate(text)
