import pytest
from scripts.fed_content_blocks import extract_content_blocks

def test_document_order_nested_lists_and_no_duplicate_paragraphs():
    html = '''<main><p>Introduction <em>first</em>.</p><ol>
    <li><p>One <b>item</b>.</p><ul><li>Nested item</li></ul>After nested.</li>
    <li>Second item</li></ol><p>Final paragraph.</p></main>'''
    blocks = extract_content_blocks(html, 'main')
    assert [(x['kind'], x.get('text')) for x in blocks] == [
        ('paragraph', 'Introduction first.'), ('list_item', 'One item.'),
        ('list_item', 'Nested item'), ('list_item', 'After nested.'),
        ('list_item', 'Second item'), ('paragraph', 'Final paragraph.')]
    assert [(x['depth'], x['list_type']) for x in blocks if x['kind'] == 'list_item'] == [
        (1, 'ol'), (2, 'ul'), (1, 'ol'), (1, 'ol')]

def test_table_keeps_coordinates_headers_and_paragraph_order():
    html = '''<article><p>Context</p><table><thead><tr><th scope="col">Bank</th>
    <th scope="col">Limit</th></tr></thead><tbody><tr><th scope="row">Canada</th>
    <td>2,000</td></tr><tr><td>Mexico</td><td colspan="2">3,000</td></tr></tbody>
    </table><p>After</p></article>'''
    blocks = extract_content_blocks(html, 'article')
    assert [b['kind'] for b in blocks] == ['paragraph', 'table', 'paragraph']
    rows = blocks[1]['rows']
    assert [[cell['text'] for cell in row] for row in rows] == [
        ['Bank', 'Limit'], ['Canada', '2,000'], ['Mexico', '3,000']]
    assert rows[0][0]['header'] and rows[1][0]['scope'] == 'row'
    assert rows[2][1]['colspan'] == 2

def test_scope_is_explicit_and_nested_tables_are_rejected():
    with pytest.raises(ValueError, match='exactly one'):
        extract_content_blocks('<p>A</p><p>B</p>', 'p')
    with pytest.raises(ValueError, match='nested tables'):
        extract_content_blocks('<main><table><tr><td><table></table></td></tr></table></main>', 'main')

def test_inline_list_in_paragraph_retains_order():
    html = '<main><p>Before<ul><li>Item</li></ul>After</p></main>'
    assert [x['text'] for x in extract_content_blocks(html, 'main')] == ['Before', 'Item', 'After']


def test_ordered_list_start_and_explicit_item_value_are_retained():
    blocks = extract_content_blocks(
        '<main><ol start="4"><li>Fourth</li><li value="9">Ninth</li></ol></main>', 'main')
    assert [(b['list_start'], b['item_value'], b['text']) for b in blocks] == [
        (4, None, 'Fourth'), (4, 9, 'Ninth')]


def test_headings_caption_and_nested_continuation_identity():
    html = '''<main><h2>Strategy</h2><ol start="4"><li><p>Before</p>
    <ul><li>Child</li></ul>After</li><li value="9">Explicit</li><li>Next</li></ol>
    <h3>Limits</h3><table><caption>Currency limits</caption><tr><th>Bank</th>
    <th>Amount</th></tr><tr><td>Canada</td><td>2,000</td></tr></table></main>'''
    blocks = extract_content_blocks(html, 'main')
    assert [b['kind'] for b in blocks] == ['heading', 'list_item', 'list_item',
        'list_item', 'list_item', 'list_item', 'heading', 'table']
    assert (blocks[0]['level'], blocks[0]['text']) == (2, 'Strategy')
    before, child, after, explicit, following = blocks[1:6]
    assert before['item_id'] == after['item_id'] == child['parent_item_id']
    assert before['item_index'] == after['item_index'] == 1
    assert before['ordinal'] == after['ordinal'] == 4
    assert child['ordinal'] is None
    assert (explicit['ordinal'], following['ordinal']) == (9, 10)
    assert blocks[-1]['caption'] == 'Currency limits'
    assert blocks[-1]['rows'][1][0]['text'] == 'Canada'


def test_reversed_ordered_list_defaults_to_number_of_items():
    blocks = extract_content_blocks('<main><ol reversed><li>A</li><li>B</li></ol></main>', 'main')
    assert [b['ordinal'] for b in blocks] == [2, 1]
