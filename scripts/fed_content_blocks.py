"""Opt-in HTML content blocks for future Fed ingestion; never rewrites old inputs.

Call with an explicitly chosen document-body selector. The result preserves
heading/paragraph/list/table order, list identity and table cell/header structure.
It does not guarantee arbitrary direct HTML text, image transcription, source
availability, PDF parity, or boilerplate filtering.
"""
from bs4 import BeautifulSoup, NavigableString, Tag

_SKIP = {'script', 'style', 'noscript', 'template'}
_LISTS = {'ul', 'ol'}

def _clean(parts):
    return ' '.join(''.join(parts).split())

def extract_content_blocks(html, selector):
    """Return independent structured blocks from exactly one selected HTML body."""
    soup = BeautifulSoup(html, 'html.parser')
    matches = soup.select(selector)
    if len(matches) != 1:
        raise ValueError('selector must match exactly one document body')
    output = []
    list_counter = 0

    def table_block(table):
        if table.find('table') is not None:
            raise ValueError('nested tables need explicit manual handling')
        rows = []
        for tr in table.find_all('tr'):
            if tr.find_parent('table') is not table:
                continue
            cells = []
            for cell in tr.find_all(['th', 'td'], recursive=False):
                text = ' '.join(cell.stripped_strings)
                cells.append({'text': text, 'header': cell.name == 'th',
                              'scope': cell.get('scope'),
                              'rowspan': int(cell.get('rowspan', 1)),
                              'colspan': int(cell.get('colspan', 1))})
            if cells:
                rows.append(cells)
        if rows:
            caption = table.find('caption', recursive=False)
            output.append({'kind': 'table', 'caption': ' '.join(caption.stripped_strings) if caption else None,
                           'rows': rows})

    def text_parts(node, kind, depth=0, list_type=None, list_start=None, item_value=None,
                   item_id=None, item_index=None, ordinal=None, parent_item_id=None):
        parts = []
        def flush():
            text = _clean(parts)
            if text:
                block = {'kind': kind, 'text': text}
                if kind == 'list_item':
                    block.update(depth=depth, list_type=list_type,
                                 list_start=list_start, item_value=item_value, item_id=item_id,
                                 item_index=item_index, ordinal=ordinal, parent_item_id=parent_item_id)
                output.append(block)
            parts.clear()
        def visit(child):
            if isinstance(child, NavigableString):
                parts.append(str(child)); return
            if not isinstance(child, Tag) or child.name in _SKIP:
                return
            if child.name in _LISTS:
                flush(); walk_list(child, depth + 1, item_id); return
            if child.name == 'table':
                flush(); table_block(child); return
            if child.name == 'br':
                parts.append(' '); return
            # A paragraph within a list item belongs to that item, not twice.
            for c in child.children:
                visit(c)
            if child.name in {'p', 'div'}:
                parts.append(' ')
        for child in node.children:
            visit(child)
        flush()

    def walk_list(node, depth, parent_item_id=None):
        nonlocal list_counter
        list_counter += 1
        list_id = list_counter
        children = [c for c in node.children if isinstance(c, Tag) and c.name == 'li']
        start = int(node['start']) if node.name == 'ol' and node.has_attr('start') else None
        reverse = node.name == 'ol' and node.has_attr('reversed')
        current = start if start is not None else (len(children) if reverse else 1)
        for index, child in enumerate(children, 1):
            value = int(child['value']) if child.has_attr('value') else None
            if node.name == 'ol' and value is not None:
                current = value
            ordinal = current if node.name == 'ol' else None
            item_id = f'list-{list_id}-item-{index}'
            text_parts(child, 'list_item', depth, node.name, start, value,
                       item_id, index, ordinal, parent_item_id)
            current += -1 if reverse else 1

    def walk(node):
        for child in node.children:
            if not isinstance(child, Tag) or child.name in _SKIP:
                continue
            if child.name in {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}:
                text = ' '.join(child.stripped_strings)
                if text:
                    output.append({'kind': 'heading', 'level': int(child.name[1]), 'text': text})
            elif child.name == 'p':
                text_parts(child, 'paragraph')
            elif child.name in _LISTS:
                walk_list(child, 1)
            elif child.name == 'table':
                table_block(child)
            else:
                walk(child)
    walk(matches[0])
    return output
