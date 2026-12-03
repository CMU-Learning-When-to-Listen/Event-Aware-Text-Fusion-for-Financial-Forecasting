#!/usr/bin/env python3
"""Render the canonical Markdown narrative as a development-only PDF."""
from pathlib import Path
import argparse
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'report/final/research-reset-draft.md'
OUTPUT = ROOT / 'output/pdf/gs-fuse-research-reset-draft.pdf'
PANDOC = shutil.which('pandoc')
TEX = shutil.which('pdflatex')
if not PANDOC or not TEX:
    missing = ', '.join(name for name, value in [('pandoc', PANDOC), ('pdflatex', TEX)] if not value)
    raise SystemExit(f'Missing required executable(s): {missing}. Add them to PATH and retry.')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--evidence-commit')
args = parser.parse_args()
commit = args.evidence_commit or subprocess.check_output(
    ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
if not re.fullmatch('[0-9a-f]{40}', commit):
    raise ValueError('Use a full evidence commit SHA')
BASE = f'https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/{commit}/'


def link(match):
    destination = match.group(2)
    if destination.startswith(('http://', 'https://', '#')):
        return match.group(0)
    target = (SOURCE.parent / destination).resolve().relative_to(ROOT)
    if not (ROOT / target).is_file():
        raise FileNotFoundError(target)
    subprocess.run(['git', 'cat-file', '-e', f'{commit}:{target.as_posix()}'],
                   cwd=ROOT, check=True, capture_output=True)
    return f'[{match.group(1)}]({BASE}{target.as_posix()})'


def wrap_identifier(match):
    escapes = {
        '~': r'\textasciitilde{}\allowbreak{}',
        '+': r'+\allowbreak{}', ')': r')\allowbreak{}',
        '-': r'-\allowbreak{}', '_': r'\_\allowbreak{}',
    }
    text = ''.join(escapes.get(char, char) for char in match.group(1))
    return r'`\texttt{' + text + r'}`{=latex}'


with tempfile.TemporaryDirectory(prefix='gs-fuse-pdf-') as temp:
    temp = Path(temp)
    source = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, SOURCE.read_text())
    # Long architecture IDs must wrap rather than extend beyond the page.
    # Only simple identifier characters are admitted into the raw TeX span.
    source = re.sub(
        r'`([A-Za-z0-9+~()._=-]{71,})`',
        wrap_identifier, source)
    # PDF engine uses ASCII punctuation; mathematical minus signs remain visible.
    source = source.replace('—', '--').replace('–', '-').replace('‑', '-').replace('−', '-')
    (temp / 'draft.md').write_text(source)
    (temp / 'style.tex').write_text(r'''\usepackage{fancyhdr}
\usepackage{microtype}
\usepackage{xcolor}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\textsf{GS-FUSE / RESEARCH RESET}}
\fancyhead[R]{\small\textsf{DRAFT / DEVELOPMENT ONLY}}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\setlength{\headheight}{14pt}
\setlength{\emergencystretch}{3em}
''')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([PANDOC, str(temp / 'draft.md'), '--standalone', '--from=markdown',
                    '--pdf-engine=' + TEX, '-V', 'geometry:margin=0.8in',
                    '-V', 'fontsize=10pt', '-V', 'urlcolor=blue',
                    '--include-in-header=' + str(temp / 'style.tex'),
                    '-o', str(OUTPUT)], check=True, cwd=ROOT)
print(OUTPUT)
