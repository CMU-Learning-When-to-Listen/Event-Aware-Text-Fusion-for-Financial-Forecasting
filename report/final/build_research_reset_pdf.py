#!/usr/bin/env python3
"""Render the canonical Markdown narrative as a development-only PDF."""
from pathlib import Path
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
BASE = 'https://github.com/DaezeI/11785-GS-Fuse-Submission-Public/blob/0856c9915ffdf602021a01e2d5b152efb1763f41/'


def link(match):
    destination = match.group(2)
    if destination.startswith(('http://', 'https://', '#')):
        return match.group(0)
    target = (SOURCE.parent / destination).resolve().relative_to(ROOT)
    if not (ROOT / target).is_file():
        raise FileNotFoundError(target)
    return f'[{match.group(1)}]({BASE}{target.as_posix()})'


with tempfile.TemporaryDirectory(prefix='gs-fuse-pdf-') as temp:
    temp = Path(temp)
    source = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, SOURCE.read_text())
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
