#!/usr/bin/env python3
"""
Patch suspenselens_batch.py in place so that --texts accepts .txt and .csv files.

  .txt  split into sentences as before (split rule fixed for curly closing quotes ” ’ »)
  .csv  one sentence per row, used as given: no splitting, so the models rate exactly the
        units of the CSV (e.g. the sentences of the human annotation sheets).
        Text column: the first header containing "sentence" but not "id", else "text", else column 1.
        Rows with empty text are skipped. The title is taken from a .txt with the same name in the
        same folder if there is one, otherwise from the first row.

Usage (on the server, next to the script):  python patch_csv_input.py suspenselens_batch.py
A backup is written to suspenselens_batch.py.bak. Running the patch twice does nothing.
"""
import shutil, sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else 'suspenselens_batch.py')
src = path.read_text(encoding='utf-8')
if 'def read_sentence_csv' in src:
    sys.exit('already patched')

def sub(old, new, count=1):
    global src
    if src.count(old) != count:
        sys.exit(f'patch failed: expected {count} occurrence(s) of:\n{old}')
    src = src.replace(old, new)

# 1) imports
sub('import argparse, json, math, os, re, subprocess, sys, time, urllib.request, urllib.error',
    'import argparse, csv, json, math, os, re, subprocess, sys, time, urllib.request, urllib.error')

# 2) split rule: also end a sentence before a curly closing quote (the old rule dropped those sentences)
sub("""SPLIT_RE  = re.compile("[^.!?]+(?:[.!?]+(?=['\\"]?" + WS + "|\\\\Z)|\\\\Z)")""",
    """SPLIT_RE  = re.compile("[^.!?]+(?:[.!?]+(?=['\\"\\u2019\\u201d\\u00bb]?" + WS + "|\\\\Z)|\\\\Z)")""")

# 3) CSV reader
sub("""def split_sentences(raw):""", '''def read_sentence_csv(path):
    """CSV with one sentence per row -> (sentences, joined text)."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        sample = f.read(4096); f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',;\\t')
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(f, dialect))
    if not rows:
        raise RuntimeError(str(path) + ' is empty')
    header = [h.strip().lower() for h in rows[0]]
    col = next((i for i, h in enumerate(header) if 'sentence' in h and 'id' not in h), None)
    if col is None:
        col = next((i for i, h in enumerate(header) if h == 'text'), None)
    if col is None:
        raise RuntimeError(str(path) + ': no column named "sentence" or "text" in the header ' + str(rows[0]))
    texts = [js_trim(r[col].replace('\\r\\n', '\\n').replace('\\r', '\\n'))
             for r in rows[1:] if len(r) > col]
    texts = [t for t in texts if t]
    return [{'id': i, 'text': t} for i, t in enumerate(texts)], '\\n'.join(texts)


def split_sentences(raw):''')

# 4) session creation: CSV sentences are used as given
sub("""    raw = read_text(text_path)
    sentences = split_sentences(raw)
    session = {'author': extract_author(Path(text_path).name), 'title': extract_title(raw),""",
    """    if Path(text_path).suffix.lower() == '.csv':
        sentences, raw = read_sentence_csv(text_path)
        twin = Path(text_path).with_suffix('.txt')
        title = extract_title(read_text(twin)) if twin.exists() else extract_title(raw)
    else:
        raw = read_text(text_path)
        sentences = split_sentences(raw)
        title = extract_title(raw)
    session = {'author': extract_author(Path(text_path).name), 'title': title,""")

# 5) file discovery: .txt and .csv; a .csv wins over a .txt with the same name
sub("""    texts = [tp] if tp.is_file() else sorted(tp.glob('*.txt'))
    if not texts:
        sys.exit('no .txt files found in ' + str(tp))""",
    """    if tp.is_file():
        texts = [tp]
    else:
        found = {}
        for p in sorted(tp.glob('*.txt')) + sorted(tp.glob('*.csv')):   # .csv overrides .txt
            found[p.stem] = p
        texts = [found[k] for k in sorted(found)]
    if not texts:
        sys.exit('no .txt or .csv files found in ' + str(tp))""")
sub("""help='folder with .txt files (or a single .txt file)'""",
    """help='folder with .txt and/or .csv files, or a single file (.csv: one sentence per row, not re-split)'""")

shutil.copy2(path, str(path) + '.bak')
path.write_text(src, encoding='utf-8')
print('patched', path, '(backup:', str(path) + '.bak)')
