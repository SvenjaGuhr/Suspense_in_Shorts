#!/usr/bin/env python3
"""
Error-analysis workbooks: one .xlsx per story with the sheets T1-T4. Each row is one gold sentence;
the columns hold every human annotator, the majority vote and every model run side by side.

Columns per sheet (left to right)
  Sentence_ID, Sentence
  Gold reader / Gold char / Gold agree    majority vote and share of annotators agreeing (reader)
  Human mean / Human range                mean and max-min of the annotators' reader levels
  <model> mean / <model> range / <model> err    per model: reader level averaged over its runs,
                                          max-min across runs, and mean minus gold (+ = model higher)
  Models mean / Models err                over all models and runs
  H<a> reader, H<a> char, H<a> character, H<a> element             per human annotator
  <model> r<k> reader, ... char, ... character, ... element         per model and run
Reader-level columns carry a light color scale (0 = white, 5 = dark) for scanning.

In addition, all_annotations_long.csv holds every value in long format (one row per story, theory,
sentence and source) for systematic analysis in pandas.

Inputs
  --annotations-root   folder with one subfolder per story holding <story>_T1.xlsx ... _T4.xlsx,
                       one sheet per annotator (the input of build_gold_standard.py)
  --gold-dir           the *_gold.xlsx files
  --runs               model run roots, each holding suspense_lens_* folders, in run order
Model sentences are aligned to the gold sentences with the same alignment as evaluate_all_models.py,
which must sit in the same folder as this script.

Usage
  python build_error_analysis.py --runs goldsplit goldsplit_run2 goldsplit_run3
"""
import argparse, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import evaluate_all_models as ev
except ImportError:
    sys.exit('evaluate_all_models.py must be in the same folder as this script')

ANNOTATIONS_ROOT = '16_suspense-annotated_short_stories'   # paths relative to the repository root
GOLD_DIR = 'gold_standards_16_stories'
OUT_DIR = 'evaluation_outputs/error_analysis'
THEORIES = ['t1', 't2', 't3', 't4']

# ── human annotator files (same reading as build_gold_standard.py) ──────────────
THEORY_RE = re.compile(r"(?:^|[^A-Za-z0-9])T([1-4])(?=_|\.xlsx$)", re.IGNORECASE)
COL_ID, COL_TEXT, COL_READER, COL_CHAR_LVL, COL_CHARACTER, COL_ELEMENT = range(6)

def annotator_label(sheet_name):
    m = re.match(r"T\d([A-Za-z0-9]+)_", sheet_name)
    return m.group(1) if m else sheet_name

def theory_files(folder):
    files = {}
    for p in sorted(folder.glob('*.xlsx')):
        if p.name.startswith('~$') or 'gold' in p.name.lower():
            continue
        m = THEORY_RE.search(p.name)
        if m:
            files[f't{m.group(1)}'] = p
    return files

def read_annotators(path):
    out = {}
    for name, df in pd.read_excel(path, sheet_name=None).items():
        c = df.columns
        tidy = pd.DataFrame({
            'id': pd.to_numeric(df[c[COL_ID]], errors='coerce'),
            'reader': pd.to_numeric(df[c[COL_READER]], errors='coerce'),
            'char': pd.to_numeric(df[c[COL_CHAR_LVL]], errors='coerce'),
            'character': df[c[COL_CHARACTER]].fillna('').astype(str).str.replace('\xa0', ' ').str.strip(),
            'element': df[c[COL_ELEMENT]].fillna('').astype(str).str.replace('\xa0', ' ').str.strip(),
        }).dropna(subset=['id'])
        tidy['id'] = tidy['id'].astype(int)
        out[annotator_label(name)] = tidy.drop_duplicates('id').set_index('id')
    return out


# ── gold ────────────────────────────────────────────────────────────────────────
def read_gold(path):
    gold = {}
    for name, df in pd.read_excel(path, sheet_name=None).items():
        m = re.match(r'^t([1-4])', name.lower())
        if not m or 'Sentence' not in df.columns:
            continue
        gold[f't{m.group(1)}'] = df
    return gold


# ── models ──────────────────────────────────────────────────────────────────────
def model_runs(run_roots):
    """{model label: [(run label, folder), ...]} over all run roots."""
    runs = {}
    for k, root in enumerate(run_roots, 1):
        for d in sorted(Path(root).expanduser().glob(ev.MODEL_GLOB)):
            if d.is_dir():
                runs.setdefault(ev.model_meta(d.name)[0], []).append((f'r{k}', d))
    return runs

def model_values(folder, gold_stem, theory, gold_df, cache):
    """List aligned to the gold rows: dict(reader, char, character, element) or None."""
    if folder not in cache:
        cache[folder] = ev.session_files(folder)
    sp, _, _ = ev.find_session(gold_stem, cache[folder])
    if sp is None:
        return None
    s = ev.load_session(sp)
    rows = [{'text': str(t), 'gold_id': i, 'reader_level': 0, 'char_level': 0}
            for i, t in zip(gold_df['Sentence_ID'], gold_df['Sentence'])]
    out = []
    for mt in ev.match_rows(rows, s['sentences']):
        ta = (s['annotations'].get(str(mt['model_id'])) or {}).get('theories', {}).get(theory) \
            if mt['model_id'] is not None else None
        out.append(None if not ta else {'reader': ta.get('reader_level'), 'char': ta.get('char_level'),
                                        'character': ta.get('character', ''), 'element': ta.get('element', '')})
    return out


# ── workbook ────────────────────────────────────────────────────────────────────
def build_sheet(gold_df, humans, models, gold_stem, theory, cache, long_rows):
    story = gold_stem.replace('_gold', '')
    base = pd.DataFrame({'Sentence_ID': gold_df['Sentence_ID'].values, 'Sentence': gold_df['Sentence'].values,
                         'Gold reader': gold_df['reader_suspense_level'].values,
                         'Gold char': gold_df['character_anxiety_level'].values,
                         'Gold agree': gold_df.get('R_share_agreeing', pd.Series([np.nan] * len(gold_df))).values})
    ids = base['Sentence_ID'].tolist()

    for _, r in base.iterrows():
        long_rows.append({'story': story, 'theory': theory.upper(), 'sentence_id': r['Sentence_ID'],
                          'source': 'gold', 'annotator': 'majority', 'run': '',
                          'reader': r['Gold reader'], 'char': r['Gold char'], 'character': '', 'element': ''})

    # humans
    hcols, hreader = {}, []
    for a, df in sorted(humans.items()):
        col = f'H{a} reader'
        vals = {f: [df.at[i, f] if i in df.index else np.nan for i in ids]
                for f in ('reader', 'char', 'character', 'element')}
        hcols.update({f'H{a} reader': vals['reader'], f'H{a} char': vals['char'],
                      f'H{a} character': vals['character'], f'H{a} element': vals['element']})
        hreader.append(col)
        for i, sid in enumerate(ids):
            long_rows.append({'story': story, 'theory': theory.upper(), 'sentence_id': sid, 'source': 'human',
                              'annotator': a, 'run': '', **{f: vals[f][i] for f in vals}})
    H = pd.DataFrame(hcols)

    # models
    mcols, msummary, all_model_reader = {}, {}, []
    for label, runs in models.items():
        reader_cols = []
        for run, folder in runs:
            vals = model_values(folder, gold_stem, theory, gold_df, cache)
            if vals is None:
                continue
            pre = f'{label} {run}'
            for f in ('reader', 'char', 'character', 'element'):
                mcols[f'{pre} {f}'] = [v[f] if v else (np.nan if f in ('reader', 'char') else '') for v in vals]
            reader_cols.append(f'{pre} reader')
            for i, sid in enumerate(ids):
                v = vals[i] or {}
                long_rows.append({'story': story, 'theory': theory.upper(), 'sentence_id': sid, 'source': 'model',
                                  'annotator': label, 'run': run, 'reader': v.get('reader', np.nan),
                                  'char': v.get('char', np.nan), 'character': v.get('character', ''),
                                  'element': v.get('element', '')})
        if reader_cols:
            m = pd.DataFrame({c: mcols[c] for c in reader_cols}).astype(float)
            msummary[f'{label} mean'] = m.mean(axis=1).round(2)
            msummary[f'{label} range'] = (m.max(axis=1) - m.min(axis=1))
            msummary[f'{label} err'] = (m.mean(axis=1) - base['Gold reader']).round(2)
            all_model_reader += reader_cols
    M = pd.DataFrame(mcols)

    summ = pd.DataFrame(index=base.index)
    if hreader:
        hr = H[hreader].astype(float)
        summ['Human mean'] = hr.mean(axis=1).round(2)
        summ['Human range'] = hr.max(axis=1) - hr.min(axis=1)
    for k, v in msummary.items():
        summ[k] = v
    if all_model_reader:
        am = M[all_model_reader].astype(float).mean(axis=1)
        summ['Models mean'] = am.round(2)
        summ['Models err'] = (am - base['Gold reader']).round(2)
    return pd.concat([base, summ, H, M], axis=1)


def format_sheet(ws, df):
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Font, Alignment
    from openpyxl.utils import get_column_letter
    ws.freeze_panes = 'C2'
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical='top')
    n = len(df) + 1
    for j, col in enumerate(df.columns, 1):
        L = get_column_letter(j)
        if col == 'Sentence':
            width = 70
        elif col.endswith(('element', 'character')):
            width = 24
        else:
            width = 9
        ws.column_dimensions[L].width = width
        if col.endswith(('reader', ' mean')) or col == 'Gold reader':
            ws.conditional_formatting.add(f'{L}2:{L}{n}', ColorScaleRule(
                start_type='num', start_value=0, start_color='FFFFFF',
                end_type='num', end_value=5, end_color='E8833A'))
    ws.row_dimensions[1].height = 45


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--annotations-root', default=ANNOTATIONS_ROOT)
    ap.add_argument('--gold-dir', default=GOLD_DIR)
    ap.add_argument('--runs', nargs='+', required=True, help='run roots in order (r1 r2 r3)')
    ap.add_argument('--out-dir', default=OUT_DIR)
    args = ap.parse_args()

    out = Path(args.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
    ann_root = Path(args.annotations_root).expanduser()
    models = model_runs(args.runs)
    print('models and runs:', {m: [r for r, _ in v] for m, v in models.items()})
    cache, long_rows = {}, []

    for gf in sorted(Path(args.gold_dir).expanduser().glob('*_gold.xlsx')):
        if gf.name.startswith('~$'):
            continue
        story = gf.stem.replace('_gold', '')
        gold = read_gold(gf)
        folder = ann_root / story
        tfiles = theory_files(folder) if folder.is_dir() else {}
        if not tfiles:
            print(f'! {story}: no annotator files in {folder}; human columns left out')
        dest = out / f'{story}_error_analysis.xlsx'
        with pd.ExcelWriter(dest, engine='openpyxl') as xw:
            for t in THEORIES:
                if t not in gold:
                    continue
                humans = read_annotators(tfiles[t]) if t in tfiles else {}
                df = build_sheet(gold[t], humans, models, gf.stem, t, cache, long_rows)
                df.to_excel(xw, sheet_name=t.upper(), index=False)
                format_sheet(xw.book[t.upper()], df)
        print(f'{dest.name}: {", ".join(t.upper() for t in THEORIES if t in gold)}'
              f'  ·  humans {len(tfiles)} files  ·  {len(gold.get("t1", []))} sentences')

    pd.DataFrame(long_rows).to_csv(out / 'all_annotations_long.csv', index=False)
    print(f'\nwritten to {out}: one *_error_analysis.xlsx per story, all_annotations_long.csv')


if __name__ == '__main__':
    main()
