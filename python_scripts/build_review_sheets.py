#!/usr/bin/env python3
"""
Review workbooks for a systematic error analysis by human annotators.

One workbook per story with a Guide sheet and the sheets T1-T4. One row per sentence, in story
order, with only these columns:

  ID | Sentence | Gold | Humans | <one column per model> | Flags | Error type | Comment

  Gold       majority vote (reader suspense, or character anxiety with --dimension char)
  Humans     each annotator's value, e.g. "a0 c0 d2 o0"
  <model>    the model's value, averaged over its runs (a decimal such as 1.5 means the runs differ)
             cell color = deviation from Gold: orange = model higher, blue = model lower, white = equal
  Flags      automatic hints: models higher / models lower / humans split / models split
  Error type dropdown for the annotator (categories in ERROR_TYPES below)
  Comment    free text for the annotator

Details are in cell notes (hover over a cell, or right-click > Show Note):
  Humans cell   each annotator's character and evoking element
  model cell    each run's value, character and evoking element
The header row has filters, so annotators can show e.g. only flagged sentences.

Usage (next to evaluate_all_models.py and build_error_analysis.py):
  python build_review_sheets.py --annotations-root finished_all_annotations --runs goldsplit goldsplit_run2
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_error_analysis as ea      # reading of annotator files, gold and model runs
ev = ea.ev

OUT_DIR = 'evaluation_outputs/error_review'

# Error categories offered in the dropdown: edit to your coding scheme before handing out the files
ERROR_TYPES = [
    'surface cue (danger words, no real uncertainty)',
    'missed implicit / structural suspense',
    'theory misapplied',
    'missing or wrong context',
    'character vs. reader confused',
    'gold questionable / humans split',
    'segmentation problem',
    'no error',
    'other (see comment)',
]

# Flag thresholds
FLAG_ERR = 1.5          # mean over all models minus gold
FLAG_HUMAN_RANGE = 2    # max - min over annotators
FLAG_MODEL_SPREAD = 3   # max - min over the model means

ORANGE, BLUE = 'F4A261', '7FB2E5'          # model higher / model lower (light fills)


def short_name(label):
    return label.replace('Mistral Small 3.2 ', 'Mistral ').replace(' 3.1 ', ' ')


def review_rows(gold_df, humans, models, gold_stem, theory, dim, cache):
    """Data for one sheet: list of row dicts plus notes {(row, col_key): text}."""
    gkey = 'reader_suspense_level' if dim == 'reader' else 'character_anxiety_level'
    hkey = 'reader' if dim == 'reader' else 'char'
    ids = gold_df['Sentence_ID'].tolist()
    gold_vals = gold_df[gkey].astype(float).tolist()

    # model values per run, aligned to the gold rows
    per_model = {}
    for label, runs in models.items():
        got = [(run, ea.model_values(folder, gold_stem, theory, gold_df, cache)) for run, folder in runs]
        got = [(r, v) for r, v in got if v is not None]
        if got:
            per_model[label] = got

    rows, notes = [], {}
    for i, sid in enumerate(ids):
        g = gold_vals[i]
        row = {'ID': sid, 'Sentence': ' '.join(str(gold_df['Sentence'].iloc[i]).split()), 'Gold': g}

        hv, hnote = [], []
        for a, df in sorted(humans.items()):
            v = df.at[sid, hkey] if sid in df.index else np.nan
            hv.append((a, v))
            if sid in df.index:
                ch, el = df.at[sid, 'character'], df.at[sid, 'element']
                hnote.append(f'{a}: {"" if pd.isna(v) else int(v)}' + (f'  ({ch})' if ch else '') +
                             (f'  {el}' if el else ''))
        row['Humans'] = ' '.join(f'{a}{"" if pd.isna(v) else int(v)}' for a, v in hv)
        if hnote:
            notes[(i, 'Humans')] = '\n'.join(hnote)
        hnum = [v for _, v in hv if not pd.isna(v)]

        means = []
        for label, got in per_model.items():
            vals, mnote = [], []
            for run, v in got:
                x = v[i]
                if x and x.get(hkey if hkey == 'reader' else 'char') is not None:
                    val = x['reader'] if dim == 'reader' else x['char']
                    vals.append(val)
                    mnote.append(f'{run}: {val}' + (f'  ({x["character"]})' if x.get('character') else '') +
                                 (f'  {x["element"]}' if x.get('element') else ''))
                else:
                    mnote.append(f'{run}: no answer')
            m = round(float(np.mean(vals)), 1) if vals else np.nan
            row[short_name(label)] = m
            notes[(i, short_name(label))] = '\n'.join(mnote)
            if vals:
                means.append(m)

        flags = []
        if means:
            err = float(np.mean(means)) - g
            if err >= FLAG_ERR: flags.append('models higher')
            if err <= -FLAG_ERR: flags.append('models lower')
            if max(means) - min(means) >= FLAG_MODEL_SPREAD: flags.append('models split')
        if hnum and max(hnum) - min(hnum) >= FLAG_HUMAN_RANGE:
            flags.append('humans split')
        row['Flags'] = ', '.join(flags)
        row['Error type'] = ''
        row['Comment'] = ''
        rows.append(row)
    return rows, notes, [short_name(m) for m in per_model]


def write_sheet(wb, title, rows, notes, model_cols):
    from openpyxl.comments import Comment
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    ws = wb.create_sheet(title)
    cols = ['ID', 'Sentence', 'Gold', 'Humans'] + model_cols + ['Flags', 'Error type', 'Comment']
    widths = {'ID': 6, 'Sentence': 80, 'Gold': 7, 'Humans': 16, 'Flags': 22, 'Error type': 34, 'Comment': 40}
    ws.append(cols)
    for r in rows:
        ws.append([None if (isinstance(r[c], float) and np.isnan(r[c])) else r[c] for c in cols])

    bold, wrap = Font(bold=True), Alignment(wrap_text=True, vertical='top')
    for j, c in enumerate(cols, 1):
        L = get_column_letter(j)
        ws.column_dimensions[L].width = widths.get(c, 10)
        cell = ws.cell(1, j); cell.font = bold; cell.alignment = Alignment(wrap_text=True, vertical='bottom')
    center = Alignment(horizontal='center', vertical='top')
    numeric = {cols.index(c) for c in ['ID', 'Gold'] + model_cols}
    for row in ws.iter_rows(min_row=2):
        for k, cell in enumerate(row):
            cell.alignment = center if k in numeric else wrap
    ws.freeze_panes = 'C2'
    ws.auto_filter.ref = ws.dimensions
    ws.page_setup.orientation = 'landscape'               # printing: one page wide
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = '1:1'
    ws.row_dimensions[1].height = 32
    edge = Side(style='thin', color='BBBBBB')
    for j, c in enumerate(cols, 1):            # separators before models and before the coding columns
        if c in (model_cols[:1] + ['Error type']):
            for k in range(1, len(rows) + 2):
                ws.cell(k, j).border = Border(left=edge)

    # model cells colored by deviation from Gold (column C)
    n = len(rows) + 1
    for c in model_cols:
        L = get_column_letter(cols.index(c) + 1)
        rng = f'{L}2:{L}{n}'
        for lo, hi, color, alpha in ((1, 1.99, ORANGE, '66'), (2, 9, ORANGE, 'FF'),
                                     (-1.99, -1, BLUE, '66'), (-9, -2, BLUE, 'FF')):
            fill = PatternFill('solid', start_color=_blend(color, alpha), end_color=_blend(color, alpha))
            f = f'AND(ISNUMBER({L}2),{L}2-$C2>={lo},{L}2-$C2<={hi})'
            ws.conditional_formatting.add(rng, FormulaRule(formula=[f], fill=fill))

    # notes
    for (i, key), text in notes.items():
        if key in cols and text:
            cm = Comment(text, 'SuspenseLens'); cm.width, cm.height = 420, 30 + 18 * text.count('\n') + 18
            ws.cell(i + 2, cols.index(key) + 1).comment = cm

    # dropdown for the error type
    L = get_column_letter(cols.index('Error type') + 1)
    dv = DataValidation(type='list', formula1="=Guide!$B$" + str(GUIDE_TYPES_ROW) + ":$B$" +
                        str(GUIDE_TYPES_ROW + len(ERROR_TYPES) - 1), allow_blank=True)
    dv.error, dv.errorTitle, dv.showErrorMessage = 'Choose a category from the list (or edit the Guide sheet).', 'Error type', True
    ws.add_data_validation(dv); dv.add(f'{L}2:{L}{n}')


def _blend(hex6, alpha):
    """Light version of a color: alpha '66' = 40 % strength over white, 'FF' = 70 %."""
    k = 0.4 if alpha == '66' else 0.7
    r, g, b = (int(hex6[i:i + 2], 16) for i in (0, 2, 4))
    return ''.join(f'{round(255 - k * (255 - x)):02X}' for x in (r, g, b))


GUIDE_TYPES_ROW = 22

def write_guide(wb, story, dim, model_cols):
    from openpyxl.styles import Font, Alignment
    ws = wb.active; ws.title = 'Guide'
    ws.page_setup.orientation = 'landscape'
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.column_dimensions['A'].width = 18; ws.column_dimensions['B'].width = 100
    lines = [
        (f'{story}: error review ({ "reader suspense" if dim == "reader" else "character anxiety"})', ''),
        ('', ''),
        ('Sheets', 'T1 to T4, one per theory. One row per sentence, in story order.'),
        ('ID, Sentence', 'Sentence number and text as in the gold standard.'),
        ('Gold', 'Majority vote of the human annotators (0 to 5).'),
        ('Humans', 'Each annotator\'s value, e.g. "a0 c0 d2" = annotator a gave 0, c gave 0, d gave 2. '
                   'Hover over the cell for their character and evoking element.'),
        ('Model columns', ', '.join(model_cols) + ': the model\'s value, averaged over its runs. '
                          'A decimal (e.g. 1.5) means the runs disagree. Hover for each run\'s value, character and element.'),
        ('Colors', 'Orange = model higher than Gold, blue = model lower. Light = 1 level off, strong = 2 or more. White = equal.'),
        ('Flags', f'Automatic hints: "models higher/lower" = models on average at least {FLAG_ERR} above/below Gold; '
                  f'"humans split" = annotators differ by {FLAG_HUMAN_RANGE} or more; '
                  f'"models split" = model means differ by {FLAG_MODEL_SPREAD} or more.'),
        ('Error type', 'Choose one category from the dropdown (list below).'),
        ('Comment', 'Free text: what the model got wrong and why, in a few words.'),
        ('', ''),
        ('Filtering', 'Use the filter arrows in the header row, e.g. Flags = "models higher" to review only those rows. '
                      'Read neighboring sentences for context before deciding.'),
        ('', ''), ('', ''), ('', ''), ('', ''), ('', ''), ('', ''),
        ('', ''),
        ('Error types', '(edit this list to change the dropdown in all sheets)'),
    ]
    for a, b in lines:
        ws.append([a, b])
    for k, t in enumerate(ERROR_TYPES):
        ws.cell(GUIDE_TYPES_ROW + k, 2, t)
    ws['A1'].font = Font(bold=True, size=13)
    for row in ws.iter_rows(min_row=3):
        row[0].font = Font(bold=True)
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical='top')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--annotations-root', default=ea.ANNOTATIONS_ROOT)
    ap.add_argument('--gold-dir', default=ea.GOLD_DIR)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--dimension', choices=['reader', 'char'], default='reader')
    args = ap.parse_args()

    from openpyxl import Workbook
    out = Path(args.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
    models = ea.model_runs(args.runs)
    print('models and runs:', {m: [r for r, _ in v] for m, v in models.items()})
    cache, ann_root = {}, Path(args.annotations_root).expanduser()

    for gf in sorted(Path(args.gold_dir).expanduser().glob('*_gold.xlsx')):
        if gf.name.startswith('~$'):
            continue
        story = gf.stem.replace('_gold', '')
        gold = ea.read_gold(gf)
        folder = ann_root / story
        tfiles = ea.theory_files(folder) if folder.is_dir() else {}
        wb = Workbook()
        model_cols_all, n_flag = None, 0
        sheets = []
        for t in ea.THEORIES:
            if t not in gold:
                continue
            humans = ea.read_annotators(tfiles[t]) if t in tfiles else {}
            rows, notes, model_cols = review_rows(gold[t], humans, models, gf.stem, t, args.dimension, cache)
            sheets.append((t.upper(), rows, notes, model_cols))
            model_cols_all = model_cols_all or model_cols
            n_flag += sum(bool(r['Flags']) for r in rows)
        write_guide(wb, story, args.dimension, model_cols_all or [])
        for title, rows, notes, model_cols in sheets:
            write_sheet(wb, title, rows, notes, model_cols)
        suffix = '' if args.dimension == 'reader' else '_char'
        dest = out / f'{story}_review{suffix}.xlsx'
        wb.save(dest)
        print(f'{dest.name}: {len(sheets)} theories · {len(sheets[0][1]) if sheets else 0} sentences · '
              f'{n_flag} flagged rows' + ('' if tfiles else ' · no annotator files found'))
    print(f'\nwritten to {out}')


if __name__ == '__main__':
    main()
