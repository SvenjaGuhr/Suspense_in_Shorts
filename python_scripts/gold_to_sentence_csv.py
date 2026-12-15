#!/usr/bin/env python3
"""
Write one sentence CSV per gold standard, so the models annotate exactly the human sentence units.

For each *_gold.xlsx the sentences are taken from the theory sheet with the most rows (the sheets
should agree; differences are reported). Each CSV is named after the matching original text file
(e.g. 43048_Anderson_Karen_The_Piebald_Hippogriff.csv), so the batch script derives the same author
and the evaluation pairs the results with the gold file as before.

Usage (on the laptop):
  python gold_to_sentence_csv.py --gold-dir <gold_standards> --texts <folder with the .txt files> --out <csv folder>
Columns written: sentence_id, sentence
"""
import argparse, csv, re, sys
from difflib import SequenceMatcher
from pathlib import Path
import pandas as pd

STOP = {'the', 'a', 'an', 'of', 'and', 'gold', 'xlsx', 'txt'}

def tokens(stem):
    return [t for t in re.split(r'[^a-z0-9]+', stem.lower()) if t and not t.isdigit() and t not in STOP]

def tok_match(g, s):
    if g == s: return True
    if min(len(g), len(s)) >= 4 and (s.startswith(g) or g.startswith(s)): return True
    return min(len(g), len(s)) >= 5 and SequenceMatcher(None, g, s).ratio() >= 0.85

def pair_score(gold_stem, text_stem):
    gt, st = tokens(gold_stem), tokens(text_stem)
    if not gt or not any(tok_match(gt[0], s) for s in st):
        return 0.0
    return sum(any(tok_match(g, s) for s in st) for g in gt) / len(gt)

def sentence_column(df):
    return next((c for c in df.columns if 'sentence' in str(c).lower() and 'id' not in str(c).lower()), None)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gold-dir', required=True)
    ap.add_argument('--texts', help='folder with the original .txt files (for the file names)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    txts = sorted(Path(args.texts).expanduser().glob('*.txt')) if args.texts else []

    for gf in sorted(Path(args.gold_dir).expanduser().glob('*_gold.xlsx')):
        if gf.name.startswith('~$'): continue
        sheets = pd.read_excel(gf, sheet_name=None, dtype=object)
        cand = {}
        for name, df in sheets.items():
            if not re.match(r'^t[1-4]', name.lower()): continue
            col = sentence_column(df)
            if col is None: continue
            cand[name] = [str(x).strip() for x in df[col].tolist() if pd.notna(x) and str(x).strip()]
        if not cand:
            print(f'! {gf.name}: no theory sheet with a sentence column'); continue
        best = max(cand, key=lambda n: len(cand[n]))
        sents = cand[best]
        diff = {n: len(v) for n, v in cand.items() if v != sents}
        note = f'  (other sheets differ: {diff})' if diff else ''

        stem = gf.stem.replace('_gold', '')
        if txts:
            scored = sorted(((pair_score(gf.stem, t.stem), t) for t in txts), key=lambda x: -x[0])
            if scored and scored[0][0] >= 0.5:
                stem = scored[0][1].stem
                if len(scored) > 1 and scored[1][0] == scored[0][0]:
                    note += f'  ! ambiguous: also {scored[1][1].name}'
            else:
                note += '  ! no matching .txt, named after the gold file'
        dest = out / f'{stem}.csv'
        with open(dest, 'w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['sentence_id', 'sentence'])
            for i, s in enumerate(sents):
                w.writerow([i, s])
        print(f'{gf.name} -> {dest.name}: {len(sents)} sentences from {best}{note}')

if __name__ == '__main__':
    main()
