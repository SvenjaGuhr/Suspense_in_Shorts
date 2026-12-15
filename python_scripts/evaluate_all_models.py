#!/usr/bin/env python3
"""
SuspenseLens: evaluate every model folder against every gold standard in one run.

For each model folder (suspense_lens_*), each gold file (*_gold.xlsx) and each theory (T1–T4),
the script matches gold sentences to model sentences exactly as SuspenseLens v3.8 does
(text similarity, threshold 0.35) and computes the Evaluation-tab metrics for reader suspense
and character anxiety. Spearman's rho is the headline metric.

Outputs (in OUT_DIR):
  mapping.csv              which session JSON was paired with which gold file, per model
  per_story.csv            model × story × theory × dimension, all metrics + coverage + flags
  per_sentence.csv         every matched sentence with gold and model values
  summary.csv              model × theory × dimension: mean per-story Spearman with 95% bootstrap CI,
                           pooled Spearman over all sentences, and the means of the other metrics
  spearman_reader.pdf/png  figure: mean Spearman (reader suspense) by model size, one panel per theory
  spearman_char.pdf/png    the same for character anxiety

Usage:
  python evaluate_all_models.py
  python evaluate_all_models.py --gold-dir ... --models-root ... --out-dir ...
"""
import argparse, json, math, re, sys, warnings
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

# ── Defaults: edit or pass on the command line ──────────────────────────────
GOLD_DIR    = 'gold_standards_16_stories'          # paths relative to the repository root
MODELS_ROOT = 'model_annotations/fewshot_run1'      # contains the suspense_lens_* folders
MODEL_GLOB  = 'suspense_lens_*'
OUT_DIR     = 'evaluation_outputs/evaluation_all'
EXCLUDE_MODELS = []                     # folder names to skip, e.g. ['suspense_lens_llama-3.1-8b']
THEORIES    = ['t1', 't2', 't3', 't4']
THEORY_LABELS = {'t1': 'T1', 't2': 'T2', 't3': 'T3', 't4': 'T4'}   # e.g. {'t2': 'T2 (Smuts)'}

# Display names, sizes (billions of parameters) and families. Folders not listed here
# fall back to a size parsed from the folder name ("…-31b") and the first name token.
MODEL_INFO = {
    'suspense_lens_qwen_4b-small':            ('Qwen3 4B',            4,  'Qwen'),
    'suspense_lens_llama-3.1-8b':             ('Llama 3.1 8B',        8,  'Llama'),
    'suspense_lens_mistral-small-3.2-24b':    ('Mistral Small 3.2 24B', 24, 'Mistral'),
    'suspense_lens_qwen_27b-large':           ('Qwen3.8 27B',         27, 'Qwen'),
    'suspense_lens_gemma-4-31b':              ('Gemma 4 31B',         31, 'Gemma'),
    'suspense_lens_olmo-3.1-32b':             ('OLMo 3.1 32B',        32, 'OLMo'),
}

# Gold files whose automatic pairing is wrong or ambiguous: gold stem → a string contained in
# the session file name, e.g. {'Doyle_Contest_gold': '26153_'}.
MANUAL_MAP = {}

MATCH_MODE = 'monotone'   # 'monotone': order-preserving alignment that also handles merged sentences;
                          # 'ui': the greedy one-to-one matching of the SuspenseLens Evaluation tab
MERGE_MIN_CONTAINMENT = 0.9   # share of a gold row's words that must occur in a merged model sentence
MIN_GOLD_NONZERO = 5      # pairs whose gold has fewer non-zero sentences are left out of the
                          # Spearman aggregates (near-constant gold, e.g. Anderson T2 with 1 of 134)
MIN_COVERAGE     = 0.95   # below this share of gold sentences with a model answer, a model is
                          # drawn with an open marker and flagged in the tables
N_BOOT, SEED = 2000, 20261202

LEVELS = [0, 1, 2, 3, 4, 5]
SIM_THRESHOLD = 0.35


# ── Loading (as in the notebook) ────────────────────────────────────────────
def load_session(path):
    try:
        s = json.loads(Path(path).read_text(encoding='utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(s, dict) or 'sentences' not in s or 'annotations' not in s:
        return None
    return s

def _parse_float(v):
    m = re.match(r'^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)', str(v if v is not None else ''))
    x = float(m.group(1)) if m else 0.0
    return x if x == x else 0.0

def load_gold_book(xlsx):
    return pd.read_excel(xlsx, sheet_name=None, dtype=object)

def gold_rows(sheets, theory):
    name = next((n for n in sheets if n.lower().startswith(theory)), None)
    if name is None:
        return None, []
    df = sheets[name].where(pd.notna(sheets[name]), '')
    rows = []
    for i, row in enumerate(df.to_dict('records')):
        keys = list(row)
        get = lambda pat: next((row[k] for k in keys if pat.lower() in str(k).lower()), '')
        tx_key = next((k for k in keys if 'sentence' in str(k).lower() and 'id' not in str(k).lower()), None)
        raw_id = get('sentence_id') or get('id')
        try: gid = int(float(str(raw_id).strip()))
        except ValueError: gid = i
        rows.append({
            'gold_id': gid,
            'text': str(row[tx_key] if tx_key else '').strip(),
            'reader_level': _parse_float(get('reader_suspense')),
            'char_level': _parse_float(get('character_anxiety')) or _parse_float(get('char_level')),
        })
    return name, rows


# ── Sentence matching (identical to SuspenseLens / the notebook) ────────────
_JS_WS = '[\t\n\x0b\x0c\r \xa0  -     　﻿]'

def norm_text(t):
    t = re.sub(r'[\r\n\t]+', ' ', str(t or ''))
    t = re.sub("['`´]", "'", t)
    t = re.sub('[–—]', '-', t)
    t = re.sub("[^A-Za-z0-9_" + _JS_WS[1:-1] + "'-]", ' ', t)
    t = re.sub(_JS_WS + '+', ' ', t)
    return re.sub('^' + _JS_WS + '+|' + _JS_WS + '+$', '', t).lower()

def jaccard_sim(a, b):
    wa = {w for w in a.split(' ') if len(w) > 2}
    wb = {w for w in b.split(' ') if len(w) > 2}
    if not wa and not wb: return 1.0
    if not wa or not wb: return 0.0
    inter = len(wa & wb)
    return inter / (len(wa) + len(wb) - inter)

def lcs_len(a, b):
    wa, wb = a.split(' '), b.split(' ')
    best, prev = 0, [0] * (len(wb) + 1)
    for i in range(1, len(wa) + 1):
        cur = [0] * (len(wb) + 1)
        for j in range(1, len(wb) + 1):
            if wa[i-1] == wb[j-1]:
                cur[j] = prev[j-1] + 1
                best = max(best, cur[j])
        prev = cur
    return best

def sentence_sim(a, b):
    jacc = jaccard_sim(a, b)
    na = len([w for w in a.split(' ') if len(w) > 2])
    nb = len([w for w in b.split(' ') if len(w) > 2])
    if na < 5 or nb < 5:
        return max(jacc, lcs_len(a, b) / max(na, nb, 1))
    return jacc

def match_gold_to_model(rows, sentences):
    model = [(s['id'], s['text'], norm_text(s['text'])) for s in sentences]
    used, out = set(), []
    for g in rows:
        gn = norm_text(g['text'])
        best, best_i = -1.0, -1
        for i, (mid, _, mn) in enumerate(model):
            if mid in used: continue
            sc = sentence_sim(gn, mn)
            if sc > best: best, best_i = sc, i
        if best >= SIM_THRESHOLD and best_i >= 0:
            mid, mtext, _ = model[best_i]
            used.add(mid)
            out.append({'gold': g, 'model_id': mid, 'model_text': mtext, 'score': best})
        else:
            out.append({'gold': g, 'model_id': None, 'model_text': None, 'score': best})
    return out


def _words(t):
    return [w for w in t.split(' ') if w]

_ALIGN_CACHE = {}

def align_monotone(rows, sentences):
    """Order-preserving one-to-one alignment of gold rows to model sentences (dynamic programming,
    gaps allowed on both sides), maximizing the summed SuspenseLens sentenceSim over pairs >= SIM_THRESHOLD.
    A second pass assigns a still unmatched gold row to a model sentence between its aligned neighbors
    only if that model sentence contains (nearly) all of the row's words (>= MERGE_MIN_CONTAINMENT),
    i.e. where the model split merged several gold sentences. Gold rows whose text the model never
    received (e.g. sentences dropped by the splitter) stay unmatched."""
    key = (tuple(r['text'] for r in rows), tuple(x['text'] for x in sentences))
    if key in _ALIGN_CACHE:
        return [{**m, 'gold': r} for m, r in zip(_ALIGN_CACHE[key], rows)]
    G, M = len(rows), len(sentences)
    gnorm = [norm_text(r['text']) for r in rows]
    mnorm = [norm_text(x['text']) for x in sentences]
    S = np.zeros((G, M))
    for i, gn in enumerate(gnorm):
        for j, mn in enumerate(mnorm):
            sc = sentence_sim(gn, mn)
            if sc >= SIM_THRESHOLD: S[i, j] = sc
    if G and M:   # tie-break toward the expected relative position (repeated short lines)
        drift = np.abs(np.arange(M)[None, :] / M - np.arange(G)[:, None] / G)
        S = np.where(S > 0, S - 1e-3 * drift, 0.0)
    D = np.zeros((G + 1, M + 1)); P = np.zeros((G + 1, M + 1), dtype=np.int8)   # 1 diag, 2 up, 3 left
    for i in range(1, G + 1):
        Si, Dp, Di, Pi = S[i - 1], D[i - 1], D[i], P[i]
        for j in range(1, M + 1):
            best, ptr = Dp[j], 2
            if Di[j - 1] > best: best, ptr = Di[j - 1], 3
            if Si[j - 1] > 0 and Dp[j - 1] + Si[j - 1] > best: best, ptr = Dp[j - 1] + Si[j - 1], 1
            Di[j], Pi[j] = best, ptr
    assign, i, j = [None] * G, G, M
    while i > 0 and j > 0:
        if P[i, j] == 1: assign[i - 1] = j - 1; i -= 1; j -= 1
        elif P[i, j] == 2: i -= 1
        else: j -= 1
    mtype = ['one-to-one' if a is not None else 'unmatched' for a in assign]
    score = [float(S[k, a]) if a is not None else float(S[k].max(initial=0)) for k, a in enumerate(assign)]
    # second pass: merged sentences
    mset = [set(_words(t)) for t in mnorm]
    for k in range(G):
        if assign[k] is not None: continue
        gw = set(_words(gnorm[k]))
        if not gw: continue
        lo = next((assign[q] for q in range(k - 1, -1, -1) if assign[q] is not None and mtype[q] == 'one-to-one'), 0)
        hi = next((assign[q] for q in range(k + 1, G) if assign[q] is not None and mtype[q] == 'one-to-one'), M - 1)
        best, best_j = 0.0, None
        for jj in range(lo, hi + 1):
            c = len(gw & mset[jj]) / len(gw)
            if c > best: best, best_j = c, jj
        if best_j is not None and best >= MERGE_MIN_CONTAINMENT:
            assign[k], mtype[k], score[k] = best_j, 'merged', best
    out = []
    for k, g in enumerate(rows):
        a = assign[k]
        out.append({'gold': g, 'model_id': sentences[a]['id'] if a is not None else None,
                    'model_text': sentences[a]['text'] if a is not None else None,
                    'score': score[k], 'match_type': mtype[k]})
    _ALIGN_CACHE[key] = out
    return out

def match_rows(rows, sentences):
    if MATCH_MODE == 'ui':
        return [{**m, 'match_type': 'one-to-one' if m['model_id'] is not None else 'unmatched'}
                for m in match_gold_to_model(rows, sentences)]
    return align_monotone(rows, sentences)

# ── Metrics (as in the notebook; correlations are NaN when one side is constant) ──
def round_level(v):
    return min(5, max(0, math.floor(v + 0.5)))

def pearson(a, b):
    n = len(a)
    if n < 2: return float('nan')
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a); db = sum((y - mb) ** 2 for y in b)
    return num / math.sqrt(da * db) if da and db else float('nan')

def rank_avg(arr):
    order = sorted(range(len(arr)), key=lambda i: arr[i])
    ranks, i = [0.0] * len(arr), 0
    while i < len(order):
        j = i
        while j < len(order) and arr[order[j]] == arr[order[i]]: j += 1
        for k in range(i, j): ranks[order[k]] = (i + j - 1) / 2
        i = j
    return ranks

def spearman(a, b):
    return pearson(rank_avg(a), rank_avg(b))

def dimension_metrics(raw_pairs):
    n = len(raw_pairs)
    if not n: return None
    pairs = [(round_level(h), m, h) for h, m in raw_pairs]
    exact = sum(1 for h, m, _ in pairs if m == h)
    near  = sum(1 for h, m, _ in pairs if abs(m - h) <= 1)
    mae   = sum(abs(m - hr) for _, m, hr in pairs) / n
    rmse  = math.sqrt(sum((m - hr) ** 2 for _, m, hr in pairs) / n)
    cm = np.zeros((6, 6))
    for h, m, _ in pairs: cm[h, min(5, max(0, int(m)))] += 1
    row, col = cm.sum(1), cm.sum(0)
    po, pe = exact / n, sum((row[l] / n) * (col[l] / n) for l in LEVELS)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float('nan')
    w = np.array([[1 - abs(h - m) / 5 for m in LEVELS] for h in LEVELS])
    poW = (w * cm / n).sum(); peW = (w * np.outer(row / n, col / n)).sum()
    kappa_w = (poW - peW) / (1 - peW) if peW < 1 else float('nan')
    f1s, sups = [], []
    for k in LEVELS:
        tp = cm[k, k]; fp = col[k] - tp; fn = row[k] - tp
        if row[k] == 0: continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0); sups.append(row[k])
    gold, mod = [hr for _, _, hr in pairs], [m for _, m, _ in pairs]
    return {
        'n': n, 'spearman': spearman(gold, mod), 'pearson': pearson(gold, mod),
        'exact_acc': exact / n, 'near_acc': near / n, 'mae': mae, 'rmse': rmse,
        'kappa': kappa, 'kappa_weighted': kappa_w,
        'macro_f1': float(np.mean(f1s)), 'weighted_f1': float(np.dot(f1s, sups) / n),
        'gold_nonzero': sum(1 for h in gold if h > 0), 'model_nonzero': sum(1 for m in mod if m > 0),
    }


# ── Pairing gold files with session files ───────────────────────────────────
STOP = {'the', 'a', 'an', 'of', 'and', 'gold', 'xlsx', 'json'}

def tokens(stem):
    return [t for t in re.split(r'[^a-z0-9]+', stem.lower()) if t and not t.isdigit() and t not in STOP]

def tok_match(g, s):
    if g == s: return True
    if min(len(g), len(s)) >= 4 and (s.startswith(g) or g.startswith(s)): return True
    return min(len(g), len(s)) >= 5 and SequenceMatcher(None, g, s).ratio() >= 0.85   # spelling variants

def pair_score(gold_stem, session_stem):
    gt, st = tokens(gold_stem), tokens(session_stem)
    if not gt or not any(tok_match(gt[0], s) for s in st):   # first gold token = author, required
        return 0.0
    if len(gt) > 1 and not any(tok_match(g, s) for g in gt[1:] for s in st):
        return 0.0                                            # and at least one title word
    return sum(any(tok_match(g, s) for s in st) for g in gt) / len(gt)

def find_session(gold_stem, session_paths):
    if gold_stem in MANUAL_MAP:
        hits = [p for p in session_paths if MANUAL_MAP[gold_stem] in p.name]
        return (hits[0], 1.0, 'manual') if hits else (None, 0.0, 'manual: not found')
    scored = sorted(((pair_score(gold_stem, p.stem), p) for p in session_paths), key=lambda x: -x[0])
    if not scored or scored[0][0] < 0.5:
        return None, scored[0][0] if scored else 0.0, 'no match'
    note = 'ambiguous' if len(scored) > 1 and scored[1][0] == scored[0][0] else ''
    return scored[0][1], scored[0][0], note


# ── Model folders ───────────────────────────────────────────────────────────
def model_meta(folder):
    if folder in MODEL_INFO:
        return MODEL_INFO[folder]
    rest = folder.replace('suspense_lens_', '')
    sizes = re.findall(r'(\d+(?:\.\d+)?)b(?![a-z])', rest.lower())
    return rest, float(sizes[-1]) if sizes else float('nan'), re.split(r'[_\-]', rest)[0].capitalize()

def session_files(folder):
    """All session JSONs below a model folder; if a story occurs twice, keep the one with most answers."""
    found = {}
    for p in sorted(Path(folder).rglob('*.json')):
        if p.name.startswith('._'): continue
        s = load_session(p)
        if s is None: continue
        n_ans = sum(len((a or {}).get('theories', {})) for a in s['annotations'].values())
        key = p.stem
        if key not in found or n_ans > found[key][1]:
            found[key] = (p, n_ans)
    return [p for p, _ in found.values()]


# ── Bootstrap over stories ──────────────────────────────────────────────────
def boot_ci(values, rng):
    v = np.asarray([x for x in values if x == x], dtype=float)
    if len(v) == 0: return float('nan'), float('nan'), float('nan')
    if len(v) == 1: return v[0], float('nan'), float('nan')
    means = rng.choice(v, size=(N_BOOT, len(v)), replace=True).mean(1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


# ── Figure ──────────────────────────────────────────────────────────────────
FAMILY_COLOR = {   # one hue per model family, validated for colorblind separation
    'Qwen': '#257de0', 'Mistral': '#f47230', 'Gemma': '#00b894', 'OLMo': '#f2a600', 'Llama': '#ee7fac',
}
MARKERS = ['o', 'v', '^', 's', 'D', 'h', 'P', 'X']   # one shape per model (second channel)
TEXT, GRID = '#222222', '#dddddd'

def plot_spearman(summary, dim, out_base):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['CMU Serif', 'Computer Modern Roman',
                         'Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'cm',
                         'axes.edgecolor': TEXT, 'axes.labelcolor': TEXT, 'xtick.color': TEXT,
                         'ytick.color': TEXT, 'text.color': TEXT})
    d = summary[summary.dimension == dim]
    if d.empty or d.spearman_mean.isna().all(): return
    lo = min(-0.1, np.nanmin(d.ci_low.fillna(d.spearman_mean)) - 0.05)
    hi = max(0.6, np.nanmax(d.ci_high.fillna(d.spearman_mean)) + 0.05)
    xmax = np.nanmax(d.params_b) * 1.08
    models = d.sort_values('params_b').drop_duplicates('model')[['model', 'family']].values.tolist()
    style = {m: (FAMILY_COLOR.get(f, '#888888'), MARKERS[i % len(MARKERS)]) for i, (m, f) in enumerate(models)}
    ncol = 2 if len(THEORIES) > 2 else len(THEORIES)
    nrow = math.ceil(len(THEORIES) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol + 2.2, 3.4 * nrow), sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(THEORIES):]: ax.set_visible(False)
    for i, (ax, t) in enumerate(zip(axes, THEORIES)):
        dt = d[d.theory == t.upper()].dropna(subset=['spearman_mean'])
        for _, r in dt.iterrows():
            color, marker = style[r.model]
            filled = r.min_coverage >= MIN_COVERAGE
            if r.ci_low == r.ci_low:
                ax.plot([r.params_b, r.params_b], [r.ci_low, r.ci_high], color=color, lw=1.6, alpha=0.55,
                        solid_capstyle='butt', zorder=2)
            ax.plot(r.params_b, r.spearman_mean, marker=marker, ms=8, mew=1.6, color=color,
                    mfc=color if filled else 'white', ls='none', zorder=3)
        if len(dt) >= 3:   # least-squares trend over model size, as in the reference figure
            k, b = np.polyfit(dt.params_b, dt.spearman_mean, 1)
            xs = np.array([0, xmax])
            ax.plot(xs, k * xs + b, ls='--', lw=1.6, color='#555555', zorder=1)
            trend = f'Trend {k * 10:+.2f} per 10B params'
        else:
            trend = ''
        ax.set_title(f'{THEORY_LABELS.get(t, t.upper())}\n{trend}', loc='left', fontsize=10.5)
        ax.axhline(0, color=TEXT, lw=0.6)
        ax.set_xlim(0, xmax); ax.set_ylim(lo, hi)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        if i >= len(THEORIES) - ncol: ax.set_xlabel('Model size (billion parameters)')
        if i % ncol == 0:
            ax.set_ylabel(f"Spearman's ρ, {'reader suspense' if dim == 'reader' else 'character anxiety'}")
    handles = [Line2D([], [], marker=style[m][1], color=style[m][0], ls='none', ms=8, label=m) for m, _ in models]
    handles += [Line2D([], [], ls='none', label=' '),
                Line2D([], [], marker='o', color='#555555', ls='none', ms=8, label='Complete annotations'),
                Line2D([], [], marker='o', color='#555555', mfc='white', ls='none', ms=8,
                       label=f'Coverage < {MIN_COVERAGE:.0%}')]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out_base}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gold-dir', default=GOLD_DIR)
    ap.add_argument('--models-root', default=MODELS_ROOT)
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--exclude', nargs='*', default=EXCLUDE_MODELS, help='model folder names to skip')
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    gold_files = sorted(p for p in Path(args.gold_dir).glob('*_gold.xlsx') if not p.name.startswith('~$'))
    model_dirs = sorted(p for p in Path(args.models_root).glob(MODEL_GLOB)
                        if p.is_dir() and p.name not in args.exclude)
    if not gold_files: sys.exit(f'no *_gold.xlsx in {args.gold_dir}')
    if not model_dirs: sys.exit(f'no {MODEL_GLOB} folders in {args.models_root}')
    print(f'{len(gold_files)} gold files, {len(model_dirs)} model folders')

    gold = {}
    for gf in gold_files:
        book = load_gold_book(gf)
        gold[gf.stem] = {t: gold_rows(book, t) for t in THEORIES}

    mapping, per_story, per_sentence = [], [], []
    for md in model_dirs:
        label, size, family = model_meta(md.name)
        sessions = session_files(md)
        print(f'\n{label}: {len(sessions)} session files')
        for gstem, by_theory in gold.items():
            sp, score, note = find_session(gstem, sessions)
            mapping.append({'model': label, 'gold': gstem, 'session': sp.name if sp else None,
                            'score': round(score, 2), 'note': note})
            if sp is None:
                print(f'  ! {gstem}: no session file ({note})'); continue
            if note: print(f'  ! {gstem} → {sp.name} ({note})')
            s = load_session(sp)
            ann = s['annotations']
            match_cache = {}
            for t in THEORIES:
                sheet, rows = by_theory[t]
                if not rows: continue
                key = tuple(r['text'] for r in rows)       # T-sheets often share the segmentation
                if key not in match_cache:
                    match_cache[key] = match_rows(rows, s['sentences'])
                # reuse the alignment, but with this theory's gold values
                matches = [{**m, 'gold': r} for m, r in zip(match_cache[key], rows)]
                reader, char, answered = [], [], 0
                for mt in matches:
                    if mt['model_id'] is None: continue
                    ta = (ann.get(str(mt['model_id'])) or {}).get('theories', {}).get(t)
                    if not ta: continue
                    answered += 1
                    g = mt['gold']
                    mr, mc = ta.get('reader_level') or 0, ta.get('char_level') or 0
                    reader.append((g['reader_level'], mr)); char.append((g['char_level'], mc))
                    per_sentence.append({'model': label, 'story': gstem.replace('_gold', ''), 'theory': t.upper(),
                                         'gold_id': g['gold_id'], 'model_id': mt['model_id'],
                                         'sim': round(mt['score'], 3), 'match_type': mt.get('match_type'),
                                         'gold_text': g['text'], 'sentence': mt['model_text'],
                                         'gold_reader': g['reader_level'], 'model_reader': mr,
                                         'gold_char': g['char_level'], 'model_char': mc})
                n_unmatched = sum(m['model_id'] is None for m in matches)
                n_merged = sum(m.get('match_type') == 'merged' for m in matches)
                matched = len(rows) - n_unmatched
                coverage = answered / matched if matched else 0.0     # model gaps only
                match_rate = matched / len(rows)                      # sentence alignment
                for dim, pairs in (('reader', reader), ('char', char)):
                    m = dimension_metrics(pairs)
                    if m is None: continue
                    # judged on the full gold sheet, so the flag is the same for every model
                    gkey = 'reader_level' if dim == 'reader' else 'char_level'
                    gold_nz_sheet = sum(1 for r in rows if r[gkey] > 0)
                    degenerate = gold_nz_sheet < MIN_GOLD_NONZERO
                    per_story.append({'model': label, 'params_b': size, 'family': family,
                                      'story': gstem.replace('_gold', ''), 'session': sp.name,
                                      'theory': t.upper(), 'gold_sheet': sheet, 'dimension': dim,
                                      'gold_rows': len(rows), 'unmatched_gold': n_unmatched,
                                      'merged_matches': n_merged, 'match_rate': match_rate,
                                      'coverage': coverage, 'gold_nonzero_sheet': gold_nz_sheet,
                                      'near_constant_gold': degenerate, **m})

    mapping = pd.DataFrame(mapping); per_story = pd.DataFrame(per_story)
    per_sentence = pd.DataFrame(per_sentence)
    if per_story.empty: sys.exit('nothing evaluated: check the mapping')

    # Aggregate: mean of per-story rho (stories with near-constant gold or undefined rho left out),
    # 95% CI by resampling stories; pooled rho over all sentences; means of the other metrics.
    rng = np.random.default_rng(SEED)
    rows = []
    for (model, t, dim), g in per_story.groupby(['model', 'theory', 'dimension'], sort=False):
        use = g[~g.near_constant_gold]
        mean, lo, hi = boot_ci(use.spearman.tolist(), rng)
        ps = per_sentence[(per_sentence.model == model) & (per_sentence.theory == t)]
        ps = ps[ps.story.isin(use.story)]
        gcol, mcol = ('gold_reader', 'model_reader') if dim == 'reader' else ('gold_char', 'model_char')
        rows.append({'model': model, 'params_b': g.params_b.iloc[0], 'family': g.family.iloc[0],
                     'theory': t, 'dimension': dim, 'stories': len(g),
                     'stories_in_rho': int(use.spearman.notna().sum()),
                     'spearman_mean': mean, 'ci_low': lo, 'ci_high': hi,
                     'spearman_median': use.spearman.median(),
                     'spearman_pooled': spearman(ps[gcol].tolist(), ps[mcol].tolist()) if len(ps) else np.nan,
                     **{f'{k}_mean': g[k].mean() for k in ('pearson', 'exact_acc', 'near_acc', 'mae', 'rmse',
                                                            'kappa', 'kappa_weighted', 'macro_f1')},
                     'mean_coverage': g.coverage.mean(), 'min_coverage': g.coverage.min()})
    summary = pd.DataFrame(rows).sort_values(['dimension', 'theory', 'params_b'])

    mapping.to_csv(out / 'mapping.csv', index=False)
    per_story.to_csv(out / 'per_story.csv', index=False)
    per_sentence.to_csv(out / 'per_sentence.csv', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    for dim in ('reader', 'char'):
        plot_spearman(summary, dim, out / f'spearman_{dim}')

    # Console overview
    pd.set_option('display.width', 200)
    print('\nNear-constant gold (left out of the rho aggregates):')
    nc = (per_story[per_story.near_constant_gold][['story', 'theory', 'dimension', 'gold_rows', 'gold_nonzero_sheet']]
          .drop_duplicates().sort_values(['story', 'theory', 'dimension']))
    print(nc.to_string(index=False) if len(nc) else '  none')
    al = (per_story[per_story.dimension == 'reader'].groupby('story')
          [['gold_rows', 'merged_matches', 'unmatched_gold', 'match_rate']].mean().round(3))
    print('\nSentence alignment per story (mean over models and theories):')
    print(al.sort_values('match_rate').to_string())
    low = per_story[per_story.coverage < MIN_COVERAGE].groupby('model').size()
    if len(low): print('\nStory × theory pairs where the model answered fewer than', f'{MIN_COVERAGE:.0%}',
                           'of the matched sentences:', low.to_dict())
    tab = summary[summary.dimension == 'reader'].pivot(index='model', columns='theory', values='spearman_mean')
    tab = tab.loc[summary[summary.dimension == 'reader'].drop_duplicates('model').model]
    print("\nMean Spearman's rho, reader suspense (model × theory):")
    print(tab.round(3).to_string())
    print(f'\nwritten to {out}: mapping.csv, per_story.csv, per_sentence.csv, summary.csv, '
          'spearman_reader.pdf/png, spearman_char.pdf/png')


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')
    main()
