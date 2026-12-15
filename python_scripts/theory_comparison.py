#!/usr/bin/env python3
"""
Sentence-level comparison of the four theories (RQ1, H1/H2) and of theory fidelity of the models (RQ2, H3).

All scores are computed per story over the sentences (Spearman's rho, or Cohen's kappa with --binary)
and then averaged over stories, with 95% bootstrap intervals over stories. A vector enters a comparison
only if it has at least MIN_GOLD_NONZERO suspense sentences (binary: also that many without suspense).

A  Humans, annotator pairs (H1/H2). Mean agreement of two individual annotators of the same theory
   (diagonal) and of two annotators of different theories (off-diagonal), on the same story. H1/H2
   predict diagonal > off-diagonal. A paired test per theory compares within-theory agreement with the
   agreement between that theory and each other theory, story by story.
B  Gold standards across theories. Agreement of the majority votes of two theories, raw and corrected for
   the reliability of the gold (Spearman-Brown from the mean within-theory annotator agreement): the
   corrected value estimates how strongly the theories would agree with perfectly reliable gold.
C  Models: output under theory i vs. gold of theory j (theory fidelity). If theory prompting works, each
   row peaks on the diagonal. The fidelity contrast for T1-T3 is
       agreement(model_Tk, gold_Tk) - agreement(model_Tk, gold_T4)
   i.e. how much closer the theory-k output is to the theory-k gold than to the casual-reader gold.
   The human analogue uses each annotator of Tk against the majority vote of the OTHER Tk annotators.
   H3 predicts a smaller contrast for the models than for the humans.
D  Models: own output under theory i vs. own output under theory j (differentiation). H3 predicts that
   the T1-T3 outputs stay close to the model's own T4 output, i.e. above the corrected gold values of B.

Model output per sentence = mean level over the runs (binary: majority of runs).

Usage (laptop, same folder as evaluate_all_models.py, build_error_analysis.py, evaluate_runs.py):
  python theory_comparison.py --runs goldsplit_run1 goldsplit_run2 goldsplit_run3 \
      --gold-dir gold_15_without_how_it_happened --annotations-root 16_suspense-annotated_short_stories \
      --out-dir theory_comparison_15
  ... the same with --binary
  --exclude-stories Wilde_Model_Millionaire   leaves out stories (e.g. the few-shot source)
"""
import argparse, itertools, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_error_analysis as ea
import evaluate_runs as er
ev = ea.ev

T = ['T1', 'T2', 'T3', 'T4']
N_BOOT, SEED = 2000, 20261214
MIN_RELIABILITY = 0.2   # below this gold reliability, no corrected value is reported
rng = np.random.default_rng(SEED)


def boot(v):
    v = np.asarray([x for x in v if x == x], float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(v) < 2:
        return v.mean(), np.nan, np.nan, len(v)
    m = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(v)


def paired(d):
    d = np.asarray([x for x in d if x == x], float)
    mean, lo, hi, n = boot(d)
    try:
        p = wilcoxon(d).pvalue if n >= 5 and np.any(d != 0) else np.nan
    except ValueError:
        p = np.nan
    return {'mean_diff': mean, 'ci_low': lo, 'ci_high': hi, 'n_stories': n, 'positive': int((d > 0).sum()), 'p_wilcoxon': p}


def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    idx = np.argsort(np.where(ok, p, np.inf)); m, run = ok.sum(), 0.0
    for k, i in enumerate(idx[:m]):
        run = max(run, min(1.0, (m - k) * p[i])); out[i] = run
    return out


def add_holm(df, by):
    df = df.copy(); df['p_holm'] = np.nan
    for _, g in df.groupby(by):
        df.loc[g.index, 'p_holm'] = holm(g.p_wilcoxon.values)
    return df


def spearman_brown(r, k):
    return k * r / (1 + (k - 1) * r) if r == r and r > 0 else np.nan


# ── data ──────────────────────────────────────────────────────────────────────
def load(args, mode):
    """{story: {theory: {'gold': Series, 'humans': {letter: Series}, 'models': {label: Series}}}}"""
    models = ea.model_runs(args.runs)
    print('models and runs:', {m: [r for r, _ in v] for m, v in models.items()})
    ann_root = Path(args.annotations_root).expanduser()
    gold_files = [f for f in sorted(Path(args.gold_dir).expanduser().glob('*_gold.xlsx'))
                  if not f.name.startswith('~$')]
    gold_files = [f for f in gold_files if f.stem.replace('_gold', '') not in set(args.exclude_stories)]
    if not gold_files:
        sys.exit(f'no *_gold.xlsx files in {Path(args.gold_dir).expanduser().resolve()}')
    print(len(gold_files), 'stories')
    cache, data = {}, {}
    for gf in gold_files:
        story = gf.stem.replace('_gold', '')
        gold = ea.read_gold(gf)
        tfiles = ea.theory_files(ann_root / story) if (ann_root / story).is_dir() else {}
        if not tfiles:
            print(f'! {story}: no annotator files')
        data[story] = {}
        for t in ea.THEORIES:
            if t not in gold:
                continue
            g = gold[t]
            ids = g['Sentence_ID'].astype(int).tolist()
            el = g['suspense_evoking_element'] if 'suspense_evoking_element' in g.columns else pd.Series([''] * len(g))
            entry = {'gold': pd.Series(mode.conv(g['reader_suspense_level'].astype(float).values), index=ids),
                     'raw': pd.Series(g['reader_suspense_level'].astype(float).values, index=ids),
                     'text': pd.Series(g['Sentence'].astype(str).values, index=ids),
                     'element': pd.Series(el.fillna('').astype(str).values, index=ids),
                     'humans': {}, 'models': {}}
            if t in tfiles:
                for a, df in ea.read_annotators(tfiles[t]).items():
                    v = [df.at[i, 'reader'] if i in df.index else np.nan for i in ids]
                    entry['humans'][a] = pd.Series(mode.conv(v), index=ids)
            for label, runs in models.items():
                R = []
                for _, folder in runs:
                    vals = ea.model_values(folder, gf.stem, t, g, cache)
                    if vals is not None:
                        R.append(mode.conv([(v['reader'] if v and v.get('reader') is not None else np.nan) for v in vals]))
                if R:
                    entry['models'][label] = pd.Series(mode.combine_runs(np.array(R, float)), index=ids)
            data[story][t.upper()] = entry
        print(f'{story}: done')
    return data, list(models)


def score(mode, a, b):
    """Agreement of two Series over shared sentence IDs; NaN if either side is near-constant."""
    common = a.index.intersection(b.index)
    x, y = a[common].values.astype(float), b[common].values.astype(float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    if not (mode.usable(x) and mode.usable(y)):
        return np.nan
    return mode.score(x, y)


def loo_majority(humans, a):
    others = [s for k, s in humans.items() if k != a]
    if len(others) < 2:
        return None
    M = pd.concat(others, axis=1)
    return pd.Series([er.majority(row) for row in M.values], index=M.index)


# ── analyses ──────────────────────────────────────────────────────────────────
def analysis_a(data, mode):
    """Annotator pairs within and between theories. Returns per-story cell means and the matrix."""
    cells = {}                                         # (Ti, Tj) -> {story: mean}
    for story, th in data.items():
        for ti, tj in itertools.combinations_with_replacement(T, 2):
            if ti not in th or tj not in th:
                continue
            Hi, Hj = th[ti]['humans'], th[tj]['humans']
            if ti == tj:
                prs = [(Hi[a], Hi[b]) for a, b in itertools.combinations(Hi, 2)]
            else:
                prs = [(Hi[a], Hj[b]) for a in Hi for b in Hj]
            vals = [score(mode, x, y) for x, y in prs]
            vals = [v for v in vals if v == v]
            if vals:
                cells.setdefault((ti, tj), {})[story] = float(np.mean(vals))
    rows = []
    for (ti, tj), d in cells.items():
        m, lo, hi, n = boot(list(d.values()))
        rows.append({'theory_a': ti, 'theory_b': tj, 'mean': m, 'ci_low': lo, 'ci_high': hi, 'n_stories': n})
    tests = []
    for ti in T:
        within = cells.get((ti, ti), {})
        for tj in T:
            if tj == ti:
                continue
            between = cells.get(tuple(sorted((ti, tj))), {})
            common = sorted(set(within) & set(between))
            tests.append({'theory': ti, 'versus': tj, **paired([within[s] - between[s] for s in common])})
    return cells, pd.DataFrame(rows), pd.DataFrame(tests)


def analysis_b(data, mode, cells_a):
    rows = []
    for ti, tj in itertools.combinations(T, 2):
        vals = [score(mode, th[ti]['gold'], th[tj]['gold']) for th in data.values() if ti in th and tj in th]
        m, lo, hi, n = boot(vals)
        rel = []
        for t in (ti, tj):
            r_within = np.nanmean(list(cells_a.get((t, t), {}).values())) if cells_a.get((t, t)) else np.nan
            k = np.mean([len(th[t]['humans']) for th in data.values() if t in th and th[t]['humans']] or [np.nan])
            rel.append(spearman_brown(r_within, k))
        # correction only where both gold standards are at least moderately reliable; clipped to [-1, 1]
        corr = m / np.sqrt(rel[0] * rel[1]) if all(r == r and r >= MIN_RELIABILITY for r in rel) else np.nan
        corr = float(np.clip(corr, -1, 1)) if corr == corr else corr
        rows.append({'theory_a': ti, 'theory_b': tj, 'gold_mean': m, 'ci_low': lo, 'ci_high': hi, 'n_stories': n,
                     'reliability_a': rel[0], 'reliability_b': rel[1], 'corrected': corr})
    return pd.DataFrame(rows)


def analysis_c(data, mode, models):
    mat, con, per_story = [], [], {}
    for label in models:
        for ti in T:
            for tj in T:
                vals = [score(mode, th[ti]['models'][label], th[tj]['gold']) for th in data.values()
                        if ti in th and tj in th and label in th[ti]['models']]
                m, lo, hi, n = boot(vals)
                mat.append({'model': label, 'output': ti, 'gold': tj, 'mean': m, 'ci_low': lo, 'ci_high': hi, 'n_stories': n})
        for tk in ['T1', 'T2', 'T3']:
            d = []
            for story, th in data.items():
                if tk in th and 'T4' in th and label in th[tk]['models']:
                    out = th[tk]['models'][label]
                    v = score(mode, out, th[tk]['gold']) - score(mode, out, th['T4']['gold'])
                    d.append(v); per_story[(label, tk, story)] = v
            con.append({'source': label, 'theory': tk, **paired(d)})
    for tk in ['T1', 'T2', 'T3']:                       # human analogue
        d = []
        for story, th in data.items():
            if tk not in th or 'T4' not in th:
                continue
            per = []
            for a, s in th[tk]['humans'].items():
                ref = loo_majority(th[tk]['humans'], a)
                if ref is not None:
                    per.append(score(mode, s, ref) - score(mode, s, th['T4']['gold']))
            per = [x for x in per if x == x]
            if per:
                d.append(float(np.mean(per))); per_story[('Human annotators', tk, story)] = float(np.mean(per))
        con.append({'source': 'Human annotators', 'theory': tk, **paired(d)})
    # model contrast minus human contrast, story by story (negative = model less theory-faithful)
    direct = []
    for label in models:
        for tk in ['T1', 'T2', 'T3']:
            dd = [per_story[(label, tk, s_)] - per_story[('Human annotators', tk, s_)] for s_ in data
                  if (label, tk, s_) in per_story and ('Human annotators', tk, s_) in per_story
                  and per_story[(label, tk, s_)] == per_story[(label, tk, s_)]]
            direct.append({'model': label, 'theory': tk, **paired(dd)})
    con = add_holm(pd.DataFrame(con), 'theory')
    direct = add_holm(pd.DataFrame(direct), 'theory')
    return pd.DataFrame(mat), con, direct


def analysis_d(data, mode, models):
    rows = []
    for label in models:
        for ti, tj in itertools.combinations(T, 2):
            vals = [score(mode, th[ti]['models'][label], th[tj]['models'][label]) for th in data.values()
                    if ti in th and tj in th and label in th[ti]['models'] and label in th[tj]['models']]
            m, lo, hi, n = boot(vals)
            rows.append({'model': label, 'theory_a': ti, 'theory_b': tj, 'mean': m, 'ci_low': lo, 'ci_high': hi, 'n_stories': n})
    return pd.DataFrame(rows)


def square(df, a, b, val='mean'):
    m = pd.DataFrame(np.nan, index=T, columns=T)
    for _, r in df.iterrows():
        m.loc[r[a], r[b]] = r[val]
        if a.startswith('theory'):
            m.loc[r[b], r[a]] = r[val]
    return m.round(2)


def analysis_e(data, mode, models):
    """Does a model's deviation from its own T4 output follow the humans' deviation of gold Tk from gold T4?"""
    rows = []
    for label in models:
        for tk in ['T1', 'T2', 'T3']:
            vals = []
            for th in data.values():
                if tk in th and 'T4' in th and label in th[tk]['models'] and label in th['T4']['models']:
                    hd = (th[tk]['raw'] - th['T4']['raw']).dropna()
                    md = (th[tk]['models'][label] - th['T4']['models'][label]).dropna()
                    common = hd.index.intersection(md.index)
                    x, y = hd[common].values, md[common].values
                    if len(common) >= 10 and np.std(x) > 0 and np.std(y) > 0 and (x != 0).sum() >= ev.MIN_GOLD_NONZERO:
                        vals.append(ev.spearman(x.tolist(), y.tolist()))
            rows.append({'model': label, 'theory': tk, **paired(vals)})
    return add_holm(pd.DataFrame(rows).rename(columns={'mean_diff': 'mean_rho'}), 'theory')


def analysis_f(data, models, n_bins=10):
    """Mean difference Tk - T4 by relative position in the story (deciles), gold and each model."""
    rows, div = [], []
    for story, th in data.items():
        if 'T4' not in th:
            continue
        for tk in ['T1', 'T2', 'T3']:
            if tk not in th:
                continue
            gd = (th[tk]['raw'] - th['T4']['raw']).dropna()
            if len(gd) < n_bins:
                continue
            pos = pd.Series(np.arange(len(gd)) / len(gd), index=gd.index)
            bins = (pos * n_bins).astype(int).clip(upper=n_bins - 1)
            srcs = {'Gold (humans)': gd}
            for label in models:
                if label in th[tk]['models'] and label in th['T4']['models']:
                    srcs[label] = (th[tk]['models'][label] - th['T4']['models'][label]).reindex(gd.index)
            for src, v in srcs.items():
                for b, m in v.groupby(bins).mean().items():
                    rows.append({'theory': tk, 'source': src, 'story': story, 'decile': int(b) + 1, 'diff': m})
            for sid in gd.index[gd.abs() >= 2]:
                div.append({'story': story, 'theory': tk, 'Sentence_ID': sid, 'position': round(pos[sid], 2),
                            f'gold_{tk}': th[tk]['raw'][sid], 'gold_T4': th['T4']['raw'][sid], 'diff': gd[sid],
                            'sentence': th[tk]['text'][sid], f'elements_{tk}': th[tk]['element'][sid],
                            'elements_T4': th['T4']['element'][sid]})
    prof = pd.DataFrame(rows).groupby(['theory', 'source', 'decile'])['diff'].mean().reset_index()
    return prof, pd.DataFrame(div)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--gold-dir', required=True)
    ap.add_argument('--annotations-root', default=ea.ANNOTATIONS_ROOT)
    ap.add_argument('--out-dir', default='theory_comparison')
    ap.add_argument('--binary', action='store_true')
    ap.add_argument('--exclude-stories', nargs='*', default=[])
    args = ap.parse_args()
    mode = er.Mode(args.binary)
    tag = 'binary' if args.binary else 'ordinal'
    out = Path(args.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
    print('mode:', mode.label)
    data, models = load(args, mode)
    pd.set_option('display.width', 200)

    cells, a_mat, a_tests = analysis_a(data, mode)
    b = analysis_b(data, mode, cells)
    a_tests = add_holm(a_tests, 'theory')
    c_mat, c_con, c_direct = analysis_c(data, mode, models)
    d = analysis_d(data, mode, models)
    e = analysis_e(data, mode, models)
    f_prof, f_div = analysis_f(data, models) if not args.binary else (pd.DataFrame(), pd.DataFrame())
    for name, df in [('A_annotator_pairs', a_mat), ('A_within_vs_between', a_tests), ('B_gold_across_theories', b),
                     ('C_model_output_vs_gold', c_mat), ('C_fidelity_contrast', c_con), ('C_model_minus_human_contrast', c_direct),
                     ('D_model_across_theories', d), ('E_divergence_from_T4', e),
                     ('F_position_profile', f_prof), ('F_divergent_sentences', f_div)]:
        if df.empty:
            continue
        df.to_csv(out / f'{name}_{tag}.csv', index=False)

    print(f'\nA  Human annotator pairs ({mode.label}): diagonal = same theory, off-diagonal = different theories')
    print(square(a_mat, 'theory_a', 'theory_b').to_string())
    print('\n   Within minus between, per story (positive = higher agreement within the theory):')
    print(a_tests.round(3).to_string(index=False))  # p_holm: over the three comparisons per theory

    print(f'\nB  Gold standards across theories: raw (upper) and corrected for gold reliability (lower; clipped to [-1, 1], empty if a gold reliability < MIN_RELIABILITY)')
    raw = square(b, 'theory_a', 'theory_b', 'gold_mean'); cor = square(b, 'theory_a', 'theory_b', 'corrected')
    show = raw.copy()
    for i, ti in enumerate(T):
        for j, tj in enumerate(T):
            if i > j:
                show.loc[ti, tj] = cor.loc[ti, tj]
    print(show.to_string())
    print('   gold reliability (Spearman-Brown):',
          {t: round(v, 2) for t, v in pd.concat([b[['theory_a', 'reliability_a']].set_axis(['t', 'r'], axis=1),
                                                  b[['theory_b', 'reliability_b']].set_axis(['t', 'r'], axis=1)])
                                         .groupby('t').r.first().items()})

    print(f'\nC  Model output under theory (rows) vs. gold of theory (columns)')
    for label in models:
        print(f'\n   {label}')
        print(square(c_mat[c_mat.model == label], 'output', 'gold').to_string())
    print('\n   Fidelity contrast: agreement with own-theory gold minus agreement with T4 gold (Holm per theory)')
    print(c_con.round(3).to_string(index=False))
    print('\n   Model contrast minus human contrast, per story (negative = model less theory-faithful; Holm over models)')
    print(c_direct.round(3).to_string(index=False))

    print(f'\nD  Model output across theories (same model), compare with B')
    for label in models:
        print(f'\n   {label}')
        print(square(d[d.model == label], 'theory_a', 'theory_b').to_string())
    print(f'\nE  Divergence from T4: per-story correlation of (model Tk - model T4) with (gold Tk - gold T4)')
    print('   positive = the model moves away from its default in the same direction as the humans (Holm over models)')
    print(e.round(3).to_string(index=False))
    if not f_prof.empty:
        print('\nF  Mean difference Tk - T4 by relative position in the story (deciles; + = Tk higher than T4)')
        for tk in ['T1', 'T2', 'T3']:
            tab = f_prof[f_prof.theory == tk].pivot(index='decile', columns='source', values='diff')
            cols = ['Gold (humans)'] + [c for c in tab.columns if c != 'Gold (humans)']
            print(f'\n   {tk} - T4')
            print(tab[cols].round(2).to_string())
        print(f'\n   {len(f_div)} sentences where gold Tk and gold T4 differ by 2 or more levels: F_divergent_sentences_ordinal.csv')
    print(f'\nwritten to {out}')


if __name__ == '__main__':
    main()
