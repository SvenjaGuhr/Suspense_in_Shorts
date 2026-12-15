#!/usr/bin/env python3
"""
Paired comparison of the models (and of each model against the human annotators), per theory.

All models were evaluated on the same stories, so differences are computed story by story:
  * per story and theory, a model's score is the mean over its runs (Spearman or Cohen's kappa,
    as written by evaluate_runs.py); only story-theory pairs marked usable are kept
  * for each pair of models: mean of the per-story differences, a 95% bootstrap interval over
    stories, the number of stories in which A scores higher than B, and a Wilcoxon signed-rank
    test; p-values are Holm-corrected within each theory (10 model pairs)
  * model vs. humans: the per-story human reference is the mean of the top-N annotations
    (ranks 1..N, as in the human figure); same statistics, Holm-corrected per theory over models.
    Caveat: models are scored against the full majority vote, each annotator against the majority
    of the others, so this comparison is indicative.

Usage (on the laptop, after evaluate_runs.py):
  python paired_comparison.py --eval-dir evaluation_runs_16
  python paired_comparison.py --eval-dir evaluation_runs_16 --tag reader_binary
Writes paired_models_<tag>.csv and paired_models_vs_humans_<tag>.csv into --eval-dir.
"""
import argparse, itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

N_BOOT, SEED = 2000, 20261214
MODEL_ORDER = ['Qwen3 4B', 'Mistral Small 3.2 24B', 'Qwen3.8 27B', 'Gemma 4 31B', 'OLMo 3.1 32B']


def boot_ci(d, rng):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan, np.nan
    means = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m, running = ok.sum(), 0.0
    for k, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - k) * p[i]))
        out[i] = running
    return out


def compare(a, b, rng):
    """a, b: Series indexed by story. Returns statistics of a - b over the shared stories."""
    common = a.index.intersection(b.index)
    d = (a[common] - b[common]).dropna()
    lo, hi = boot_ci(d, rng)
    try:
        p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
    except ValueError:
        p = np.nan
    return {'n_stories': len(d), 'mean_diff': d.mean() if len(d) else np.nan,
            'ci_low': lo, 'ci_high': hi, 'a_higher': int((d > 0).sum()), 'b_higher': int((d < 0).sum()),
            'p_wilcoxon': p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-dir', required=True, help='output folder of evaluate_runs.py')
    ap.add_argument('--tag', default='reader', help='reader (Spearman) or reader_binary (kappa); also char, char_binary')
    ap.add_argument('--top-annotators', type=int, default=4)
    args = ap.parse_args()
    ev = Path(args.eval_dir).expanduser()
    rng = np.random.default_rng(SEED)

    per = pd.read_csv(ev / f'per_story_models_{args.tag}.csv')
    per = per[per.usable.astype(str).str.lower() == 'true']
    per = per[per.run.astype(str).str.match(r'^r\d+$')]          # single runs only
    story_scores = per.groupby(['model', 'theory', 'story']).score.mean()
    models = [m for m in MODEL_ORDER if m in per.model.unique()] + \
             sorted(set(per.model.unique()) - set(MODEL_ORDER))
    theories = sorted(per.theory.unique())

    # model vs model
    rows = []
    for t in theories:
        block = []
        for a, b in itertools.combinations(models, 2):
            sa, sb = story_scores[a][t], story_scores[b][t]
            block.append({'theory': t, 'model_a': a, 'model_b': b, **compare(sa, sb, rng)})
        for r, ph in zip(block, holm([r['p_wilcoxon'] for r in block])):
            r['p_holm'] = ph
        rows += block
    pm = pd.DataFrame(rows)
    pm.to_csv(ev / f'paired_models_{args.tag}.csv', index=False)

    # model vs humans
    hfile = ev / f'per_story_humans_{args.tag}.csv'
    hv = pd.DataFrame()
    if hfile.exists():
        hum = pd.read_csv(hfile)
        hum = hum[hum['rank'] <= args.top_annotators]
        hum_scores = hum.groupby(['theory', 'story']).score.mean()
        rows = []
        for t in theories:
            if t not in hum_scores.index.get_level_values(0):
                continue
            block = [{'theory': t, 'model': m, **compare(story_scores[m][t], hum_scores[t], rng)} for m in models]
            for r, ph in zip(block, holm([r['p_wilcoxon'] for r in block])):
                r['p_holm'] = ph
            rows += block
        hv = pd.DataFrame(rows).rename(columns={'a_higher': 'model_higher', 'b_higher': 'humans_higher'})
        hv.to_csv(ev / f'paired_models_vs_humans_{args.tag}.csv', index=False)
    else:
        print(f'! {hfile.name} not found: model vs. humans skipped')

    # print
    pd.set_option('display.width', 200)
    short = {m: m.replace(' Small 3.2', '').replace('Gemma 4 ', 'Gemma ').replace('OLMo 3.1 ', 'OLMo ') for m in models}
    show = pm.assign(model_a=pm.model_a.map(short), model_b=pm.model_b.map(short))
    cols = ['theory', 'model_a', 'model_b', 'n_stories', 'mean_diff', 'ci_low', 'ci_high', 'a_higher', 'b_higher', 'p_wilcoxon', 'p_holm']
    print(f'\nModel pairs ({args.tag}): mean of per-story differences A - B, 95% bootstrap CI over stories\n')
    print(show[cols].round(3).to_string(index=False))
    sig = show[show.p_holm < 0.05]
    print('\nHolm-corrected p < 0.05:', 'none' if sig.empty else '')
    for _, r in sig.iterrows():
        better, worse = (r.model_a, r.model_b) if r.mean_diff > 0 else (r.model_b, r.model_a)
        print(f'  {r.theory}: {better} > {worse}  (diff {abs(r.mean_diff):.3f}, p_holm {r.p_holm:.3f})')
    if not hv.empty:
        print(f'\nModels vs. humans (top {args.top_annotators}): model minus human mean, per story\n')
        print(hv.assign(model=hv.model.map(short)).round(3).to_string(index=False))
    print(f'\nwritten to {ev}: paired_models_{args.tag}.csv' + (f', paired_models_vs_humans_{args.tag}.csv' if not hv.empty else ''))


if __name__ == '__main__':
    main()
