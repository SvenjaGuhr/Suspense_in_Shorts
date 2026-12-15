#!/usr/bin/env python3
"""
Few-shot vs. zero-shot: paired comparison per story, and position profiles of Tk - T4.

For each model present in both conditions and each theory T1-T3, per story (ordinal, Spearman):
  own_gold    agreement of the Tk output with the Tk gold
  fidelity    agreement with the Tk gold minus agreement with the T4 gold        (higher = more theory-faithful)
  divergence  correlation of (model Tk - model T4) with (gold Tk - gold T4)     (higher = shifts like the humans)
  closeness   agreement of the model's Tk output with its own T4 output          (lower = more differentiated)
Reported: zero-shot minus few-shot, mean over stories with 95% bootstrap interval, the number of stories in
which zero-shot is higher, and a Wilcoxon signed-rank test, Holm-corrected over the models per metric and theory.

Figure: mean difference Tk - T4 per tenth of the story (T2 and T3), for the human gold and for each model under
few-shot and zero-shot prompting, with 95% bootstrap bands over stories.

Usage (laptop, same folder as theory_comparison.py and its helpers):
  python compare_prompting.py --fewshot-runs goldsplit_run1 --zeroshot-runs zeroshot_run1 \
      --gold-dir gold_15_without_how_it_happened --annotations-root 16_suspense-annotated_short_stories \
      --out-dir prompting_15
"""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theory_comparison as tc
ev, er = tc.ev, tc.er

N_BINS = 10
COLORS = {'Gold (humans)': '#191919', 'few-shot': '#257de0', 'zero-shot': '#f47230'}   # neutral + slots 1-2
STYLES = {'Gold (humans)': '-', 'few-shot': '-', 'zero-shot': '--'}


def per_story_metrics(data, mode, label):
    """{(metric, theory, story): value} for one model in one condition."""
    out = {}
    for story, th in data.items():
        if 'T4' not in th or label not in th['T4']['models']:
            continue
        m4, g4 = th['T4']['models'][label], th['T4']['gold']
        for tk in ['T1', 'T2', 'T3']:
            if tk not in th or label not in th[tk]['models']:
                continue
            mk, gk = th[tk]['models'][label], th[tk]['gold']
            own = tc.score(mode, mk, gk)
            out[('own_gold', tk, story)] = own
            out[('fidelity', tk, story)] = own - tc.score(mode, mk, g4)
            out[('closeness', tk, story)] = tc.score(mode, mk, m4)
            hd = (th[tk]['raw'] - th['T4']['raw']).dropna()
            md = (mk - m4).dropna()
            common = hd.index.intersection(md.index)
            x, y = hd[common].values, md[common].values
            if len(common) >= 10 and np.std(x) > 0 and np.std(y) > 0 and (x != 0).sum() >= ev.MIN_GOLD_NONZERO:
                out[('divergence', tk, story)] = ev.spearman(x.tolist(), y.tolist())
    return out


def profile_rows(data, label, condition):
    """Per story and decile: mean of model Tk - model T4 (and the gold difference, once)."""
    rows = []
    for story, th in data.items():
        if 'T4' not in th:
            continue
        for tk in ['T2', 'T3']:
            if tk not in th:
                continue
            gd = (th[tk]['raw'] - th['T4']['raw']).dropna()
            if len(gd) < N_BINS:
                continue
            bins = pd.Series((np.arange(len(gd)) / len(gd) * N_BINS).astype(int), index=gd.index).clip(upper=N_BINS - 1)
            srcs = {}
            if condition == 'few-shot':
                srcs['Gold (humans)'] = gd
            if label in th[tk]['models'] and label in th['T4']['models']:
                srcs[condition] = (th[tk]['models'][label] - th['T4']['models'][label]).reindex(gd.index)
            for src, v in srcs.items():
                for b, m in v.groupby(bins).mean().items():
                    rows.append({'model': label, 'theory': tk, 'source': src, 'story': story,
                                 'decile': int(b) + 1, 'diff': m})
    return rows


def summarize_profile(df):
    rng = np.random.default_rng(tc.SEED)
    out = []
    for key, g in df.groupby(['model', 'theory', 'source', 'decile']):
        v = g['diff'].dropna().values
        if len(v) == 0:
            continue
        boots = v[rng.integers(0, len(v), (tc.N_BOOT, len(v)))].mean(axis=1) if len(v) > 1 else np.array([v.mean()])
        out.append(dict(zip(['model', 'theory', 'source', 'decile'], key), mean=v.mean(),
                        ci_low=np.percentile(boots, 2.5), ci_high=np.percentile(boots, 97.5), n_stories=len(v)))
    return pd.DataFrame(out)


def plot(prof, models, out_base):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919',
                         'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.spines.top': False,
                         'axes.spines.right': False})
    theories = ['T3', 'T2']
    fig, axes = plt.subplots(len(models), len(theories), figsize=(7.2, 2.1 * len(models) + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    gold = prof[prof.source == 'Gold (humans)'].groupby(['theory', 'decile'])[['mean', 'ci_low', 'ci_high']].first()
    x = np.arange(1, N_BINS + 1)
    for i, label in enumerate(models):
        for j, tk in enumerate(theories):
            ax = axes[i][j]
            ax.axhline(0, color='#cccccc', lw=1, zorder=0)
            for src in ['Gold (humans)', 'few-shot', 'zero-shot']:
                if src == 'Gold (humans)':
                    if tk not in gold.index.get_level_values(0):
                        continue
                    d = gold.loc[tk].reindex(x)
                else:
                    d = prof[(prof.model == label) & (prof.theory == tk) & (prof.source == src)].set_index('decile').reindex(x)
                if d['mean'].isna().all():
                    continue
                ax.fill_between(x, d.ci_low, d.ci_high, color=COLORS[src], alpha=0.12, lw=0)
                ax.plot(x, d['mean'], STYLES[src], color=COLORS[src], lw=2, label=src)
            if i == 0:
                ax.set_title(f'{tk} minus T4', fontsize=10, color='#191919')
            if j == 0:
                ax.set_ylabel(f'{label}\nmean level difference', fontsize=9)
            if i == len(models) - 1:
                ax.set_xlabel('relative position in the story (tenths)')
            ax.set_xticks(x)
            ax.grid(axis='y', color='#eeeeee', lw=0.8)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, ['human gold', 'model, few-shot', 'model, zero-shot'], loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out_base}.{ext}', dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fewshot-runs', nargs='+', default=['model_annotations/fewshot_run1'])
    ap.add_argument('--zeroshot-runs', nargs='+', default=['model_annotations/zeroshot_run1'])
    ap.add_argument('--gold-dir', required=True)
    ap.add_argument('--annotations-root', default=tc.ea.ANNOTATIONS_ROOT)
    ap.add_argument('--out-dir', default='prompting_comparison')
    ap.add_argument('--exclude-stories', nargs='*', default=[])
    args = ap.parse_args()
    mode = er.Mode(False)
    out = Path(args.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)

    common = dict(gold_dir=args.gold_dir, annotations_root=args.annotations_root, exclude_stories=args.exclude_stories)
    print('few-shot:'); fs, fs_models = tc.load(SimpleNamespace(runs=args.fewshot_runs, **common), mode)
    print('zero-shot:'); zs, zs_models = tc.load(SimpleNamespace(runs=args.zeroshot_runs, **common), mode)
    models = [m for m in fs_models if m in zs_models]
    if not models:
        sys.exit('no model is present in both conditions')
    print('models in both conditions:', models)

    rows, prof = [], []
    for label in models:
        a, b = per_story_metrics(fs, mode, label), per_story_metrics(zs, mode, label)
        for metric in ['own_gold', 'fidelity', 'divergence', 'closeness']:
            for tk in ['T1', 'T2', 'T3']:
                keys = sorted(k for k in a if k[0] == metric and k[1] == tk and k in b)
                d = [b[k] - a[k] for k in keys if a[k] == a[k] and b[k] == b[k]]
                fs_mean = np.nanmean([a[k] for k in keys]) if keys else np.nan
                zs_mean = np.nanmean([b[k] for k in keys]) if keys else np.nan
                rows.append({'metric': metric, 'theory': tk, 'model': label, 'few_shot': fs_mean, 'zero_shot': zs_mean,
                             **tc.paired(d)})
        prof += profile_rows(fs, label, 'few-shot') + profile_rows(zs, label, 'zero-shot')
    res = pd.DataFrame(rows).rename(columns={'mean_diff': 'zs_minus_fs', 'positive': 'zs_higher'})
    res['p_holm'] = np.nan
    for _, g in res.groupby(['metric', 'theory']):
        res.loc[g.index, 'p_holm'] = tc.holm(g.p_wilcoxon.values)
    res.to_csv(out / 'fewshot_vs_zeroshot.csv', index=False)

    pd.set_option('display.width', 200)
    notes = {'own_gold': 'agreement with own-theory gold', 'fidelity': 'own-theory gold minus T4 gold (higher = more faithful)',
             'divergence': 'shift away from own T4 like the humans (higher = better)',
             'closeness': 'agreement with own T4 output (lower = more differentiated)'}
    for metric, note in notes.items():
        print(f'\n{metric}: {note}; zero-shot minus few-shot per story')
        print(res[res.metric == metric].drop(columns='metric').round(3).to_string(index=False))

    pr = summarize_profile(pd.DataFrame(prof).drop_duplicates(['model', 'theory', 'source', 'story', 'decile']))
    gold_once = pr[pr.source == 'Gold (humans)'].drop_duplicates(['theory', 'decile'])
    pr = pd.concat([gold_once, pr[pr.source != 'Gold (humans)']])
    pr.to_csv(out / 'position_profile_T2_T3.csv', index=False)
    plot(pr, models, out / 'position_profile_T2_T3')
    print(f'\nwritten to {out}: fewshot_vs_zeroshot.csv, position_profile_T2_T3.csv, position_profile_T2_T3.png/.pdf')


if __name__ == '__main__':
    main()
