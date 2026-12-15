#!/usr/bin/env python3
"""
Three-run evaluation of models and human annotators, ordinal (levels 0-5) or binary (suspense yes/no).

Modes
  default    ordinal: levels 0-5, score = Spearman's rho, agreement = Krippendorff's alpha (ordinal)
  --binary   0 stays 0, 1-5 becomes 1: score = Cohen's kappa, agreement = Krippendorff's alpha (nominal),
             plus pooled precision / recall / F1 for "suspense present". Binary gold = majority of the
             annotators' binarized votes (ties count as 0, like the gold builder's conservative tie rule);
             stories without annotator files fall back to gold level > 0.

Per model and theory
  run mean / SD     score per run (mean over stories), then mean and SD over the runs
  averaged          the model's runs combined per sentence (ordinal: mean level; binary: majority of
                    runs), scored against gold per story; mean over stories with a 95% bootstrap interval
  alpha self        Krippendorff's alpha between the model's runs, all sentences pooled (reproducibility)
Humans
  each annotation is scored against the majority vote of the other annotators of that story and theory;
  per story and theory the top N annotations (default 4) are kept and labeled 1-N by rank
  (1 = highest agreement; ranks, not persons). alpha humans = Krippendorff's alpha between annotators.

Story-theory pairs with fewer than MIN_GOLD_NONZERO positive gold sentences (binary: also fewer than that
many negatives) are left out of the scores; the alphas use all sentences.

Figures (OUT_DIR, <tag> = reader / char, plus _binary)
  models_<tag>     single runs (open) and averaged runs (filled, 95% CI) per model, dashed = human mean
  humans_<tag>     annotators by agreement rank and their mean
  combined_<tag>   humans and models side by side on one axis

Usage (next to evaluate_all_models.py and build_error_analysis.py):
  python evaluate_runs.py --runs goldsplit_run1 goldsplit_run2 goldsplit_run3 --annotations-root finished_all_annotations
  python evaluate_runs.py --runs goldsplit_run1 goldsplit_run2 goldsplit_run3 --annotations-root finished_all_annotations --binary
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_error_analysis as ea
ev = ea.ev

OUT_DIR = 'evaluation_outputs/evaluation_runs'
LEVELS = range(6)
HUMAN_COLOR = '#555555'


# ── agreement and scores ────────────────────────────────────────────────────────
def kripp_alpha(units, metric='ordinal'):
    """Krippendorff's alpha from a coincidence matrix; units = lists of integer levels 0-5 (NaN = missing)."""
    o = np.zeros((6, 6))
    for vals in units:
        vals = [int(v) for v in vals if v == v]
        m = len(vals)
        if m < 2:
            continue
        cnt = np.bincount(np.clip(vals, 0, 5), minlength=6).astype(float)
        o += (np.outer(cnt, cnt) - np.diag(cnt)) / (m - 1)
    n_c = o.sum(1); n = n_c.sum()
    if n <= 1:
        return np.nan
    if metric == 'nominal':
        d = 1 - np.eye(6)
    elif metric == 'interval':
        d = np.array([[(c - k) ** 2 for k in LEVELS] for c in LEVELS], float)
    else:
        d = np.zeros((6, 6))
        for c in LEVELS:
            for k in LEVELS:
                if c != k:
                    lo, hi = min(c, k), max(c, k)
                    d[c, k] = (n_c[lo:hi + 1].sum() - (n_c[c] + n_c[k]) / 2) ** 2
    de = (np.outer(n_c, n_c) * d).sum()
    return np.nan if de == 0 else 1 - (n - 1) * (o * d).sum() / de


def cohen_kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) < 2:
        return np.nan
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe >= 1 else (po - pe) / (1 - pe)


def majority(col):
    """Plurality vote with median tie-break, lower value if still tied (as in build_gold_standard.py)."""
    v = [int(x) for x in col if x == x]
    if not v:
        return np.nan
    cnt = np.bincount(v, minlength=6); top = cnt.max()
    tied = [k for k in range(len(cnt)) if cnt[k] == top]
    med = float(np.median(v))
    return sorted(tied, key=lambda k: (abs(k - med), k))[0]


def pairs(g, p):
    g, p = np.asarray(g, float), np.asarray(p, float)
    ok = ~np.isnan(g) & ~np.isnan(p)
    return g[ok], p[ok]


class Mode:
    def __init__(self, binary):
        self.binary = binary
        self.name = 'kappa' if binary else 'spearman'
        self.label = "Cohen's κ" if binary else "Spearman's ρ"
        self.alpha_metric = 'nominal' if binary else 'ordinal'

    def conv(self, x):
        x = np.asarray(x, float)
        return np.where(np.isnan(x), np.nan, (x > 0).astype(float)) if self.binary else x

    def score(self, g, p):
        g, p = pairs(g, p)
        if len(g) < 3:
            return np.nan
        return cohen_kappa(g, p) if self.binary else ev.spearman(g.tolist(), p.tolist())

    def combine_runs(self, R):
        m = np.nanmean(R, axis=0)
        return np.where(np.isnan(m), np.nan, (m > 0.5).astype(float)) if self.binary else m

    def usable(self, g):
        g = np.asarray(g, float); g = g[~np.isnan(g)]
        pos = int((g > 0).sum())
        return pos >= ev.MIN_GOLD_NONZERO and (not self.binary or len(g) - pos >= ev.MIN_GOLD_NONZERO)


def confusion(g, p):
    g, p = pairs(g, p)
    return np.array([((g == 1) & (p == 1)).sum(), ((g == 0) & (p == 1)).sum(), ((g == 1) & (p == 0)).sum()])


def prf(c):
    tp, fp, fn = c
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else np.nan
    return prec, rec, f1


# ── main ────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--annotations-root', default=ea.ANNOTATIONS_ROOT)
    ap.add_argument('--gold-dir', default=ea.GOLD_DIR)
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--dimension', choices=['reader', 'char'], default='reader')
    ap.add_argument('--binary', action='store_true', help='0 = no suspense, 1-5 = suspense')
    ap.add_argument('--exclude-stories', nargs='*', default=[], help='story names to leave out, e.g. Doyle_How_it_happened')
    ap.add_argument('--top-annotators', type=int, default=4,
                    help='per story and theory, keep the N annotations with the highest agreement (0 = all)')
    args = ap.parse_args()
    mode = Mode(args.binary)
    dim = args.dimension
    gcol = 'reader_suspense_level' if dim == 'reader' else 'character_anxiety_level'
    hkey = 'reader' if dim == 'reader' else 'char'
    tag = dim + ('_binary' if args.binary else '')

    out = Path(args.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
    models = ea.model_runs(args.runs)
    print('mode:', 'binary (0 vs 1-5), Cohen\'s kappa' if args.binary else 'ordinal (0-5), Spearman')
    print('models and runs:', {m: [r for r, _ in v] for m, v in models.items()})
    ann_root = Path(args.annotations_root).expanduser()
    cache = {}
    per_rows, avg_rows, hum_rows = [], [], []
    units_model, units_human = {}, {}
    conf_model, conf_human = {}, {}

    gold_files = [f for f in sorted(Path(args.gold_dir).expanduser().glob('*_gold.xlsx')) if not f.name.startswith('~$')]
    gold_files = [f for f in gold_files if f.stem.replace('_gold', '') not in set(args.exclude_stories)]
    if not gold_files:
        sys.exit(f'no *_gold.xlsx files in {Path(args.gold_dir).expanduser().resolve()}')
    print(len(gold_files), 'gold files in', Path(args.gold_dir).expanduser().resolve())
    for gf in gold_files:
        if gf.name.startswith('~$'):
            continue
        story = gf.stem.replace('_gold', '')
        gold = ea.read_gold(gf)
        tfiles = ea.theory_files(ann_root / story) if (ann_root / story).is_dir() else {}
        if not tfiles:
            print(f'! {story}: no annotator files')
        for t in ea.THEORIES:
            if t not in gold:
                continue
            g = gold[t]; T = t.upper()
            ids = g['Sentence_ID'].tolist()
            H = None
            if t in tfiles:
                hum = ea.read_annotators(tfiles[t])
                names = list(hum)
                H = mode.conv(np.array([[df.at[i, hkey] if i in df.index else np.nan for i in ids]
                                        for df in hum.values()], float))
            if args.binary and H is not None:
                gv = np.array([majority(H[:, j]) for j in range(H.shape[1])], float)
            else:
                gv = mode.conv(g[gcol].astype(float).values)
            usable = mode.usable(gv)

            # humans
            if H is not None:
                units_human.setdefault(T, []).extend(H.T.tolist())
                if usable and len(H) >= 2:
                    for a, name in enumerate(names):
                        rest = np.delete(H, a, axis=0)
                        others = np.array([majority(rest[:, j]) for j in range(rest.shape[1])], float)
                        hum_rows.append({'story': story, 'theory': T, 'letter': name,
                                         'score': mode.score(others, H[a])})
                        if args.binary:
                            conf_human[T] = conf_human.get(T, 0) + confusion(others, H[a])

            # models
            for label, runs in models.items():
                R = []
                for run, folder in runs:
                    vals = ea.model_values(folder, gf.stem, t, g, cache)
                    if vals is None:
                        continue
                    mv = mode.conv([(v[hkey] if v and v.get(hkey) is not None else np.nan) for v in vals])
                    R.append(mv)
                    meta = ev.model_meta(folder.name)
                    per_rows.append({'model': label, 'params_b': meta[1], 'family': meta[2], 'run': run,
                                     'story': story, 'theory': T, 'usable': usable,
                                     'score': mode.score(gv, mv) if usable else np.nan})
                if not R:
                    continue
                R = np.array(R, float)
                units_model.setdefault((label, T), []).extend(R.T.tolist())
                comb = mode.combine_runs(R)
                avg_rows.append({'model': label, 'theory': T, 'story': story,
                                 'score': mode.score(gv, comb) if usable else np.nan})
                if args.binary and usable:
                    conf_model[(label, T)] = conf_model.get((label, T), 0) + confusion(gv, comb)
        print(f'{story}: done')

    if not per_rows:
        print('\n! no model file was paired with any gold file. Pairing for the first model folder:')
        label, runs = next(iter(models.items()))
        files = ev.session_files(runs[0][1])
        print('  folder:', runs[0][1], '·', len(files), 'json files')
        for gf in gold_files:
            sp, sc, note = ev.find_session(gf.stem, files)
            print(f'  {gf.stem:40s} -> {sp.name if sp else None}  ({sc:.2f} {note})')
        sys.exit(1)
    per = pd.DataFrame(per_rows); avg = pd.DataFrame(avg_rows); hum = pd.DataFrame(hum_rows)
    per.to_csv(out / f'per_story_models_{tag}.csv', index=False)
    rng = np.random.default_rng(ev.SEED)

    # humans: rank per story and theory, keep top N
    hsum, human_ref = pd.DataFrame(), {}
    if len(hum):
        hum = hum.dropna(subset=['score']).copy()
        human_ref = hum.groupby(['theory', 'story']).score.mean().groupby('theory').mean().to_dict()
        hum['rank'] = hum.groupby(['story', 'theory']).score.rank(ascending=False, method='first').astype(int)
        if args.top_annotators:
            hum = hum[hum['rank'] <= args.top_annotators]
        hum.to_csv(out / f'per_story_humans_{tag}.csv', index=False)
        rows = []
        for T, gh in hum.groupby('theory'):
            for r, gr in gh.groupby('rank'):
                rows.append({'theory': T, 'annotator': str(r), 'stories': int(gr.story.nunique()),
                             'score': gr.score.mean()})
            m, lo, hi = ev.boot_ci(gh.groupby('story').score.mean().tolist(), rng)
            row = {'theory': T, 'annotator': 'mean', 'stories': int(gh.story.nunique()),
                   'score': m, 'ci_low': lo, 'ci_high': hi,
                   'alpha_humans': kripp_alpha(units_human.get(T, []), mode.alpha_metric)}
            if args.binary and T in conf_human:
                row.update(dict(zip(['precision', 'recall', 'f1'], prf(conf_human[T]))))
            rows.append(row)
        hsum = pd.DataFrame(rows)
        hsum.to_csv(out / f'summary_humans_{tag}.csv', index=False)

    # models
    rows = []
    for (label, T), gm in per.groupby(['model', 'theory'], sort=False):
        run_means = gm[gm.usable].groupby('run').score.mean()
        a = avg[(avg.model == label) & (avg.theory == T)]
        m, lo, hi = ev.boot_ci(a.score.tolist(), rng)
        row = {'model': label, 'params_b': gm.params_b.iloc[0], 'family': gm.family.iloc[0], 'theory': T,
               'runs': gm.run.nunique(), 'stories': int(a.score.notna().sum()),
               'run_mean': run_means.mean(), 'run_sd': run_means.std(ddof=1),
               'averaged': m, 'ci_low': lo, 'ci_high': hi,
               'alpha_self': kripp_alpha(units_model[(label, T)], mode.alpha_metric),
               'human_mean_all': human_ref.get(T, np.nan)}
        if args.binary and (label, T) in conf_model:
            row.update(dict(zip(['precision', 'recall', 'f1'], prf(conf_model[(label, T)]))))
        rows.append(row)
    msum = pd.DataFrame(rows).sort_values(['theory', 'params_b'])
    msum.to_csv(out / f'summary_models_{tag}.csv', index=False)

    # figures with a shared y-axis
    run_means = per[per.usable].groupby(['model', 'theory', 'run']).score.mean().reset_index()
    vals = pd.concat([msum.ci_low, msum.ci_high, msum.averaged, run_means.score, msum.human_mean_all] +
                     ([hsum.score, hsum.ci_low, hsum.ci_high] if len(hsum) else [])).dropna()
    ylim = (min(-0.1, vals.min() - 0.05), max(0.6, vals.max() + 0.05)) if len(vals) else (-0.1, 1.0)
    ylab = f"{mode.label}" + (' (suspense yes/no)' if args.binary else '')
    plot_panels(out / f'models_{tag}', ylim, ylab + '\nwith gold', msum, run_means, None, ref=True)
    if len(hsum):
        plot_panels(out / f'humans_{tag}', ylim, ylab + ' with the majority\nvote of the other annotators',
                    None, None, hsum)
        plot_panels(out / f'combined_{tag}', ylim, ylab + '\n(models: with gold; humans: with the others)',
                    msum, run_means, hsum)

    # console
    pd.set_option('display.width', 220)
    cols = ['model', 'theory', 'run_mean', 'run_sd', 'averaged', 'ci_low', 'ci_high', 'alpha_self'] + \
           (['precision', 'recall', 'f1'] if args.binary else [])
    print(f'\nModels ({mode.name}):')
    print(msum[[c for c in cols if c in msum]].round(3).to_string(index=False))
    if len(hsum):
        print(f'\nHumans ({mode.name} with the majority vote of the other annotators; 1-N = ranks per story, '
              f'not persons):')
        print(hsum.pivot(index='annotator', columns='theory', values='score').round(3).to_string())
        hm = hsum[hsum.annotator == 'mean']
        hcols = ['theory', 'score', 'ci_low', 'ci_high', 'alpha_humans'] + \
                (['precision', 'recall', 'f1'] if args.binary else [])
        print(hm[[c for c in hcols if c in hm]].round(3).to_string(index=False))
        print('human mean over all annotations (dashed line):', {k: round(v, 3) for k, v in human_ref.items()})
    print(f'\nwritten to {out}: summary_models_{tag}.csv, summary_humans_{tag}.csv, '
          f'models_{tag} / humans_{tag} / combined_{tag} (.pdf/.png)')


# ── figures ─────────────────────────────────────────────────────────────────────
def plot_panels(out_base, ylim, ylabel, msum=None, run_means=None, hsum=None, ref=False):
    """One panel per theory. Humans (gray) on the left, models (family colors) on the right."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['CMU Serif', 'Computer Modern Roman',
                         'Times New Roman', 'DejaVu Serif'], 'axes.edgecolor': ev.TEXT, 'axes.labelcolor': ev.TEXT,
                         'xtick.color': ev.TEXT, 'ytick.color': ev.TEXT, 'text.color': ev.TEXT})
    frames = [d for d in (msum, hsum) if d is not None and len(d)]
    theories = [t.upper() for t in ea.THEORIES if any(t.upper() in set(d.theory) for d in frames)]
    hnames = sorted((a for a in hsum.annotator.unique() if a != 'mean'), key=int) if hsum is not None else []
    models = msum.sort_values('params_b').drop_duplicates('model')[['model', 'family']].values.tolist() \
        if msum is not None else []

    # x positions
    xs, labels, x = [], [], 0.0
    for a in hnames:
        xs.append(x); labels.append(f'Annotator {a}'); x += 1
    if hsum is not None:
        x += 0.3; xs.append(x); labels.append('Humans: mean'); x += 1.5 if models else 1
    mx0 = x
    for m, _ in models:
        xs.append(x); labels.append(m); x += 1
    width = 3.2 + 0.55 * len(xs)

    fig, axes = plt.subplots(2, 2, figsize=(max(9, 2 * width), 7.4), sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax, T in zip(axes, theories):
        if hsum is not None:
            h = hsum[hsum.theory == T]
            for k, a in enumerate(hnames):
                r = h[h.annotator == a].score
                if len(r) and r.iloc[0] == r.iloc[0]:
                    ax.plot(xs[k], r.iloc[0], 'o', ms=7, mfc='white', mec=HUMAN_COLOR, mew=1.4, zorder=2)
            mrow = h[h.annotator == 'mean']
            xm = xs[len(hnames)]
            if len(mrow) and mrow.score.iloc[0] == mrow.score.iloc[0]:
                if mrow.ci_low.iloc[0] == mrow.ci_low.iloc[0]:
                    ax.plot([xm, xm], [mrow.ci_low.iloc[0], mrow.ci_high.iloc[0]], color=HUMAN_COLOR, lw=1.6, alpha=0.6)
                ax.plot(xm, mrow.score.iloc[0], 'o', ms=9, color=HUMAN_COLOR, zorder=3)
            if models:
                ax.axvline(mx0 - 0.75, color=ev.GRID, lw=1)
        for k, (m, fam) in enumerate(models):
            color = ev.FAMILY_COLOR.get(fam, '#888888')
            xk = mx0 + k
            r = run_means[(run_means.model == m) & (run_means.theory == T)].score.values
            if len(r):
                ax.plot(xk - 0.18 + np.linspace(-0.08, 0.08, len(r)) if len(r) > 1 else [xk - 0.18], r, 'o',
                        ms=5, mfc='white', mec=color, mew=1.2, zorder=2)
            s = msum[(msum.model == m) & (msum.theory == T)]
            if len(s) and s.averaged.iloc[0] == s.averaged.iloc[0]:
                if s.ci_low.iloc[0] == s.ci_low.iloc[0]:
                    ax.plot([xk + 0.12] * 2, [s.ci_low.iloc[0], s.ci_high.iloc[0]], color=color, lw=1.6, alpha=0.6)
                ax.plot(xk + 0.12, s.averaged.iloc[0], 'o', ms=8, color=color, zorder=3)
        if ref and msum is not None:
            v = msum[msum.theory == T].human_mean_all
            if len(v) and v.iloc[0] == v.iloc[0]:
                ax.axhline(v.iloc[0], color=HUMAN_COLOR, ls='--', lw=1.2)
        ax.axhline(0, color=ev.TEXT, lw=0.6)
        ax.set_title(ev.THEORY_LABELS.get(T.lower(), T), loc='left', fontsize=11)
        ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8.5)
        ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6); ax.set_ylim(*ylim)
        ax.yaxis.grid(True, color=ev.GRID, lw=0.8); ax.set_axisbelow(True)
        for s_ in ('top', 'right'):
            ax.spines[s_].set_visible(False)
    for ax in axes[len(theories):]:
        ax.set_visible(False)
    for ax in axes[::2]:
        ax.set_ylabel(ylabel, fontsize=10)

    handles = []
    if hsum is not None:
        handles += [Line2D([], [], marker='o', ls='none', mfc='white', mec=HUMAN_COLOR, label='annotator (agreement rank)'),
                    Line2D([], [], marker='o', ls='none', color=HUMAN_COLOR, ms=8, label='human mean (95% CI)')]
    if models:
        handles += [Line2D([], [], marker='o', ls='none', mfc='white', mec='#888888', ms=5, label='model, single run'),
                    Line2D([], [], marker='o', ls='none', color='#888888', ms=8, label='model, runs combined (95% CI)')]
    if ref:
        handles += [Line2D([], [], ls='--', color=HUMAN_COLOR, label='human mean, all annotations')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.03), fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out_base}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
