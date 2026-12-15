# Suspense in Shorts

**Theory-pluralist annotation and evaluation of suspense in short fiction.**

This repository documents the annotation data, corpus preparation, and evaluation
pipeline for the URAP project *Measuring Suspense in Fiction* at UC Berkeley
(spring, summer, and fall semesters of 2026). It is the companion data-and-analysis repository to
[**SuspenseLens**](https://github.com/SvenjaGuhr/SuspenseLens), the browser-based
annotation tool.

---

## Overview

Suspense is one of the most contested concepts in literary theory: competing accounts
disagree not only on how to measure it but on what has to be true for it to occur at
all. Rather than choosing one account, this project operationalizes several
*incompatible* theories of suspense in parallel and annotates the same short stories
under each, so that agreement and disagreement can be measured **within** and
**across** theoretical frames.

Because suspense has no ground truth to validate against, agreement among annotators
working from a shared operationalization is the only available standard, and
disagreement across operationalizations is treated as an object of study rather than
as noise to be removed. This repository holds the manual annotations produced under
that design and the code that evaluates them.

Two research questions organize the work:

1. **Reliability.** When annotators follow the guidelines for a single theory, how
   consistently do they rate sentences, and does that consistency break down when
   annotations from different theories are compared?
2. **Theory vs. intrinsic concept.** Can a large language model system be prompted
   to follow a specified theory of suspense, or does it fall back on its own
   pretrained, everyday notion? This comparison runs the annotation procedure of [SuspenseLens](https://github.com/SvenjaGuhr/SuspenseLens) as a script on a GPU server, with the same prompts and settings as the browser tool, for five open-weight models; the model annotations, scripts, and results are part of this repository (see [Model annotation and evaluation](#model-annotation-and-evaluation-jcls-paper)).

---

## Annotation scheme

Each text is annotated sentence by sentence under **four conditions**:

1. **T1 — Uncertainty-based suspense** (suspense depends on uncertainty about an
   anticipated, high-stakes outcome)
2. **T2 — Desire-frustration** (suspense without uncertainty: a strong desire to affect
   an imminent outcome combined with an inability to act)
3. **T3 — Partial uncertainty / anomalous suspense** (suspense that survives partial or
   retained knowledge of the outcome)
4. **T4 — Casual reader** (an atheoretical baseline: surface-level judgments of tension
   with no theoretical guidance)

Every sentence carries **two independent 0–5 ratings**:

- `reader_suspense_level` — suspense experienced by the reader
- `character_anxiety_level` — anxiety experienced by a character in the story world

`0` is the default, and long stretches of a text are expected to remain at `0`.
Annotations also record the suspense-experiencing entity (character or narrator) and
the suspense-evoking element, following a shared *constitutional* prompt held constant
across all four conditions.

In the pilot evaluation set (`20260720_IAA_Evaluation/`), annotations are organized by
**annotator group** (`a`, `b`, `o`). One worksheet
corresponds to one *(theory, group)* pair and is named `T<theory><group>_<Text>`
(for example, `T1a_Doyle_How_It_Happened` is group A working under theory 1). We refer
to each such series as an annotation **unit**.

---

## Repository structure

```
Suspense_in_Shorts/
├── 16_suspense-annotated_short_stories/     # final manual annotations: 16 stories,
│   └── <Story>/<Story>_T1.xlsx … _T4.xlsx   #   one file per theory, one sheet per annotator
├── gold_standards_16_stories/               # majority-vote gold standard per story (T1_gold … T4_gold)
├── sentence_units_csv/                      # gold sentence units, the input of the model runs
├── model_annotations/                       # SuspenseLens session files of the model runs
│   ├── fewshot_run1/ … fewshot_run3/        #   five models × three runs, few-shot prompting
│   └── zeroshot_run1/                       #   three models, zero-shot prompting
├── python_scripts/                          # gold standard, model runs, and evaluation scripts
│
├── 20260720_IAA_Evaluation/                 # pilot annotations, one folder per text
│   ├── Anderson_Hippogriff/                 #   each folder holds Group_A/B/O .xlsx files
│   ├── Doyle_How_It_Happened/
│   ├── Gaskell_Old_Nurses_Story/
│   ├── Hemingway_The_Killers/
│   ├── London_The_Heathen/
│   ├── Marks_Wedding_Day/
│   ├── Munro_Defensive_Diamond/
│   ├── Nesbit_The_Semi-detached/
│   ├── Wharton_Miss_Mary/
│   └── Wilde_Model_Millionaire/
│
├── 202607_annotator_evaluation_combined.ipynb   # main evaluation notebook (interactive)
├── 20260430_IAA_Suspense.ipynb                  # earlier IAA notebook (superseded)
│
├── Gutenberg_text_filter_corpus_preparation.ipynb   # corpus scraping and filtering
├── sentence_splitting_for_suspense_annotion.py      # one-sentence-per-line splitting
│
├── evaluation_outputs/                      # generated results
│   ├── run_20260728_094740/                 #   pilot evaluation: figures/, results.xlsx, run_log.txt
│   └── 2026-12_model_evaluation/            #   model evaluation and theory comparison (JCLS paper)
│
├── Flowchart_Suspense_Annotation.png        # workflow diagram
├── LICENSE
└── README.md
```

Each text folder under `20260720_IAA_Evaluation/` contains the three
`Group_*.xlsx` files for that story; coverage is not uniform, since not every group
annotated every condition on every text. The ten stories here are the current
evaluation set: the five pilot texts used to develop the annotation guidelines
(*How It Happened*, *Wedding Day*, *The Old Nurse's Story*, *The Killers*, and
*The Heathen*) together with five further stories, drawn from a larger short-fiction
corpus under active development.

The folder `16_suspense-annotated_short_stories/` holds the final annotations used for
the model evaluation. Each of the sixteen stories was annotated under all four theories
by at least four annotators per theory (up to eight). Each file holds one theory, and
each sheet one annotator, named `T<theory><letter>_<Story>`. The letters distinguish the
annotations within a story and theory; they do not identify persons across stories.

---

## The evaluation pipeline

The main notebook, `202607_annotator_evaluation_combined.ipynb`, walks from *who
annotated what* to *how reliable the annotations are* to *whether sharing a theory
makes annotators agree more*, and exports the results. It answers the two questions
above with tools chosen for the data, which is ordinal (0–5) and heavily
zero-inflated.

**1. Reliability (within a theory).**
Inter-annotator agreement is reported per text, per condition, and overall using:

- **Krippendorff's α (ordinal)** — the headline coefficient; handles two or more
  raters, missing data, and the ordinal scale;
- **Weighted Cohen's κ (quadratic)** — a pairwise, ordinal companion;
- **Percent agreement (raw)** — not chance-corrected, but defined even when a unit used
  a single value throughout, which the chance-corrected coefficients are not.

Units that did not complete a text, or whose ratings carry no variance, are excluded
and reported, since a chance-corrected coefficient is undefined for a constant series.
This matters most on `character_anxiety_level`, where several units rate every sentence
`0`.

**2. Coherence (within vs. across theory).**
To test whether the operationalizations produce distinguishable behavior, every pair of
annotation units within a text is labelled **intra**-theory (same condition) or
**inter**-theory (different condition), and the **Spearman rank correlation** between
the two units is computed over the sentences they share. The test statistic is
`mean(intra) − mean(inter)`, and its significance is assessed with a **permutation
test** (labels shuffled, N = 10,000, one-tailed). Spearman is used because it asks only
whether annotators *order* sentences similarly and is invariant to how each annotator
uses the 0–5 range.

**Outputs.** Results are written to a timestamped folder under `evaluation_outputs/`:
heatmaps (unit × unit, theory × theory, group × group) as PNGs, a single
`results.xlsx` workbook (completeness, per-text agreement matrices, an IAA summary, and
the coherence tables), and a `run_log.txt` of the console output.

### Preliminary findings

Across the ten-story evaluation set, annotator pairs who shared a theory ranked
sentences more similarly than pairs using different theories, the pattern the
theory-pluralist design predicts. On the character-anxiety scale this within- versus
across-theory separation is statistically reliable (permutation test, N = 10,000), and
the direction holds in a clear majority of the individual texts; the reader-suspense
scale shows the same direction. At the same time, absolute agreement stays low on both
scales, which is consistent with suspense being a highly subjective, contested construct
that explicit guidelines constrain without resolving. These are results from an evolving
evaluation set rather than final figures; the current numbers, per-text and per-theory
breakdowns, and figures are in `evaluation_outputs/`.

---

## Model annotation and evaluation (JCLS paper)

This part of the repository documents the comparison of human and model annotations
reported in the JCLS paper. All scripts are in `python_scripts/` and are run from the
repository root.

### Data and exclusions

- **Gold standards.** `build_gold_standard_16_folders.py` builds one workbook per story
  from `16_suspense-annotated_short_stories/`, with a plurality vote per sentence and a
  median tie-break (lower value if still tied). Empty cells count as missing votes, and
  an annotator who rated every sentence 0 on a dimension is left out of that dimension's
  vote.
- **Evaluated stories.** Arthur Conan Doyle's *How It Happened* served as the calibration
  text of the annotation project: every annotator annotated it first, before the
  remaining fifteen texts. It is therefore excluded from the evaluation, which covers
  fifteen stories with 3,098 sentences (`--exclude-stories Doyle_How_it_happened`).
- **Few-shot source.** The few-shot examples in the SuspenseLens prompts are taken from
  Oscar Wilde's *The Model Millionaire*, one of the evaluated stories. Without this story,
  the agreement and correlation measures of the theory comparison change by at most 0.03,
  and the position profiles keep their shape
  (`evaluation_outputs/2026-12_model_evaluation/theory_comparison_14_no_model_millionaire/`).
- **T3 reading procedure.** Under T3, human annotators and models alike read the last
  10% of a story's sentences first and then annotated the story from the beginning.

### Model runs

Five open-weight large language model systems annotated every story under all four
theories with the SuspenseLens v3.8 prompts, at a temperature of 0.1, in batches of
three sentences, served by llama.cpp (`llama-server`): Qwen3 4B (Q4_K_M), Mistral Small
3.2 24B, Qwen3.8 27B, Gemma 4 31B, and OLMo 3.1 32B (all Q8_0).

1. `gold_to_sentence_csv.py` writes the gold sentence units of each story to
   `sentence_units_csv/`, so that the models annotate exactly the human sentence units.
2. `suspenselens_batch.py` runs SuspenseLens headlessly over these files.
   `patch_csv_input.py` adds the CSV input, and `patch_zeroshot.py` adds the
   `--zero-shot` option, which replaces the annotated examples by a description of the
   output fields.
3. Each model ran three times with few-shot prompting (`model_annotations/fewshot_run1–3/`).
   Gemma 4 31B, Mistral Small 3.2 24B, and Qwen3.8 27B ran once more with zero-shot
   prompting (`model_annotations/zeroshot_run1/`).

Each file in `model_annotations/` is a SuspenseLens session file that records the model,
model file, quantization, prompting condition, and settings of every theory run.

### Evaluation scripts

| Script | What it computes |
|---|---|
| `evaluate_runs.py` | Spearman's ρ (ordinal) or Cohen's κ (`--binary`) per story against the gold standard, three-run means, Krippendorff's α between runs and between annotators, leave-one-out human reference (top four annotations per story and theory) |
| `paired_comparison.py` | paired Wilcoxon tests between models and between each model and the human annotators, Holm-corrected |
| `theory_comparison.py` | human agreement within vs. across theories, gold standards across theories (raw and reliability-corrected), theory fidelity of the models, divergence from T4, position profiles |
| `compare_prompting.py` | few-shot vs. zero-shot, paired per story, and the position-profile figure for T2 and T3 |
| `evaluate_all_models.py`, `build_error_analysis.py`, `build_review_sheets.py` | single-run evaluation, sentence alignment, and error-analysis workbooks |

Reproducing the main results:

```bash
pip install pandas numpy scipy matplotlib openpyxl
R="model_annotations/fewshot_run1 model_annotations/fewshot_run2 model_annotations/fewshot_run3"
O=evaluation_outputs/2026-12_model_evaluation
python python_scripts/evaluate_runs.py --runs $R --gold-dir gold_standards_16_stories --annotations-root 16_suspense-annotated_short_stories --exclude-stories Doyle_How_it_happened --out-dir $O/evaluation_runs_15
python python_scripts/evaluate_runs.py --runs $R --gold-dir gold_standards_16_stories --annotations-root 16_suspense-annotated_short_stories --exclude-stories Doyle_How_it_happened --out-dir $O/evaluation_runs_15 --binary
python python_scripts/paired_comparison.py --eval-dir $O/evaluation_runs_15
python python_scripts/theory_comparison.py --runs $R --gold-dir gold_standards_16_stories --annotations-root 16_suspense-annotated_short_stories --exclude-stories Doyle_How_it_happened --out-dir $O/theory_comparison_15
python python_scripts/compare_prompting.py --fewshot-runs model_annotations/fewshot_run1 --zeroshot-runs model_annotations/zeroshot_run1 --gold-dir gold_standards_16_stories --annotations-root 16_suspense-annotated_short_stories --exclude-stories Doyle_How_it_happened --out-dir $O/prompting_15
```

### Main results (fifteen stories)

- **Agreement with the gold standards.** Under T1 and T4, the strongest models reach the
  human reference range (Qwen3.8 27B: ρ = 0.41 and 0.50; human annotators: 0.39 and
  0.40). Under T2, all models remain clearly below the human annotators (0.06 to 0.15
  compared to 0.32).
- **Reproducibility.** The three runs of each model agree with Krippendorff's α between
  0.85 and 0.99, whereas the human annotators reach α between 0.14 and 0.28.
- **Theories in the human annotation.** T2 forms a group of its own. Annotators of T1 and
  T4 agree with each other as much as two annotators of T1, and T3 annotators agree more
  with T4 annotators than with each other.
- **Theory fidelity of the models.** In every theory, the models stay closer to the casual
  reading (T4) than the human annotators do, most clearly under T2. Under T3, the human
  annotations fall below T4 in the second half of the stories, whereas the models rise
  above T4 in the final third.
- **Few-shot vs. zero-shot.** Removing the annotated examples leaves the agreement with
  the gold standards nearly unchanged and weakens the theory-specific signal of the
  models, most clearly under T2.

---

## Running the evaluation

Requirements (Python 3.10+):

```bash
pip install pandas numpy scipy matplotlib seaborn openpyxl ipywidgets
```

Then open `202607_annotator_evaluation_combined.ipynb` in Jupyter, JupyterLab, or
PyCharm and:

1. Set `ROOT` in the configuration cell to the `20260720_IAA_Evaluation` folder.
2. Run all cells. The notebook auto-discovers the text folders.
3. Use the interactive explorer to switch text, target column, metric, and the groups
   and theories being compared; heatmaps and summaries update on demand.
4. Run the export cell to write figures and `results.xlsx` to `evaluation_outputs/`.

To evaluate the character-anxiety scale instead of reader suspense, set
`DEFAULT_TARGET = "character_anxiety_level"` and re-run.

---

## Corpus preparation

`Gutenberg_text_filter_corpus_preparation.ipynb` documents how the short-fiction corpus
was scraped from Project Gutenberg and filtered, following the cleaning procedures
established for the *d-Prose (1870–1920)* collection. `sentence_splitting_for_suspense_annotion.py`
splits each story into one sentence per line, the format the annotation workbooks
expect.

---

## Companion tool: SuspenseLens

[**SuspenseLens**](https://github.com/SvenjaGuhr/SuspenseLens) is a browser-based tool
that loads a short story sentence by sentence, runs it through a locally hosted
language model (default: Qwen3-4B), and returns sentence-level suspense annotations
under the same four theoretical perspectives used here. Results are shown as a
color-coded heatmap with theory-specific underlines and can be evaluated against the
human gold-standard annotations in this repository.

<img width="1229" alt="SuspenseLens annotating 'Oh Rats!'" src="https://github.com/user-attachments/assets/cf8677e9-6588-4386-8103-0c8d5c4fd483" />

---

## How to cite

> Guhr, Svenja. 2026. *Suspense in Shorts.* GitHub repository.
> https://github.com/SvenjaGuhr/Suspense_in_Shorts

> Guhr, Svenja. 2026. *SuspenseLens.* GitHub repository.
> https://github.com/SvenjaGuhr/SuspenseLens

---

## References

- Carroll, Noël. 1997. "The Paradox of Suspense." In *Suspense: Conceptualizations,
  Theoretical Analyses, and Empirical Explorations.* LEA's Communication Series.
- De Ford, Miriam Allen. 1961. "Oh Rats!" *Galaxy Magazine*, December 1961.
  https://www.gutenberg.org/ebooks/51751
- Gerrig, Richard. 1989. "Suspense in the Absence of Uncertainty." *Journal of Memory
  and Language* 28 (6): 633–48. https://doi.org/10.1016/0749-596X(89)90001-6
- Halterman, Andrew, and Katherine A. Keith. 2026. "Codebook LLMs: Evaluating LLMs as
  Measurement Tools for Political Science Concepts." *Political Analysis* 34 (2):
  188–204. https://doi.org/10.1017/pan.2025.10017
- Iwata, Yumiko. 2009. "Creating Suspense and Surprise in Short Literary Fiction: A
  Stylistic and Narratological Approach." Doctoral thesis, University of Birmingham.
  https://etheses.bham.ac.uk/id/eprint/284/
- Smuts, Aaron. 2008. "The Desire-Frustration Theory of Suspense." *Journal of
  Aesthetics and Art Criticism* 66 (3): 281–90.
  https://doi.org/10.1111/j.1540-6245.2008.00309.x
- Tseng, Yu-Min, et al. 2024. "Two Tales of Persona in LLMs: A Survey of Role-Playing
  and Personalization." *Findings of the ACL: EMNLP 2024*, 16612–31.
  https://doi.org/10.18653/v1/2024.findings-emnlp.969

---

## License

Released under the terms of the [LICENSE](LICENSE) file in this repository.

*Part of the URAP project "Measuring Suspense in Fiction," UC Berkeley, spring, summer, and fall semesters of 2026.*
