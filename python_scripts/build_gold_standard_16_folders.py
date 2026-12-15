"""
Build a SuspenseLens (v3.6) gold-standard workbook from multi-annotator Excel files.

Input
-----
One .xlsx per theory, with the theory at the end of the file name
("Anderson_Hippogriff_T1.xlsx", ..., "_T4.xlsx"; the older prefix style "T1_..." also works).
Each sheet in a file is one annotator; all sheets share the column layout
    Sentence_ID | Sentence | reader_suspense_level | character_anxiety_level |
    character | suspense/anxiety-evoking_element | arising_questions | question_answered_in_Sentence_ID

Output
------
One .xlsx with one sheet per theory (T1_gold ... T4_gold), in the column layout that
SuspenseLens parses, plus an "agreement" sheet with per-annotator statistics.
SuspenseLens picks the sheet whose name starts with the selected theory ("t1", "t2", ...).

Majority vote (per sentence, per dimension)
-------------------------------------------
* Plurality vote over the annotators' 0-5 levels.
* Ties are broken by the value closest to the median of all votes; if still tied,
  the lower value wins (conservative).
* Empty cells count as missing votes, not as 0.
* An annotator whose column is 0 throughout (e.g. character anxiety not annotated)
  is excluded from that dimension's vote, so the silent default does not outvote others.

Usage
-----
    pip install pandas openpyxl
    # all story folders below one root folder, one gold file per story:
    python build_gold_standard_16_folders.py --root-dir 16_suspense-annotated_short_stories --output-dir gold_standards_16_stories
    # a single story folder:
    python build_gold_standard_16_folders.py --input-dir 16_suspense-annotated_short_stories/Doyle_How_it_happened \
        --output Doyle_How_it_happened_gold.xlsx
"""

import argparse
import itertools
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# ── settings ──────────────────────────────────────────────────────────────
# Theory in the file name: "Anderson_Hippogriff_T1.xlsx" (suffix) or "T1_..." (older prefix style)
THEORY_RE = re.compile(r"(?:^|[^A-Za-z0-9])T([1-4])(?=_|\.xlsx$)", re.IGNORECASE)
EXCLUDE_ALL_ZERO_ANNOTATORS = True   # drop an annotator from a dimension they never used
DROP_NON_TEXT_ROWS = True            # drop rows such as "*   *   *" (section breaks)
DUPLICATE_WARN_THRESHOLD = 0.95      # warn when two sheets agree on >= 95 % of reader levels

# Column positions in the annotator sheets (headers vary slightly, positions do not)
COL_ID, COL_TEXT, COL_READER, COL_CHAR_LVL, COL_CHARACTER, COL_ELEMENT = range(6)


# ── reading ───────────────────────────────────────────────────────────────
def annotator_label(sheet_name: str) -> str:
    """'T3a_Doyle_How_It_Happened' -> 'a'."""
    m = re.match(r"T\d([A-Za-z0-9]+)_", sheet_name)
    return m.group(1) if m else sheet_name


def read_theory_file(path: Path) -> dict[str, pd.DataFrame]:
    """Return {annotator: tidy DataFrame indexed by Sentence_ID}."""
    sheets = pd.read_excel(path, sheet_name=None)
    out = {}
    for name, df in sheets.items():
        cols = df.columns
        tidy = pd.DataFrame({
            "id":        pd.to_numeric(df[cols[COL_ID]], errors="coerce"),
            "text":      df[cols[COL_TEXT]].astype(str).str.strip(),
            "reader":    pd.to_numeric(df[cols[COL_READER]], errors="coerce"),
            "char_lvl":  pd.to_numeric(df[cols[COL_CHAR_LVL]], errors="coerce"),
            "character": df[cols[COL_CHARACTER]].fillna("").astype(str)
                           .str.replace("\xa0", " ").str.strip(),
            "element":   df[cols[COL_ELEMENT]].fillna("").astype(str)
                           .str.replace("\xa0", " ").str.strip(),
        }).dropna(subset=["id"])
        tidy["id"] = tidy["id"].astype(int)
        tidy = tidy.drop_duplicates(subset="id", keep="first")   # a repeated Sentence_ID would break .at lookups
        label = annotator_label(name)
        while label in out:                                      # two sheets with the same letter
            label += "'"
        out[label] = tidy.set_index("id")
    return out


# ── voting ────────────────────────────────────────────────────────────────
def majority_level(values: list[float]) -> tuple[float, int, int]:
    """Plurality vote with median tie-break. Returns (level, n_votes, n_agreeing)."""
    votes = [int(v) for v in values if not pd.isna(v)]
    if not votes:
        return np.nan, 0, 0
    counts = Counter(votes)
    top = max(counts.values())
    tied = [v for v, c in counts.items() if c == top]
    if len(tied) > 1:
        med = float(np.median(votes))
        tied.sort(key=lambda v: (abs(v - med), v))
    return tied[0], len(votes), top


def majority_label(values: list[str]) -> str:
    """Most frequent non-empty label (case-insensitive), returned in its first spelling."""
    vals = [v for v in values if v]
    if not vals:
        return ""
    counts = Counter(v.lower() for v in vals)
    winner = counts.most_common(1)[0][0]
    return next(v for v in vals if v.lower() == winner)


def build_theory_gold(annotators: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    labels = list(annotators)
    ref = max(annotators.values(), key=len)   # the most complete sheet defines the sentences

    # Which annotators count for which dimension
    def active(dim):
        if not EXCLUDE_ALL_ZERO_ANNOTATORS:
            return labels
        return [a for a in labels if annotators[a][dim].fillna(0).ne(0).any()]
    reader_voters, char_voters = active("reader"), active("char_lvl")

    rows = []
    for sid in ref.index:
        text = ref.at[sid, "text"]
        if DROP_NON_TEXT_ROWS and not re.search(r"\w", text):
            continue
        r_who = [a for a in reader_voters if sid in annotators[a].index]
        c_who = [a for a in char_voters if sid in annotators[a].index]
        r_vals = [annotators[a].at[sid, "reader"] for a in r_who]
        c_vals = [annotators[a].at[sid, "char_lvl"] for a in c_who]
        r_lvl, r_n, r_top = majority_level(r_vals)
        c_lvl, c_n, c_top = majority_level(c_vals) if char_voters else (0, 0, 0)

        has = [a for a in labels if sid in annotators[a].index]   # annotators whose sheet has this sentence
        character = majority_label([annotators[a].at[sid, "character"] for a in has]) if c_lvl else ""
        elements = " | ".join(f"{a}: {annotators[a].at[sid, 'element']}"
                              for a in has if annotators[a].at[sid, "element"])

        rows.append({
            # Order matters: SuspenseLens takes the FIRST column whose header contains a
            # keyword, so "character" must precede "character_anxiety_level", and no
            # later column may contain "sentence", "id", "character" or "element".
            "Sentence_ID": sid,
            "Sentence": text,
            "reader_suspense_level": int(r_lvl) if not pd.isna(r_lvl) else 0,
            "character": character,
            "character_anxiety_level": int(c_lvl) if not pd.isna(c_lvl) else 0,
            "suspense_evoking_element": elements,
            "R_votes": " ".join(f"{a}={'' if pd.isna(v) else int(v)}" for a, v in zip(r_who, r_vals)),
            "R_share_agreeing": round(r_top / r_n, 2) if r_n else np.nan,
            "C_votes": " ".join(f"{a}={'' if pd.isna(v) else int(v)}" for a, v in zip(c_who, c_vals)),
            "C_share_agreeing": round(c_top / c_n, 2) if c_n else np.nan,
        })

    info = {
        "annotators": labels,
        "reader_voters": reader_voters,
        "char_voters": char_voters,
        "excluded_char": [a for a in labels if a not in char_voters],
        "excluded_reader": [a for a in labels if a not in reader_voters],
    }
    return pd.DataFrame(rows), info


# ── diagnostics ───────────────────────────────────────────────────────────
def agreement_rows(theory, annotators, gold):
    """Per-annotator agreement with the majority vote (exact match and mean abs. difference)."""
    g = gold.set_index("Sentence_ID")
    out = []
    for a, df in annotators.items():
        common = g.index.intersection(df.index)
        for dim, gcol in (("reader", "reader_suspense_level"), ("char_lvl", "character_anxiety_level")):
            pair = pd.DataFrame({"a": df.loc[common, dim], "g": g.loc[common, gcol]}).dropna()
            out.append({
                "theory": theory, "annotator": a,
                "dimension": "reader_suspense" if dim == "reader" else "character_anxiety",
                "n": len(pair),
                "exact_match_with_vote": round((pair.a == pair.g).mean(), 3) if len(pair) else np.nan,
                "mean_abs_diff_to_vote": round((pair.a - pair.g).abs().mean(), 3) if len(pair) else np.nan,
                "all_zero": bool(df[dim].fillna(0).eq(0).all()),
            })
    return out


def warn_duplicates(all_sheets, min_nonzero=10):
    """Flag same-theory annotator pairs that agree on (nearly) every sentence either of them marked as
    suspenseful (possible copied sheet). Sentences both rated 0 are left out, so that two annotators who
    independently mark almost nothing are not flagged."""
    for (k1, d1), (k2, d2) in itertools.combinations(all_sheets.items(), 2):
        if k1[:2] != k2[:2]:
            continue
        common = d1.index.intersection(d2.index)
        a, b = d1.loc[common, "reader"].fillna(0), d2.loc[common, "reader"].fillna(0)
        mask = (a != 0) | (b != 0)
        if mask.sum() < min_nonzero:
            continue
        same = (a[mask] == b[mask]).mean()
        if same >= DUPLICATE_WARN_THRESHOLD:
            print(f"  ! {k1} and {k2} agree on {same:.0%} of {mask.sum()} suspenseful sentences: check for a copied sheet")


# ── main ──────────────────────────────────────────────────────────────────
def theory_files(folder: Path) -> dict[int, Path]:
    """{theory number: file} for the T1 ... T4 files in one folder (gold files and Excel lock files skipped)."""
    files = {}
    for p in sorted(folder.glob("*.xlsx")):
        if p.name.startswith("~$") or "gold" in p.name.lower():
            continue
        m = THEORY_RE.search(p.name)
        if m:
            t = int(m.group(1))
            if t in files:
                raise SystemExit(f"two files for T{t} in {folder}: {files[t].name}, {p.name}")
            files[t] = p
    return files


def build_one(folder: Path, output: Path) -> None:
    files = theory_files(folder)
    if not files:
        raise SystemExit(f"No ..._T1.xlsx ... _T4.xlsx files found in {folder}")

    golds, stats, all_sheets = {}, [], {}
    for t in sorted(files):
        annotators = read_theory_file(files[t])
        gold, info = build_theory_gold(annotators)
        golds[t] = gold
        stats += agreement_rows(f"T{t}", annotators, gold)
        all_sheets.update({f"T{t}{a}": df for a, df in annotators.items()})
        print(f"T{t}: {files[t].name}")
        print(f"  annotators: {', '.join(info['annotators'])}  ·  {len(gold)} sentences")
        if info["excluded_char"]:
            print(f"  character anxiety all 0, excluded from that vote: {', '.join(info['excluded_char'])}")
        print(f"  mean share agreeing with vote: reader {gold.R_share_agreeing.mean():.2f}, "
              f"character {gold.C_share_agreeing.mean():.2f}")
    missing = [f"T{t}" for t in range(1, 5) if t not in files]
    if missing:
        print(f"  note: no file for {', '.join(missing)}")
    warn_duplicates(all_sheets)

    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine="openpyxl") as xw:
        for t, gold in golds.items():
            gold.to_excel(xw, sheet_name=f"T{t}_gold", index=False)   # name must start with "T1" etc.
        pd.DataFrame(stats).to_excel(xw, sheet_name="agreement", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "C2"
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:50])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
    print(f"Wrote {output}  (sheets: {', '.join(f'T{t}_gold' for t in golds)}, agreement)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-dir", help="folder whose subfolders each hold one story's ..._T1 ... _T4 .xlsx files")
    ap.add_argument("--output-dir", help="where the gold files go with --root-dir (default: the root folder)")
    ap.add_argument("--input-dir", default=".", help="a single story folder (used without --root-dir)")
    ap.add_argument("--output", help="output file for --input-dir (default: <folder name>_gold.xlsx)")
    args = ap.parse_args()

    if args.root_dir:
        root = Path(args.root_dir).expanduser()
        out_dir = Path(args.output_dir).expanduser() if args.output_dir else root
        folders = sorted(d for d in root.iterdir() if d.is_dir() and theory_files(d))
        if not folders:
            raise SystemExit(f"No story folders with ..._T1 ... _T4 .xlsx files found in {root}")
        done, failed = [], []
        for d in folders:
            print(f"\n■ {d.name}")
            try:
                build_one(d, out_dir / f"{d.name}_gold.xlsx")
                done.append(d.name)
            except Exception as e:                       # keep going with the other stories
                print(f"  ! failed: {e}")
                failed.append(d.name)
        print(f"\n{len(done)} gold files written to {out_dir}" +
              (f"; failed: {', '.join(failed)}" if failed else ""))
    else:
        folder = Path(args.input_dir).expanduser()
        build_one(folder, Path(args.output).expanduser() if args.output else Path(f"{folder.resolve().name}_gold.xlsx"))


if __name__ == "__main__":
    main()
