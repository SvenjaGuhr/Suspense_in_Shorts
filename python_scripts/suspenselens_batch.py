#!/usr/bin/env python3
"""
SuspenseLens batch runner: headless annotation for many texts and models.

Reproduces the annotation step of SuspenseLens v3.8 (build 2026-10-02d) without the browser:
same sentence split, prompts, few-shot examples, feed-forward context, batching, request
parameters (temperature 0.1, thinking off), three attempts per batch and the same JSON parsing.
Writes one SuspenseLens session JSON per text and model; load it in the UI via "Session JSON".

For each model in MODELS the script starts llama-server on one GPU, annotates every .txt file in
--texts under every selected theory, saves after each theory, then stops the server and moves on.
Re-running the same command resumes: finished theories are skipped, missing sentences are retried.

Standard library only (Python 3.8+). Run on the GPU server, ideally inside tmux.
"""
import argparse, csv, json, math, os, re, subprocess, sys, time, urllib.request, urllib.error
from datetime import datetime, timezone
from pathlib import Path

# ── Settings to edit ──────────────────────────────────────────────────────────────────
LLAMA_BIN    = '/data/sguhr/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.73.0'
LLAMA_VENDOR = '/data/sguhr/.lmstudio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1'
MODEL_DIR    = '/data/sguhr/.lmstudio/models'

# alias = name used in the API and recorded in the exports; gguf = path of the model file
MODELS = [
    {'alias': 'qwen/qwen3-4b-2507', 'gguf': MODEL_DIR + '/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'},
    {'alias': 'qwen/qwen3.8-27b-q8',
     'gguf': MODEL_DIR + '/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf'},
    {'alias': 'google/gemma-4-31b-it-q8',
     'gguf': MODEL_DIR + '/lmstudio-community/gemma-4-31B-it-GGUF/gemma-4-31B-it-Q8_0.gguf'},
    {'alias': 'allenai/olmo-3.1-32b-instruct-q8',
     'gguf': MODEL_DIR + '/lmstudio-community/Olmo-3.1-32B-Instruct-GGUF/Olmo-3.1-32B-Instruct-Q8_0.gguf'},
    {'alias': 'mistralai/mistral-small-3.2-24b-instruct-q8',
     'gguf': MODEL_DIR + '/lmstudio-community/Mistral-Small-3.2-24B-Instruct-2506-GGUF/Mistral-Small-3.2-24B-Instruct-2506-Q8_0.gguf'},
    {'alias': 'meta-llama/llama-3.1-8b-instruct-q8',
     'gguf': MODEL_DIR + '/lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf'},
]

# ── Fixed settings, identical to SuspenseLens v3.8 ────────────────────────────────────
SUSPENSELENS_VERSION = '3.8 (build 2026-10-02d)'
RUNNER_VERSION       = 'suspenselens_batch.py 1.0'
ZERO_SHOT = False
ZERO_SHOT_FORMAT = ('OUTPUT FORMAT (never reproduce sentence text): a JSON array with one object per '
                    'sentence, with the fields id, reader_suspense_level, character_anxiety_level, '
                    'character, suspense_element.\n\n---\n')
LLM_TEMPERATURE      = 0.1
CONTEXT_CHAR_BUDGET  = 40000
REQUEST_TIMEOUT      = 120
THEORIES             = ['t1', 't2', 't3', 't4']

# Prompts and few-shot examples, extracted verbatim from SuspenseLens_V3_8.html
CONSTITUTIONAL = "You are a computational literary studies annotator. For each sentence, annotate reader suspense and character anxiety using the selected suspense theory. Rate both on a Likert scale (0 = no suspense, 5 = very high suspense). Name the suspense-experiencing character (character or narrator) and identify the suspense-evoking element. For first-person narration, label anxiety as 'Narrator' only for the narrator's present, retrospective reflection; use the character's name for anxiety felt in the moment, including by the narrator's own past self. Third-person narrators cannot be labeled as suspense-experiencing; only story-world characters can. Use feed-forward context. Annotate only where reasonable for the selected theory; expect long stretches rated 0. Output ONLY a valid JSON array; no preamble, no markdown:\n{'id': <int>, 'reader_suspense_level': <0–5>, 'character_anxiety_level': <0–5>, 'character': '<str>', 'suspense_element': '<str>'}\nInclude ALL sentence IDs. Do not reproduce sentence text."

THEORY_PROMPTS = {'t1': 'You are an expert on uncertainty-based suspense theory (Nomikos, Opton, and Averill (1968), Yumiko '
       'Iwata (2009)). Annotate every sentence for suspense caused by uncertainty. Uncertainty-based '
       'suspense is defined as including, but is not limited to, the following features: anticipation of the '
       'unknown outcome of an event; the process and discovery of an event or realization resulting in '
       'surprise; the stress-based reactions occurring during an anticipatory period, which is relieved '
       'during a possible confrontation with an anxiety-provoking event; and the forward-looking measure of '
       'expectations including hope, fear, and urgency, which can include learning something about the past '
       'that has the potential to influence the future of the story.\n'
       '\n'
       'You are a computational literary studies annotator. For each sentence, annotate reader suspense and '
       'character anxiety using the selected suspense theory. Rate both on a Likert scale (0 = no suspense, '
       '5 = very high suspense). Name the suspense-experiencing character (character or narrator) and '
       "identify the suspense-evoking element. For first-person narration, label anxiety as 'Narrator' only "
       "for the narrator's present, retrospective reflection; use the character's name for anxiety felt in "
       "the moment, including by the narrator's own past self. Third-person narrators cannot be labeled as "
       'suspense-experiencing; only story-world characters can. Use feed-forward context. Annotate only '
       'where reasonable for the selected theory; expect long stretches rated 0. Output ONLY a valid JSON '
       'array; no preamble, no markdown:\n'
       "{'id': <int>, 'reader_suspense_level': <0–5>, 'character_anxiety_level': <0–5>, 'character': "
       "'<str>', 'suspense_element': '<str>'}\n"
       'Include ALL sentence IDs. Do not reproduce sentence text.',
 't2': "You are an expert on Aaron Smuts (2008) 'The Desire-Frustration Theory of Suspense.' According to "
       'the theory, reader suspense occurs when the reader possesses information that could help a character '
       'avoid imminent danger, desires to communicate that information to the character to change the '
       'outcome, but is unable to do so. Read this story twice. On your second read, annotate every line for '
       'reader suspense (the suspense a perfect reader would experience while reading the story a second '
       'time). When you notice foreshadowing, only make note of it as being suspenseful if a reader, at that '
       'moment, would want to warn or guide a character, or interfere with the story. Additionally, annotate '
       'character anxiety where a character in the story becomes aware of an outcome they are powerless to '
       "prevent, structurally identical to the reader's own desire-frustration. Base each rating on the "
       'context knowledge of the first read and the lines before the annotated line.\n'
       '\n'
       'You are a computational literary studies annotator. For each sentence, annotate reader suspense and '
       'character anxiety using the selected suspense theory. Rate both on a Likert scale (0 = no suspense, '
       '5 = very high suspense). Name the suspense-experiencing character (character or narrator) and '
       "identify the suspense-evoking element. For first-person narration, label anxiety as 'Narrator' only "
       "for the narrator's present, retrospective reflection; use the character's name for anxiety felt in "
       "the moment, including by the narrator's own past self. Third-person narrators cannot be labeled as "
       'suspense-experiencing; only story-world characters can. Use feed-forward context. Annotate only '
       'where reasonable for the selected theory; expect long stretches rated 0. Output ONLY a valid JSON '
       'array; no preamble, no markdown:\n'
       "{'id': <int>, 'reader_suspense_level': <0–5>, 'character_anxiety_level': <0–5>, 'character': "
       "'<str>', 'suspense_element': '<str>'}\n"
       'Include ALL sentence IDs. Do not reproduce sentence text.',
 't3': "You are an expert on Richard Gerrig (1989) 'Suspense in the Absence of Uncertainty' Theory. Please "
       "read the last 10% of the given text's lines. Then, go to the beginning of the text and read the rest "
       "of it, annotating each line, given the fact that you have already read the last 10% of the text's "
       'lines. Base your annotations on this working definition of suspense: the anxiety, anticipation, '
       'and/or uncertainty that one experiences before an outcome is realized, given partial knowledge of '
       "that outcome from having read the story's final 10% first. Pay particular attention to sentences "
       'that relate to whatever outcome or event you encountered in the final 10%. Under this theory, '
       'suspense-evoking elements often include foreshadowing, dramatic irony, and pathetic fallacy, since '
       "these specifically depend on the reader's partial foreknowledge of the outcome.\n"
       '\n'
       'You are a computational literary studies annotator. For each sentence, annotate reader suspense and '
       'character anxiety using the selected suspense theory. Rate both on a Likert scale (0 = no suspense, '
       '5 = very high suspense). Name the suspense-experiencing character (character or narrator) and '
       "identify the suspense-evoking element. For first-person narration, label anxiety as 'Narrator' only "
       "for the narrator's present, retrospective reflection; use the character's name for anxiety felt in "
       "the moment, including by the narrator's own past self. Third-person narrators cannot be labeled as "
       'suspense-experiencing; only story-world characters can. Use feed-forward context. Annotate only '
       'where reasonable for the selected theory; expect long stretches rated 0. Output ONLY a valid JSON '
       'array; no preamble, no markdown:\n'
       "{'id': <int>, 'reader_suspense_level': <0–5>, 'character_anxiety_level': <0–5>, 'character': "
       "'<str>', 'suspense_element': '<str>'}\n"
       'Include ALL sentence IDs. Do not reproduce sentence text.',
 't4': 'You are a reader. For each sentence, rate how suspenseful you find it, using whatever sense of '
       'suspense feels natural to you. Do not follow any specific theory, definition, or checklist of '
       'suspense-related features. Do not overanalyze; respond with your immediate impression.\n'
       '\n'
       'You are a computational literary studies annotator. For each sentence, annotate reader suspense and '
       'character anxiety using the selected suspense theory. Rate both on a Likert scale (0 = no suspense, '
       '5 = very high suspense). Name the suspense-experiencing character (character or narrator) and '
       "identify the suspense-evoking element. For first-person narration, label anxiety as 'Narrator' only "
       "for the narrator's present, retrospective reflection; use the character's name for anxiety felt in "
       "the moment, including by the narrator's own past self. Third-person narrators cannot be labeled as "
       'suspense-experiencing; only story-world characters can. Use feed-forward context. Annotate only '
       'where reasonable for the selected theory; expect long stretches rated 0. Output ONLY a valid JSON '
       'array; no preamble, no markdown:\n'
       "{'id': <int>, 'reader_suspense_level': <0–5>, 'character_anxiety_level': <0–5>, 'character': "
       "'<str>', 'suspense_element': '<str>'}\n"
       'Include ALL sentence IDs. Do not reproduce sentence text.'}

FEW_SHOT = {'t1': [{'id': 23,
         'reader_suspense_level': 1,
         'character_anxiety_level': 1,
         'character': 'Hughie',
         'suspense_element': 'Colonel refuses engagement — outcome of relationship completely unknown'},
        {'id': 60,
         'reader_suspense_level': 1,
         'character_anxiety_level': 1,
         'character': 'Trevor',
         'suspense_element': 'Unexplained interruption — reader cannot predict why framemaker intervenes'},
        {'id': 94,
         'reader_suspense_level': 3,
         'character_anxiety_level': 3,
         'character': 'Hughie',
         'suspense_element': "Revelation — beggar's true identity concealed; consequences entirely "
                             'uncertain'},
        {'id': 134,
         'reader_suspense_level': 2,
         'character_anxiety_level': 2,
         'character': 'Hughie',
         'suspense_element': 'Sealed envelope from Baron — content unknown'}],
 't2': [{'id': 65,
         'reader_suspense_level': 2,
         'character_anxiety_level': 0,
         'character': 'Hughie',
         'suspense_element': "Reader sees through beggar's disguise; desires to warn Hughie but cannot"},
        {'id': 74,
         'reader_suspense_level': 2,
         'character_anxiety_level': 0,
         'character': 'Hughie',
         'suspense_element': "Reader knows Trevor is revealing Hughie's private affairs; Hughie remains "
                             'unaware'},
        {'id': 93,
         'reader_suspense_level': 2,
         'character_anxiety_level': 2,
         'character': 'Hughie',
         'suspense_element': 'Reader aware of private disclosure; Hughie only now learning of it — cannot be '
                             'undone'},
        {'id': 135,
         'reader_suspense_level': 0,
         'character_anxiety_level': 0,
         'character': '',
         'suspense_element': 'Resolution — no gap between reader knowledge and character knowledge remains'}],
 't3': [{'id': 23,
         'reader_suspense_level': 1,
         'character_anxiety_level': 1,
         'character': 'Hughie',
         'suspense_element': 'Dramatic irony — reader knowing the happy ending reads this obstacle as '
                             "temporary but still feels Hughie's anguish"},
        {'id': 65,
         'reader_suspense_level': 2,
         'character_anxiety_level': 0,
         'character': 'Hughie',
         'suspense_element': 'Dramatic irony — reader knows this sovereign will become the pivot of the '
                             'resolution'},
        {'id': 94,
         'reader_suspense_level': 2,
         'character_anxiety_level': 3,
         'character': 'Hughie',
         'suspense_element': "Foreshadowing confirmed — reader feels Hughie's horror knowing the outcome is "
                             'benign but Hughie does not'},
        {'id': 134,
         'reader_suspense_level': 1,
         'character_anxiety_level': 2,
         'character': 'Hughie',
         'suspense_element': 'Residual tension — reader in new mental space with Hughie despite knowing the '
                             'letter is good news'}],
 't4': [{'id': 23,
         'reader_suspense_level': 1,
         'character_anxiety_level': 1,
         'character': 'Hughie',
         'suspense_element': 'The Colonel is stopping Hughie and Laura from being together'},
        {'id': 60,
         'reader_suspense_level': 1,
         'character_anxiety_level': 0,
         'character': 'Trevor',
         'suspense_element': 'Sudden interruption — something might happen while Trevor is out of the room'},
        {'id': 94,
         'reader_suspense_level': 3,
         'character_anxiety_level': 3,
         'character': 'Hughie',
         'suspense_element': 'Shocking twist — the beggar was a millionaire all along!'},
        {'id': 133,
         'reader_suspense_level': 2,
         'character_anxiety_level': 2,
         'character': 'Hughie',
         'suspense_element': "Hughie is terrified and stammering apologies to the Baron's messenger"}]}


# ── JavaScript-compatible helpers (so that splitting, trimming and parsing match the browser) ─
_WS_CHARS = '\t\n\x0b\x0c\r \xa0  -     　﻿'
WS = '[' + _WS_CHARS + ']'                       # JavaScript \s
_TRIM_RE  = re.compile('^' + WS + '+|' + WS + '+\\Z')
_WSRUN_RE = re.compile(WS + '+')
SPLIT_RE  = re.compile("[^.!?]+(?:[.!?]+(?=['\"\u2019\u201d\u00bb]?" + WS + "|\\Z)|\\Z)")
THINK_RE  = re.compile(r'<think>[\s\S]*?</think>', re.I)
MISSING   = object()                             # JavaScript undefined


def js_trim(s):
    return _TRIM_RE.sub('', s)


def js_len(s):                                   # JavaScript string length (UTF-16 units)
    return len(s.encode('utf-16-le')) // 2


def js_stringify(obj):                           # JSON.stringify without spacing
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def _reject_constant(c):
    raise ValueError('invalid JSON constant ' + c)


def js_json_parse(s):                            # JSON.parse (no NaN/Infinity)
    return json.loads(s, parse_constant=_reject_constant)


def js_string(v):                                # String(v)
    if v is MISSING: return 'undefined'
    if v is None: return 'null'
    if isinstance(v, bool): return 'true' if v else 'false'
    if isinstance(v, int): return str(v)
    if isinstance(v, float):
        if math.isnan(v): return 'NaN'
        if v.is_integer() and abs(v) < 1e21: return str(int(v))
        return repr(v)
    if isinstance(v, list): return ','.join('' if x is None else js_string(x) for x in v)
    if isinstance(v, dict): return '[object Object]'
    return str(v)


def js_truthy(v):
    if v is MISSING or v is None or v is False: return False
    if isinstance(v, (int, float)) and not isinstance(v, bool): return v != 0 and not math.isnan(v)
    if isinstance(v, str): return v != ''
    return True


_NUM_RE = re.compile(r'^[+-]?(?:[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?)$')


def js_number(v):                                # Number(v)
    if v is MISSING: return float('nan')
    if v is None: return 0.0
    if isinstance(v, bool): return 1.0 if v else 0.0
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, list):
        if not v: return 0.0
        if len(v) == 1: return js_number(js_string(v[0]))
        return float('nan')
    if isinstance(v, dict): return float('nan')
    s = js_trim(str(v))
    if s == '': return 0.0
    if _NUM_RE.match(s): return float(s)
    if re.match(r'^0[xX][0-9a-fA-F]+$', s): return float(int(s, 16))
    if s in ('Infinity', '+Infinity'): return float('inf')
    if s == '-Infinity': return float('-inf')
    return float('nan')


def js_parse_int(v):                             # parseInt(v)
    s = _TRIM_RE.sub('', js_string(v))
    m = re.match(r'^([+-]?)0[xX]([0-9a-fA-F]+)', s)
    if m: return int(m.group(1) + m.group(2), 16)
    m = re.match(r'^[+-]?[0-9]+', s)
    return int(m.group(0)) if m else float('nan')


def js_get(obj, key):                            # obj.key
    return obj.get(key, MISSING) if isinstance(obj, dict) else MISSING


def is_nan(x):
    return isinstance(x, float) and math.isnan(x)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ── Text loading: same as "Load Text" (file read, textarea, loadText) ─────────────────
def read_text(path):
    raw = Path(path).read_text(encoding='utf-8-sig', errors='replace')
    raw = raw.replace('\r\n', '\n').replace('\r', '\n')     # the textarea normalizes line breaks
    return js_trim(raw)


def read_sentence_csv(path):
    """CSV with one sentence per row -> (sentences, joined text)."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        sample = f.read(4096); f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',;\t')
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(f, dialect))
    if not rows:
        raise RuntimeError(str(path) + ' is empty')
    header = [h.strip().lower() for h in rows[0]]
    col = next((i for i, h in enumerate(header) if 'sentence' in h and 'id' not in h), None)
    if col is None:
        col = next((i for i, h in enumerate(header) if h == 'text'), None)
    if col is None:
        raise RuntimeError(str(path) + ': no column named "sentence" or "text" in the header ' + str(rows[0]))
    texts = [js_trim(r[col].replace('\r\n', '\n').replace('\r', '\n'))
             for r in rows[1:] if len(r) > col]
    texts = [t for t in texts if t]
    return [{'id': i, 'text': t} for i, t in enumerate(texts)], '\n'.join(texts)


def split_sentences(raw):
    t = js_trim(raw)
    parts = SPLIT_RE.findall(t) or [t]
    kept = [s for s in (js_trim(p) for p in parts) if js_len(s) > 3]
    return [{'id': i, 'text': s} for i, s in enumerate(kept)]


def extract_title(text):
    first = js_trim(js_trim(text).split('\n')[0])
    return js_trim(re.sub(r'^["\'_\-]+|["\'_\-]+\Z', '', first))


def extract_author(filename):
    stem = re.sub(r'\.[^.]+\Z', '', filename)
    stem = re.sub(r'^[0-9]+_', '', stem)
    parts = [p for p in stem.split('_') if p]
    if len(parts) >= 2 and re.match('^[A-Z]', parts[0]) and re.match('^[A-Z]', parts[1]):
        return parts[1] + ' ' + parts[0]
    return ' '.join(parts[:2])


# ── Feed-forward context: same as buildReadingContext ─────────────────────────────────
def ctx_line(s):
    return '[' + str(s['id']) + '] ' + js_trim(_WSRUN_RE.sub(' ', s['text']))


def trim_to_budget(lines, budget):
    total, start = 0, len(lines)
    while start > 0 and total + js_len(lines[start - 1]) + 1 <= budget:
        total += js_len(lines[start - 1]) + 1
        start -= 1
    return (['[… ' + str(start) + ' earlier lines omitted …]'] if start > 0 else []) + lines[start:]


def build_reading_context(sentences, theory, first_idx, mode):
    if mode == 'none':
        return ''
    before = [ctx_line(s) for s in sentences[:first_idx]]
    parts = []
    if mode == 'theory' and theory == 't2':
        parts.append('FIRST READ (you have already read the complete story; use this knowledge of the outcome):\n' +
                     '\n'.join(trim_to_budget([ctx_line(s) for s in sentences], CONTEXT_CHAR_BUDGET / 2)))
    if mode == 'theory' and theory == 't3':
        k = max(1, math.ceil(len(sentences) * 0.1))
        parts.append('ENDING (the last 10% of the story, which you read first):\n' +
                     '\n'.join(ctx_line(s) for s in sentences[-k:]))
    if before:
        parts.append('STORY SO FAR (lines before the ones to annotate; context only, do not annotate):\n' +
                     '\n'.join(trim_to_budget(before, CONTEXT_CHAR_BUDGET / (2 if parts else 1))))
    else:
        parts.append('STORY SO FAR: (this is the beginning of the story)')
    return '\n\n'.join(parts) + '\n\n---\n'


# ── Model answer parsing: same as extractJSONArray / hasLevels / clamp ────────────────
def extract_json_array(raw):
    if not raw:
        return []
    text = js_trim(THINK_RE.sub('', raw))
    text = re.sub('^```(?:json)?' + WS + '*', '', text, count=1, flags=re.I | re.M)
    text = js_trim(re.sub(WS + '*```' + WS + '*$', '', text, count=1, flags=re.M))
    try:
        r = js_json_parse(text)
        return r if isinstance(r, list) else ([r] if isinstance(r, dict) else [])
    except ValueError:
        pass
    m = re.search(r'\[[\s\S]*\]', text)
    if m:
        try:
            r = js_json_parse(m.group(0))
            return r if isinstance(r, list) else []
        except ValueError:
            pass
    objs = []
    for om in re.finditer(r'\{[^{}]*"id"' + WS + '*:' + WS + '*[0-9]+[^{}]*\\}', text):
        try:
            objs.append(js_json_parse(om.group(0)))
        except ValueError:
            pass
    return objs


def has_levels(item):
    for k in ('reader_suspense_level', 'character_anxiety_level'):
        v = js_get(item, k)
        if v is not MISSING and v is not None and v != '' and not is_nan(js_parse_int(v)):
            return True
    return False


def level(v):
    n = js_parse_int(v)
    n = 0 if is_nan(n) or n == 0 else n
    return min(5, max(0, n))


# ── Server access: same request as callLLM (LM Studio backend) ────────────────────────
def http_json(url, body=None, timeout=REQUEST_TIMEOUT):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'},
                                 method='POST' if body is not None else 'GET')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def call_llm(base, model, user_msg, system_msg, max_tokens, stats, _retry=False):
    body = {
        'model': model,
        'max_tokens': max_tokens,
        'temperature': LLM_TEMPERATURE,
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [{'role': 'system', 'content': system_msg + '\n/no_think'},
                     {'role': 'user', 'content': user_msg}]
    }
    t0 = time.time()
    try:
        data = http_json(base + '/v1/chat/completions', body, timeout=REQUEST_TIMEOUT)
    except urllib.error.HTTPError as e:
        raise RuntimeError('HTTP ' + str(e.code) + ': ' + e.read().decode('utf-8', 'replace')[:100])
    stats['n'] += 1
    stats['sec'] += time.time() - t0
    choice = (data.get('choices') or [{}])[0]
    msg0 = choice.get('message') or {}
    reasoning = msg0.get('reasoning_content') or msg0.get('reasoning') or ''
    if choice.get('finish_reason') == 'length' and not _retry:
        bigger = min(max(max_tokens * 4, 4096), 16384)
        log('   answer cut off at', max_tokens, 'tokens; retrying with', bigger)
        return call_llm(base, model, user_msg, system_msg, bigger, stats, True)
    content = msg0.get('content') or None
    if not content and reasoning:
        for cand in reversed(re.findall(r'\[\s*\{[\s\S]*?\}\s*\]', reasoning)):
            try:
                arr = js_json_parse(cand)
                if isinstance(arr, list) and arr and all(isinstance(o, dict) and 'id' in o for o in arr):
                    content = cand
                    break
            except ValueError:
                pass
    if content:
        content = js_trim(THINK_RE.sub('', content))
    return content


# ── One theory over the target sentences: same as annotateTheory ──────────────────────
def annotate_theory(session, theory, target_idx, base, model, mode, batch, stats, label):
    sentences, annotations = session['sentences'], session['annotations']
    sys_msg = THEORY_PROMPTS[theory]
    few = ('EXAMPLE OUTPUT (use this exact JSON shape — never reproduce sentence text):\n' +
           js_stringify(FEW_SHOT.get(theory, FEW_SHOT['t4'])) + '\n\n---\n')
    if ZERO_SHOT:
        few = ZERO_SHOT_FORMAT
    failed = []
    for k in range(0, len(target_idx), batch):
        idxs = target_idx[k:k + batch]
        i = idxs[0]
        b = [sentences[j] for j in idxs]
        input_json = js_stringify([{'id': s['id'], 'sentence': s['text'],
                                    'reader_suspense_level': None, 'character_anxiety_level': None,
                                    'character': '', 'suspense_element': ''} for s in b])
        user_msg = (few + build_reading_context(sentences, theory, i, mode) +
                    "Now annotate EVERY sentence in this JSON input, reading them in order: each sentence follows the story so far " +
                    "and the input sentences before it. Replace every null with a number from 0 to 5. " +
                    "Keep the output minimal: suspense_element at most 6 words; character a name or empty; " +
                    "if both levels are 0, leave character and suspense_element empty. No explanations. " +
                    "Return ONLY a JSON array with one object per sentence, using the exact IDs shown. " +
                    "INPUT:\n" + input_json + "\n\nJSON ARRAY OUTPUT:")
        batch_ids = {s['id'] for s in b}
        items = []
        for attempt in range(3):
            try:
                raw = call_llm(base, model, user_msg, sys_msg, 400 + 80 * len(b), stats)
                arr = extract_json_array(raw)
                if any(x is None for x in arr):        # the browser throws here and retries
                    raise ValueError('null element in the model answer')
                items = []
                for it in arr:
                    n = js_number(js_get(it, 'id'))
                    if not is_nan(n) and n in batch_ids and has_levels(it):
                        items.append((int(n), it))
                if items:
                    break
                log('   ' + label + ' batch ' + str(i) + ' attempt ' + str(attempt + 1) + ': no usable levels:',
                    (raw or '')[:200].replace('\n', ' '))
            except Exception as e:
                log('   ' + label + ' batch ' + str(i) + ' attempt ' + str(attempt + 1) + ':', e)
            time.sleep(1.5 * (attempt + 1))
        for sid, it in items:
            ann = annotations.setdefault(str(sid), {'reader_level': 0, 'char_level': 0, 'character': '',
                                                    'element': '', 'theories': {}})
            ann.setdefault('theories', {})[theory] = {
                'reader_level': level(js_get(it, 'reader_suspense_level')),
                'char_level':   level(js_get(it, 'character_anxiety_level')),
                'character':    js_trim(js_string(js_get(it, 'character') if js_truthy(js_get(it, 'character')) else '')),
                'element':      js_trim(js_string(js_get(it, 'suspense_element') if js_truthy(js_get(it, 'suspense_element')) else ''))
            }
        got = {sid for sid, _ in items}
        missing = [s['id'] for s in b if s['id'] not in got]
        failed += missing
        done = min(k + batch, len(target_idx))
        per = (' · %.1f s/request' % (stats['sec'] / stats['n'])) if stats['n'] else ''
        log('   ' + label + ' ' + str(done) + '/' + str(len(target_idx)) + per +
            (' · no answer for ' + ', '.join(map(str, missing)) if missing else ''))
    return failed


# ── Session file: same structure as "Export → Session JSON" ───────────────────────────
def run_info_line(session):
    runs = session['runs']
    ctx_name = {'theory': 'per theory', 'feedforward': 'story so far', 'none': 'none'}
    parts = []
    for t in [t for t in THEORIES if t in runs]:
        r = runs[t]
        prev = r.get('previous')
        s = (t.upper() + ': ' + str(r['model']) + ' (' + str(r['backend']) + '), context ' +
             ctx_name.get(r['context'], r['context']) + ', batch ' + str(r['batch_size']) +
             ', temperature ' + str(r['temperature']) + ', ' + (r.get('status') or 'running'))
        if r.get('resumed'):
            s += ' (resumed' + (', earlier part with ' + prev['model'] if prev and prev.get('model') != r['model'] else '') + ')'
        if r.get('finished'): s += ' ' + r['finished']
        if r.get('merged_with'): s += ', merged with a run of ' + r['merged_with']['model']
        if r.get('sentences_annotated') is not None:
            s += ', ' + str(r['sentences_annotated']) + '/' + str(r['sentences_total']) + ' sentences'
        if r.get('sentences_without_answer'):
            s += ', no answer: ' + ' '.join(map(str, r['sentences_without_answer']))
        parts.append(s)
    return ('SuspenseLens ' + SUSPENSELENS_VERSION + ' | ' +
            (session['author'] + ', ' if session['author'] else '') + (session['title'] or 'untitled') +
            ' | exported ' + now_iso() + ' | ' +
            (' ; '.join(parts) if parts else 'no model runs recorded (imported or human annotations)'))


def save_session(session, path):
    out = {'suspenselens_run': run_info_line(session), 'version': 3, 'exportedAt': now_iso(),
           'author': session['author'], 'title': session['title'], 'runs': session['runs'],
           'sentences': session['sentences'], 'annotations': session['annotations']}
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_or_new_session(text_path, out_path):
    if Path(text_path).suffix.lower() == '.csv':
        sentences, raw = read_sentence_csv(text_path)
        twin = Path(text_path).with_suffix('.txt')
        title = extract_title(read_text(twin)) if twin.exists() else extract_title(raw)
    else:
        raw = read_text(text_path)
        sentences = split_sentences(raw)
        title = extract_title(raw)
    session = {'author': extract_author(Path(text_path).name), 'title': title,
               'runs': {}, 'sentences': sentences, 'annotations': {}}
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding='utf-8'))
        if [s['text'] for s in old.get('sentences', [])] != [s['text'] for s in sentences]:
            raise RuntimeError(str(out_path) + ' belongs to a different version of the text; move it away first')
        session['runs'] = old.get('runs', {})
        session['annotations'] = old.get('annotations', {})
    return session


# ── llama-server management ───────────────────────────────────────────────────────────
def server_ready(base):
    for path in ('/health', '/v1/models'):
        try:
            http_json(base + path, timeout=5)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            return False
        except Exception:
            return False
    return False


def start_server(model, gpu, port, ctx_size, log_dir):
    env = os.environ.copy()
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['LD_LIBRARY_PATH'] = ':'.join(p for p in (LLAMA_BIN, LLAMA_VENDOR, env.get('LD_LIBRARY_PATH', '')) if p)
    cmd = [LLAMA_BIN + '/llama-server', '--model', model['gguf'], '--alias', model['alias'],
           '--host', '127.0.0.1', '--port', str(port), '--jinja', '--ctx-size', str(ctx_size),
           '--n-gpu-layers', '999', '--parallel', '1', '--flash-attn', 'on']
    log_path = Path(log_dir) / ('llama-server_' + slug(model['alias']) + '.log')
    logf = open(log_path, 'a')
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    base = 'http://127.0.0.1:' + str(port)
    log('starting llama-server for', model['alias'], 'on GPU', gpu, '(log:', str(log_path) + ')')
    t0 = time.time()
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            raise RuntimeError('llama-server exited while loading; see ' + str(log_path))
        if server_ready(base):
            log('model loaded after %.0f s' % (time.time() - t0))
            return proc, base
        time.sleep(2)
    proc.terminate()
    raise RuntimeError('llama-server did not become ready within 15 minutes; see ' + str(log_path))


def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


def model_meta(base):
    try:
        d = http_json(base + '/v1/models', timeout=10)
        m = (d.get('data') or [{}])[0]
        return m.get('id'), (m.get('meta') or {}).get('ftype')
    except Exception:
        return None, None


def slug(s):
    return re.sub(r'[^A-Za-z0-9._-]+', '__', s)


# ── Main loop ─────────────────────────────────────────────────────────────────────────
def run_model(alias, base, gguf, texts, args):
    _, quant = model_meta(base)
    out_dir = Path(args.out) / slug(alias)
    out_dir.mkdir(parents=True, exist_ok=True)
    for text_path in texts:
        out_path = out_dir / (Path(text_path).stem + '.json')
        session = load_or_new_session(text_path, out_path)
        sentences = session['sentences']
        log('■', alias, '·', Path(text_path).name, '·', len(sentences), 'sentences')
        for theory in args.theories:
            has = lambda sid: theory in (session['annotations'].get(str(sid), {}).get('theories') or {})
            n_done = sum(1 for s in sentences if has(s['id']))
            if args.redo:
                target = list(range(len(sentences)))
            else:
                target = [i for i, s in enumerate(sentences) if not has(s['id'])]
            if not target:
                log('  ', theory.upper(), 'complete, skipped')
                continue
            previous = session['runs'].get(theory)
            run = {'model': alias, 'backend': 'llama-server (LM Studio runtime)', 'server': base,
                   'context': args.context, 'batch_size': args.batch, 'temperature': LLM_TEMPERATURE, 'prompting': 'zero-shot' if ZERO_SHOT else 'few-shot',
                   'reasoning': 'requested off (/no_think, enable_thinking=false)',
                   'suspenselens': SUSPENSELENS_VERSION + ' · ' + RUNNER_VERSION, 'started': now_iso(),
                   'model_file': Path(gguf).name if gguf else None, 'quantization': quant,
                   'request_timeout_s': args.timeout}
            if not args.redo and n_done > 0 and previous:
                run['resumed'] = True
                run['previous'] = previous
            session['runs'][theory] = run
            stats = {'n': 0, 'sec': 0.0}
            status = 'completed'
            failed = []
            try:
                failed = annotate_theory(session, theory, target, base, alias, args.context, args.batch,
                                         stats, theory.upper())
            except KeyboardInterrupt:
                status = 'cancelled'
                raise
            finally:
                run.update({'status': status, 'finished': now_iso(), 'sentences_total': len(sentences),
                            'sentences_annotated': sum(1 for s in sentences if has(s['id'])),
                            'sentences_without_answer': failed, 'requests': stats['n'],
                            'seconds_per_request': round(stats['sec'] / stats['n'], 2) if stats['n'] else None})
                save_session(session, out_path)
            log('  ', theory.upper(), 'done:', run['sentences_annotated'], '/', len(sentences),
                ('· no answer: ' + ' '.join(map(str, failed))) if failed else '', '→', out_path)


def main():
    ap = argparse.ArgumentParser(description='Headless SuspenseLens annotation for many texts and models.')
    ap.add_argument('--texts', required=True, help='folder with .txt and/or .csv files, or a single file (.csv: one sentence per row, not re-split)')
    ap.add_argument('--out', required=True, help='output folder; one subfolder per model')
    ap.add_argument('--models', help='comma-separated aliases from MODELS (default: all)')
    ap.add_argument('--theories', default='t1,t2,t3,t4', help='default: t1,t2,t3,t4')
    ap.add_argument('--batch', type=int, default=3, choices=[1, 3, 5], help='sentences per request (default 3)')
    ap.add_argument('--context', default='theory', choices=['theory', 'feedforward', 'none'],
                    help='theory = per theory (default), feedforward = story so far, none')
    ap.add_argument('--gpu', default='1', help='GPU number as shown by nvidia-smi (default 1)')
    ap.add_argument('--port', type=int, default=1240, help='port for the llama-server started by this script')
    ap.add_argument('--ctx-size', type=int, default=16384)
    ap.add_argument('--timeout', type=int, default=120, help='seconds per request (default 120, as in the browser)')
    ap.add_argument('--server-url', help='use an already running server instead of starting one (single model)')
    ap.add_argument('--server-model', help='model name to request from --server-url (default: first model it lists)')
    ap.add_argument('--redo', action='store_true', help='re-annotate all sentences instead of resuming')
    ap.add_argument('--zero-shot', action='store_true', help='no annotated examples in the prompt')
    args = ap.parse_args()
    globals()['ZERO_SHOT'] = args.zero_shot
    if args.zero_shot:
        log('zero-shot: no annotated examples in the prompt')
    global REQUEST_TIMEOUT
    REQUEST_TIMEOUT = args.timeout
    args.theories = [t.strip() for t in args.theories.split(',') if t.strip()]
    if any(t not in THEORIES for t in args.theories):
        sys.exit('unknown theory in --theories')

    tp = Path(args.texts).expanduser()
    if tp.is_file():
        texts = [tp]
    else:
        found = {}
        for p in sorted(tp.glob('*.txt')) + sorted(tp.glob('*.csv')):   # .csv overrides .txt
            found[p.stem] = p
        texts = [found[k] for k in sorted(found)]
    if not texts:
        sys.exit('no .txt or .csv files found in ' + str(tp))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    log(len(texts), 'texts ·', 'theories', ','.join(args.theories), '· batch', args.batch, '· context', args.context)

    if args.server_url:
        base = args.server_url.rstrip('/')
        alias = args.server_model or model_meta(base)[0]
        if not alias:
            sys.exit('no model found at ' + base + '/v1/models')
        run_model(alias, base, None, texts, args)
        return

    models = MODELS
    if args.models:
        wanted = [m.strip() for m in args.models.split(',')]
        models = [m for m in MODELS if m['alias'] in wanted]
        if len(models) != len(wanted):
            sys.exit('unknown alias in --models; configured: ' + ', '.join(m['alias'] for m in MODELS))
    for model in models:
        if not Path(model['gguf']).exists():
            sys.exit('model file not found: ' + model['gguf'])
    for model in models:
        proc = None
        try:
            proc, base = start_server(model, args.gpu, args.port, args.ctx_size, args.out)
            run_model(model['alias'], base, model['gguf'], texts, args)
        finally:
            stop_server(proc)
            log('stopped llama-server for', model['alias'])
    log('all done')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log('cancelled; finished parts are saved, re-run the same command to resume')
        sys.exit(130)
