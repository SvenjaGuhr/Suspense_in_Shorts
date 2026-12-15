#!/usr/bin/env python3
"""
Add a --zero-shot option to suspenselens_batch.py (run on tahoe, in ~/suspenselens).

With --zero-shot, each request carries no annotated examples. The block
    EXAMPLE OUTPUT (use this exact JSON shape ...): [ ...four annotated sentences of The Model Millionaire... ]
is replaced by a format description of the same JSON fields without any values, so the only difference
to the few-shot condition is the absence of example annotations. Everything else (system prompts,
reading context, batching, temperature) stays identical. Each run records 'prompting': 'zero-shot' or
'few-shot' in the session file.

Usage:
  python patch_zeroshot.py suspenselens_batch.py
A backup is written to suspenselens_batch.py.bak_zeroshot. Running the patch twice changes nothing.
"""
import re, shutil, sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else 'suspenselens_batch.py')
s = path.read_text(encoding='utf-8')
if 'ZERO_SHOT' in s:
    sys.exit(f'{path} already has the zero-shot option; nothing changed')

FORMAT = ('ZERO_SHOT = False\n'
          "ZERO_SHOT_FORMAT = ('OUTPUT FORMAT (never reproduce sentence text): a JSON array with one object per '\n"
          "                    'sentence, with the fields id, reader_suspense_level, character_anxiety_level, '\n"
          "                    'character, suspense_element.\\n\\n---\\n')\n")

# 1 settings
m = re.search(r"^RUNNER_VERSION\s*=.*\n", s, re.M)
if not m: sys.exit('RUNNER_VERSION line not found')
s = s[:m.end()] + FORMAT + s[m.end():]

# 2 few-shot block in annotate_theory
m = re.search(r"^(\s*)few = \('EXAMPLE OUTPUT.*?\n.*?'\\n\\n---\\n'\)\n", s, re.M | re.S)
if not m: sys.exit('few-shot block not found')
indent = m.group(1)
s = s[:m.end()] + f"{indent}if ZERO_SHOT:\n{indent}    few = ZERO_SHOT_FORMAT\n" + s[m.end():]

# 3 record the condition in each run
key = "'batch_size': args.batch, 'temperature': LLM_TEMPERATURE,"
if s.count(key) != 1: sys.exit('run record not found')
s = s.replace(key, key + " 'prompting': 'zero-shot' if ZERO_SHOT else 'few-shot',")

# 4 command-line option
m = re.search(r"^(\s*)args = ap\.parse_args\(\)\n", s, re.M)
if not m: sys.exit('argument parsing not found')
ind = m.group(1)
s = (s[:m.start()] +
     f"{ind}ap.add_argument('--zero-shot', action='store_true', help='no annotated examples in the prompt')\n" +
     s[m.start():m.end()] +
     f"{ind}globals()['ZERO_SHOT'] = args.zero_shot\n" +
     f"{ind}if args.zero_shot:\n{ind}    log('zero-shot: no annotated examples in the prompt')\n" +
     s[m.end():])

shutil.copy(path, str(path) + '.bak_zeroshot')
path.write_text(s, encoding='utf-8')
compile(s, str(path), 'exec')
print(f'patched {path} (backup: {path}.bak_zeroshot)')
