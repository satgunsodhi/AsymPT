"""Stitch the executed copies of a resumable notebook (one per Colab/Kaggle session) into one notebook.

Usage (sessions in the order they ran):
    python -I runs/stitch_sessions.py OUT.ipynb "runs/... (run 1).ipynb" "runs/... (run 2).ipynb" ... [--note "text"]

* Code is taken from the LAST session (the code that finished the run). Under every cell, the outputs of each
  session follow in order, each block headed "── session k: <file> ──". A cell whose code differed in an earlier
  session (e.g. a pasted memory fix) is flagged in that session's header.
* Outputs are scrubbed of secrets (GitHub / Google tokens, credentials inside URLs); sources are not modified.
* Widget state, Colab provenance metadata and execution counts are dropped (they differ per session).
* A short markdown note listing the sessions is inserted after the title cell.
"""
import difflib
import json
import re
import sys
from datetime import date
from pathlib import Path

SECRETS = [
    (re.compile(r'ghp_[A-Za-z0-9]{20,}'), 'ghp_***'),
    (re.compile(r'github_pat_\w{20,}'), 'github_pat_***'),
    (re.compile(r'ya29\.[\w.-]+'), 'ya29.***'),
    (re.compile(r'1//[\w-]{20,}'), '1//***'),
    (re.compile(r'GOCSPX-[\w-]+'), 'GOCSPX-***'),
    (re.compile(r'(https?://)[^/\s@"\']+@'), r'\1***@'),   # user:token@host
]
WIDGET = 'application/vnd.jupyter.widget-view+json'
n_scrubbed = 0


def scrub(text):
    global n_scrubbed
    joined = ''.join(text) if isinstance(text, list) else text
    for pat, rep in SECRETS:
        joined, n = pat.subn(rep, joined)
        n_scrubbed += n
    return joined


def clean_output(o):
    o = dict(o)
    t = o.get('output_type')
    if t == 'stream':
        o['text'] = scrub(o['text'])
    elif t in ('display_data', 'execute_result'):
        data = {k: (scrub(v) if k.startswith('text/') else v) for k, v in o.get('data', {}).items() if k != WIDGET}
        if not data:
            return None
        o['data'] = data
        if t == 'execute_result':
            o['execution_count'] = None
    elif t == 'error':
        o['traceback'] = [scrub(line) for line in o.get('traceback', [])]
        o['evalue'] = scrub(o.get('evalue', ''))
    return o


def src(cell):
    s = cell.get('source', '')
    return ''.join(s) if isinstance(s, list) else s


def header(k, name, changed):
    note = '  (this session ran an earlier version of this cell)' if changed else ''
    return {'output_type': 'stream', 'name': 'stdout', 'text': f'── session {k}: {name} ──{note}\n'}


def main(out_path, session_paths, extra_note=''):
    sessions = [(Path(p).name, json.loads(Path(p).read_text(encoding='utf-8'))) for p in session_paths]
    final_name, final = sessions[-1]
    cells = final['cells']

    # Match each session's cells to the final cells by aligning their sources (Colab copies do not keep cell
    # ids, and sessions may insert or edit cells). Unchanged cells align exactly; an edited cell sits in a
    # 'replace' block and is paired with the most similar cell of that block (so a cell that exists in only one
    # version, e.g. a platform-specific one, does not shift the pairing); a cell with no similar match is unpaired.
    def align(nb):
        a, b = [src(c) for c in nb['cells']], [src(c) for c in cells]
        pair = {}
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if op == 'equal':
                pair.update(zip(range(j1, j2), range(i1, i2)))
            elif op == 'replace':
                free = list(range(i1, i2))
                for j in range(j1, j2):
                    same = [i for i in free if nb['cells'][i]['cell_type'] == cells[j]['cell_type']]
                    score = {i: difflib.SequenceMatcher(a=a[i], b=b[j], autojunk=False).ratio() for i in same}
                    best = max(score, key=score.get, default=None)
                    if best is not None and score[best] > 0.5:
                        pair[j] = best
                        free.remove(best)
        lost = [i for i in range(len(a)) if i not in pair.values() and nb['cells'][i].get('outputs')]
        return pair, lost

    pairs = []
    for k, (name, nb) in enumerate(sessions):
        pair, lost = align(nb)
        pairs.append(pair)
        for i in lost:
            print(f'  ⚠ session {k + 1}: outputs of a cell with no counterpart in the final code are dropped: '
                  f'{src(nb["cells"][i]).splitlines()[0][:70]}')
    match = lambda k, j: sessions[k][1]['cells'][pairs[k][j]] if j in pairs[k] else None
    how = 'aligned sources'

    many = len(sessions) > 1
    changed_cells, per_session = [], [0] * len(sessions)
    out_cells = []
    for j, cell in enumerate(cells):
        cell = dict(cell)
        if cell['cell_type'] == 'code':
            outs = []
            for k, (name, _) in enumerate(sessions):
                c = match(k, j)
                got = [o for o in (clean_output(o) for o in (c or {}).get('outputs', [])) if o is not None]
                if not got:
                    continue
                per_session[k] += 1
                changed = src(c) != src(cell)
                if changed:
                    changed_cells.append((k + 1, src(cell).splitlines()[0][:70]))
                if many:
                    outs.append(header(k + 1, name, changed))
                outs += got
            cell['outputs'] = outs
            cell['execution_count'] = None
        cell.get('metadata', {}).pop('colab', None)
        cell.get('metadata', {}).pop('outputId', None)
        out_cells.append(cell)

    listing = '\n'.join(f'{k + 1}. `{name}`' for k, (name, _) in enumerate(sessions))
    note = {'cell_type': 'markdown', 'id': 'stitched-sessions', 'metadata': {},
            'source': [f'**Executed record** (stitched {date.today().isoformat()}): this run resumed across '
                       f'{len(sessions)} session(s). The code below is the code of the last session; each cell shows '
                       f'the outputs of every session in order.\n\n{listing}\n'
                       + (f'\n{extra_note}\n' if extra_note else '')]}
    out_cells.insert(1, note)

    meta = {k: v for k, v in final.get('metadata', {}).items() if k in ('kernelspec', 'language_info', 'accelerator')}
    nb = {'cells': out_cells, 'metadata': meta, 'nbformat': final['nbformat'],
          'nbformat_minor': final.get('nbformat_minor', 5)}
    text = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'

    leftover = [pat.pattern for pat, _ in SECRETS[:-1] if pat.search(text)]
    assert not leftover, f'secret-like strings remain: {leftover}'
    Path(out_path).write_text(text, encoding='utf-8')

    print(f'stitched {len(sessions)} session(s) by {how} -> {out_path}')
    for k, (name, _) in enumerate(sessions):
        print(f'  session {k + 1}: {name}: outputs in {per_session[k]} cells')
    print(f'  secrets scrubbed from outputs: {n_scrubbed}')
    for k, first in changed_cells:
        print(f'  ⚠ session {k} ran a different version of: {first}')
    try:
        import nbformat
        nbformat.validate(nbformat.reads(text, as_version=4))
        print('  ✓ valid nbformat')
    except ImportError:
        pass


if __name__ == '__main__':
    args = sys.argv[1:]
    note = ''
    if '--note' in args:   # free-text note for the header cell, e.g. a session whose outputs were not saved
        i = args.index('--note'); note = args[i + 1]; del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    main(args[0], args[1:], note)
