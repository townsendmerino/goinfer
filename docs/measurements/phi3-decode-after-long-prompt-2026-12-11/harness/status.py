#!/usr/bin/env python3
"""status.py KEY VALUE ...: set KEY: VALUE lines in the session status file (replace or append); UPDATED is refreshed."""
import os, sys, time
p = os.path.expanduser('~/goinfer-status/rel27-mac-gates.md')
kv = dict(zip(sys.argv[1::2], sys.argv[2::2]))
kv['UPDATED'] = time.strftime('%F %T %Z')
lines = open(p).read().split('\n')
for k, v in kv.items():
    for i, l in enumerate(lines):
        if l.startswith(k + ':'):
            lines[i] = f'{k}: {v}'; break
    else:
        lines.append(f'{k}: {v}')
open(p, 'w').write('\n'.join(l for l in lines if l != '') + '\n')
