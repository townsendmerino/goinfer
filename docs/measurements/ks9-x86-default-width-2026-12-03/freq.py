import csv, collections, statistics as st, sys, glob, os
# per 0.5 s interval: effective GHz of the unhalted CPUs = sum(aperf)/sum(mperf) x P0 3.30 GHz (mperf counts at P0 on Zen 3);
# unhalted CPUs = sum(mperf)/(0.5 s x 3.30 GHz). Busy intervals: > 4 CPUs unhalted.
P0 = 3.30e9
for tag in sys.argv[1:]:
    iv = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in csv.reader(open(f'{tag}-freq.csv')):
        if len(r) < 5 or r[0].startswith('#'): continue
        try: iv[float(r[0])][r[4]] += float(r[2])
        except ValueError: pass
    g, u = [], []
    for t in sorted(iv):
        A, M = iv[t]['msr/aperf/'], iv[t]['msr/mperf/']
        n = M / (0.5 * P0)
        if n > 4: g.append(A / M * P0 / 1e9); u.append(n)
    en = []
    for r in csv.reader(open(f'{tag}-energy.csv')):
        if len(r) > 3 and not r[0].startswith('#'):
            try: en.append(float(r[1]) / 0.5)
            except ValueError: pass
    temps = [float(tok[5:].strip('+').replace('°C', '')) for line in open(f'{tag}-temp.log') for tok in line.split() if tok.startswith('Tctl:')]
    if g:
        print(f"{tag:18s} busy GHz median {st.median(g):.2f} (min {min(g):.2f} max {max(g):.2f}) unhalted {st.median(u):.1f} | pkg W median {st.median([e for e in en if e > 30] or [0]):.0f} max {max(en):.0f} | Tctl max {max(temps) if temps else 'n/a'}")
    else:
        print(tag, "no busy intervals")
