import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

warm, cold = defaultdict(list), defaultdict(list)
paths = sorted([*Path('.').glob('warm-*.csv'), *Path('.').glob('cold-*.csv')])
with open('grammar-startup-results.csv', 'w', newline='') as out:
    writer = csv.writer(out)
    writer.writerow('run mode case engine rep init_us first_mask_us sequence_us payload_tokens vocab'.split())
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f):
                writer.writerow([path.name, *r.values()])
                init = float(r['init_us'])
                first = float(r['first_mask_us'])
                seq = float(r['sequence_us'])
                if path.name.startswith('warm') and int(r['rep']) > 0:
                    warm[r['mode'], r['case'], r['engine']].append((init, first, seq, init + seq))
                if path.name.startswith('cold') and r['case'] == 'math':
                    cold[r['engine']].append(init)
assert len(warm) == 8 and all(len(v) == 200 for v in warm.values())
assert len(cold) == 2 and all(len(v) == 10 for v in cold.values())
print('mode case engine N init_p50_us init_p95_us first_mask_p50_us sequence_p50_us init_plus_sequence_p50_us')
for key, rows in sorted(warm.items()):
    a, b, c, t = zip(*rows)
    print(*key, len(rows), *(round(x, 2) for x in (median(a), quantiles(a, n=100)[94], median(b), median(c), median(t))))
for key, rows in sorted(cold.items()):
    print('cold', key, len(rows), *(round(x, 2) for x in (median(rows), min(rows), max(rows))))
