#!/usr/bin/env python3
import argparse
import csv
from io import StringIO
from pathlib import Path
from statistics import median
import subprocess

parser = argparse.ArgumentParser()
for arg in ('baseline', 'arena', 'model', 'fixture_dir', 'output'):
    parser.add_argument(arg, type=Path)
parser.add_argument('--cpu', default='2')
args = parser.parse_args()
variants = {'baseline': args.baseline.resolve(), 'arena': args.arena.resolve()}
fixtures = {
    'chess': ('chess-single.gbnf', 'chess.txt', 81),
    'overlap': ('big-stacks-100.gbnf', 'overlap.txt', 5),
    'postgres': ('postgres_select_fixed.gbnf', 'postgres-valid.sql', 5),
}
args.output.mkdir(parents=True, exist_ok=True)
for name, payload in {
    'chess-single.gbnf': 'root ::= (pawn | nonpawn | castle) [+#]?\n'
                        'pawn ::= ([a-h] "x")? [a-h] [1-8] ("=" [NBKQR])?\n'
                        'nonpawn ::= [NBKQR] [a-h]? [1-8]? "x"? [a-h] [1-8]\n'
                        'castle ::= "O-O" "-O"?\n',
    'chess.txt': 'Nf3',
    'overlap.txt': '0' + 'aaaaaaaaaa0' * 100,
}.items():
    (args.output / name).write_text(payload, encoding='ascii')

def run(variant, grammar, payload, mode, reps, mask, log):
    with log.open('w') as err:
        cmd = ['nice', '-n', '10', 'taskset', '-c', args.cpu, str(variants[variant]),
               str(args.model), str(grammar), str(payload), mode, str(reps), '48', str(mask)]
        res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=err, text=True)
    rows = list(csv.DictReader(StringIO(res.stdout)))
    if len(rows) != reps:
        raise ValueError(f'{variant}: expected {reps} timing rows, got {len(rows)}')
    return rows

def load_masks(path, trace_tokens, vocab_size):
    content = path.read_bytes()
    lines = content.splitlines()
    if trace_tokens < 1 or len(lines) != trace_tokens or not content.endswith(b'\n'):
        raise ValueError(f'{path}: incomplete token-mask trace')
    for i, line in enumerate(lines):
        step, sep, ids = line.partition(b':')
        if not sep or step != str(i).encode('ascii'):
            raise ValueError(f'{path}: invalid mask step {i}')
        tokens = ids.split()
        if not tokens or any(not token.isdigit() for token in tokens):
            raise ValueError(f'{path}: missing or invalid token IDs at step {i}')
        values = [int(token) for token in tokens]
        if values[-1] >= vocab_size or any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError(f'{path}: unordered, duplicate, or out-of-range token IDs at step {i}')
    return content

with (args.output / 'samples.csv').open('w', newline='') as out:
    writer = None
    for fixture, (gfile, tfile, reps) in fixtures.items():
        gram = args.output / gfile if fixture == 'chess' else args.fixture_dir / gfile
        payload = args.fixture_dir / tfile if fixture == 'postgres' else args.output / tfile
        masks = {}
        for variant in variants:
            mask = args.output / f'{fixture}-{variant}.masks'
            row, = run(variant, gram, payload, 'full', 1, mask, args.output / f'{fixture}-{variant}-parity.log')
            masks[variant] = load_masks(mask, int(row['tokens']), int(row['vocab']))
        if masks['baseline'] != masks['arena']:
            raise ValueError(f'Mask mismatch: {fixture}')
        print('mask parity:', fixture, flush=True)
        for mode in ('one', 'full'):
            blocks = {v: [] for v in variants}
            for block in range(6):
                for variant in (list(variants) if block % 2 == 0 else list(reversed(variants))):
                    log = args.output / f'{fixture}-{mode}-{variant}-{block}.log'
                    rows = run(variant, gram, payload, mode, reps, '-', log)[1:]
                    if writer is None:
                        writer = csv.writer(out)
                        writer.writerow(['fixture', 'mode', 'variant', 'block', *rows[0]])
                    for row in rows:
                        writer.writerow([fixture, mode, variant, block, *row.values()])
                    blocks[variant].append(rows)
            def summarize(data):
                a = [median(float(r['apply_us_per_token']) for r in b) for b in data]
                c = [median(float(r['accept_us_per_token']) for r in b) for b in data]
                t = [median(float(r['accept_us_per_token']) + float(r['apply_us_per_token']) for r in b) for b in data]
                return f'apply={median(a):.3f} accept={median(c):.3f} total={median(t):.3f}'
            m = blocks['baseline'][0][0]
            out.flush()
            print(f'{fixture:8} {mode:4} tokens={m["tokens"]} stacks={m["mean_live_stacks"]}/{m["max_live_stacks"]} '
                  f'n={6 * (reps - 1)} per variant | ' + ' | '.join(f'{v}: {summarize(b)}' for v, b in blocks.items()), flush=True)
