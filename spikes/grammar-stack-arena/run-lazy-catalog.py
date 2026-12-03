#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('model', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('binaries', type=Path, nargs='+')
parser.add_argument('--cpu', default='3')
a = parser.parse_args()
a.output.mkdir(parents=True, exist_ok=True)

domains = 'calendar contacts files issues mail notes orders reports repositories sessions sheets tasks teams tickets users vault'.split()
actions = 'archive create delete get list search update validate'.split()
names = [f'{domain}_{action}' for domain in domains for action in actions]
selected = 'files_search'
trigger = '<tool_call>'
opening = trigger + '\n{"name":"'
closing = '}\n</tool_call>'
name_tail = '","arguments":'
head = 'I can look that up.\n' + opening
suffix = '","arguments":{"query":"quarterly"}}\n</tool_call>'
trace = head + selected + suffix
name_start = len(head)
name_end = name_start + len(selected)
arg_start = name_end + suffix.index('{')
arg_end = trace.rindex('}')

grammar = a.output / 'catalog.gbnf'
input_path = a.output / 'catalog.txt'
literal = json.dumps
choices = [f'tool-{i}' for i in range(len(names))]
grammar.write_text(f'root ::= {literal(opening)} tool {literal(closing)}\n'
                   + 'tool ::= ' + ' | '.join(choices) + '\n'
                   + ''.join(f'{rule} ::= {literal(name + name_tail)} args\n' for rule, name in zip(choices, names))
                   + 'args ::= ' + literal('{"query":"') + ' [a-z]+ ' + literal('"}') + '\n', encoding='ascii')
input_path.write_text(trace, encoding='ascii', newline='\n')


def phase(row):
    lo, hi = int(row['begin_byte']), int(row['end_byte'])
    if row['awaiting_trigger'] == '1':
        return 'pre/trigger'
    if lo < name_end and hi > name_start:
        return 'tool name'
    if lo < arg_end and hi > arg_start:
        return 'arguments'
    return 'envelope'


def run(binary, mode, reps, tag, mask):
    steps = a.output / f'{tag}.csv'
    with (a.output / f'{tag}.log').open('w') as log:
        cmd = ['nice', '-n', '10', 'taskset', '-c', a.cpu, str(binary.resolve()), str(a.model), str(grammar),
               str(input_path), mode, str(reps), '128', str(mask), trigger, str(steps)]
        subprocess.run(cmd, check=True, stdout=log, stderr=log)
    with steps.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or int(rows[-1]['end_byte']) != len(trace) or len(rows) != reps * (1 + int(rows[-1]['step'])):
        raise ValueError(f'bad trace: {tag}')
    if len({phase(row) for row in rows}) != 4:
        raise ValueError(f'missing phase: {tag}')
    return rows

binaries = a.binaries
masks = []
for b in binaries:
    path = a.output / f'{b.name}.masks'
    rows = run(b, 'full', 1, b.name + '-parity', path)
    raw = path.read_bytes()
    lines = raw.splitlines()
    if len(lines) != len(rows) or any(not ln.startswith(f'{i}: '.encode()) for i, ln in enumerate(lines)):
        raise ValueError(f'Incomplete mask trace: {b.name}')
    masks.append(raw)
if any(m != masks[0] for m in masks[1:]):
    raise ValueError('Tool catalog mask parity failure')
print(f'{len(names)} tools, {len(rows)} tokens, exact full mask parity', flush=True)
for mode in ('one', 'full'):
    totals = {b.name: [] for b in binaries}
    for block in range(4):
        for b in (binaries if block % 2 == 0 else binaries[::-1]):
            rows = run(b, mode, 9, f'{b.name}-{mode}-{block}', '-')
            totals[b.name].extend(r for r in rows if int(r['rep']) > 0)
    for variant, samples in totals.items():
        print(mode, variant)
        for p in ('pre/trigger', 'envelope', 'tool name', 'arguments'):
            rows = [r for r in samples if phase(r) == p]
            apply = sum(float(r['apply_us']) for r in rows) / 32
            accept = sum(float(r['accept_us']) for r in rows) / 32
            print(f'  {p:<12} tokens={len(rows)//32:2d} max_stacks={max(int(r["live_stacks"]) for r in rows):3d}'
                  f' apply={apply:9.2f} accept={accept:8.2f} us/trace')
        rows = samples[:len(samples)//32]
        for r in rows:
            if phase(r) != 'tool name': continue
            step = r['step']
            piece = trace[int(r['begin_byte']):int(r['end_byte'])]
            reps = [float(x['apply_us']) for x in samples if x['step'] == step]
            print(f'    name token {piece!r:15} stacks={r["live_stacks"]:>3} apply p50={median(reps):.2f} us')
