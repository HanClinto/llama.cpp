#!/usr/bin/env python3
"""Run the standard grammar replay suite with one or two prebuilt bench-grammar binaries."""

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/grammar'
WORKLOADS = {
    'chess': ('grammars/chess.gbnf', 'chess.txt', ()),
    'big-stacks': ('tests/fixtures/grammar/big-stacks-100.gbnf', 'big-stacks.txt', ('--max-tokens', '48')),
    'postgres': ('tests/fixtures/grammar/postgresql-select.gbnf', 'postgresql-select.sql', ('--max-tokens', '48')),
    'tools-512': (None, None, ('--trigger', '<tool_call>')),
}
TIMERS = ('init_us', 'apply_us_per_token', 'accept_us_per_token')
METRICS = ('cold_init_us', *TIMERS, 'total_us_per_token')


def write_mcp_fixture(out: Path) -> tuple[Path, Path]:
    # Synthetic inventories with shared server, resource, and action prefixes.
    servers = {
        'photoshop': 'adjustments artboards brushes channels colors document exports filters fonts history layers masks paths selections smart_objects text',
        'github': 'actions branches commits issues labels milestones pull_requests releases repositories reviews',
        'filesystem': 'archives directories files links metadata mounts permissions workspaces',
        'gdrive': 'comments documents drives files folders permissions revisions shares',
        'browser': 'downloads forms history pages tabs windows',
        'slack': 'channels messages reactions reminders threads users',
        'postgres': 'columns indexes queries schemas tables views',
        'jira': 'boards issues projects sprints',
    }
    actions = 'create delete get_properties get_property list search update_properties update_property'.split()
    names = [f'mcp__{server}__{resource}_{action}' for server, resources in servers.items()
             for resource in resources.split() for action in actions]
    rules = [f'tool-{i}' for i in range(len(names))]
    start, arguments, end = '<tool_call>\n{"name":"', '","arguments":', '}\n</tool_call>'
    chunks = [' | '.join(rules[i:i + 8]) for i in range(0, len(rules), 8)]
    rows = [f'root ::= {json.dumps(start)} tool {json.dumps(end)}', 'tool ::= (\n    ' + '\n  | '.join(chunks) + '\n)']
    rows.extend(f'{rule} ::= {json.dumps(name + arguments)} args' for rule, name in zip(rules, names))
    query_start, query_end = json.dumps('{"query":"'), json.dumps('"}')
    rows.append(f'args ::= {query_start} [a-z]+ {query_end}')
    grammar, trace = out / 'lazy-mcp-tools-512.gbnf', out / 'lazy-mcp-tools-512.txt'
    grammar.write_bytes(('\n'.join(rows) + '\n').encode('ascii'))
    text = f'I can look that up.\n{start}mcp__photoshop__layers_get_properties{arguments}{{"query":"quarterly"}}{end}'
    trace.write_bytes(text.encode('ascii'))
    return grammar, trace


def replay(command, mode, reps, path, mask=None):
    args = [*command[:4], mode, str(reps), *command[4:]]
    if mask is not None:
        args += ['--mask', str(mask)]
    log = path.with_suffix('.log')
    with path.open('wb') as output, log.open('wb') as errors:
        result = subprocess.run(args, stdout=output, stderr=errors)
    if result.returncode:
        raise ValueError(f'{path.stem}: replay exited {result.returncode}; see {log}')
    with path.open(encoding='ascii', newline='') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ['rep', 'tokens', 'vocab', *TIMERS]:
            raise ValueError(f'{path}: unexpected CSV header')
        shapes, times = set(), []
        for i, row in enumerate(reader):
            if i >= reps or None in row or None in row.values() or int(row['rep']) != i:
                raise ValueError(f'{path}: malformed replay row {i}')
            shapes.add((int(row['tokens']), int(row['vocab'])))
            init, apply, accept = (float(row[key]) for key in TIMERS)
            sample = (init, apply, accept, apply + accept)
            if any(not math.isfinite(t) or t < 0 for t in sample):
                raise ValueError(f'{path}: invalid timing at row {i}')
            times.append(sample)
    if len(times) != reps or len(shapes) != 1 or min(next(iter(shapes))) < 1:
        raise ValueError(f'{path}: inconsistent replay rows')
    return shapes.pop(), times


def mask_row(file, step, vocab):
    line = file.readline(4 * 1024 * 1024 + 1)
    prefix, sep, payload = line.partition(b': ')
    fields = prefix.split()
    if sep and fields == [str(step).encode()]:
        raise ValueError(f'{file.name}: rebuild bench-grammar to include consumed IDs in masks')
    if len(line) > 4 * 1024 * 1024 or not line.endswith(b'\n') or not sep or len(fields) != 2 or fields[0] != str(step).encode():
        raise ValueError(f'{file.name}: invalid mask row {step}')
    token, ids = int(fields[1]), list(map(int, payload.split()))
    if not ids or ids[0] < 0 or ids[-1] >= vocab or any(a >= b for a, b in zip(ids, ids[1:])) or token not in ids:
        raise ValueError(f'{file.name}: invalid token IDs at step {step}')
    return token, ids


def compare_masks(paths, shape, lazy):
    tokens, vocab = shape
    restricted = False
    with ExitStack() as stack:
        files = [stack.enter_context(path.open('rb')) for path in paths]
        for step in range(tokens):
            token, ids = mask_row(files[0], step, vocab)
            if len(files) == 2:
                other_token, other_ids = mask_row(files[1], step, vocab)
                if token != other_token:
                    raise ValueError(f'{paths[1]}: consumed IDs differ at step {step}')
                if ids != other_ids:
                    raise ValueError(f'{paths[1]}: allowed IDs differ at step {step}')
            if lazy and step == 0 and len(ids) != vocab:
                raise ValueError(f'{paths[0]}: lazy replay did not start unrestricted')
            restricted |= len(ids) < vocab
        if any(file.read(1) for file in files) or (lazy and not restricted):
            raise ValueError(f'{paths[0]}: extra mask rows or lazy trigger did not activate')


def describe(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'sha256': digest.hexdigest()}


def report(out, rows, compare):
    lines = ['# Grammar sampler benchmark', '',
             'Exact consumed IDs and masks matched. Cells are before -> after.' if compare else 'Replay validated.',
             'Init is in us; apply, accept and total are in us/token.', '',
             '| Workload | Mode | Tokens | Cold init | Warm init | Apply | Accept | Apply + accept |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    stride = 2 if compare else 1
    for i in range(0, len(rows), stride):
        group = rows[i:i + stride]
        first = group[0]
        cells = [first['fixture'], first['mode'], str(first['tokens'])]
        cells.extend(' -> '.join(f'{row[key]:.3f}' for row in group) for key in METRICS)
        lines.append('| ' + ' | '.join(cells) + ' |')
    markdown = '\n'.join(lines) + '\n'
    (out / 'report.md').write_text(markdown, encoding='utf-8')
    with (out / 'summary.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    bins = {arm: path.resolve(strict=True) for arm, path in (('before', args.before), ('after', args.bench)) if path}
    vocab = args.vocab.resolve(strict=True)
    meta = dict(command=sys.argv, host=platform.platform(), cpu_info=platform.processor() or platform.machine(),
                binaries={arm: describe(path) for arm, path in bins.items()}, vocab=describe(vocab))
    out = args.out.absolute()
    if out.exists():
        raise ValueError(f'output directory already exists: {out}')
    raw = out / 'raw'
    out.mkdir(parents=True)
    raw.mkdir()
    cases: dict[str, tuple[Path, Path, tuple[str, ...]]] = {}
    for name, (grammar, text, flags) in WORKLOADS.items():
        if not args.only or name in args.only:
            paths = (ROOT / grammar, FIXTURES / text) if grammar and text else write_mcp_fixture(out)
            cases[name] = (*paths, flags)
    meta['inputs'] = {name: [describe(grammar), describe(trace)] for name, (grammar, trace, _) in cases.items()}
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    commands = {name: {arm: [str(bin_path), str(vocab), str(grammar), str(trace), *flags] for arm, bin_path in bins.items()}
                for name, (grammar, trace, flags) in cases.items()}
    shapes = {}
    for name, arms in commands.items():
        masks, dimensions = [], set()
        for arm, command in arms.items():
            tag = raw / f'{name}-{arm}-parity'
            mask = tag.with_suffix('.mask')
            shape, _ = replay(command, 'full', 1, tag.with_suffix('.csv'), mask)
            dimensions.add(shape)
            masks.append(mask)
        if len(dimensions) != 1:
            raise ValueError(f'{name}: replay shapes differ')
        shapes[name] = dimensions.pop()
        compare_masks(masks, shapes[name], '--trigger' in cases[name][2])

    rows = []
    for name, arms in commands.items():
        sys.stderr.write(f'Timing {name}\n')
        for mode in ('one', 'full'):
            samples = {arm: [] for arm in arms}
            for block in range(args.blocks):
                for arm in (arms if block % 2 == 0 else reversed(arms)):
                    path = raw / f'{name}-{mode}-{arm}-{block}.csv'
                    shape, times = replay(arms[arm], mode, args.repetitions + 1, path)
                    if shape != shapes[name]:
                        raise ValueError(f'{path}: replay shape changed after parity check')
                    samples[arm].append((times[0][0], *(median(column) for column in zip(*times[1:]))))
            tokens, size = shapes[name]
            for arm, blocks in samples.items():
                rows.append(dict(fixture=name, mode=mode, arm=arm, tokens=tokens, vocab=size,
                                 **dict(zip(METRICS, map(median, zip(*blocks))))))
    report(out, rows, len(bins) == 2)
    if args.output == 'jsonl':
        for row in rows:
            sys.stdout.write(json.dumps(row) + '\n')
    elif args.output == 'json':
        sys.stdout.write(json.dumps(rows, indent=2) + '\n')
    else:
        filename = 'report.md' if args.output == 'md' else 'summary.csv'
        sys.stdout.write((out / filename).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bench', type=Path, help='Path to the candidate bench-grammar executable')
    parser.add_argument('--before', type=Path, help='Path to a baseline bench-grammar executable')
    parser.add_argument('--vocab', type=Path, default=ROOT / 'models/ggml-vocab-llama-bpe.gguf')
    parser.add_argument('--only', action='append', choices=WORKLOADS)
    parser.add_argument('--out', type=Path, default=Path('build-grammar-bench-results'), help='New directory for reports and raw data')
    parser.add_argument('--blocks', type=int, default=4, help='Fresh process blocks per mode (default: 4)')
    parser.add_argument('-r', '--repetitions', type=int, default=5, help='Measured replays per process after the cold replay (default: 5)')
    parser.add_argument('-o', '--output', choices=('md', 'csv', 'json', 'jsonl'), default='md', help='Stdout format (default: md)')
    args = parser.parse_args()
    if args.blocks < 2 or not 1 <= args.repetitions <= 2147483646:
        parser.error('need at least two blocks and 1 to 2147483646 measured replays per process')
    try:
        run(args)
    except FileExistsError as exc:
        parser.exit(1, f'bench-grammar: output already exists: {exc.filename}\n')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'bench-grammar: {exc}\n')


if __name__ == '__main__':
    main()
