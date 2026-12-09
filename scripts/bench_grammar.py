#!/usr/bin/env python3
"""Build and run the standard grammar sampler benchmark, optionally against a baseline."""

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import ntpath
import os
from pathlib import Path
import platform
import posixpath
import re
import shutil
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/grammar'
GRAMMARS = ROOT / 'grammars'
WORKLOADS = {
    'chess': ('Chess', GRAMMARS / 'chess.gbnf', FIXTURES / 'chess.txt', []),
    'big-stacks': ('Big Stacks', FIXTURES / 'big-stacks-100.gbnf', FIXTURES / 'big-stacks.txt', ['--max-tokens', '48']),
    'postgres': ('PostgreSQL SELECT', GRAMMARS / 'postgresql-select.gbnf', FIXTURES / 'postgresql-select.sql', ['--max-tokens', '48']),
    'sqlite': ('SQLite SELECT', GRAMMARS / 'sqlite-select.gbnf', FIXTURES / 'sqlite-select.sql', ['--max-tokens', '48']),
    'tools-128': ('128 lazy tools', FIXTURES / 'lazy-tools-128.gbnf', FIXTURES / 'lazy-tools-128.txt', ['--trigger', '<tool_call>']),
    'tools-512': ('512 MCP-style lazy tools', FIXTURES / 'lazy-mcp-tools-512.gbnf', FIXTURES / 'lazy-mcp-tools-512.txt', ['--trigger', '<tool_call>']),
}
TIMERS = ('init_us', 'apply_us_per_token', 'accept_us_per_token')
METRICS = ('cold_init_us', *TIMERS, 'total_us_per_token')
VOCAB_SNAPSHOT = 'inputs/vocab.gguf'
WORKLOAD_INPUTS = ('grammar', 'trace')
SCHEMA = 2
MAX_INT = 2**31 - 1
MAX_MASK_ROW_BYTES = 4 * 1024 * 1024
STATIC = 'static'
PREBUILT = 'prebuilt (unverified)'
COMPILER_ARG1 = r'CMAKE_(?:C|CXX)_COMPILER_ARG1'


def build(source, directory):
    for phase, cmd in (
        ('configure', ['cmake', '-S', str(source), '-B', str(directory), '-DCMAKE_BUILD_TYPE=Release',
                       '-DBUILD_SHARED_LIBS=OFF', '-DGGML_BACKEND_DL=OFF',
                       '-DLLAMA_BUILD_TESTS=ON', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_TOOLS=OFF',
                       '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_LLGUIDANCE=OFF',
                       '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF']),
        ('build', ['cmake', '--build', str(directory), '--config', 'Release', '--target', 'bench-grammar']),
    ):
        log = directory.parent / f'{directory.name}-{phase}.log'
        sys.stderr.write(f'{phase.capitalize()} {directory.name}; see {log}\n')
        sys.stderr.flush()
        with log.open('w', encoding='utf-8') as file:
            file.write(json.dumps(cmd) + '\n')
            file.flush()
            result = subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f'{phase} failed ({result.returncode}); see {log}')
    return build_binary(directory)


def build_binary(directory):
    for bin_dir in (directory / 'bin/Release', directory / 'bin'):
        for name in ('bench-grammar', 'bench-grammar.exe'):
            path = bin_dir / name
            if path.is_file():
                return path
    raise ValueError(f'bench-grammar not found after building {directory}')


def measure(cmd, raw, tag, reps):
    path, log = raw / f'{tag}.csv', raw / f'{tag}.log'
    with path.open('wb') as output, log.open('wb') as errors:
        result = subprocess.run(cmd, stdout=output, stderr=errors)
    if result.returncode:
        raise ValueError(f'{tag}: replay failed ({result.returncode}); see {log}')
    return read_samples(path, reps)


def read_samples(path, reps):
    times, shapes = [], set()
    with path.open(encoding='ascii', newline='') as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != ['rep', 'tokens', 'vocab', *TIMERS]:
            raise ValueError(f'{path}: unexpected benchmark CSV header')
        for index, row in enumerate(rows):
            if None in row or None in row.values() or int(row['rep']) != index or index >= reps:
                raise ValueError(f'{path}: malformed or unexpected row {index}')
            shapes.add((int(row['tokens']), int(row['vocab'])))
            init, apply, accept = (float(row[key]) for key in TIMERS)
            if any(not math.isfinite(n) or n < 0 for n in (init, apply, accept, apply + accept)):
                raise ValueError(f'{path}: invalid timer')
            times.append((init, apply, accept, apply + accept))
    if len(times) != reps or len(shapes) != 1 or not all(1 <= n <= MAX_INT for n in next(iter(shapes))):
        raise ValueError(f'{path}: inconsistent replay rows or shape')
    return next(iter(shapes)), times


def summarize(name, mode, shape, timings, meta, omission=None):
    blocks = {
        arm: [(times[0][0], *(median(col) for col in zip(*times[1:]))) for times in processes]
        for arm, processes in timings.items()
    }
    ratios = []
    compare = meta['comparison'] == 'interleaved'
    if compare and not omission:
        ratios = [a[-1] / b[-1] for a, b in zip(blocks['before'], blocks['after']) if a[-1] and b[-1]]
    rows = []
    for arm, processes in timings.items():
        info = meta['builds'][arm]
        samples = [sample for times in processes for sample in times[1:]]
        rows.append(dict(fixture=name, mode=mode, arm=arm, tokens=shape[0], vocab=shape[1],
                         cpu_info=meta['cpu_info'], test_time=meta['test_time'], comparison=meta['comparison'],
                         build_commit=info['build_commit'], build_dirty=info['build_dirty'], build_kind=info['build_kind'],
                         samples=len(samples), mask_parity='match' if compare else 'single', speedup_omitted=omission,
                         **dict(zip(METRICS, map(median, zip(*blocks[arm])))),
                         samples_cold_init_us=[block[0] for block in blocks[arm]], paired_block_speedups=ratios,
                         **{f'samples_{key}': list(values) for key, values in zip(METRICS[1:], zip(*samples))}))
    return rows


def read_mask_row(file, step, vocab):
    # At most one line of decimal int32 token IDs, plus the step and consumed ID.
    limit = min(MAX_MASK_ROW_BYTES, 11 * (vocab + 2) + 2)
    line = file.readline(limit + 1)
    if len(line) > limit:
        raise ValueError(f'{file.name}: mask row exceeds {limit} bytes at step {step}')
    prefix, sep, payload = line.partition(b': ')
    keys = prefix.split()
    if sep and keys == [str(step).encode()]:
        raise ValueError(f'{file.name}: legacy mask has no replay token IDs; rebuild with the current bench-grammar driver')
    if not line.endswith(b'\n') or not sep or len(keys) != 2 or keys[0] != str(step).encode() or not decimal_id(keys[1]):
        raise ValueError(f'{file.name}: malformed or missing mask at step {step}')
    replay_token = int(keys[1])
    fields = payload.split()
    if len(fields) > vocab or not all(map(decimal_id, fields)):
        raise ValueError(f'{file.name}: malformed mask at step {step}')
    ids = list(map(int, fields))
    if not ids or ids[0] < 0 or ids[-1] >= vocab or any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError(f'{file.name}: malformed mask at step {step}')
    if replay_token not in ids:
        raise ValueError(f'{file.name}: replay token not in mask at step {step}')
    return replay_token, ids


def decimal_id(field):
    return len(field) <= 10 and field.isdigit()


def compare_masks(paths, shape, lazy):
    tokens, vocab = shape
    restricted = False
    with ExitStack() as stack:
        files = [stack.enter_context(path.open('rb')) for path in paths]
        for step in range(tokens):
            token, ids = read_mask_row(files[0], step, vocab)
            for file in files[1:]:
                other_token, other_ids = read_mask_row(file, step, vocab)
                if token != other_token:
                    raise ValueError(f'{file.name}: replay token IDs differ at step {step}: {token} != {other_token}')
                if ids != other_ids:
                    raise ValueError(f'{file.name}: allowed-token masks differ at step {step}')
            if lazy and step == 0 and len(ids) != vocab:
                raise ValueError(f'{files[0].name}: lazy mask did not start unrestricted')
            restricted |= len(ids) < vocab
        for file in files:
            if file.read(1):
                raise ValueError(f'{file.name}: expected exactly {tokens} mask rows')
        if lazy and not restricted:
            raise ValueError(f'{files[0].name}: lazy mask did not become restricted')


def fingerprint(path, relative_to=None):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': path.relative_to(relative_to).as_posix() if relative_to else str(path), 'sha256': digest.hexdigest()}


def verify_receipt(root, path, receipt):
    if fingerprint(path, root) != receipt:
        raise ValueError(f'{path}: receipt does not match the run manifest')
    return path


def workload_snapshot(name, kind):
    return f'inputs/{name}.{kind}'


def static_build_info(out, arm, source):
    directory = out / f'build-{arm}'
    cache = directory / 'CMakeCache.txt'
    settings, ggml_flags = {}, {}
    for line in cache.read_text(encoding='utf-8').splitlines():
        field, sep, value = line.partition('=')
        if sep and ':' in field and not field.startswith(('//', '#')):
            key, kind = field.split(':', 1)
            settings[key] = value
            if key.startswith('GGML_') and kind == 'BOOL':
                ggml_flags[key] = value
    configs = settings.get('CMAKE_CONFIGURATION_TYPES', settings.get('CMAKE_BUILD_TYPE', '')).split(';')
    if 'Release' not in configs or any(settings.get(key) != 'OFF' for key in ('BUILD_SHARED_LIBS', 'GGML_BACKEND_DL')):
        raise ValueError(f'{cache}: expected a Release static build with dynamic backends disabled')
    # Hooks, launchers, and compiler arguments can change the build without changing the cached flags.
    override_pattern = (r'CMAKE_(TOOLCHAIN_FILE|PROJECT(?:_.*)?_INCLUDE(?:_BEFORE)?|PROJECT_TOP_LEVEL_INCLUDES|'
                        r'USER_MAKE_RULES_OVERRIDE(?:_.*)?|\w+_(?:COMPILER|LINKER)_LAUNCHER)|' + COMPILER_ARG1)
    overrides = {key for key, value in settings.items() if value and re.fullmatch(override_pattern, key)}
    records = []
    system_files = list((directory / 'CMakeFiles').glob('*/CMakeSystem.cmake'))
    compiler = {}
    if len(system_files) == 1:
        system, = system_files
        for path in (system, system.with_name('CMakeCCompiler.cmake'), system.with_name('CMakeCXXCompiler.cmake')):
            if path.is_file():
                records.append(fingerprint(path, out))
                text = path.read_text(encoding='utf-8')
                if path == system and re.search(r'^include\(', text, re.M):
                    overrides.add('CMAKE_TOOLCHAIN_FILE')
                compiler.update(re.findall(r'^set\((CMAKE_\w+) "([^"\r\n]*)"\)$', text, re.M))
                overrides.update(re.findall(rf'^set\(({COMPILER_ARG1}) "(?!"\)$)', text, re.M))

    # Compare paths using the build host's syntax, not the analysis host's filesystem.
    origin = compiler.get('CMAKE_HOST_SYSTEM_NAME')
    cache_source = settings.get('CMAKE_HOME_DIRECTORY', '')
    path_ops = ntpath if origin == 'Windows' or (not origin and ntpath.splitdrive(cache_source)[0]) else posixpath
    if not source or not cache_source or path_ops.normcase(path_ops.normpath(source)) != path_ops.normcase(path_ops.normpath(cache_source)):
        raise ValueError(f'{cache}: source does not match CMAKE_HOME_DIRECTORY')

    compiler_paths = {}
    for lang in ('C', 'CXX'):
        path = compiler.get(f'CMAKE_{lang}_COMPILER', '')
        if path_ops.isabs(path) and (path_ops is posixpath or ntpath.splitdrive(path)[0]):
            compiler_paths[lang] = path_ops.normcase(path_ops.normpath(path))
    signature = build_signature(settings, compiler, ggml_flags)
    return dict(build_kind=STATIC, build_config='Release', cmake_cache=fingerprint(cache, out),
                cmake_records=records, cmake_overrides=sorted(overrides), build_signature=signature, compiler_paths=compiler_paths,
                binary=fingerprint(build_binary(directory), out))


def build_signature(settings, compiler, ggml_flags):
    system = compiler.get('CMAKE_SYSTEM_NAME')
    keys = ('CMAKE_OSX_ARCHITECTURES', 'CMAKE_OSX_DEPLOYMENT_TARGET', 'CMAKE_GENERATOR_PLATFORM', 'CMAKE_GENERATOR_TOOLSET',
            'CMAKE_MSVC_RUNTIME_LIBRARY', 'CMAKE_INTERPROCEDURAL_OPTIMIZATION', 'CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE',
            'CMAKE_EXE_LINKER_FLAGS', 'CMAKE_EXE_LINKER_FLAGS_RELEASE', 'GGML_CPU_ARM_ARCH', 'GGML_CPU_POWERPC_CPUTYPE',
            'GGML_OPENMP_ENABLED')
    flags = {key: settings.get(key, '') for key in keys}
    flags.update(ggml_flags)
    toolchain = {}
    for lang in ('C', 'CXX'):
        prefix = f'CMAKE_{lang}_'
        arch = (settings.get('CMAKE_OSX_ARCHITECTURES') or compiler.get(prefix + 'COMPILER_ARCHITECTURE_ID')
                or settings.get(prefix + 'COMPILER_TARGET') or settings.get('CMAKE_GENERATOR_PLATFORM'))
        if not arch and system != 'Windows':
            arch = compiler.get('CMAKE_SYSTEM_PROCESSOR')
        toolchain[lang] = dict(arch=arch, compiler_id=compiler.get(prefix + 'COMPILER_ID'),
                               compiler_version=compiler.get(prefix + 'COMPILER_VERSION'),
                               pointer_bytes=compiler.get(prefix + 'SIZEOF_DATA_PTR'),
                               flags=settings.get(prefix + 'FLAGS'), release_flags=settings.get(prefix + 'FLAGS_RELEASE'))
        if not system or not all(value is not None for value in toolchain[lang].values()) or not all(
                toolchain[lang][key] for key in ('arch', 'compiler_id', 'compiler_version', 'pointer_bytes')):
            return None
    return dict(system=system, toolchain=toolchain, flags=flags)


def speedup_omission(builds):
    if any(info['build_kind'] != STATIC for info in builds.values()):
        return 'prebuilt sampler library identity was not verified'
    if any(re.fullmatch(COMPILER_ARG1, key) for info in builds.values() for key in info.get('cmake_overrides', ())):
        return 'CMake compiler arguments were not verified'
    if any(info.get('cmake_overrides') for info in builds.values()):
        return 'custom CMake toolchain, project hooks, or compiler/linker launchers were not verified'
    before, after = (builds[arm]['build_signature'] for arm in ('before', 'after'))
    if before is None or after is None:
        return 'static build settings are unknown'
    if before != after:
        return 'static build settings differ'
    paths_before, paths_after = (builds[arm]['compiler_paths'] for arm in ('before', 'after'))
    if any(set(paths) != {'C', 'CXX'} for paths in (paths_before, paths_after)):
        return 'CMake compiler executable paths are unknown'
    if paths_before != paths_after:
        return 'CMake compiler executable paths differ'
    return None


def validate_saved_build(path, info):
    if info['build_kind'] == STATIC:
        if 'cmake_cache' not in info or not (path / 'build-after/CMakeCache.txt').is_file():
            raise ValueError(f'{path}: missing static build evidence')
        actual = static_build_info(path, 'after', info['source'])
        # Older schema-2 runs may omit derived toolchain evidence.
        for key in ('cmake_overrides', 'compiler_paths'):
            actual.pop(key)
        if any(info.get(key) != value for key, value in actual.items()):
            raise ValueError(f'{path}: static build artifacts do not match the run manifest')
    elif info['build_kind'] != PREBUILT or any(info[key] is not None for key in ('source', 'build_commit', 'build_dirty')):
        raise ValueError(f'{path}: invalid prebuilt build identity')
    else:
        binary = info.get('binary')
        if not isinstance(binary, dict):
            raise ValueError(f'{path}: invalid prebuilt binary fingerprint')
        driver, digest = binary.get('path'), binary.get('sha256')
        if not isinstance(driver, str) or not driver.strip() or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', digest):
            raise ValueError(f'{path}: invalid prebuilt binary fingerprint')


def source_info(source):
    if source is None:
        return dict(source=None, build_commit=None, build_dirty=None)

    def git(*args):
        executable = shutil.which('git')
        if not executable:
            return None
        try:
            result = subprocess.run([executable, '-C', str(source), *args], capture_output=True,
                                    text=True, encoding='utf-8', errors='replace')
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None
    root = git('rev-parse', '--show-toplevel')
    commit, dirty = None, None
    if root and Path(root).resolve() == source:
        commit = git('rev-parse', 'HEAD')
        status = git('status', '--porcelain', '--untracked-files=normal')
        dirty = None if status is None else bool(status)
    return dict(source=str(source), build_commit=commit, build_dirty=dirty)


def allowed_cpus():
    if hasattr(os, 'sched_getaffinity'):
        return sorted(os.sched_getaffinity(0))
    if sys.platform == 'win32':
        import ctypes

        kernel = ctypes.WinDLL('kernel32')
        # The affinity mask cannot describe a process spanning processor groups.
        if kernel.GetActiveProcessorGroupCount() == 1:
            process, system = ctypes.c_size_t(), ctypes.c_size_t()
            if kernel.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(process), ctypes.byref(system)):
                return [cpu for cpu in range(process.value.bit_length()) if process.value & (1 << cpu)]
    return None


def hardware():
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path('/proc/cpuinfo')
    if sys.platform.startswith('linux') and cpuinfo.is_file():
        with cpuinfo.open(encoding='utf-8', errors='replace') as file:
            for line in file:
                name, sep, value = line.partition(':')
                if sep and name.strip() == 'model name':
                    cpu = value.strip()
                    break
    return dict(cpu_info=cpu, os=platform.platform(), cpu_count=os.cpu_count(), allowed_cpus=allowed_cpus())


def input_file(path):
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'expected a file: {path}')
    return path


def executable(path):
    path = input_file(path)
    if sys.platform == 'win32':
        import ctypes

        get_binary_type = ctypes.WinDLL('kernel32').GetBinaryTypeW
        get_binary_type.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
        binary_type = ctypes.c_ulong()
        valid = get_binary_type(str(path), ctypes.byref(binary_type)) and binary_type.value in (0, 6)  # Win32 or Win64
    else:
        valid = os.access(path, os.X_OK)
    if not valid:
        raise ValueError(f'not an executable: {path}')
    try:
        probe = subprocess.run([str(path), '--help'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
    except OSError as exc:
        raise ValueError(f'not an executable: {path} ({exc})') from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f'{path}: bench-grammar --help timed out') from exc
    if probe.returncode or b'VOCAB_GGUF GRAMMAR INPUT {one|full} REPS' not in probe.stdout or b'--mask' not in probe.stdout:
        raise ValueError(f'{path}: expected bench-grammar --help; rebuild with the current bench-grammar driver')
    return path


def new_output(path):
    out = path.absolute()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(f'output directory already exists: {out}') from exc
    return out


def report(rows, meta, compare, saved):
    labels = ['Workload', 'Tokens', 'Mode', 'Cold init (us)', 'Warm init (us)', 'Apply (us/token)', 'Accept (us/token)', 'Total (us/token)']
    omission = rows[0]['speedup_omitted']
    speedup = compare and not saved and not omission
    if speedup:
        labels.append('Speedup')

    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'

    lines = ['# Grammar sampler benchmark', '', f'CPU: {meta["cpu_info"]}. Vocabulary: {rows[0]["vocab"]:,} tokens.',
             f'{meta["blocks"]} process blocks, {meta["reps_including_warmup"] - 1} warm replays per block.',
             'Cold init is first sampler construction after vocab load, not process startup. Total is apply + accept.']
    for arm in dict.fromkeys(row['arm'] for row in rows):
        row = next(row for row in rows if row['arm'] == arm)
        state = 'unknown' if row['build_dirty'] is None else ('dirty' if row['build_dirty'] else 'clean')
        lines.append(f'{arm}: `{row["build_commit"] or "unknown revision"}` ({state}; {row["build_kind"]}).')
    if compare:
        lines.append('Cells show before -> after. Exact replay IDs and allowed-token masks matched.')
        if saved:
            lines.append('Saved runs were not interleaved; system load and clocks may differ.')
        if omission:
            lines.append(f'Speedup omitted: {omission}.')
        elif speedup:
            lines.append('Parentheses show observed paired-block spread, not a confidence interval.')
    lines.extend(['', line(labels), line(['---'] * 3 + ['---:'] * (len(labels) - 3))])
    stride = 2 if compare else 1
    for index in range(0, len(rows), stride):
        group = rows[index:index + stride]
        base = group[0]
        cells = [WORKLOADS[base['fixture']][0], base['tokens'], base['mode']]
        cells.extend(' -> '.join(f'{arm[key]:,.3f}' for arm in group) for key in METRICS)
        if speedup:
            a, b = (arm['total_us_per_token'] for arm in group)
            text = f'{a / b:.2f}x' if a and b else 'n/a'
            ratios = group[-1].get('paired_block_speedups', [])
            if ratios:
                text += f' ({min(ratios):.2f}-{max(ratios):.2f}x)'
            cells.append(text)
        lines.append(line(cells))
    return '\n'.join(lines) + '\n'


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def emit(out, rows, meta, output, compare=False, saved=False):
    dump(out / 'summary.json', rows)
    columns = [key for key, value in rows[0].items() if not isinstance(value, list)]
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    markdown = report(rows, meta, compare, saved)
    (out / 'report.md').write_text(markdown, encoding='utf-8')
    if output == 'jsonl':
        for row in rows:
            sys.stdout.write(json.dumps(row, allow_nan=False) + '\n')
    else:
        filename = {'md': 'report.md', 'csv': 'summary.csv', 'json': 'summary.json'}[output]
        with (out / filename).open(encoding='utf-8') as file:
            shutil.copyfileobj(file, sys.stdout)
    sys.stderr.write(f'Artifacts: {out}\n')


def run(args):
    vocab = input_file(args.vocab)
    names = [name for name in WORKLOADS if not args.only or name in args.only]
    bins = {arm: executable(path) for arm, path in (('before', args.before), ('after', args.after)) if path}
    sources = {}
    if args.before_source:
        source = input_file(args.before_source / 'CMakeLists.txt').parent
        if not (source / 'tests/bench-grammar.cpp').is_file():
            raise ValueError(f'{source}: missing tests/bench-grammar.cpp; build the current driver against the older libraries '
                             'and pass the executable with --before')
        sources['before'] = source
    if not args.after:
        sources['after'] = ROOT
    if sources and not shutil.which('cmake'):
        raise ValueError('CMake is required to build bench-grammar; install CMake or supply prebuilt executables')
    arms = [arm for arm in ('before', 'after') if arm in sources or arm in bins]
    builds = {arm: source_info(sources.get(arm)) for arm in arms}
    telemetry = input_file(args.telemetry) if args.telemetry else None
    workload_paths = {}
    for name in names:
        _, grammar, trace, options = WORKLOADS[name]
        workload_paths[name] = (input_file(grammar), input_file(trace), options)
    out = new_output(args.out)
    raw = out / 'raw'
    raw.mkdir()
    (out / 'inputs').mkdir()

    def snapshot(source, filename):
        path = out / filename
        shutil.copyfile(source, path)
        return fingerprint(path, out)

    vocab_info = snapshot(vocab, VOCAB_SNAPSHOT)
    inputs = {}
    for name, (grammar, trace, options) in workload_paths.items():
        snapshots = {kind: snapshot(path, workload_snapshot(name, kind))
                     for kind, path in zip(WORKLOAD_INPUTS, (grammar, trace))}
        inputs[name] = dict(options=options, **snapshots)
    for arm in arms:
        if arm in sources:
            build_dir = out / f'build-{arm}'
            bins[arm] = build(sources[arm], build_dir)
            builds[arm].update(static_build_info(out, arm, builds[arm]['source']))
        else:
            builds[arm].update(build_kind=PREBUILT, binary=fingerprint(bins[arm]))
    affinity = ['taskset', '-c', str(args.cpu)] if args.cpu is not None else []
    compare = len(arms) == 2
    omission = speedup_omission(builds) if compare else None
    receipts = {}
    metadata = dict(schema=SCHEMA, command=sys.argv, cwd=os.getcwd(), **hardware(),
                    comparison='interleaved' if compare else 'standalone',
                    test_time=datetime.now(timezone.utc).isoformat(), vocab=vocab_info, builds=builds,
                    blocks=args.blocks, reps_including_warmup=args.reps, cpu=args.cpu,
                    telemetry=None, inputs=inputs, receipts=receipts)

    def record(path):
        receipt = fingerprint(path, out)
        receipts[receipt['path']] = receipt

    def replay(name, arm):
        return [*affinity, str(bins[arm]), str(out / VOCAB_SNAPSHOT),
                *(str(out / workload_snapshot(name, kind)) for kind in WORKLOAD_INPUTS)]

    expected = {}
    for name in names:
        options = inputs[name]['options']
        paths, shapes = [], []
        for arm in arms:
            tag = f'{name}-{arm}-parity'
            path = raw / f'{tag}.mask'
            shape, _ = measure([*replay(name, arm), 'full', '1', *options, '--mask', str(path)], raw, tag, 1)
            paths.append(path)
            shapes.append(shape)
        if len(set(shapes)) != 1:
            raise ValueError(f'{name}: replay shapes differ: {shapes}')
        expected[name] = shapes[0]
        compare_masks(paths, expected[name], '--trigger' in options)
        for path in paths:
            record(path)
            record(path.with_suffix('.csv'))

    rows = []
    for name in names:
        sys.stderr.write(f'Timing {name}\n')
        sys.stderr.flush()
        options = inputs[name]['options']
        for mode in ('one', 'full'):
            timings = {arm: [] for arm in arms}
            for block in range(args.blocks):
                for arm in (arms if block % 2 == 0 else reversed(arms)):
                    cmd = [*replay(name, arm), mode, str(args.reps), *options]
                    tag = f'{name}-{mode}-{arm}-{block}'
                    shape, times = measure(cmd, raw, tag, args.reps)
                    if shape != expected[name]:
                        raise ValueError(f'{tag}: expected replay shape {expected[name]}; got {shape}')
                    record(raw / f'{tag}.csv')
                    timings[arm].append(times)
            rows.extend(summarize(name, mode, expected[name], timings, metadata, omission))
    if telemetry:
        sidecar = out / 'telemetry.jsonl'
        shutil.copyfile(telemetry, sidecar)
        metadata['telemetry'] = fingerprint(sidecar, out)
    emit(out, rows, metadata, args.output, compare=compare)
    dump(out / 'run.json.tmp', metadata)
    (out / 'run.json.tmp').replace(out / 'run.json')


def compare_runs(args):
    paths = [path.resolve(strict=True) for path in args.compare_runs]
    meta = [json.loads((path / 'run.json').read_text(encoding='utf-8')) for path in paths]
    for path, item in zip(paths, meta):
        if (not isinstance(item, dict) or item.get('schema') != SCHEMA or item.get('comparison') != 'standalone'
                or set(item.get('builds', {})) != {'after'}):
            raise ValueError('compare-runs requires two standalone runs with the current schema')
        if not all(type(item[key]) is int and 2 <= item[key] <= MAX_INT for key in ('blocks', 'reps_including_warmup')):
            raise ValueError('saved runs have invalid block or repetition counts')
        if not isinstance(item.get('receipts'), dict):
            raise ValueError(f'{path}: missing replay receipts')
        validate_saved_build(path, item['builds']['after'])
        verify_receipt(path, path / VOCAB_SNAPSHOT, item['vocab'])
        if item['telemetry'] is not None:
            verify_receipt(path, path / 'telemetry.jsonl', item['telemetry'])
    a, b = meta
    omission = 'effective build settings were not verified across saved runs'
    for key in ('cpu_info', 'os', 'cpu_count', 'allowed_cpus', 'blocks', 'reps_including_warmup', 'cpu'):
        if a[key] != b[key]:
            raise ValueError(f'saved runs differ in {key}')
    if a['vocab']['sha256'] != b['vocab']['sha256'] or set(a['inputs']) != set(b['inputs']):
        raise ValueError('saved runs use different vocabularies or workloads')
    rows = []
    names = [name for name in WORKLOADS if name in a['inputs']]
    if not names or set(names) != set(a['inputs']):
        raise ValueError('saved runs need known workloads')

    def receipt(path, item, filename):
        key = f'raw/{filename}'
        return verify_receipt(path, path / key, item['receipts'].get(key))

    reconstructed = [[], []]
    for name in names:
        first, second = (item['inputs'][name] for item in meta)
        options = WORKLOADS[name][3]
        if any(item.get('options') != options for item in (first, second)):
            raise ValueError(f'{name}: saved replay options do not match the workload')
        if any(first[k]['sha256'] != second[k]['sha256'] for k in WORKLOAD_INPUTS):
            raise ValueError(f'{name}: saved runs use different inputs')
        for path, item in zip(paths, (first, second)):
            for kind in WORKLOAD_INPUTS:
                verify_receipt(path, path / workload_snapshot(name, kind), item[kind])
        shape, other_shape = (read_samples(receipt(path, item, f'{name}-after-parity.csv'), 1)[0]
                              for path, item in zip(paths, meta))
        if shape != other_shape:
            raise ValueError(f'{name}: saved replay shapes differ')
        compare_masks([receipt(path, item, f'{name}-after-parity.mask') for path, item in zip(paths, meta)],
                      shape, '--trigger' in options)
        for mode in ('one', 'full'):
            for arm, path, item, record in zip(('before', 'after'), paths, meta, reconstructed):
                blocks = []
                for block in range(item['blocks']):
                    sample = receipt(path, item, f'{name}-{mode}-after-{block}.csv')
                    sample_shape, times = read_samples(sample, item['reps_including_warmup'])
                    if sample_shape != shape:
                        raise ValueError(f'{sample}: expected replay shape {shape}; got {sample_shape}')
                    blocks.append(times)
                row, = summarize(name, mode, shape, {'after': blocks}, item)
                record.append(row)
                rows.append(dict(row, arm=arm, mask_parity='match', comparison='saved', speedup_omitted=omission))
    for path, record in zip(paths, reconstructed):
        if json.loads((path / 'summary.json').read_text(encoding='utf-8')) != record:
            raise ValueError(f'{path}: summary does not match the run manifest and raw samples')
    out = new_output(args.out)
    dump(out / 'run.json', dict(schema=SCHEMA, comparison='saved', saved_runs=[fingerprint(path / 'run.json') for path in paths]))
    emit(out, rows, a, args.output, compare=True, saved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument('--before', type=Path, help='Use a trusted prebuilt baseline bench-grammar (timings only)')
    baseline.add_argument('--before-source', type=Path, help='Build the baseline from a trusted checkout containing bench-grammar')
    baseline.add_argument('--compare-runs', type=Path, nargs=2, metavar=('BEFORE', 'AFTER'), help='Compare absolute timings from two saved standalone run directories')
    parser.add_argument('--after', type=Path, help='Use a trusted prebuilt candidate bench-grammar (default: build this checkout)')
    parser.add_argument('--vocab', type=Path, help='Vocabulary GGUF (default: in-tree llama-bpe vocabulary)')
    parser.add_argument('-o', '--output', choices=('csv', 'json', 'jsonl', 'md'), default='md', help='Output format printed to stdout (default: md)')
    parser.add_argument('--out', type=Path, default=Path('build-grammar-bench-results'), help='New directory for results and any builds')
    parser.add_argument('--only', action='append', choices=WORKLOADS, help='Run only the selected workload(s)')
    parser.add_argument('-r', '--reps', type=int, help='Replays per process including one warm-up (default: 5)')
    parser.add_argument('--blocks', type=int, help='Fresh processes per arm, workload and mode (default: 4)')
    parser.add_argument('--cpu', type=int, help='Pin replay processes to this CPU using taskset (optional, Linux)')
    parser.add_argument('--telemetry', type=Path, help='Attach an externally sampled, timestamped telemetry JSONL file')
    args = parser.parse_args()
    live_options = (args.after, args.only, args.cpu, args.telemetry, args.reps, args.blocks, args.vocab)
    if args.compare_runs and any(value is not None for value in live_options):
        parser.error('--compare-runs reads settings and workload selection from the saved runs')
    args.vocab = ROOT / 'models/ggml-vocab-llama-bpe.gguf' if args.vocab is None else args.vocab
    args.blocks = 4 if args.blocks is None else args.blocks
    args.reps = 5 if args.reps is None else args.reps
    if not (2 <= args.blocks <= MAX_INT and 2 <= args.reps <= MAX_INT):
        parser.error(f'--blocks and --reps must be between 2 and {MAX_INT}')
    if args.cpu is not None:
        if not hasattr(os, 'sched_getaffinity') or not shutil.which('taskset'):
            parser.error('--cpu requires Linux taskset and CPU affinity support')
        if args.cpu not in os.sched_getaffinity(0):
            parser.error('--cpu is outside the current CPU affinity')
    try:
        (compare_runs if args.compare_runs else run)(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'bench-grammar: {exc}\n')


if __name__ == '__main__':
    main()
