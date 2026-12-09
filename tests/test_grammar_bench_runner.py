#!/usr/bin/env python3
"""Run with Python and the path to a built bench-grammar executable."""

import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/bench_grammar.py'
SAVED_OMISSION = 'effective build settings were not verified across saved runs'


class RunnerTest(unittest.TestCase):
    def run_suite(self, out, *args, workload='chess'):
        return subprocess.run([
            sys.executable, str(RUNNER),
            '--after', str(BENCH), '--out', str(out), '--only', workload,
            '--blocks', '2', '--reps', '2', *args,
        ], cwd=out.parent, capture_output=True, text=True)

    def test_comparison_from_outside_repo(self):
        with tempfile.TemporaryDirectory(prefix='grammar benchmark ') as directory:
            out = Path(directory) / 'comparison'
            run = self.run_suite(out, '--before', str(BENCH))
            self.assertEqual(run.returncode, 0, run.stderr)
            with (out / 'summary.csv').open(newline='', encoding='utf-8') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([(r['mode'], r['arm']) for r in rows], [
                ('one', 'before'), ('one', 'after'), ('full', 'before'), ('full', 'after'),
            ])
            self.assertTrue(all(r['mask_parity'] == 'match' and r['samples'] == '2' for r in rows))
            self.assertTrue(all(r['cold_init_us'] and r['init_us'] for r in rows))
            self.assertEqual(len(list((out / 'raw').glob('*.csv'))), 10)
            self.assertEqual(len(list((out / 'raw').glob('*.mask'))), 2)
            report = (out / 'report.md').read_text(encoding='utf-8')
            self.assertEqual(run.stdout, report)
            self.assertIn('| Chess | 9 |', report)
            self.assertIn('Speedup omitted: prebuilt sampler library identity was not verified.', report)
            self.assertIn('Cold init', report)

    def test_single_run_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'single'
            run = self.run_suite(out, '-o', 'csv')
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertNotIn('Speedup', (out / 'report.md').read_text(encoding='utf-8'))
            original = (out / 'summary.csv').read_bytes()
            self.assertEqual(len(original.splitlines()), 3)
            self.assertEqual(run.stdout.splitlines(), original.decode().splitlines())
            run = self.run_suite(out)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('already exists', run.stderr)
            self.assertEqual((out / 'summary.csv').read_bytes(), original)

    def test_jsonl_output_and_saved_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before, after = root / 'before', root / 'after'
            telemetry = root / 'external.jsonl'
            telemetry.write_bytes(b'{"time":"2026-01-01T00:00:00Z","load":0.5}\n')
            for out, output in ((before, 'json'), (after, 'jsonl')):
                run = self.run_suite(out, '-o', output, '--telemetry', str(telemetry))
                self.assertEqual(run.returncode, 0, run.stderr)
                records = json.loads(run.stdout) if output == 'json' else [json.loads(line) for line in run.stdout.splitlines()]
                self.assertEqual([row['mode'] for row in records], ['one', 'full'])
                self.assertEqual(records, json.loads((out / 'summary.json').read_text(encoding='utf-8')))
                self.assertIn('cpu_info', records[0])
                self.assertEqual(len(records[0]['samples_total_us_per_token']), 2)
                metadata = json.loads((out / 'run.json').read_text(encoding='utf-8'))
                self.assertEqual(metadata['telemetry']['path'], 'telemetry.jsonl')
                self.assertEqual((out / 'telemetry.jsonl').read_bytes(), telemetry.read_bytes())
                if hasattr(os, 'sched_getaffinity') or (sys.platform == 'win32' and (os.cpu_count() or 0) < 64):
                    self.assertTrue(metadata['allowed_cpus'])
            out = root / 'saved'
            cmd = [sys.executable, str(RUNNER), '--out', str(out), '--compare-runs', str(before), str(after)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('not interleaved', run.stdout)
            self.assertTrue((out / 'summary.csv').is_file())
            sidecar = after / 'telemetry.jsonl'
            sidecar.unlink()
            for replacement in (None, b'{"time":"2026-01-01T00:00:00Z","load":0.1}\n'):
                with self.subTest(replacement=replacement):
                    if replacement:
                        sidecar.write_bytes(replacement)
                    retry = root / 'modified'
                    cmd[3] = str(retry)
                    run = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn('telemetry.jsonl', run.stderr)
                    self.assertFalse(retry.exists())

    def test_missing_binary_leaves_output_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / 'retry'
            run = self.run_suite(out, '--before', str(root / 'nonexistent'))
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists())

    def test_source_without_driver_leaves_output_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'baseline'
            source.mkdir()
            (source / 'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.16)\nproject(baseline NONE)\n',
                                                   encoding='ascii')
            out = root / 'retry'
            run = self.run_suite(out, '--before-source', str(source))
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists(), run.stderr)
            self.assertIn('tests/bench-grammar.cpp', run.stderr)
            self.assertIn('current driver against the older libraries', run.stderr)
            self.assertIn('--before', run.stderr)

    def test_not_executable_leaves_output_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / 'not-executable.exe'
            file.write_text('not a program', encoding='ascii')
            out = root / 'retry'
            run = self.run_suite(out, '--before', str(file))
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists())
            self.assertIn('not an executable', run.stderr)

    @unittest.skipIf(sys.platform == 'win32', 'requires POSIX execute permissions')
    def test_executable_text_leaves_output_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / 'not-a-program'
            file.write_text('not a program\n', encoding='ascii')
            file.chmod(0o700)
            # The executable bit alone does not make this file launchable.
            self.assertTrue(os.access(file, os.X_OK))
            out = root / 'retry'
            run = self.run_suite(out, '--after', str(file))
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists(), run.stderr)
            self.assertIn('not an executable', run.stderr)

    def test_saved_comparison_requires_complete_matching_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before, after, out = (root / name for name in ('before', 'after', 'comparison'))
            for path in (before, after):
                run = self.run_suite(path)
                self.assertEqual(run.returncode, 0, run.stderr)

            cmd = [sys.executable, str(RUNNER), '--out', str(out), '--compare-runs', str(before), str(after)]
            summary = after / 'summary.json'
            original_summary = summary.read_bytes()
            bad_summary = json.loads(original_summary)
            bad_summary[-1]['samples_total_us_per_token'] = []
            for number, (filename, replace, diagnostic) in enumerate((
                ('raw/chess-full-after-1.csv', None, 'chess-full-after-1.csv'),
                ('raw/chess-after-parity.csv', b'', 'receipt does not match'),
                ('inputs/chess.trace', b'another replay', 'receipt does not match'),
                ('summary.json', json.dumps(bad_summary).encode(), 'summary does not match'),
            )):
                with self.subTest(filename=filename):
                    candidate = root / f'comparison-{number}'
                    cmd[3] = str(candidate)
                    file = after / filename
                    original = file.read_bytes()
                    if replace is None:
                        file.unlink()
                    else:
                        file.write_bytes(replace)
                    try:
                        run = subprocess.run(cmd, capture_output=True, text=True)
                        self.assertNotEqual(run.returncode, 0)
                        self.assertIn(diagnostic, run.stderr)
                        self.assertFalse(candidate.exists())
                    finally:
                        file.write_bytes(original)

            # Editing both JSON files must not turn an external binary into a recorded static build.
            manifest = after / 'run.json'
            metadata = json.loads(manifest.read_text(encoding='utf-8'))
            metadata['builds']['after']['build_kind'] = 'static'
            manifest.write_text(json.dumps(metadata), encoding='utf-8')
            rows = json.loads(original_summary)
            for row in rows:
                row['build_kind'] = 'static'
            summary.write_text(json.dumps(rows), encoding='utf-8')
            cmd[3] = str(out)
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('missing static build evidence', run.stderr)
            self.assertFalse(out.exists())

    def test_saved_comparison_rejects_matching_unsupported_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before, after, out = (root / name for name in ('before', 'after', 'comparison'))
            run = self.run_suite(before)
            self.assertEqual(run.returncode, 0, run.stderr)
            shutil.copytree(before, after)
            for path in (before, after):
                manifest = path / 'run.json'
                data = json.loads(manifest.read_bytes())
                data['inputs']['chess']['options'] = ['--not-a-native-option']
                manifest.write_text(json.dumps(data), encoding='utf-8')
            run = subprocess.run([sys.executable, RUNNER, '--compare-runs', before, after, '--out', out],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0, run.stdout)
            self.assertIn('chess: saved replay options do not match the workload', run.stderr)
            self.assertFalse(out.exists())

    def test_saved_comparison_rejects_inactive_lazy_masks_even_without_trigger_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before, after, out = (root / name for name in ('before', 'after', 'comparison'))
            run = self.run_suite(before, workload='tools-128')
            self.assertEqual(run.returncode, 0, run.stderr)
            mask = before / 'raw/tools-128-after-parity.mask'
            mask.unlink()
            inputs = before / 'inputs'
            run = subprocess.run([BENCH, inputs / 'vocab.gguf', inputs / 'tools-128.grammar', inputs / 'tools-128.trace',
                                  'full', '1', '--trigger', '<never_matches>', '--mask', mask], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            manifest = before / 'run.json'
            data = json.loads(manifest.read_bytes())
            data['receipts']['raw/tools-128-after-parity.mask']['sha256'] = hashlib.sha256(mask.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(data), encoding='utf-8')
            shutil.copytree(before, after)
            cmd = [sys.executable, RUNNER, '--compare-runs', before, after, '--out', out]
            # With options intact, the native masks must reach the activation check and fail there.
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0, run.stdout)
            self.assertIn('lazy mask did not become restricted', run.stderr)
            self.assertFalse(out.exists())

            data['inputs']['tools-128']['options'] = []
            for path in (before, after):
                (path / 'run.json').write_text(json.dumps(data), encoding='utf-8')
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0, run.stdout)
            self.assertIn('tools-128: saved replay options do not match the workload', run.stderr)
            self.assertFalse(out.exists())

    def test_saved_prebuilt_requires_driver_fingerprint_but_not_driver_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            driver = root / BENCH.name
            shutil.copy2(BENCH, driver)
            before, after, control, out = (root / name for name in ('before', 'after', 'control', 'comparison'))
            for path in (before, after):
                run = self.run_suite(path, '--after', str(driver))
                self.assertEqual(run.returncode, 0, run.stderr)

            manifest = after / 'run.json'
            metadata = json.loads(manifest.read_text(encoding='utf-8'))
            build = metadata['builds']['after']
            self.assertEqual(Path(build['binary']['path']), driver)
            self.assertEqual(build['binary']['sha256'], hashlib.sha256(driver.read_bytes()).hexdigest())
            driver.unlink()
            cmd = [sys.executable, str(RUNNER), '--compare-runs', str(before), str(after), '--out']
            run = subprocess.run([*cmd, str(control)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assert_comparison_omits_speedups(control, SAVED_OMISSION)

            original = build.pop('binary')
            for variant, invalid in (('missing', {}), ('blank path', {'binary': dict(original, path=' ')}),
                                     ('malformed digest', {'binary': dict(original, sha256='g' * 64)})):
                with self.subTest(variant=variant):
                    metadata['builds']['after'] = dict(build, **invalid)
                    manifest.write_text(json.dumps(metadata), encoding='utf-8')
                    candidate = out.with_name(f'{out.name}-{variant}')
                    run = subprocess.run([*cmd, str(candidate)], capture_output=True, text=True)
                    self.assertNotEqual(run.returncode, 0, run.stdout)
                    self.assertIn('invalid prebuilt binary fingerprint', run.stderr)
                    self.assertFalse(candidate.exists())

    def test_saved_comparison_rejects_unused_timing_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / 'comparison'
            cmd = [sys.executable, str(RUNNER), '--out', str(out), '--compare-runs', str(root), str(root), '-r', '5']
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('reads settings and workload selection from the saved runs', run.stderr)
            self.assertFalse(out.exists())

    def test_saved_comparison_rejects_identically_replaced_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before, after, out = (root / name for name in ('before', 'after', 'comparison'))
            for path in (before, after):
                run = self.run_suite(path)
                self.assertEqual(run.returncode, 0, run.stderr)
                mask = path / 'raw/chess-after-parity.mask'
                rows = mask.read_bytes().splitlines(keepends=True)
                prefix, allowed = rows[-1].split(b': ')
                step, consumed = prefix.split()
                alternate = next(token for token in allowed.split() if token != consumed)
                rows[-1] = step + b' ' + alternate + b': ' + allowed
                mask.write_bytes(b''.join(rows))
            cmd = [sys.executable, str(RUNNER), '--out', str(out), '--compare-runs', str(before), str(after)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0, run.stdout)
            self.assertIn('chess-after-parity.mask', run.stderr)
            self.assertIn('receipt does not match', run.stderr)
            self.assertFalse(out.exists())

    def test_original_inputs_can_change_after_snapshot(self):
        runner = runpy.run_path(str(RUNNER))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocab, grammar, trace = (root / name for name in ('original.gguf', 'original.gbnf', 'original.txt'))
            shutil.copyfile(ROOT / 'models/ggml-vocab-llama-bpe.gguf', vocab)
            grammar.write_bytes(b'root ::= [ab]\n')
            trace.write_bytes(b'a')
            originals = [path.read_bytes() for path in (vocab, grammar, trace)]
            out = root / 'single'
            argv = [str(RUNNER), '--after', str(BENCH), '--out', str(out), '--only', 'chess',
                    '--vocab', str(vocab), '--blocks', '2', '-r', '2']
            launch = subprocess.run
            launches = []

            def mutate_then_launch(cmd, **kwargs):
                if cmd[0] == str(BENCH) and cmd[1] != '--help':
                    if not launches:
                        with vocab.open('ab') as file:
                            file.write(b'trailer')
                        grammar.write_bytes(b'root ::= [bc]\n')
                        trace.write_bytes(b'b')
                    launches.append(cmd[1:4])
                return launch(cmd, **kwargs)

            workload = ('Letters', grammar, trace, [])
            with patch.object(sys, 'argv', argv), patch.dict(runner['WORKLOADS'], chess=workload), \
                    patch.object(subprocess, 'run', side_effect=mutate_then_launch), patch('sys.stdout'), patch('sys.stderr'):
                runner['main']()
            metadata = json.loads((out / 'run.json').read_text(encoding='utf-8'))
            files = [metadata['vocab'], metadata['inputs']['chess']['grammar'], metadata['inputs']['chess']['trace']]
            snapshots = [out / item['path'] for item in files]
            self.assertEqual(launches, [[str(path) for path in snapshots]] * 5)
            digests = [hashlib.sha256(data).hexdigest() for data in originals]
            self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest() for path in snapshots], digests)
            self.assertEqual([item['sha256'] for item in files], digests)

    def test_unavailable_cpu_leaves_output_available(self):
        if not hasattr(os, 'sched_getaffinity') or not shutil.which('taskset'):
            self.skipTest('requires Linux taskset')
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'retry'
            run = self.run_suite(out, '--cpu', str(max(os.sched_getaffinity(0)) + 1))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('outside the current CPU affinity', run.stderr)
            self.assertFalse(out.exists())

    def test_malformed_mask_rows(self):
        compare = runpy.run_path(str(RUNNER))['compare_masks']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'replay.mask'
            path.write_bytes(b'0 1: 0 1\n')
            compare([path], (1, 2), False)
            for bad in (b'', b'1 1: 0 1\n', b'0 1: 1 0\n', b'0 1: 1 1\n', b'0 1: 0\n',
                        b'0 1: 0 1 2\n', b'0 1: 0 1\n\n', b'0 1: 0 1', b'0 +1: 0 +1\n'):
                with self.subTest(mask=bad):
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        compare([path], (1, 2), False)
            path.write_bytes(b'0 1: 0 1\n')
            with self.assertRaisesRegex(ValueError, 'lazy mask did not become restricted'):
                compare([path], (1, 2), True)
            path.write_bytes(b'0: 0 1\n')
            with self.assertRaisesRegex(ValueError, 'legacy mask has no replay token IDs; rebuild'):
                compare([path], (1, 2), False)

    def test_large_declared_vocab_does_not_raise_mask_row_limit(self):
        compare = runpy.run_path(str(RUNNER))['compare_masks']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'oversized.mask'
            path.write_bytes(b'0 1: 0 1' + b' ' * (4 * 1024 * 1024) + b'\n')
            with self.assertRaisesRegex(ValueError, 'mask row exceeds .* bytes at step 0'):
                compare([path], (1, 2147483647), False)

    def test_static_speedups_require_known_matching_build_settings(self):
        runner = runpy.run_path(str(RUNNER))
        signature = runner['build_signature']
        settings = {'CMAKE_HOME_DIRECTORY': 'C:/source-one'}
        detected = {'CMAKE_SYSTEM_NAME': 'Windows', 'CMAKE_SYSTEM_PROCESSOR': 'ARM64'}
        for lang in ('C', 'CXX'):
            prefix = f'CMAKE_{lang}_'
            settings.update({prefix + 'FLAGS': '', prefix + 'FLAGS_RELEASE': '/O2 /DNDEBUG'})
            detected.update({prefix + 'COMPILER_ID': 'MSVC', prefix + 'COMPILER_VERSION': '19.44',
                             prefix + 'COMPILER_ARCHITECTURE_ID': 'x64', prefix + 'SIZEOF_DATA_PTR': '8'})
        baseline = signature(settings, detected, {})
        self.assertIsNotNone(baseline)
        for after, reason in (
            (signature(dict(settings, CMAKE_HOME_DIRECTORY='C:/source-two'), detected, {}), None),
            (signature(settings, dict(detected, CMAKE_CXX_COMPILER_ARCHITECTURE_ID='ARM64'), {}), 'static build settings differ'),
            (signature(dict(settings, CMAKE_CXX_FLAGS_RELEASE='/Od /DNDEBUG'), detected, {}), 'static build settings differ'),
            (signature(settings, dict(detected, CMAKE_CXX_COMPILER_ARCHITECTURE_ID=''), {}), 'static build settings are unknown'),
        ):
            with self.subTest(reason=reason, after=after):
                paths = {'C': 'c:/toolchain/cl.exe', 'CXX': 'c:/toolchain/cl.exe'}
                builds = {'before': dict(build_kind='static', build_signature=baseline, compiler_paths=paths),
                          'after': dict(build_kind='static', build_signature=after, compiler_paths=paths)}
                self.assertEqual(runner['speedup_omission'](builds), reason)

    def test_static_speedups_require_both_compiler_paths_from_build_host(self):
        runner = runpy.run_path(str(RUNNER))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            source = 'C:/source'
            build = out / 'build-after'
            records = build / 'CMakeFiles/4.0'
            records.mkdir(parents=True)
            (records / 'CMakeSystem.cmake').write_text(
                'set(CMAKE_HOST_SYSTEM_NAME "Windows")\nset(CMAKE_SYSTEM_NAME "Windows")\n', encoding='ascii')
            (build / 'CMakeCache.txt').write_text(
                f'CMAKE_HOME_DIRECTORY:INTERNAL={source}\nCMAKE_BUILD_TYPE:STRING=Release\n'
                'BUILD_SHARED_LIBS:BOOL=OFF\nGGML_BACKEND_DL:BOOL=OFF\n'
                'CMAKE_C_FLAGS:STRING=\nCMAKE_CXX_FLAGS:STRING=\n'
                'CMAKE_C_FLAGS_RELEASE:STRING=/O2\nCMAKE_CXX_FLAGS_RELEASE:STRING=/O2\n', encoding='ascii')
            binary = build / 'bin' / BENCH.name
            binary.parent.mkdir()
            shutil.copyfile(BENCH, binary)

            def record(lang, path):
                prefix = f'CMAKE_{lang}_'
                (records / f'CMake{lang}Compiler.cmake').write_text(
                    f'set({prefix}COMPILER "{path}")\nset({prefix}COMPILER_ID "MSVC")\n'
                    f'set({prefix}COMPILER_VERSION "19.44")\nset({prefix}COMPILER_ARCHITECTURE_ID "x64")\n'
                    f'set({prefix}SIZEOF_DATA_PTR "8")\n', encoding='ascii')

            for lang in ('C', 'CXX'):
                record(lang, 'C:/toolchain/cl.exe')
            baseline = runner['static_build_info'](out, 'after', source)
            for lang in ('C', 'CXX'):
                for path, reason in ((r'c:\TOOLCHAIN\CL.EXE', None),
                                     ('C:/wrappers/cl.exe', 'CMake compiler executable paths differ'),
                                     ('', 'CMake compiler executable paths are unknown')):
                    with self.subTest(lang=lang, path=path):
                        record(lang, path)
                        after = runner['static_build_info'](out, 'after', source)
                        self.assertEqual(after['build_signature'], baseline['build_signature'])
                        self.assertEqual(runner['speedup_omission']({'before': baseline, 'after': after}), reason)
                record(lang, 'C:/toolchain/cl.exe')

    def test_static_speedups_omit_unverified_cmake_overrides(self):
        runner = runpy.run_path(str(RUNNER))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            source = '/fixture'
            build = out / 'build-after'
            records = build / 'CMakeFiles/4.0'
            records.mkdir(parents=True)
            system = records / 'CMakeSystem.cmake'
            system_data = 'set(CMAKE_HOST_SYSTEM_NAME "Linux")\nset(CMAKE_SYSTEM_NAME "Linux")\nset(CMAKE_SYSTEM_PROCESSOR "x86_64")\n'
            system.write_text(system_data, encoding='utf-8')
            cache = build / 'CMakeCache.txt'
            cache_data = (f'CMAKE_HOME_DIRECTORY:INTERNAL={source}\nCMAKE_BUILD_TYPE:STRING=Release\n'
                          'BUILD_SHARED_LIBS:BOOL=OFF\nGGML_BACKEND_DL:BOOL=OFF\n')
            for lang in ('C', 'CXX'):
                prefix = f'CMAKE_{lang}_'
                cache_data += f'{prefix}FLAGS:STRING=\n{prefix}FLAGS_RELEASE:STRING=-O3 -DNDEBUG\n'
                (records / f'CMake{lang}Compiler.cmake').write_text(
                    f'set({prefix}COMPILER "/usr/bin/cc")\nset({prefix}COMPILER_ID "GNU")\nset({prefix}COMPILER_VERSION "15")\n'
                    f'set({prefix}SIZEOF_DATA_PTR "8")\n', encoding='utf-8')
            binary = build / 'bin' / BENCH.name
            binary.parent.mkdir()
            shutil.copyfile(BENCH, binary)
            cache.write_text(cache_data, encoding='utf-8')
            before = runner['static_build_info'](out, 'after', source)
            self.assertIsNone(runner['speedup_omission']({'before': before, 'after': before}))

            for override in ('CMAKE_TOOLCHAIN_FILE', 'CMAKE_PROJECT_llama.cpp_INCLUDE_BEFORE', 'CMAKE_PROJECT_TOP_LEVEL_INCLUDES',
                             'CMAKE_USER_MAKE_RULES_OVERRIDE_CXX', 'CMAKE_C_COMPILER_LAUNCHER', 'CMAKE_CXX_COMPILER_LAUNCHER',
                             'CMAKE_C_LINKER_LAUNCHER', 'CMAKE_CXX_LINKER_LAUNCHER', None):
                with self.subTest(override=override):
                    cache.write_text(cache_data + (f'{override}:STRING=wrapper\n' if override else ''), encoding='utf-8')
                    system.write_text(system_data + ('' if override else 'include("custom.cmake")\n'), encoding='utf-8')
                    after = runner['static_build_info'](out, 'after', source)
                    self.assertEqual(after['build_signature'], before['build_signature'])
                    reason = 'custom CMake toolchain, project hooks, or compiler/linker launchers were not verified'
                    self.assertEqual(runner['speedup_omission']({'before': before, 'after': after}), reason)

            system.write_text(system_data, encoding='utf-8')
            for lang in ('C', 'CXX'):
                record = records / f'CMake{lang}Compiler.cmake'
                original = record.read_text(encoding='utf-8')
                key = f'CMAKE_{lang}_COMPILER_ARG1'
                for location in ('cache', 'compiler record'):
                    with self.subTest(key=key, location=location):
                        cache.write_text(cache_data + (f'{key}:STRING=-fno-inline\n' if location == 'cache' else ''),
                                         encoding='utf-8')
                        record.write_text(original + (f'set({key} " -fno-inline")\n' if location == 'compiler record' else ''),
                                          encoding='utf-8')
                        after = runner['static_build_info'](out, 'after', source)
                        self.assertEqual(after['build_signature'], before['build_signature'])
                        self.assertIn(key, after['cmake_overrides'])
                        self.assertEqual(runner['speedup_omission']({'before': before, 'after': after}),
                                         'CMake compiler arguments were not verified')
                record.write_text(original, encoding='utf-8')

    def test_unlaunchable_git_leaves_provenance_unknown(self):
        source_info = runpy.run_path(str(RUNNER))['source_info']
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory).resolve()
            git = source / ('git.exe' if os.name == 'nt' else 'git')
            git.write_text('not an executable\n', encoding='ascii')
            git.chmod(0o700)
            with patch.dict(os.environ, {'PATH': str(source)}):
                resolved = shutil.which('git')
                assert resolved is not None
                self.assertEqual(Path(resolved).resolve(), git)
                with self.assertRaises(OSError):
                    subprocess.run([str(git), '--version'], check=True, capture_output=True)
                self.assertEqual(source_info(source), dict(source=str(source), build_commit=None, build_dirty=None))

    def cmake_fixture(self, root):
        if not all(map(shutil.which, ('cmake', 'ninja', 'cc', 'c++'))):
            self.skipTest('requires CMake, Ninja, and a C/C++ compiler')
        source = root / 'fixture'
        for subdir in ('scripts', 'tests/fixtures/grammar', 'grammars'):
            (source / subdir).mkdir(parents=True)
        for path in (RUNNER, ROOT / 'grammars/chess.gbnf', ROOT / 'tests/fixtures/grammar/chess.txt'):
            shutil.copyfile(path, source / path.relative_to(ROOT))
        # Keep the CMake builds cheap without replacing the native replay.
        (source / 'tests/bench-grammar.cpp').write_text(
            '#include <cstdio>\n#ifndef PROBE_FLAG\n#define PROBE_FLAG 0\n#endif\n'
            'int main() { std::printf("compiler probe: %d\\n", PROBE_FLAG); }\n', encoding='ascii')
        (source / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\nproject(compiler_fixture LANGUAGES C CXX)\n'
            'add_executable(compiler-probe tests/bench-grammar.cpp)\n'
            'add_custom_target(bench-grammar\n'
            '    COMMAND "$<TARGET_FILE:compiler-probe>"\n'
            '    COMMAND "${CMAKE_COMMAND}" -E make_directory bin\n'
            '    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$ENV{TEST_REPLAY_DRIVER}" bin/bench-grammar\n'
            '    DEPENDS compiler-probe VERBATIM)\n', encoding='ascii')
        env = dict(os.environ, CMAKE_GENERATOR='Ninja', CC='cc', CXX='c++', TEST_REPLAY_DRIVER=str(BENCH))
        env.pop('CMAKE_CXX_COMPILER_LAUNCHER', None)
        cmd = [sys.executable, str(source / RUNNER.relative_to(ROOT))]
        settings = ['--only', 'chess', '--vocab', str(ROOT / 'models/ggml-vocab-llama-bpe.gguf'), '--blocks', '2', '-r', '2']
        return source, env, cmd, settings

    def assert_comparison_omits_speedups(self, out, reason):
        rows = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row['mask_parity'] == 'match' and row['samples'] == 2 for row in rows))
        self.assertEqual([row['speedup_omitted'] for row in rows], [reason] * 4)
        self.assertTrue(all(not row['paired_block_speedups'] for row in rows))
        report = (out / 'report.md').read_text(encoding='utf-8')
        self.assertIn(f'Speedup omitted: {reason}.', report)
        self.assertNotIn(' | Speedup |', report)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires a POSIX CMake fixture')
    def test_saved_comparison_is_absolute_only_with_matching_static_build_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, env, cmd, settings = self.cmake_fixture(root)
            before, after, saved = (root / name for name in ('before', 'after', 'saved'))
            builds = []
            for out in (before, after):
                run = subprocess.run([*cmd, '--out', str(out), *settings], env=env, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                builds.append(json.loads((out / 'run.json').read_bytes())['builds']['after'])

            # The archived records match, but cannot establish the effective options used in separate builds.
            self.assertEqual([build['build_kind'] for build in builds], ['static', 'static'])
            for key in ('build_signature', 'compiler_paths'):
                self.assertTrue(builds[0][key])
                self.assertEqual(builds[0][key], builds[1][key])
            run = subprocess.run([*cmd, '--out', str(saved), '--compare-runs', str(before), str(after), '-o', 'json'],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout), json.loads((saved / 'summary.json').read_bytes()))
            self.assertIn('not interleaved', (saved / 'report.md').read_text(encoding='utf-8'))
            self.assert_comparison_omits_speedups(saved, SAVED_OMISSION)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires a POSIX compiler launcher')
    def test_live_and_saved_comparisons_omit_speedups_with_compiler_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, env, cmd, settings = self.cmake_fixture(root)
            launcher = root / 'launcher'
            launcher.write_text(
                '#!/bin/sh\ncase "$PWD" in\n'
                '    */live/build-after|*/standalone-after/build-after)\n'
                '        compiler=$1; shift; exec "$compiler" -fno-inline -DPROBE_FLAG=1 "$@" ;;\n'
                'esac\nexec "$@"\n', encoding='ascii')
            launcher.chmod(0o700)
            env['CMAKE_CXX_COMPILER_LAUNCHER'] = str(launcher)
            live, before, after, saved = (root / name for name in ('live', 'standalone-before', 'standalone-after', 'saved'))
            for out, args in ((live, ['--before-source', str(source)]), (before, []), (after, [])):
                run = subprocess.run([*cmd, '--out', str(out), *settings, *args], env=env, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)

            for out, arm, flag in ((live, 'before', 0), (live, 'after', 1), (before, 'after', 0), (after, 'after', 1)):
                build_log = (out / f'build-{arm}-build.log').read_text(encoding='utf-8')
                self.assertIn(f'compiler probe: {flag}', build_log)
            build_info = json.loads((live / 'run.json').read_text(encoding='utf-8'))['builds']
            self.assertEqual(build_info['before']['build_signature'], build_info['after']['build_signature'])

            # Older schema-2 runs had an empty override list even when their cache declared a launcher.
            manifest = after / 'run.json'
            data = json.loads(manifest.read_text(encoding='utf-8'))
            data['builds']['after']['cmake_overrides'] = []
            manifest.write_text(json.dumps(data), encoding='utf-8')
            run = subprocess.run([*cmd, '--out', str(saved), '--compare-runs', str(before), str(after)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('not interleaved', run.stdout)

            self.assert_comparison_omits_speedups(
                live, 'custom CMake toolchain, project hooks, or compiler/linker launchers were not verified')
            self.assert_comparison_omits_speedups(saved, SAVED_OMISSION)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires a GCC-compatible compiler')
    def test_saved_comparison_omits_speedups_with_compiler_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, env, cmd, settings = self.cmake_fixture(root)
            before, after, saved = (root / name for name in ('before', 'after', 'saved'))
            for out, cxx, flag in ((before, 'c++', 0), (after, 'c++ -DPROBE_FLAG=1', 1)):
                run = subprocess.run([*cmd, '--out', str(out), *settings], env=dict(env, CXX=cxx), capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                # Verify the argument changed the actual compile, not only the cache.
                self.assertIn(f'compiler probe: {flag}', (out / 'build-after-build.log').read_text(encoding='utf-8'))

            manifest = after / 'run.json'
            data = json.loads(manifest.read_text(encoding='utf-8'))
            # Schema-2 archives made before ARG1 detection may record no overrides.
            data['builds']['after']['cmake_overrides'] = []
            manifest.write_text(json.dumps(data), encoding='utf-8')
            run = subprocess.run([*cmd, '--out', str(saved), '--compare-runs', str(before), str(after)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('not interleaved', run.stdout)
            self.assert_comparison_omits_speedups(saved, SAVED_OMISSION)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires a POSIX compiler wrapper')
    def test_saved_comparison_omits_speedups_with_different_compiler_executables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, env, cmd, settings = self.cmake_fixture(root)
            before, after, saved = (root / name for name in ('before', 'after', 'saved'))
            wrapper = root / 'cxx-wrapper'
            wrapper.write_text('#!/bin/sh\nexec c++ -fno-inline -DPROBE_FLAG=1 "$@"\n', encoding='ascii')
            wrapper.chmod(0o700)
            for out, cxx, flag in ((before, 'c++', 0), (after, str(wrapper), 1)):
                run = subprocess.run([*cmd, '--out', str(out), *settings], env=dict(env, CXX=cxx), capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(f'compiler probe: {flag}', (out / 'build-after-build.log').read_text(encoding='utf-8'))

            # Read schema-2 archives made before compiler paths were checked, without the wrapper on disk.
            wrapper.unlink()
            for out in (before, after):
                manifest = out / 'run.json'
                data = json.loads(manifest.read_bytes())
                data['builds']['after'].pop('compiler_paths', None)
                manifest.write_text(json.dumps(data), encoding='utf-8')
            run = subprocess.run([*cmd, '--out', str(saved), '--compare-runs', str(before), str(after)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('not interleaved', run.stdout)
            self.assert_comparison_omits_speedups(saved, SAVED_OMISSION)

    def test_native_replay_masks_and_ids_checked_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            grammar, trace = root / 'letters.gbnf', root / 'trace.txt'
            vocab = ROOT / 'models/ggml-vocab-llama-bpe.gguf'
            paths = []
            for alphabet, token in (('ab', 'a'), ('ab', 'b'), ('abc', 'a')):
                mask = root / f'{alphabet}-{token}.mask'
                grammar.write_text(f'root ::= [{alphabet}]\n', encoding='ascii')
                trace.write_text(token, encoding='ascii')
                run = subprocess.run([BENCH, vocab, grammar, trace, 'full', '1', '--mask', mask], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                paths.append(mask)
            compare = runpy.run_path(str(RUNNER))['compare_masks']
            with self.assertRaisesRegex(ValueError, 'replay token IDs differ at step 0'):
                compare(paths[:2], (1, 128256), False)
            with self.assertRaisesRegex(ValueError, 'allowed-token masks differ at step 0'):
                compare(paths[::2], (1, 128256), False)


if __name__ == '__main__':
    BENCH = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main()
