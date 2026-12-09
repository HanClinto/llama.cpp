"""Smoke-test the suite runner with a real bench-grammar executable."""

import csv
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/bench_grammar.py'
VOCAB = ROOT / 'models/ggml-vocab-llama-bpe.gguf'
BENCH: Path | None = None


class RunnerTest(unittest.TestCase):
    def setUp(self):
        if BENCH is None:
            self.skipTest('run via CTest or pass a bench-grammar executable directly')
        self.bench = BENCH

    def test_live_report_and_raw_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'results'
            cmd = [sys.executable, RUNNER, self.bench, '--before', self.bench, '--only', 'chess',
                   '--blocks', '2', '-r', '2', '--out', out]
            result = subprocess.run(cmd, cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('| chess | one |', result.stdout)
            self.assertIn('before -> after', result.stdout)
            self.assertEqual(result.stdout, (out / 'report.md').read_text(encoding='utf-8'))
            with (out / 'summary.csv').open(newline='', encoding='utf-8') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([(r['mode'], r['arm'], r['tokens']) for r in rows], [
                ('one', 'before', '9'), ('one', 'after', '9'), ('full', 'before', '9'), ('full', 'after', '9'),
            ])
            self.assertEqual(len(list((out / 'raw').glob('*.csv'))), 10)
            self.assertEqual(len(list((out / 'raw').glob('*.mask'))), 2)
            for path in (out / 'raw').glob('chess-*-*-?.csv'):
                with path.open(newline='', encoding='utf-8') as file:
                    self.assertEqual([r['rep'] for r in csv.DictReader(file)], ['0', '1', '2'])
            self.assertEqual(set(json.loads((out / 'run.json').read_bytes())['binaries']), {'before', 'after'})
            repeat = subprocess.run(cmd, cwd=directory, capture_output=True, text=True)
            self.assertNotEqual(repeat.returncode, 0)
            self.assertIn('already exists', repeat.stderr)

    def test_one_measured_repetition(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'results'
            cmd = [sys.executable, RUNNER, self.bench, '--only', 'chess', '--blocks', '2', '--repetitions', '1', '--out', out]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (out / 'raw/chess-one-after-0.csv').open(newline='', encoding='utf-8') as file:
                self.assertEqual([r['rep'] for r in csv.DictReader(file)], ['0', '1'])

    def test_rejects_different_consumed_ids_or_masks(self):
        compare = runpy.run_path(str(RUNNER))['compare_masks']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            grammar, trace = root / 'letters.gbnf', root / 'trace.txt'
            paths = []
            for letters, token in (('ab', 'a'), ('ab', 'b'), ('abc', 'a')):
                grammar.write_text(f'root ::= [{letters}]\n', encoding='ascii')
                trace.write_text(token, encoding='ascii')
                path = root / f'{letters}-{token}.mask'
                result = subprocess.run([self.bench, VOCAB, grammar, trace, 'full', '1', '--mask', path], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                paths.append(path)
            with self.assertRaisesRegex(ValueError, 'consumed IDs differ at step 0'):
                compare(paths[:2], (1, 128256), False)
            with self.assertRaisesRegex(ValueError, 'allowed IDs differ at step 0'):
                compare(paths[::2], (1, 128256), False)


if __name__ == '__main__':
    BENCH = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main()
