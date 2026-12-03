"""Compare the compiled Phase 4 loader with the Phase 3 NumPy reference."""

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'phase-3-build-numpy' / 'reference'))
import nano_engine as reference


def fixture(tied):
    header = struct.pack('<7i', 4, 6, 1, 2, 1, 5 if tied else -5, 2)
    return header + np.arange(156 if tied else 176, dtype='<f4').tobytes()


class LoaderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'checkpoint.bin'

    def run_loader(self, path):
        return subprocess.run([str(self.executable), str(path)], capture_output=True, text=True,
                              timeout=30)

    def assert_matches_reference(self, path):
        output = self.run_loader(path)
        self.assertEqual(output.returncode, 0, output.stderr)
        header, config_line, classifier, *rows = output.stdout.splitlines()
        config, weights = reference.load_checkpoint(path)
        self.assertEqual(header.split(), ['header_bytes', str(reference.HEADER.size)])
        self.assertEqual(config_line.split(), ['config', *map(str, config.values())])
        tied = weights['wcls'] is weights['emb']
        self.assertEqual(classifier, 'classifier tied' if tied else 'classifier untied')
        self.assertEqual(len(rows), len(weights))

        payload_start = weights['emb'].ctypes.data
        for row, (name, tensor) in zip(rows, weights.items()):
            with self.subTest(tensor=name):
                byte_offset = reference.HEADER.size + tensor.ctypes.data - payload_start
                bits = tensor.view('<u4').ravel()
                expected = ['tensor', name, str(byte_offset), str(tensor.size),
                            f'{bits[0]:08x}', f'{bits[-1]:08x}']
                self.assertEqual(row.lower().split(), expected)

    def test_stories15m(self):
        if self.model is None:
            self.skipTest('pass --model to check the Stories15M file')
        with self.model.open('rb') as file:
            header = struct.unpack('<7i', file.read(28))
        self.assertEqual(header, (288, 768, 6, 6, 6, 32000, 256))
        self.assertEqual(self.model.stat().st_size, 60_816_028)
        self.assert_matches_reference(self.model)

    def test_tied_and_untied_with_grouped_kv_heads(self):
        for tied in (True, False):
            with self.subTest(tied=tied):
                self.path.write_bytes(fixture(tied))
                self.assert_matches_reference(self.path)

    def test_truncated_header_and_payload(self):
        tied = fixture(True)
        untied = fixture(False)
        for data, part in ((tied[:27], 'header'), (tied[:28], 'payload'),
                           (tied[:-1], 'payload'), (untied[:-4], 'payload')):
            with self.subTest(size=len(data), part=part):
                self.path.write_bytes(data)
                output = self.run_loader(self.path)
                self.assertNotEqual(output.returncode, 0)
                self.assertEqual(output.stdout, '')
                self.assertIn(f'truncated checkpoint {part}', output.stderr)
                with self.assertRaisesRegex(ValueError, 'checkpoint (header|size)'):
                    reference.load_checkpoint(self.path)

    def test_trailing_data(self):
        self.path.write_bytes(fixture(True) + b'\x00')
        output = self.run_loader(self.path)
        self.assertNotEqual(output.returncode, 0)
        self.assertEqual(output.stdout, '')
        self.assertIn('trailing checkpoint data', output.stderr)
        with self.assertRaisesRegex(ValueError, 'checkpoint size'):
            reference.load_checkpoint(self.path)

    def test_invalid_or_overflowing_dimensions(self):
        cases = (
            ((4, 6, 1, 0, 1, 5, 2), 'invalid checkpoint dimensions'),
            ((6, 6, 1, 2, 1, 5, 2), 'invalid attention head dimensions'),
            ((8, 6, 1, 4, 3, 5, 2), 'invalid attention head dimensions'),
            ((1 << 30, 6, 32, 1, 1, 5, 2), 'exceed addressable memory'),
        )
        for fields, reason in cases:
            with self.subTest(fields=fields):
                self.path.write_bytes(struct.pack('<7i', *fields))
                output = self.run_loader(self.path)
                self.assertNotEqual(output.returncode, 0)
                self.assertEqual(output.stdout, '')
                self.assertIn(reason, output.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path, help='path to the compiled nano executable')
    parser.add_argument('--model', type=Path, help='path to the pinned stories15M.bin')
    args = parser.parse_args()
    LoaderTest.executable = args.executable.resolve()
    LoaderTest.model = args.model
    unittest.main(argv=[sys.argv[0]], verbosity=2)
