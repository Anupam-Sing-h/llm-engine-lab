import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / 'reference' / 'nano_engine.py'
spec = importlib.util.spec_from_file_location('nano_engine', REFERENCE)
nano = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nano)


class LegacyCheckpointTest(unittest.TestCase):
    def test_header_sign_and_exact_size(self):
        # dim=4, one layer, two query heads, one KV head, five vocabulary IDs.
        base_floats = 20 + 4 + 16 + 8 + 8 + 16 + 4 + 24 + 24 + 24 + 4 + 2 + 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.bin'
            for vocab_count in (5, -5):
                with self.subTest(vocab_count=vocab_count):
                    floats = base_floats + (20 if vocab_count < 0 else 0)
                    header = struct.pack('<7i', 4, 6, 1, 2, 1, vocab_count, 2)
                    data = header + np.arange(floats, dtype='<f4').tobytes()
                    path.write_bytes(data)
                    config, weights = nano.load_checkpoint(path)
                    self.assertEqual(config['vocab_size'], 5)
                    self.assertEqual(weights['emb'].offset, 28)
                    self.assertEqual(weights['wk'].shape, (1, 2, 4))
                    self.assertEqual(weights['wk'][0, 0, 0], 40)
                    self.assertEqual(weights['wcls'] is weights['emb'], vocab_count > 0)
                    if vocab_count < 0:
                        self.assertEqual(weights['wcls'][0, 0], base_floats)
                    del weights  # release the file mapping before writing on Windows
                    path.write_bytes(data[:-4])
                    with self.assertRaisesRegex(ValueError, 'checkpoint size'):
                        nano.load_checkpoint(path)


class TokenizerTest(unittest.TestCase):
    def test_scored_merges_and_utf8_fallback(self):
        vocab = [b'<unk>', b'<s>', b'</s>']
        vocab.extend(f'<0x{byte:02X}>'.encode() for byte in range(256))
        vocab.extend([b' ', b'a', b'b', b'c', b'ab', b'bc'])
        scores = [0.0] * len(vocab)
        scores[-1] = 1.0
        data = struct.pack('<I', max(map(len, vocab)))
        data += b''.join(struct.pack('<fi', score, len(piece)) + piece
                         for score, piece in zip(scores, vocab))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tokenizer.bin'
            path.write_bytes(data)
            pieces, index, loaded_scores = nano.load_vocab(path, len(vocab))
            ids = nano.encode('abc🧪', pieces, index, loaded_scores)
        self.assertEqual(ids, [1, index[b' '], index[b'a'], index[b'bc'], 243, 162, 170, 173])
        decode = nano.make_decoder(pieces)
        self.assertEqual(''.join(decode(a, b) for a, b in zip(ids, ids[1:])), 'abc🧪')


class ForwardAndGenerationTest(unittest.TestCase):
    def test_silu_gate_value(self):
        x = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(nano.silu(x), [-0.26894142, 0, 0.73105858], atol=1e-7)

    def test_last_position_and_probe_align_with_prompt(self):
        class Engine:
            C = {'seq_len': 2}

            def forward(self, token):
                seen.append((self.pos, token))
                return np.array([0, 1, 2], dtype=np.float32)

        seen = []
        probes = []
        generator = nano.generate(Engine(), [1, 2], 0, 0, 0.9, None,
                                  lambda pos, token, _: probes.append((pos, token)))
        self.assertEqual(list(generator), [(1, 2, True), (2, 2, False)])
        self.assertEqual(seen, [(0, 1), (1, 2)])
        self.assertEqual(probes, [(1, 2)])

    def test_sampler_uses_strict_top_p_crossing(self):
        class RNG:
            def random(self):
                return 0.9

        logits = np.zeros(2, dtype=np.float32)
        self.assertEqual(nano.sample(logits, 1, 0.5, RNG()), 1)
        self.assertEqual(nano.sample(logits, 1, 0.1, RNG()), 0)
        self.assertEqual(nano.sample(np.array([0, 2], dtype=np.float32),
                                     1e-300, 1, RNG()), 1)


if __name__ == '__main__':
    unittest.main()
