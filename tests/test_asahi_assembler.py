"""Encoding regressions for native SIMD matrix/shared-memory instructions."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/asahi_smoke/vendor"))
import applegpu
from assemble import assemble_line


class SharedMemoryEncoding(unittest.TestCase):
    def fields(self, source):
        blob = assemble_line(source)
        word = int.from_bytes(blob, "little")
        desc = next(d for d in applegpu.instruction_descriptors if d.matches(word))
        self.assertEqual(desc.decode_size(word), len(blob))
        return blob, dict(desc.decode_fields(word))

    def test_register_indices_are_half_register_numbers(self):
        blob, fields = self.fields("threadgroup_load i16, xy, r48l_r48h, 0, r55l")
        self.assertEqual(fields["O"], 110)
        self.assertEqual(fields["R"], 96)
        self.assertEqual(len(blob), 8)
        self.assertTrue(int.from_bytes(blob, "little") & (1 << 15))

    def test_byte_address_base_and_long_register_encoding(self):
        _, fields = self.fields("threadgroup_store i16, x, r60l, r30l, 0")
        self.assertEqual(fields["R"], 120)
        self.assertEqual(fields["A"], 60)
        self.assertEqual(fields["At"], 0)
        self.assertEqual(fields["O"], 0)
        self.assertEqual(fields["Ot"], 1)

    def test_zero_base(self):
        _, fields = self.fields("threadgroup_load i8, x, r1l, 0, 123")
        self.assertEqual(fields["At"], 2)
        self.assertEqual(fields["O"], 123)

    def test_matrix_half_inputs_float_pair_destination(self):
        blob, fields = self.fields("simd_matrix_fmadd32 r64_r65, r52l_r52h, r48l_r48h, r64_r65")
        self.assertEqual(len(blob), 8)
        self.assertEqual(fields["D"], 128)


if __name__ == "__main__":
    unittest.main()
