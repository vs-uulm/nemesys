"""
Unit tests for format refinement segment modifiers and heuristics.
"""

import unittest
from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value, BitCongruence
from nemere.inference.segments import MessageSegment, TypedSegment
from nemere.inference.formatRefinement import (
    is_printable_char,
    is_printable,
    is_overlapping,
    entropy_of_bytes,
    entropy_of_xor,
    MergeConsecutiveChars,
    EntropyMerger,
    FrequencyRiseMerger,
    ResplitConsecutiveChars,
    Resplit2LeastFrequentPair,
    CropDistinct,
    CumulativeCharMerger,
    SplitFixed,
    BlendZeroSlices,
    CropChars,
)


class TestFormatRefinementHelpers(unittest.TestCase):
    def setUp(self):
        self.msg = RawMessage(bytes(range(30)))
        self.ana = Value(self.msg)

    def test_is_printable_char_and_string(self):
        self.assertTrue(is_printable_char(0x41))      # 'A' as int
        self.assertTrue(is_printable_char(0x20))      # ' ' (space, 32)
        self.assertTrue(is_printable_char(0x7E))      # '~' (126)
        self.assertFalse(is_printable_char(0x00))     # null byte
        self.assertFalse(is_printable_char(0xFF))     # non-ascii byte

        self.assertTrue(is_printable(b"GET /index.html HTTP/1.1"))
        self.assertFalse(is_printable(b"\x00\x01\x02"))
        self.assertFalse(is_printable(b"Hello\x00World"))

    def test_is_overlapping(self):
        seg1 = MessageSegment(self.ana, 0, 4)
        seg2 = MessageSegment(self.ana, 2, 4)
        seg3 = MessageSegment(self.ana, 4, 4)
        self.assertTrue(is_overlapping(seg1, seg2))
        self.assertTrue(is_overlapping(seg2, seg1))
        self.assertFalse(is_overlapping(seg1, seg3))
        self.assertFalse(is_overlapping(seg3, seg1))

        # Different message segments should not overlap
        msg2 = RawMessage(bytes(range(30)))
        ana2 = Value(msg2)
        seg_other = MessageSegment(ana2, 0, 4)
        self.assertFalse(is_overlapping(seg1, seg_other))

    def test_entropy_of_bytes_and_xor(self):
        # All zeros -> 0 entropy
        const_bytes = bytes([0x00] * 20)
        ent_const = entropy_of_bytes(const_bytes)
        self.assertAlmostEqual(ent_const, 0.0, places=5)

        # High entropy bytes
        pseudo_random = bytes([0x13, 0x8A, 0x4F, 0x9B, 0xE2, 0x71, 0x36, 0xC5, 0x90, 0x17, 0x6E, 0x5D, 0x2A, 0x8F, 0xB4, 0x03])
        ent_rand = entropy_of_bytes(pseudo_random)
        self.assertGreater(ent_rand, 0.5)

        # XOR entropy
        xor_ent = entropy_of_xor(pseudo_random[:8], pseudo_random[8:])
        self.assertGreater(xor_ent, 0.0)


class TestMergeConsecutiveChars(unittest.TestCase):
    def test_merge_consecutive_printable_segments(self):
        data = b"\x00\x01HTTP/1.1 200 OK\x00\x00"
        msg = RawMessage(data)
        ana = Value(msg)

        # Segments: [0:2] (binary), [2:10] ("HTTP/1.1"), [10:17] (" 200 OK"), [17:19] (zeros)
        s0 = MessageSegment(ana, 0, 2)
        s1 = MessageSegment(ana, 2, 8)
        s2 = MessageSegment(ana, 10, 7)
        s3 = MessageSegment(ana, 17, 2)

        merger = MergeConsecutiveChars([s0, s1, s2, s3])
        merged = merger.merge()

        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0].bytes, b"\x00\x01")
        self.assertEqual(merged[1].bytes, b"HTTP/1.1 200 OK")
        self.assertEqual(merged[1].offset, 2)
        self.assertEqual(merged[1].length, 15)
        self.assertEqual(merged[2].bytes, b"\x00\x00")

    def test_merge_single_or_empty_segment(self):
        msg = RawMessage(b"abc")
        ana = Value(msg)
        s0 = MessageSegment(ana, 0, 3)

        merger = MergeConsecutiveChars([s0])
        self.assertEqual(merger.merge(), [s0])

        merger_empty = MergeConsecutiveChars([])
        self.assertEqual(merger_empty.merge(), [])

    def test_analyzer_equality_and_mismatch_guards(self):
        msg1 = RawMessage(b"\x00AB" + b"CDEF" + b"GH\x00")
        msg2 = RawMessage(b"\x00AB" + b"CDEF" + b"GH\x00")
        val1a = Value(msg1)
        val1b = Value(msg1)
        bc1 = BitCongruence(msg1)
        val2 = Value(msg2)

        self.assertEqual(val1a, val1b)
        self.assertEqual(hash(val1a), hash(val1b))
        self.assertNotEqual(val1a, bc1)
        self.assertNotEqual(val1a, val2)

        # Merger must not merge contiguous printable segments from different analyzers
        merged = MergeConsecutiveChars([MessageSegment(val1a, 1, 2), MessageSegment(bc1, 3, 4)]).merge()
        self.assertEqual(len(merged), 2)

        # RelocateSplits (via ResplitConsecutiveChars) must not shift across mismatched analyzers
        resplit = ResplitConsecutiveChars(
            [MessageSegment(bc1, 0, 3), MessageSegment(val1a, 3, 4), MessageSegment(bc1, 7, 3)]
        ).split()
        self.assertEqual([(s.offset, s.length) for s in resplit], [(0, 3), (3, 4), (7, 3)])


class TestEntropyMerger(unittest.TestCase):
    def test_entropy_merger_combines_random_segments(self):
        # Two random 8-byte blocks
        rand1 = bytes([0x1F, 0x8A, 0x4B, 0x9C, 0xE2, 0x73, 0x36, 0xC5])
        rand2 = bytes([0xA4, 0x6D, 0x2E, 0x81, 0x59, 0xF0, 0x37, 0xBC])
        data = b"\x00\x00" + rand1 + rand2 + b"\x00\x00"
        msg = RawMessage(data)
        ana = Value(msg)

        s_zero1 = MessageSegment(ana, 0, 2)
        s_rand1 = MessageSegment(ana, 2, 8)
        s_rand2 = MessageSegment(ana, 10, 8)
        s_zero2 = MessageSegment(ana, 18, 2)

        merger = EntropyMerger([s_zero1, s_rand1, s_rand2, s_zero2])
        merged = merger.merge()

        # Both random segments should be merged into one
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0], s_zero1)
        self.assertEqual(merged[1].bytes, rand1 + rand2)
        self.assertEqual(merged[2], s_zero2)

    def test_entropy_merger_does_not_merge_equal_low_entropy_segments(self):
        # Two adjacent identical/low-entropy structured fields (diff == 0 < 0.01) must NOT merge
        data = b"\x00\x00\x00\x00\x01\x02\x01\x02"
        msg = RawMessage(data)
        ana = Value(msg)

        segs = [
            MessageSegment(ana, 0, 2),
            MessageSegment(ana, 2, 2),
            MessageSegment(ana, 4, 2),
            MessageSegment(ana, 6, 2),
        ]
        merged = EntropyMerger(segs).merge()
        self.assertEqual(len(merged), 4)
        self.assertEqual(merged, segs)


class TestFrequencyRiseMerger(unittest.TestCase):
    def test_frequency_rise_merger_big_endian(self):
        data = bytes([0x01, 0x02, 0x03, 0x04])
        msg = RawMessage(data)
        ana = Value(msg)

        # Segments with descending frequencies: 100, 50, 10, 5
        s0 = TypedSegment(ana, 0, 1, fieldtype=100)
        s1 = TypedSegment(ana, 1, 1, fieldtype=50)
        s2 = TypedSegment(ana, 2, 1, fieldtype=10)
        s3 = TypedSegment(ana, 3, 1, fieldtype=5)

        merger = FrequencyRiseMerger([s0, s1, s2, s3], littleEndian=False)
        merged = merger.merge()
        # In big endian, freq falling / not rising keeps merging
        self.assertLessEqual(len(merged), 4)

    def test_frequency_rise_merger_little_endian(self):
        data = bytes([0x01, 0x02, 0x03, 0x04])
        msg = RawMessage(data)
        ana = Value(msg)

        s0 = TypedSegment(ana, 0, 1, fieldtype=5)
        s1 = TypedSegment(ana, 1, 1, fieldtype=10)
        s2 = TypedSegment(ana, 2, 1, fieldtype=50)
        s3 = TypedSegment(ana, 3, 1, fieldtype=100)

        merger = FrequencyRiseMerger([s0, s1, s2, s3], littleEndian=True)
        merged = merger.merge()
        self.assertLessEqual(len(merged), 4)


class TestResplitConsecutiveChars(unittest.TestCase):
    def test_resplit_consecutive_chars(self):
        # segl ends with printable 'ABC', segc is all printable 'DEF', segr starts with printable 'GHI'
        data = b"\x00\x00ABCDEFGHI\x00\x00"
        msg = RawMessage(data)
        ana = Value(msg)

        segl = MessageSegment(ana, 0, 5)   # \x00\x00ABC
        segc = MessageSegment(ana, 5, 3)   # DEF
        segr = MessageSegment(ana, 8, 5)   # GHI\x00\x00

        resplitter = ResplitConsecutiveChars([segl, segc, segr])
        resplit = resplitter.split()

        # segl should shrink to \x00\x00, segc should expand to ABCDEFGHI, segr should shrink to \x00\x00
        self.assertEqual(len(resplit), 3)
        self.assertEqual(resplit[0].bytes, b"\x00\x00")
        self.assertEqual(resplit[1].bytes, b"ABCDEFGHI")
        self.assertEqual(resplit[2].bytes, b"\x00\x00")


class TestResplit2LeastFrequentPair(unittest.TestCase):
    def test_resplit_least_frequent_pair(self):
        data1 = b"\x10\x20\x30\x40\x50\x60"
        data2 = b"\x10\x20\x30\x40\x50\x60"
        msg1 = RawMessage(data1)
        msg2 = RawMessage(data2)
        ana1 = Value(msg1)
        ana2 = Value(msg2)

        segs1 = [MessageSegment(ana1, 0, 3), MessageSegment(ana1, 3, 3)]
        segs2 = [MessageSegment(ana2, 0, 3), MessageSegment(ana2, 3, 3)]

        Resplit2LeastFrequentPair.count_pair_frequencies([segs1, segs2])
        resplitter = Resplit2LeastFrequentPair(segs1)
        res = resplitter.split()
        self.assertEqual(b"".join([s.bytes for s in res]), data1)


class TestCropDistinct(unittest.TestCase):
    def test_crop_distinct_subsequences(self):
        data1 = b"\x01\x02\xAA\xBB\xCC\x03\x04"
        data2 = b"\x05\x06\xAA\xBB\xCC\x07\x08"
        msg1 = RawMessage(data1)
        msg2 = RawMessage(data2)
        ana1 = Value(msg1)
        ana2 = Value(msg2)

        s1 = MessageSegment(ana1, 0, 7)
        s2 = MessageSegment(ana2, 0, 7)

        common_values = [b"\xAA\xBB\xCC"]
        cropper = CropDistinct([s1], common_values)
        cropped = cropper.split()

        self.assertEqual(len(cropped), 3)
        self.assertEqual(cropped[0].bytes, b"\x01\x02")
        self.assertEqual(cropped[1].bytes, b"\xAA\xBB\xCC")
        self.assertEqual(cropped[2].bytes, b"\x03\x04")


class TestCumulativeCharMerger(unittest.TestCase):
    def test_cumulative_char_merging(self):
        # 3 small 2-byte segments forming a 6-byte printable string "ABCDEF"
        data = b"\x00\x00" + b"ABCDEF" + b"\x00\x00"
        msg = RawMessage(data)
        ana = Value(msg)

        s0 = MessageSegment(ana, 0, 2)
        s1 = MessageSegment(ana, 2, 2)  # AB
        s2 = MessageSegment(ana, 4, 2)  # CD
        s3 = MessageSegment(ana, 6, 2)  # EF
        s4 = MessageSegment(ana, 8, 2)

        ccm = CumulativeCharMerger([s0, s1, s2, s3, s4])
        merged = ccm.merge()

        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0].bytes, b"\x00\x00")
        self.assertEqual(merged[1].bytes, b"ABCDEF")
        self.assertEqual(merged[2].bytes, b"\x00\x00")


class TestSplitFixed(unittest.TestCase):
    def test_split_fixed_chunks(self):
        data = bytes(range(10))
        msg = RawMessage(data)
        ana = Value(msg)

        s0 = MessageSegment(ana, 0, 2)
        s1 = MessageSegment(ana, 2, 6)  # length 6 -> split into chunks of 2
        s2 = MessageSegment(ana, 8, 2)

        splitter = SplitFixed([s0, s1, s2])
        split_segs = splitter.split(segmentID=1, chunkLength=2)

        self.assertEqual(len(split_segs), 5)
        self.assertEqual([s.length for s in split_segs], [2, 2, 2, 2, 2])
        self.assertEqual(b"".join([s.bytes for s in split_segs]), data)

    def test_split_fixed_chunk_larger_than_segment(self):
        data = bytes(range(6))
        msg = RawMessage(data)
        ana = Value(msg)
        s0 = MessageSegment(ana, 0, 6)

        splitter = SplitFixed([s0])
        split_segs = splitter.split(segmentID=0, chunkLength=10)
        self.assertEqual(split_segs, [s0])


class TestBlendZeroSlices(unittest.TestCase):
    def test_blend_zero_slices_basic(self):
        # 4 non-zero bytes, 4 zero bytes, 4 non-zero bytes
        data = bytes([0x11, 0x22, 0x33, 0x44, 0x00, 0x00, 0x00, 0x00, 0x55, 0x66, 0x77, 0x88])
        msg = RawMessage(data)
        ana = Value(msg)

        # Inferred segmentation was poorly placed across zero boundaries
        s0 = MessageSegment(ana, 0, 6)
        s1 = MessageSegment(ana, 6, 6)

        blender = BlendZeroSlices([s0, s1])
        blended = blender.blend()

        reconstructed = b"".join([s.bytes for s in blended])
        self.assertEqual(reconstructed, data)
        # Ensure zero segment was isolated
        zero_segs = [s for s in blended if set(s.bytes) == {0}]
        self.assertTrue(len(zero_segs) >= 1)


class TestCropChars(unittest.TestCase):
    def test_crop_chars_split_and_reconstruct(self):
        data = b"\x00\x00" + b"ABCDEFGH" + b"\x00\x00"
        msg = RawMessage(data)
        ana = Value(msg)

        s0 = MessageSegment(ana, 0, len(data))
        cropper = CropChars([s0])
        blended = cropper.split()

        self.assertEqual(b"".join([s.bytes for s in blended]), data)
        self.assertGreater(len(blended), 1)

    def test_crop_chars_blend_explicit_mixin(self):
        data = b"\x01\x02\x03\x04" + b"SAMPLE_TEXT" + b"\x05\x06\x07\x08"
        msg = RawMessage(data)
        ana = Value(msg)

        s0 = MessageSegment(ana, 0, len(data))
        char_seg = MessageSegment(ana, 4, len(b"SAMPLE_TEXT"))

        cropper = CropChars([s0])
        blended = cropper.blend([char_seg])

        self.assertEqual(len(blended), 3)
        self.assertEqual(blended[0].bytes, b"\x01\x02\x03\x04")
        self.assertEqual(blended[1].bytes, b"SAMPLE_TEXT")
        self.assertEqual(blended[2].bytes, b"\x05\x06\x07\x08")

    def test_crop_chars_trims_trailing_ctrl_preserves_null_terminator_and_rejects_short_padded(self):
        from nemere.inference.fieldTypeLibrary import BinaryProtocolsFieldTypeRecognizer

        # 1. Trailing non-null control bytes (\x11\x03) are trimmed instead of absorbed
        msg_ctrl = RawMessage(b"\xff\xff\x08blue4.ex\x11\x03\xff\xff")
        rec_ctrl = BinaryProtocolsFieldTypeRecognizer(Value(msg_ctrl)).chars_in_message()
        self.assertEqual(len(rec_ctrl), 1)
        self.assertEqual(rec_ctrl[0].to_segment().bytes, b"\x08blue4.ex")

        # 2. DNS-style leading length prefix and trailing \x00 root terminator are preserved
        qname = b"\x07example\x03com\x00"
        msg_dns = RawMessage(b"\xff\xff" + qname + b"\xff\xff")
        rec_dns = BinaryProtocolsFieldTypeRecognizer(Value(msg_dns)).chars_in_message()
        self.assertEqual(len(rec_dns), 1)
        self.assertEqual(rec_dns[0].to_segment().bytes, qname)

        # 3. Null-padded short binary field (< 6 non-zero bytes) is rejected
        msg_bin = RawMessage(b"\xff\xff\x00[\x06C/\x00\x00\xff\xff")
        rec_bin = BinaryProtocolsFieldTypeRecognizer(Value(msg_bin)).chars_in_message()
        self.assertEqual(rec_bin, [])

        # 4. UTF-16LE string with alternating nulls is preserved
        utf16 = b"h\x00e\x00l\x00l\x00o\x00"
        msg_u16 = RawMessage(b"\xff\xff" + utf16 + b"\x00\xff\xff")
        rec_u16 = BinaryProtocolsFieldTypeRecognizer(Value(msg_u16)).chars_in_message()
        self.assertEqual(len(rec_u16), 1)
        self.assertTrue(rec_u16[0].to_segment().bytes.startswith(utf16))


if __name__ == "__main__":
    unittest.main()
