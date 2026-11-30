import csv
import io
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from typing import List

from nemere.core import reportWriter
from nemere.core.loader import SpecimenLoader
from nemere.core.message import AbstractMessage
from nemere.core.pcapImporter import TOP_LAYER
from nemere.core.symbol import Symbol, Field, Raw
from nemere.inference.analyzers import NoneAnalysis
from nemere.inference.segments import MessageSegment
from nemere.validation.dissectorMatcher import (
    MessageComparator,
    BaseDissectorMatcher,
    MatrixList,
    MessageScoreStatistics,
    print_result_matrix,
    print_fms,
    get_similarity_quality,
    get_specificity,
    get_format_match_score,
    get_similarity,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def segmentTshark(comparator: MessageComparator, message: AbstractMessage) -> List[MessageSegment]:
    """Segment message exactly according to the tshark dissection ground truth."""
    raw_message = comparator.messages[message] if message in comparator.messages else message
    tformat = comparator.dissections[raw_message]
    segments = []
    offset = 0
    analyzer = NoneAnalysis(message)
    for sfieldtype, fieldlength in tformat:
        segments.append(MessageSegment(analyzer, offset, fieldlength))
        offset += fieldlength
    return segments


def segmentOnePerMsg(message: AbstractMessage) -> List[MessageSegment]:
    """Segment message as a single whole-message segment (under-specific baseline)."""
    return [MessageSegment(NoneAnalysis(message), 0, len(message.data))]


def segmentEachByte(message: AbstractMessage) -> List[MessageSegment]:
    """Segment message into 1-byte segments (over-specific baseline)."""
    segments = []
    analyzer = NoneAnalysis(message)
    for i in range(len(message.data)):
        segments.append(MessageSegment(analyzer, i, 1))
    return segments


def segmentFixedOffsets(message: AbstractMessage, offsets: List[int]) -> List[MessageSegment]:
    """Segment message using explicit segment boundaries/lengths."""
    segments = []
    last_off = 0
    analyzer = NoneAnalysis(message)
    for off in offsets:
        if off > len(message.data):
            break
        segments.append(MessageSegment(analyzer, last_off, off - last_off))
        last_off = off
    if last_off < len(message.data):
        segments.append(MessageSegment(analyzer, last_off, len(message.data) - last_off))
    return segments


class TestFMSValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pcap_path = DATA_DIR / "deduped-orig" / "dns_ictf2010_deduped-100.pcap"
        if not pcap_path.exists():
            raise unittest.SkipTest(f"Test trace {pcap_path} not found.")
        cls.specimens = SpecimenLoader(str(pcap_path), layer=TOP_LAYER)
        cls.comparator = MessageComparator(cls.specimens, layer=TOP_LAYER)
        cls.messages = list(cls.specimens.message_pool.keys())

    def test_exact_groundtruth_fms(self):
        """Exact segmentation according to tshark dissections should yield FMS == 1.0."""
        for msg in self.messages[:10]:
            segs = segmentTshark(self.comparator, msg)
            dm = BaseDissectorMatcher(self.comparator, segs)
            fms = dm.calc_fms()
            self.assertAlmostEqual(fms.score, 1.0, places=5)
            self.assertEqual(fms.exact_count, fms.true_count)
            self.assertEqual(fms.near_count, 0)
            self.assertEqual(fms.specificy, 0)

    def test_under_specific_single_segment_fms(self):
        """Single full-message segment should yield FMS == 0.0."""
        for msg in self.messages[:10]:
            segs = segmentOnePerMsg(msg)
            dm = BaseDissectorMatcher(self.comparator, segs)
            fms = dm.calc_fms()
            self.assertAlmostEqual(fms.score, 0.0, places=5)
            self.assertEqual(fms.exact_count, 0)

    def test_over_specific_each_byte_fms(self):
        """1-byte segments should suffer high specificity penalty."""
        for msg in self.messages[:10]:
            segs = segmentEachByte(msg)
            dm = BaseDissectorMatcher(self.comparator, segs)
            fms = dm.calc_fms()
            # Under extreme over-segmentation, score should be strictly lower than exact matching
            self.assertLess(fms.score, 0.5)

    def test_near_matches_and_weights(self):
        """Slight boundary shifts should produce near matches with exponentially decaying weight."""
        for msg in self.messages[:5]:
            tsegs = segmentTshark(self.comparator, msg)
            if len(tsegs) < 3:
                continue

            # Introduce a 1-byte offset shift on one boundary
            offsets = [s.next_offset for s in tsegs[:-1]]
            shifted_offsets = [offsets[0], offsets[1] - 1] + offsets[2:]
            segs = segmentFixedOffsets(msg, shifted_offsets)

            dm = BaseDissectorMatcher(self.comparator, segs)
            fms = dm.calc_fms()

            # Should have nearCount > 0 and a high but < 1.0 score
            self.assertGreater(fms.near_count, 0)
            self.assertLess(fms.score, 1.0)
            self.assertGreater(fms.score, 0.0)

    def test_fms_score_symmetry_and_bounds(self):
        """FMS score should always be bounded in [0.0, 1.0]."""
        for msg in self.messages[:15]:
            # Random segmentation
            cut_points = sorted(random.sample(range(1, len(msg.data)), min(3, len(msg.data) - 1)))
            segs = segmentFixedOffsets(msg, cut_points)
            dm = BaseDissectorMatcher(self.comparator, segs)
            fms = dm.calc_fms()
            self.assertTrue(0.0 <= fms.score <= 1.0, f"Score out of bounds: {fms.score}")

    def test_segment_list_fms(self):
        """BaseDissectorMatcher.segment_list_fms computes FMS for each segmented message."""
        sample_msgs = self.messages[:3]
        segmented = [segmentOnePerMsg(m) for m in sample_msgs]

        msg_fms = BaseDissectorMatcher.segment_list_fms(self.comparator, segmented)
        self.assertEqual(list(msg_fms.keys()), sample_msgs)
        for msg in sample_msgs:
            fms = msg_fms[msg]
            self.assertIs(fms.message, msg)
            self.assertEqual(fms.inferred_count, 0)
            self.assertIsNotNone(fms.score)

    def test_matrix_list_and_fms_statistics(self):
        """Test MatrixList formatting, MessageScoreStatistics, and scoring helpers."""
        ml = MatrixList()
        ml.headers = ["ColA", "ColB"]
        ml.append(["1", "2"])
        ml_str = str(ml)
        self.assertIn("ColA", ml_str)
        self.assertIn("ColB", ml_str)
        self.assertIn("1", ml_str)
        self.assertIn("2", ml_str)

        # Build symbol and compute segment_list_fms
        sample_msg = self.messages[0]
        field = Field(Raw(nbBytes=len(sample_msg.data)), name="FullField")
        symbol = Symbol(fields=[field], messages=[sample_msg], name="Sym")
        msg_fms = BaseDissectorMatcher.segment_list_fms(self.comparator, [segmentOnePerMsg(sample_msg)])

        # Test MessageScoreStatistics
        mss = MessageScoreStatistics(self.comparator)
        tformat = list(self.comparator.dissections[self.comparator.messages[sample_msg]])
        count = mss.message_count_per_format(symbol, tformat)
        self.assertEqual(count, 1)

        # Test threshold metrics dict
        th_dict = {(50, sample_msg): msg_fms[sample_msg]}
        mmm = MessageScoreStatistics.min_max_mean(th_dict)
        self.assertIn(50, mmm)
        self.assertEqual(mmm[50][0], msg_fms[sample_msg].score)

        # Test printMinMax output
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            MessageScoreStatistics.print_min_max(th_dict)
        finally:
            sys.stdout = old_stdout
        self.assertIn("Overall format matching score statistics:", buf.getvalue())

        # Test helper functions
        th_sym_dict = {(50, symbol): msg_fms[sample_msg]}
        sim_qual = get_similarity_quality(th_sym_dict)
        self.assertEqual(len(sim_qual), 1)
        self.assertEqual(get_specificity(sim_qual), [msg_fms[sample_msg].specificy])
        self.assertEqual(get_format_match_score(sim_qual), [msg_fms[sample_msg].score])
        self.assertEqual(get_similarity(sim_qual), [50])

        # Test printResultMatrix and printFMS
        buf = io.StringIO()
        try:
            sys.stdout = buf
            print_result_matrix([("Sym0", "Format 0", 0.85, 10, 8, 1, 0)])
            print_fms({(50, symbol, ()): (0.85, 10, 8, 1, 0)}, withsymbols=False)
        finally:
            sys.stdout = old_stdout
        self.assertIn("Quality", buf.getvalue())
        self.assertIn("### 50", buf.getvalue())

    def test_count_matches_and_score_statistics_csv(self):
        """Test countMatches and writeReport including true field bound count."""
        sample_msg = self.messages[0]
        segs = segmentTshark(self.comparator, sample_msg)
        dm = BaseDissectorMatcher(self.comparator, segs)
        fms = dm.calc_fms()

        formatmatchmetrics = {sample_msg: fms}
        exactcount, offbyonecount, offbymorecount, trueboundcount = reportWriter.count_matches(formatmatchmetrics.values())
        self.assertEqual(exactcount, fms.exact_count)
        self.assertEqual(offbyonecount, 0)
        self.assertEqual(offbymorecount, 0)
        self.assertEqual(trueboundcount, fms.true_count)
        self.assertGreater(trueboundcount, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            reportWriter.write_report(formatmatchmetrics, 1.23, self.comparator, "test_run", folder=tmpdir)
            score_csv = os.path.join(tmpdir, "ScoreStatistics.csv")
            self.assertTrue(os.path.exists(score_csv))
            with open(score_csv, "r") as f:
                reader = csv.reader(f)
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertIn("trueboundcount", rows[0])
            truebound_idx = rows[0].index("trueboundcount")
            self.assertEqual(int(rows[1][truebound_idx]), trueboundcount)


class TestBaseDissectorMatcherUnit(unittest.TestCase):
    """Self-contained unit tests for MessageComparator and BaseDissectorMatcher without PCAP dependencies."""

    def test_lookup_values_for_field_name_with_message_subset(self):
        """MessageComparator.lookupValues4FieldName restricts results when messages are supplied."""
        from unittest.mock import MagicMock
        from nemere.core.message import RawMessage

        raw1, raw2, raw3 = RawMessage(b"\x00\x01"), RawMessage(b"\x00\x02"), RawMessage(b"\x00\x03")
        l4_1, l4_2, l4_3 = RawMessage(b"\x01"), RawMessage(b"\x02"), RawMessage(b"\x03")

        pm1, pm2, pm3 = MagicMock(), MagicMock(), MagicMock()
        pm1.get_values_by_name.return_value = ["0001"]
        pm2.get_values_by_name.return_value = ["0002"]
        pm3.get_values_by_name.return_value = ["0003"]

        mc = object.__new__(MessageComparator)
        mc._dissections = {raw1: pm1, raw2: pm2, raw3: pm3}
        mc._specimens = MagicMock()
        mc._specimens.message_pool = {l4_1: raw1, l4_2: raw2, l4_3: raw3}
        mc.messages = mc._specimens.message_pool

        self.assertEqual(mc.lookup_values_for_field_name("dns.id"), ["0001", "0002", "0003"])
        self.assertEqual(mc.lookup_values_for_field_name("dns.id", messages=[l4_1, l4_3]), ["0001", "0003"])
        self.assertEqual(mc.lookup_values_for_field_name("dns.id", messages=[raw2]), ["0002"])
        self.assertEqual(mc.lookup_values_for_field_name("dns.id", messages=[]), [])

    def test_segment_list_fms_independent_per_message(self):
        """BaseDissectorMatcher.segment_list_fms computes an independent FormatMatchScore for each message."""
        from unittest.mock import MagicMock
        from nemere.core.message import RawMessage

        # Two 8-byte messages with identical inferred boundaries [2, 4, 8] but different true formats
        raw1, raw2 = RawMessage(b"\x01" * 8), RawMessage(b"\x02" * 8)
        msg1, msg2 = RawMessage(b"\x01" * 8), RawMessage(b"\x02" * 8)

        # msg1 true field lengths: [2, 2, 4] (ends [2, 4, 8]) -> matches inferred [2, 4, 8] exactly (FMS == 1.0)
        # msg2 true field lengths: [4, 4] (ends [4, 8]) -> differs from inferred [2, 4, 8] (FMS < 1.0)
        tformat1 = [("a", 2), ("b", 2), ("c", 4)]
        tformat2 = [("x", 4), ("y", 4)]

        pm1, pm2 = MagicMock(), MagicMock()
        pm1.get_type_sequence.return_value = tformat1
        pm2.get_type_sequence.return_value = tformat2

        mc = object.__new__(MessageComparator)
        mc._dissections = {raw1: pm1, raw2: pm2}
        mc._specimens = MagicMock()
        mc._specimens.message_pool = {msg1: raw1, msg2: raw2}
        mc.messages = mc._specimens.message_pool
        mc.debug = False

        segs1 = segmentFixedOffsets(msg1, [2, 4])
        segs2 = segmentFixedOffsets(msg2, [2, 4])

        fms_by_msg = BaseDissectorMatcher.segment_list_fms(mc, [segs1, segs2])
        self.assertEqual(list(fms_by_msg.keys()), [msg1, msg2])
        self.assertIs(fms_by_msg[msg1].message, msg1)
        self.assertIs(fms_by_msg[msg2].message, msg2)
        self.assertAlmostEqual(fms_by_msg[msg1].score, 1.0, places=5)
        self.assertLess(fms_by_msg[msg2].score, 1.0)

    def test_gapped_and_unsorted_segments(self):
        """BaseDissectorMatcher supports gapped (leading/interior/trailing) and unsorted segment sequences."""
        from unittest.mock import MagicMock
        from nemere.core.message import RawMessage

        msg = RawMessage(b"\xaa" * 10)
        analyzer = NoneAnalysis(msg)

        # True format has field ends [2, 5, 7, 10]
        pm = MagicMock()
        pm.get_type_sequence.return_value = [("a", 2), ("b", 3), ("c", 2), ("d", 3)]

        mc = object.__new__(MessageComparator)
        mc._dissections = {msg: pm}
        mc._specimens = MagicMock()
        mc._specimens.message_pool = {msg: msg}
        mc.messages = mc._specimens.message_pool
        mc.debug = False

        # Interior gap (2..5) and trailing gap (7..10), given in reverse (unsorted) order
        seg_first = MessageSegment(analyzer, 0, 2)
        seg_second = MessageSegment(analyzer, 5, 2)
        dm = BaseDissectorMatcher(mc, [seg_second, seg_first])
        self.assertEqual(dm.inferred_fields, [0, 2, 5, 7, 10])
        fms = dm.calc_fms()
        self.assertAlmostEqual(fms.score, 1.0, places=5)
        self.assertEqual(fms.exact_matches, [2, 5, 7])
        self.assertEqual(fms.symbol, [seg_first, seg_second])

        # Leading gap (0..3) and trailing gap (7..10)
        pm_lead = MagicMock()
        pm_lead.get_type_sequence.return_value = [("a", 3), ("b", 4), ("c", 3)]
        mc._dissections = {msg: pm_lead}
        dm_lead = BaseDissectorMatcher(mc, [MessageSegment(analyzer, 3, 4)])
        self.assertEqual(dm_lead.inferred_fields, [0, 3, 7, 10])
        self.assertAlmostEqual(dm_lead.calc_fms().score, 1.0, places=5)

    def test_near_matches_excludes_message_boundaries(self):
        """near_matches and inferred_in_dissector_scopes exclude message start (0) and end (msglen)."""
        from unittest.mock import MagicMock
        from nemere.core.message import RawMessage

        msg = RawMessage(b"\x01" * 10)
        # True fields: 2 bytes, 6 bytes, 2 bytes -> true field ends [2, 8, 10]
        # Scope for true boundary 8 has right = 10 -> pivr = 8 - 1 + (10 - 8)//2 = 8 (or if right=12, pivr includes msglen)
        # With true fields [2, 5, 3] -> ends [2, 7, 10], for 7: left=2, center=7, right=10 -> pivl=4, pivr=7 (not reaching 10)
        # If dissection has trailing field of 2 bytes or if scope reaches 0 or msglen:
        # e.g. true ends [1, 9, 10] -> for center=1: left=10 (wraparound), pivl=1, pivr=4.
        # If dissection has ends beyond or equal so scope covers 0 or msglen, e.g., single-segment inference [0, 10]:
        pm = MagicMock()
        pm.get_type_sequence.return_value = [("a", 2), ("b", 6), ("c", 2)]

        mc = object.__new__(MessageComparator)
        mc._dissections = {msg: pm}
        mc._specimens = MagicMock()
        mc._specimens.message_pool = {msg: msg}
        mc.messages = mc._specimens.message_pool
        mc.debug = False

        # Single whole-message segment -> _inferredFields = [0, 10] (no interior boundaries)
        segs = segmentOnePerMsg(msg)
        dm = BaseDissectorMatcher(mc, segs)
        # Even if a scope were to cover 0 or 10, near_matches and inferred_in_dissector_scopes must exclude 0 and 10
        dm._dissectionFields = [1, 9, 10]  # artificial ends where scope could overlap with boundaries if not excluded
        self.assertEqual(dm.near_matches(), {})
        self.assertEqual(dm.inferred_in_dissector_scopes(), {})


if __name__ == "__main__":
    unittest.main()
