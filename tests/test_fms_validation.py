import io
from pathlib import Path
import random
import sys
import unittest
from typing import List

from nemere.core.loader import SpecimenLoader
from nemere.core.message import AbstractMessage
from nemere.core.pcap_importer import TOP_LAYER
from nemere.core.symbol import Symbol, Field, Raw
from nemere.inference.analyzers import NoneAnalysis
from nemere.inference.segments import MessageSegment
from nemere.validation.dissectorMatcher import (
    MessageComparator,
    BaseDissectorMatcher,
    DissectorMatcher,
    MatrixList,
    MessageScoreStatistics,
    printResultMatrix,
    printFMS,
    getSimilarityquality,
    getSpecificity,
    getFormatMatchScore,
    getSimilarity,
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
    analyzer = NoneAnalysis(message)
    return [MessageSegment(analyzer, i, 1) for i in range(len(message.data))]


def segmentFixedLength(message: AbstractMessage, length: int = 4) -> List[MessageSegment]:
    """Segment message into fixed-length chunks."""
    analyzer = NoneAnalysis(message)
    segments = []
    msg_len = len(message.data)
    for i in range(0, msg_len, length):
        seg_len = min(length, msg_len - i)
        segments.append(MessageSegment(analyzer, i, seg_len))
    return segments


def segmentRandom(message: AbstractMessage, rng: random.Random) -> List[MessageSegment]:
    """Segment message into pseudo-random chunks."""
    msg_len = len(message.data)
    analyzer = NoneAnalysis(message)
    if msg_len <= 1:
        return [MessageSegment(analyzer, 0, msg_len)]
    # Pick random internal split points
    num_splits = rng.randint(1, min(msg_len - 1, 10))
    split_points = sorted(rng.sample(range(1, msg_len), num_splits))
    boundaries = [0] + split_points + [msg_len]
    segments = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        segments.append(MessageSegment(analyzer, start, end - start))
    return segments


class TestFMSValidation(unittest.TestCase):
    PCAP = str(DATA_DIR / "maxdiff-fromOrig" / "ntp_SMIA-20111010_maxdiff-100.pcap")

    @classmethod
    def setUpClass(cls):
        cls.specimens = SpecimenLoader(cls.PCAP, layer=TOP_LAYER)
        cls.comparator = MessageComparator(cls.specimens, layer=TOP_LAYER)
        cls.messages = list(cls.specimens.messagePool.keys())

    def test_tshark_groundtruth_fms(self):
        """Ground truth segmentation must yield an FMS score of exactly 1.0 for all messages."""
        for msg in self.messages:
            segments = segmentTshark(self.comparator, msg)
            matcher = BaseDissectorMatcher(self.comparator, segments)
            fms = matcher.calcFMS()

            self.assertAlmostEqual(fms.score, 1.0, places=5)
            self.assertAlmostEqual(fms.specificyPenalty, 1.0, places=5)
            self.assertAlmostEqual(fms.matchGain, 1.0, places=5)
            self.assertEqual(fms.exactCount, fms.trueCount)
            self.assertEqual(fms.nearCount, 0)
            self.assertEqual(fms.specificy, 0)
            self.assertEqual(len(fms.exactMatches), fms.trueCount)

    def test_dummy_segmenters_relative_performance(self):
        """FMS score for ground truth must strictly outperform dummy segmentation baselines."""
        rng = random.Random(42)

        tshark_scores = []
        whole_scores = []
        eachbyte_scores = []
        fixed_scores = []
        random_scores = []

        for msg in self.messages:
            # Ground truth
            tshark_fms = BaseDissectorMatcher(self.comparator, segmentTshark(self.comparator, msg)).calcFMS()
            tshark_scores.append(tshark_fms.score)

            # Whole message
            whole_fms = BaseDissectorMatcher(self.comparator, segmentOnePerMsg(msg)).calcFMS()
            whole_scores.append(whole_fms.score)

            # Each byte
            eachbyte_fms = BaseDissectorMatcher(self.comparator, segmentEachByte(msg)).calcFMS()
            eachbyte_scores.append(eachbyte_fms.score)

            # Fixed length (4 bytes)
            fixed_fms = BaseDissectorMatcher(self.comparator, segmentFixedLength(msg, 4)).calcFMS()
            fixed_scores.append(fixed_fms.score)

            # Random
            rand_fms = BaseDissectorMatcher(self.comparator, segmentRandom(msg, rng)).calcFMS()
            random_scores.append(rand_fms.score)

        avg_tshark = sum(tshark_scores) / len(tshark_scores)
        avg_whole = sum(whole_scores) / len(whole_scores)
        avg_eachbyte = sum(eachbyte_scores) / len(eachbyte_scores)
        avg_fixed = sum(fixed_scores) / len(fixed_scores)
        avg_random = sum(random_scores) / len(random_scores)

        self.assertAlmostEqual(avg_tshark, 1.0, places=5)
        self.assertGreater(avg_tshark, avg_whole)
        self.assertGreater(avg_tshark, avg_eachbyte)
        self.assertGreater(avg_tshark, avg_fixed)
        self.assertGreater(avg_tshark, avg_random)

    def test_whole_message_penalty(self):
        """Whole-message segmentation should incur an under-specificity penalty."""
        for msg in self.messages:
            segments = segmentOnePerMsg(msg)
            matcher = BaseDissectorMatcher(self.comparator, segments)
            fms = matcher.calcFMS()

            # For messages with > 1 true field, score < 1.0 and penalty < 1.0
            if fms.trueCount > 0:
                self.assertLess(fms.score, 1.0)
                self.assertLess(fms.specificyPenalty, 1.0)
                self.assertEqual(fms.inferredCount, 0)

    def test_each_byte_penalty(self):
        """Single-byte segmentation should incur an over-specificity penalty."""
        for msg in self.messages:
            segments = segmentEachByte(msg)
            matcher = BaseDissectorMatcher(self.comparator, segments)
            fms = matcher.calcFMS()

            if len(msg.data) > fms.trueCount + 1:
                self.assertLess(fms.score, 1.0)
                self.assertLess(fms.specificyPenalty, 1.0)
                self.assertEqual(fms.inferredCount, len(msg.data) - 1)

    def test_dissector_matcher_with_symbol(self):
        """DissectorMatcher correctly compares a Netzob Symbol to ground truth."""
        sample_msg = self.messages[0]
        # Create a single-field Symbol containing the message
        field = Field(Raw(nbBytes=len(sample_msg.data)), name="FullField")
        symbol = Symbol(fields=[field], messages=[sample_msg], name="TestSymbol")

        dm = DissectorMatcher(self.comparator, symbol)
        fms_list = dm.calcFMS()
        self.assertEqual(len(fms_list), 1)
        fms = fms_list[0]
        self.assertEqual(fms.inferredCount, 0)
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

        # Build symbol and compute symbolListFMS
        sample_msg = self.messages[0]
        field = Field(Raw(nbBytes=len(sample_msg.data)), name="FullField")
        symbol = Symbol(fields=[field], messages=[sample_msg], name="Sym")
        msg_fms = DissectorMatcher.symbolListFMS(self.comparator, [symbol])

        # Test MessageScoreStatistics
        mss = MessageScoreStatistics(self.comparator)
        tformat = list(self.comparator.dissections[self.comparator.messages[sample_msg]])
        count = mss.messageCountPerFormat(symbol, tformat)
        self.assertEqual(count, 1)

        # Test threshold metrics dict
        th_dict = {(50, sample_msg): msg_fms[sample_msg]}
        mmm = MessageScoreStatistics.minMaxMean(th_dict)
        self.assertIn(50, mmm)
        self.assertEqual(mmm[50][0], msg_fms[sample_msg].score)

        # Test printMinMax output
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            MessageScoreStatistics.printMinMax(th_dict)
        finally:
            sys.stdout = old_stdout
        self.assertIn("Overall format matching score statistics:", buf.getvalue())

        # Test helper functions
        th_sym_dict = {(50, symbol): msg_fms[sample_msg]}
        sim_qual = getSimilarityquality(th_sym_dict)
        self.assertEqual(len(sim_qual), 1)
        self.assertEqual(getSpecificity(sim_qual), [msg_fms[sample_msg].specificy])
        self.assertEqual(getFormatMatchScore(sim_qual), [msg_fms[sample_msg].score])
        self.assertEqual(getSimilarity(sim_qual), [50])

        # Test printResultMatrix and printFMS
        buf = io.StringIO()
        try:
            sys.stdout = buf
            printResultMatrix([("Sym0", "Format 0", 0.85, 10, 8, 1, 0)])
            printFMS({(50, symbol, ()): (0.85, 10, 8, 1, 0)}, withsymbols=False)
        finally:
            sys.stdout = old_stdout
        self.assertIn("Quality", buf.getvalue())
        self.assertIn("### 50", buf.getvalue())
