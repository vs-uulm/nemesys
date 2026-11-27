"""
Unit tests for nemere.visualization.simplePrint and all SegmentPrinter subclasses.
"""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nemere.core.evaluationHelpers import StartupFilecheck
from nemere.core.loader import SpecimenLoader
from nemere.core.message import RawMessage, AbstractMessage
from nemere.core.pcapImporter import TOP_LAYER
from nemere.core.reportWriter import write_report, write_field_types_tikz, write_segmented_messages_to_csv
from nemere.inference.analyzers import Value, NoneAnalysis
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import DistanceCalculator, Template, FieldTypeTemplate
from nemere.validation.dissectorMatcher import (
    MessageComparator,
    BaseComparator,
    FormatMatchScore,
    BaseDissectorMatcher,
)
from nemere.visualization.simplePrint import (
    print_matrix,
    align_discrete_values,
    tabu_seq_of_seg,
    resolve_idx_to_seg,
    print_marked_bytes_in_message,
    mark_segment_in_message,
    inferred_for_segment,
    mark_seg_near_match,
    SegmentPrinter,
    ComparingPrinter,
    FieldtypeHelper,
    FieldtypeComparingPrinter,
    FieldClassesPrinter,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestSimplePrintStandaloneFunctions(unittest.TestCase):
    def setUp(self):
        self.msg1 = RawMessage(b"\x01\x02\x03\x04\x05\x06\x07\x08")
        self.msg2 = RawMessage(b"\x11\x22\x33\x44\x55\x66\x77\x88")
        self.ana1 = Value(self.msg1)
        self.ana2 = Value(self.msg2)
        self.seg1 = MessageSegment(self.ana1, 0, 4)
        self.seg2 = MessageSegment(self.ana1, 4, 4)
        self.seg3 = MessageSegment(self.ana2, 0, 8)

    def test_print_matrix(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            print_matrix([[1.23456, "foo"], [7.89, "bar"]], headers=["Col1", "Col2"])
        output = buf.getvalue()
        self.assertIn("1.235", output)
        self.assertIn("foo", output)
        self.assertIn("Col1", output)

    def test_align_discrete_values(self):
        listA = [2, 5, 8]
        listB = [1, 2, 4, 7, 9]
        resA, resB = align_discrete_values(listA, listB)
        self.assertEqual(len(resA), len(resB))
        self.assertEqual(resA, [None, 2, 5, 8, None])
        self.assertEqual(resB, [1, 2, 4, 7, 9])

        # Edge cases: empty lists
        emptyA, emptyB = align_discrete_values([], [])
        self.assertEqual(emptyA, [])
        self.assertEqual(emptyB, [])

        # One empty list
        a_only_a, a_only_b = align_discrete_values([1, 2], [])
        self.assertEqual(a_only_a, [1, 2])
        self.assertEqual(a_only_b, [None, None])

        b_only_a, b_only_b = align_discrete_values([], [1, 2])
        self.assertEqual(b_only_a, [None, None])
        self.assertEqual(b_only_b, [1, 2])

    def test_tabu_seq_of_seg(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            tabu_seq_of_seg([[self.seg1, self.seg2], [self.seg3, None]])
        output = buf.getvalue()
        self.assertIn("01020304", output)
        self.assertIn("05060708", output)
        self.assertIn("1122334455667788", output)

    def test_resolve_idx_2_seg(self):
        dc = DistanceCalculator([self.seg1, self.seg2])
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            resolve_idx_to_seg(dc, [[0, 1], [-1, 0]])
        output = buf.getvalue()
        self.assertIn("01020304", output)
        self.assertIn("05060708", output)

    def test_print_marked_bytes_in_message(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            print_marked_bytes_in_message(self.msg1, 2, 4, subStart=0, subEnd=6)
        output = buf.getvalue()
        # Byte values 0102 (prefix), 0304 (marked in color 10), 0506 (suffix)
        self.assertIn("0102", output)
        self.assertIn("0304", output)
        self.assertIn("0506", output)

    def test_mark_segment_in_message(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            mark_segment_in_message(self.seg1)
        output = buf.getvalue()
        self.assertIn("01020304", output)

        # With Template
        templ = Template(self.seg1, [self.seg1, self.seg2])
        buf_templ = io.StringIO()
        with patch("sys.stdout", buf_templ):
            mark_segment_in_message(templ)
        output_templ = buf_templ.getvalue()
        self.assertIn("01020304", output_templ)
        self.assertIn("05060708", output_templ)

    def test_inferred_4_segment(self):
        seg_list = [[self.seg1, self.seg2], [self.seg3]]
        found = inferred_for_segment(self.seg2, seg_list)
        self.assertEqual(found, [self.seg1, self.seg2])

        found2 = inferred_for_segment(self.seg3, seg_list)
        self.assertEqual(found2, [self.seg3])

    def test_mark_seg_near_match(self):
        pcap_path = str(DATA_DIR / "maxdiff-fromOrig" / "ntp_SMIA-20111010_maxdiff-100.pcap")
        if not os.path.exists(pcap_path):
            self.skipTest(f"PCAP file {pcap_path} not found")

        specimens = SpecimenLoader(pcap_path, layer=TOP_LAYER)
        comparator = MessageComparator(specimens)

        msg = list(specimens.message_pool.keys())[0]
        ana = Value(msg)
        s0 = MessageSegment(ana, 0, 2)
        s1 = MessageSegment(ana, 2, 2)

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            mark_seg_near_match(s0, [[s0, s1]], comparator, withContext=2)
        output = buf.getvalue()
        self.assertTrue(len(output) > 0)

        # With Template
        templ = Template(s0, [s0, s1])
        buf2 = io.StringIO()
        with patch("sys.stdout", buf2):
            mark_seg_near_match(templ, [[s0, s1]], comparator, withContext=False)
        output2 = buf2.getvalue()
        self.assertTrue(len(output2) > 0)


class TestSegmentPrinter(unittest.TestCase):
    def setUp(self):
        self.msg1 = RawMessage(b"\x10\x20\x30\x40\x50\x60")
        self.msg2 = RawMessage(b"\xAA\xBB\xCC\xDD\xEE\xFF")
        self.ana1 = Value(self.msg1)
        self.ana2 = Value(self.msg2)

        self.seg1_0 = MessageSegment(self.ana1, 0, 2)
        self.seg1_1 = MessageSegment(self.ana1, 2, 4)
        self.seg2_0 = MessageSegment(self.ana2, 0, 3)
        self.seg2_1 = MessageSegment(self.ana2, 3, 3)

        self.segments_per_msg = [[self.seg1_0, self.seg1_1], [self.seg2_0, self.seg2_1]]
        self.printer = SegmentPrinter(self.segments_per_msg)

    def test_slice_message_data(self):
        data, abs_slice = SegmentPrinter._slice_message_data(self.msg1, None)
        self.assertEqual(data, b"\x10\x20\x30\x40\x50\x60")
        self.assertEqual(abs_slice, (0, 6))

        data, abs_slice = SegmentPrinter._slice_message_data(self.msg1, (1, 4))
        self.assertEqual(data, b"\x20\x30\x40")
        self.assertEqual(abs_slice, (1, 4))

        data, abs_slice = SegmentPrinter._slice_message_data(self.msg1, (None, 3))
        self.assertEqual(data, b"\x10\x20\x30")
        self.assertEqual(abs_slice, (0, 3))

        data, abs_slice = SegmentPrinter._slice_message_data(self.msg1, (3, None))
        self.assertEqual(data, b"\x40\x50\x60")
        self.assertEqual(abs_slice, (3, 6))

    def test_prepare_mark(self):
        self.assertEqual(SegmentPrinter._prepare_mark((1, 3), (0, 6)), (1, 3))
        self.assertEqual(SegmentPrinter._prepare_mark(self.seg1_0, (0, 6)), (0, 2))
        self.assertIsNone(SegmentPrinter._prepare_mark(None, (0, 6)))

        with self.assertRaises(AssertionError):
            SegmentPrinter._prepare_mark((0, 5), (1, 4))

    def test_inferred_field_starts_and_ends(self):
        self.assertEqual(self.printer._inferred_field_starts(self.msg1), [0, 2])
        self.assertEqual(self.printer._inferred_field_ends(self.msg1), [2, 6])
        self.assertEqual(self.printer._true_field_ends(self.msg1), ())

    def test_to_console_basic_and_with_options(self):
        # Default full output
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            self.printer.to_console()
        output = buf.getvalue()
        self.assertIn("1020", output)
        self.assertIn("30405060", output)
        self.assertIn("aabbcc", output)
        self.assertIn("ddeeff", output)

        # With selected message and mark
        buf_sel = io.StringIO()
        with patch("sys.stdout", buf_sel):
            self.printer.to_console(selectMessages=[self.msg1], mark=(0, 2), messageSlice=(0, 4))
        out_sel = buf_sel.getvalue()
        self.assertIn("1020", out_sel)
        self.assertIn("3040", out_sel)
        self.assertNotIn("ddeeff", out_sel)

    def test_to_tikz(self):
        tikz = self.printer.to_tikz()
        self.assertIn("\\begin{tikzpicture}", tikz)
        self.assertIn("\\end{tikzpicture}", tikz)
        self.assertIn("coordinate(m0f0)", tikz)
        self.assertIn("node[right=of m0f0", tikz)
        self.assertIn("10", tikz)
        self.assertIn("20", tikz)
        self.assertIn("\\node[fit=(m0f1)(m0f2), tfe] {};", tikz)
        self.assertIn("\\node[fit=(m0f3)(m0f6), tfe] {};", tikz)

        # With custom styles
        custom_styles = ["customstyle/.style={fill=red}"]
        tikz_custom = self.printer.to_tikz(selectMessages=[self.msg2], styles=custom_styles)
        self.assertIn("customstyle/.style={fill=red}", tikz_custom)
        self.assertIn("aa", tikz_custom)

    def test_to_tikz_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.printer.to_tikz_file(folder=tmpdir)
            tikz_path = os.path.join(tmpdir, "inferredMessages.tikz")
            self.assertTrue(os.path.exists(tikz_path))
            with open(tikz_path, "r") as f:
                content = f.read()
            self.assertIn("\\begin{tikzpicture}", content)

            # Re-running with existing file appends timestamp
            self.printer.to_tikz_file(folder=tmpdir)
            files = os.listdir(tmpdir)
            self.assertEqual(len(files), 2)

            # Invalid non-directory folder
            with self.assertRaises(NotADirectoryError):
                self.printer.to_tikz_file(folder=os.path.join(tmpdir, "nonexistent"))


class TestComparingPrinter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pcap_path = str(DATA_DIR / "maxdiff-fromOrig" / "ntp_SMIA-20111010_maxdiff-100.pcap")
        if not os.path.exists(cls.pcap_path):
            raise unittest.SkipTest(f"PCAP file {cls.pcap_path} not found")
        cls.specimens = SpecimenLoader(cls.pcap_path, layer=TOP_LAYER)
        cls.comparator = MessageComparator(cls.specimens)

    def setUp(self):
        self.msg = list(self.specimens.message_pool.keys())[0]
        self.ana = Value(self.msg)
        self.s0 = MessageSegment(self.ana, 0, 2)
        self.s1 = MessageSegment(self.ana, 2, 2)
        self.s2 = MessageSegment(self.ana, 4, len(self.msg.data) - 4)
        self.cprinter = ComparingPrinter(self.comparator, [[self.s0, self.s1, self.s2]])

    def test_comparing_printer_true_field_ends_and_labels(self):
        tfe = self.cprinter._true_field_ends(self.msg)
        self.assertIsInstance(tfe, (list, tuple))
        self.assertTrue(len(tfe) > 0)

        colorlabels = self.cprinter._offset_to_color_label(self.msg)
        self.assertEqual(len(colorlabels), len(self.msg.data))

        textlabels = self.cprinter._offset_to_text_label(self.msg)
        self.assertIsInstance(textlabels, dict)
        self.assertTrue(len(textlabels) > 0)

    def test_comparing_printer_to_console(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            self.cprinter.to_console([self.msg])
        output = buf.getvalue()
        self.assertTrue(len(output) > 0)
        # Verify spaces separating true fields in hex output
        self.assertIn(" ", output)

    def test_comparing_printer_to_tikz(self):
        tikz = self.cprinter.to_tikz([self.msg])
        self.assertIn("\\begin{tikzpicture}", tikz)
        self.assertIn("\\end{tikzpicture}", tikz)
        self.assertIn("true fields: SPACE | inferred fields: framed box", tikz)
        self.assertIn("1ex", tikz)
        self.assertIn("\\definecolor{col", tikz)
        self.assertIn("True field type colors:", tikz)
        self.assertIn("\\colorbox{col", tikz)
        self.assertIn("label={[tfelabel]below:\\sffamily\\tiny ", tikz)

    def test_tprint_interleaved_delegates_to_comparing_printer(self):
        from nemere.inference.segmentHandler import symbols_from_segments
        symbols = symbols_from_segments([[self.s0, self.s1, self.s2]])
        tikz_from_tprint = self.comparator.tprint_interleaved(symbols)
        tikz_from_cprinter = self.cprinter.to_tikz([self.msg])
        self.assertEqual(tikz_from_tprint, tikz_from_cprinter)

    def test_comparing_printer_base_comparator_fallback(self):
        # When comparator is a BaseComparator (not a MessageComparator)
        base_comp = BaseComparator(self.specimens)
        cp_base = ComparingPrinter(base_comp, [[self.s0, self.s1, self.s2]])

        self.assertEqual(cp_base._true_field_ends(self.msg), ())
        self.assertEqual(cp_base._offset_to_color_label(self.msg), [])
        self.assertEqual(cp_base._offset_to_text_label(self.msg), {})
        tikz_base = cp_base.to_tikz([self.msg])
        self.assertIn("\\begin{tikzpicture}", tikz_base)
        self.assertNotIn("True field type colors:", tikz_base)

    def test_write_report_with_comparing_printer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            msgs = list(self.specimens.message_pool.keys())[:3]
            format_metrics = {}
            for idx, m in enumerate(msgs):
                ana = Value(m)
                if idx == 0:
                    segs = [MessageSegment(ana, 0, 2), MessageSegment(ana, 2, len(m.data) - 2)]
                elif idx == 1:
                    segs = [MessageSegment(ana, 0, 4), MessageSegment(ana, 4, len(m.data) - 4)]
                else:
                    segs = [MessageSegment(ana, 0, len(m.data))]
                fms = BaseDissectorMatcher(self.comparator, segs).calc_fms()
                fms.symbol = segs
                format_metrics[m] = fms

            write_report(
                format_metrics, 1.23, self.comparator, "test_run", folder=tmpdir, withTitle=False
            )
            tikz_file = os.path.join(tmpdir, "example-inference-minmeanmax.tikz")
            self.assertTrue(os.path.exists(tikz_file))
            with open(tikz_file, "r") as f:
                content = f.read()
            self.assertIn("FMS values:", content)
            self.assertIn("\\begin{tikzpicture}", content)

    def test_write_segmented_messages_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            write_segmented_messages_to_csv([[self.s0, self.s1, self.s2]], folder=tmpdir)
            csv_path = os.path.join(tmpdir, "SegmentedMessages.csv")
            self.assertTrue(os.path.exists(csv_path))
            with open(csv_path, "r") as f:
                content = f.read()
            self.assertTrue(len(content) > 0)


class TestFieldtypeHelper(unittest.TestCase):
    def setUp(self):
        self.msg1 = RawMessage(b"\x01\x02\x03\x04\x05\x06\x07\x08")
        self.msg2 = RawMessage(b"\x11\x22\x33\x44\x55\x66\x77\x88")
        self.ana1 = Value(self.msg1)
        self.ana2 = Value(self.msg2)

        self.seg1_0 = MessageSegment(self.ana1, 0, 4)
        self.seg1_1 = MessageSegment(self.ana1, 4, 4)
        self.seg2_0 = MessageSegment(self.ana2, 0, 4)
        self.seg2_1 = MessageSegment(self.ana2, 4, 4)

        self.ftt1 = FieldTypeTemplate([self.seg1_0, self.seg2_0])
        self.ftt1.fieldtype = "HEADER_ID"
        self.ftt2 = FieldTypeTemplate([self.seg1_1, self.seg2_1])
        self.ftt2.fieldtype = "PAYLOAD_DATA"

        self.helper = FieldtypeHelper([self.ftt1, self.ftt2])

    def test_helper_initialization_and_mappings(self):
        self.assertEqual(len(self.helper.segmented_messages[self.msg1]), 2)
        self.assertEqual(len(self.helper.segmented_messages[self.msg2]), 2)
        self.assertEqual(self.helper._segments2labels[self.seg1_0], "HEADER_ID")
        self.assertEqual(self.helper._segments2labels[self.seg1_1], "PAYLOAD_DATA")

    def test_helper_recursive_templates(self):
        # Nested template inside FieldTypeTemplate
        inner_templ = Template(self.seg1_0, [self.seg1_0, self.seg2_0])
        nested_ftt = FieldTypeTemplate([inner_templ])
        nested_ftt.fieldtype = "NESTED_TYPE"

        labels = FieldtypeHelper.segments_to_labels([nested_ftt])
        self.assertEqual(labels[self.seg1_0], "NESTED_TYPE")
        self.assertEqual(labels[self.seg2_0], "NESTED_TYPE")

    def test_helper_offset_to_color_label(self):
        offlab1 = self.helper.offset_to_color_label(self.msg1)
        self.assertEqual(offlab1, ["HEADER_ID"] * 4 + ["PAYLOAD_DATA"] * 4)

        # Message with gaps
        msg_gap = RawMessage(b"\x00\x00\x01\x02\x03\x04\x00\x00\x00\x00")
        ana_gap = Value(msg_gap)
        seg_mid = MessageSegment(ana_gap, 2, 4)
        ftt_mid = FieldTypeTemplate([seg_mid])
        ftt_mid.fieldtype = "MID_FIELD"
        helper_gap = FieldtypeHelper([ftt_mid])
        offlab_gap = helper_gap.offset_to_color_label(msg_gap)
        self.assertEqual(offlab_gap, [None, None] + ["MID_FIELD"] * 4 + [None, None, None, None])

    def test_helper_colorHashStyles(self):
        styles, ftstyles, ftcolornames, ftcolors = self.helper.color_hash_styles([self.msg1, self.msg2])
        self.assertEqual(len(styles), 2)
        self.assertEqual(len(ftstyles), 2)
        self.assertIn("HEADER_ID", ftstyles)
        self.assertIn("PAYLOAD_DATA", ftstyles)
        self.assertTrue(any(c.startswith("\\definecolor") for c in ftcolors))


class TestFieldtypeComparingPrinter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pcap_path = str(DATA_DIR / "maxdiff-fromOrig" / "ntp_SMIA-20111010_maxdiff-100.pcap")
        if not os.path.exists(cls.pcap_path):
            raise unittest.SkipTest(f"PCAP file {cls.pcap_path} not found")
        cls.specimens = SpecimenLoader(cls.pcap_path, layer=TOP_LAYER)
        cls.comparator = MessageComparator(cls.specimens)

    def setUp(self):
        msgs = list(self.specimens.message_pool.keys())
        self.msg1 = msgs[0]
        self.msg2 = msgs[1]
        self.ana1 = Value(self.msg1)
        self.ana2 = Value(self.msg2)

        self.seg1_0 = MessageSegment(self.ana1, 0, 2)
        self.seg1_1 = MessageSegment(self.ana1, 2, 2)
        self.seg2_0 = MessageSegment(self.ana2, 0, 2)
        self.seg2_1 = MessageSegment(self.ana2, 2, 2)

        self.ftt1 = FieldTypeTemplate([self.seg1_0, self.seg2_0])
        self.ftt1.fieldtype = "NTP_FLAGS"
        self.ftt2 = FieldTypeTemplate([self.seg1_1, self.seg2_1])
        self.ftt2.fieldtype = "NTP_PEER_STRATUM"

        self.printer = FieldtypeComparingPrinter(self.comparator, [self.ftt1, self.ftt2])

    def test_to_console_field_type_colors_and_bold_adjacent(self):
        import io
        from contextlib import redirect_stdout
        import nemere.visualization.bcolors as bc

        # Add a third consecutive segment on msg1 with the same fieldtype as seg1_1 ("NTP_PEER_STRATUM")
        seg1_2 = MessageSegment(self.ana1, 4, 2)
        ftt2_extended = FieldTypeTemplate([self.seg1_1, seg1_2, self.seg2_1])
        ftt2_extended.fieldtype = "NTP_PEER_STRATUM"
        printer = FieldtypeComparingPrinter(self.comparator, [self.ftt1, ftt2_extended])

        buf = io.StringIO()
        with redirect_stdout(buf):
            printer.to_console([self.msg1])
        out = buf.getvalue()

        # Verify ANSI color escape codes and BOLD toggle on adjacent same-type segments
        self.assertIn("\033[38:5:", out)
        self.assertIn(bc.BOLD, out)
        self.assertIn(bc.ENDC, out)

    def test_offset_and_label_methods(self):
        colorlab = self.printer._offset_to_color_label(self.msg1)
        self.assertEqual(colorlab[:2], ["NTP_FLAGS", "NTP_FLAGS"])
        self.assertEqual(colorlab[2:4], ["NTP_PEER_STRATUM", "NTP_PEER_STRATUM"])

        textlab = self.printer._offset_to_text_label(self.msg1)
        self.assertIsInstance(textlab, dict)
        self.assertTrue(len(textlab) > 0)

        # Style & label rendering
        styles, self.printer._FieldtypeComparingPrinter__ftstyles, _, _ = self.printer._ftHelper.color_hash_styles([self.msg1])
        msglab = self.printer._msg_offs_to_label(self.msg1, 1)
        self.assertIn("ftsNTPFLAGS", msglab)

    def test_fieldtypes_and_to_tikz(self):
        tikz_out = self.printer.fieldtypes([self.msg1, self.msg2])
        self.assertIn("\\definecolor{col", tikz_out)
        self.assertIn("\\begin{tikzpicture}", tikz_out)
        self.assertIn("\\colorbox{col", tikz_out)
        self.assertIn("Field type colors:", tikz_out)
        self.assertIn("NTP\\_FLAGS", tikz_out)
        self.assertIn("NTP\\_PEER\\_STRATUM", tikz_out)

        # Assertion error for foreign message not in comparator
        foreign_msg = RawMessage(b"\x99\x88\x77\x66")
        with self.assertRaises(AssertionError):
            self.printer.fieldtypes([foreign_msg])

    def test_write_field_types_tikz_with_fieldtype_comparing_printer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            filechecker = StartupFilecheck(self.pcap_path, reportFullPath=tmpdir)
            msgs = list(self.specimens.message_pool.keys())[:6]
            segmented_msgs = []
            all_segs = []

            # Create varying segmentations so FMS scores differ and scoreStats has >2 unique values
            for idx, m in enumerate(msgs):
                ana = Value(m)
                if idx == 0:
                    # Exact dissection match
                    segs = [MessageSegment(ana, 0, 1), MessageSegment(ana, 1, 1), MessageSegment(ana, 2, 1),
                            MessageSegment(ana, 3, 1), MessageSegment(ana, 4, 4), MessageSegment(ana, 8, 4),
                            MessageSegment(ana, 12, 4), MessageSegment(ana, 16, 8), MessageSegment(ana, 24, 8),
                            MessageSegment(ana, 32, 8), MessageSegment(ana, 40, len(m.data) - 40)]
                elif idx == 1:
                    # Single segment
                    segs = [MessageSegment(ana, 0, len(m.data))]
                elif idx == 2:
                    # 2 large chunks
                    segs = [MessageSegment(ana, 0, 4), MessageSegment(ana, 4, len(m.data) - 4)]
                elif idx == 3:
                    # 3 chunks
                    segs = [MessageSegment(ana, 0, 2), MessageSegment(ana, 2, 6), MessageSegment(ana, 8, len(m.data) - 8)]
                elif idx == 4:
                    # 4 chunks
                    segs = [MessageSegment(ana, 0, 1), MessageSegment(ana, 1, 3), MessageSegment(ana, 4, 12), MessageSegment(ana, 16, len(m.data) - 16)]
                else:
                    # Many small chunks
                    segs = [MessageSegment(ana, i * 4, min(4, len(m.data) - i * 4)) for i in range((len(m.data) + 3) // 4)]
                segmented_msgs.append(tuple(segs))
                all_segs.extend(segs)

            ft0 = FieldTypeTemplate(all_segs)
            ft0.fieldtype = "NTP_GENERIC"

            write_field_types_tikz(self.comparator, segmented_msgs, [ft0], filechecker)
            tikz_file = os.path.join(tmpdir, "example-messages-fieldtypes.tikz")
            self.assertTrue(os.path.exists(tikz_file))
            with open(tikz_file, "r") as f:
                content = f.read()
            self.assertIn("Field type colors:", content)
            self.assertIn("\\begin{tikzpicture}", content)


class TestFieldClassesPrinter(unittest.TestCase):
    def setUp(self):
        self.msg1 = RawMessage(b"\x01\x02\x03\x04\x05\x06\x07\x08")
        self.msg2 = RawMessage(b"\x11\x22\x33\x44\x55\x66\x77\x88")
        self.ana1 = Value(self.msg1)
        self.ana2 = Value(self.msg2)

        self.seg1_0 = MessageSegment(self.ana1, 0, 4)
        self.seg1_1 = MessageSegment(self.ana1, 4, 4)
        self.seg2_0 = MessageSegment(self.ana2, 0, 4)
        self.seg2_1 = MessageSegment(self.ana2, 4, 4)

        self.ftt1 = FieldTypeTemplate([self.seg1_0, self.seg2_0])
        self.ftt1.fieldtype = "FIELD_TYPE_A"
        self.ftt2 = FieldTypeTemplate([self.seg1_1, self.seg2_1])
        self.ftt2.fieldtype = "FIELD_TYPE_B"

        self.fc_printer = FieldClassesPrinter([self.ftt1, self.ftt2])

    def test_to_tikz_and_color_labels(self):
        colorlab = self.fc_printer._offset_to_color_label(self.msg1)
        self.assertEqual(colorlab, ["FIELD_TYPE_A"] * 4 + ["FIELD_TYPE_B"] * 4)

        tikz_out = self.fc_printer.to_tikz([self.msg1, self.msg2])
        self.assertIn("\\definecolor{col", tikz_out)
        self.assertIn("\\begin{tikzpicture}", tikz_out)
        self.assertIn("Field type (from classification) colors:", tikz_out)
        self.assertIn("FIELD\\_TYPE\\_A", tikz_out)
        self.assertIn("FIELD\\_TYPE\\_B", tikz_out)

    def test_color_labels_filtered_by_selected_messages(self):
        ft_only_msg1 = FieldTypeTemplate([self.seg1_0])
        ft_only_msg1.fieldtype = "ONLY_MSG1"
        ft_only_msg2 = FieldTypeTemplate([self.seg2_1])
        ft_only_msg2.fieldtype = "ONLY_MSG2"
        printer = FieldClassesPrinter([ft_only_msg1, ft_only_msg2])

        tikz_msg1 = printer.to_tikz([self.msg1])
        self.assertIn("ONLY\\_MSG1", tikz_msg1)
        self.assertNotIn("ONLY\\_MSG2", tikz_msg1)

        # None selects all messages and includes all field types
        tikz_all = printer.to_tikz(None)
        self.assertIn("ONLY\\_MSG1", tikz_all)
        self.assertIn("ONLY\\_MSG2", tikz_all)

    def test_unrepresented_message_raises_assertion(self):
        foreign_msg = RawMessage(b"\xDE\xAD\xBE\xEF")
        with self.assertRaises(AssertionError):
            self.fc_printer.to_tikz([foreign_msg])


if __name__ == "__main__":
    unittest.main()
