"""
Unit tests for scripts/prep_filter-maxdiff-trace.py and base_refinements partition invariants.
"""

import importlib.util
from pathlib import Path
import pytest

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value, BitCongruenceDeltaGauss
from nemere.inference.formatRefinement import InvalidSegmentSequenceError
from nemere.inference.segmentHandler import base_refinements
from nemere.inference.segments import MessageSegment


def _load_prep_filter_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "prep_filter-maxdiff-trace.py"
    spec = importlib.util.spec_from_file_location("prep_filter_maxdiff_trace", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep_mod = _load_prep_filter_module()


class TestMessageValueCommonality:
    def test_rich_comparisons(self):
        msg_a = RawMessage(b"\x01\x02\x03\x04")
        msg_b = RawMessage(b"\x05\x06\x07\x08")
        low = prep_mod.MessageValueCommonality(1.0, msg_a)
        high = prep_mod.MessageValueCommonality(5.0, msg_b)
        equal = prep_mod.MessageValueCommonality(1.0, msg_b)

        assert low < high
        assert low <= high
        assert low <= equal
        assert high > low
        assert high >= low
        assert equal >= low
        assert not (low > high)
        assert not (low > equal)

        with pytest.raises(TypeError):
            _ = low < 1.0
        with pytest.raises(TypeError):
            _ = low > 1.0


class TestBaseRefinementsPartitionInvariant:
    def test_empty_input_list_returns_empty(self):
        assert base_refinements([]) == []

    def test_empty_message_partition_raises(self):
        with pytest.raises(InvalidSegmentSequenceError):
            base_refinements([[]])

    def test_single_and_multi_segment_messages_preserve_bytes(self):
        payloads = [
            b"\x01\x02\x03",
            b"\x00\x00HTTP/1.1\x00\x00",
            bytes.fromhex("0be3010000010000000000000000010001"),
        ]
        segmented = []
        for data in payloads:
            ana = BitCongruenceDeltaGauss(RawMessage(data))
            ana.set_analysis_params(1.2)
            ana.analyze()
            segs = ana.message_segmentation()
            assert len(segs) >= 1
            segmented.append(segs)

        refined = base_refinements(segmented)
        assert len(refined) == len(payloads)
        for segs, expected in zip(refined, payloads):
            assert len(segs) >= 1
            assert b"".join(s.bytes for s in segs) == expected


class TestMaxdiffFilters:
    def test_value_commonality_filter_rejects_empty_partition(self):
        msg = RawMessage(b"\x01\x02\x03\x04")
        seg = MessageSegment(Value(msg), 0, 4)
        with pytest.raises(InvalidSegmentSequenceError):
            prep_mod.value_commonality_filter([[seg], []], packetcount=1)

    def test_cosine_commonality_filter_rejects_empty_partition(self):
        msg = RawMessage(b"\x01\x02\x03\x04")
        seg = MessageSegment(Value(msg), 0, 4)
        with pytest.raises(InvalidSegmentSequenceError):
            prep_mod.cosine_commonality_filter([[seg], []], packetcount=1)

    def test_value_commonality_filter_selects_least_common_unique_messages(self):
        common_payload = b"\xaa\xbb\xcc\xdd"
        rare_payload = b"\x11\x22\x33\x44"
        medium_payload = b"\xaa\xbb\x55\x66"

        msgs = [
            RawMessage(common_payload),
            RawMessage(common_payload),
            RawMessage(common_payload),
            RawMessage(medium_payload),
            RawMessage(rare_payload),
        ]
        refined = [
            [MessageSegment(Value(m), 0, 2), MessageSegment(Value(m), 2, 2)]
            for m in msgs
        ]

        selected = prep_mod.value_commonality_filter(refined, packetcount=2)
        assert len(selected) == 2
        assert selected[0].message.data == rare_payload
        assert selected[1].message.data == medium_payload
