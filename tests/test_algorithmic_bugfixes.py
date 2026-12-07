"""
Regression tests for fixed algorithmic fallacies and implementation bugs across
inference, alignment, validation, and trace preprocessing.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy
import pytest

from nemere.core.message import RawMessage

from nemere.alignment.hirschbergAlignSegments import HirschbergOnSegmentSimilarity
from nemere.inference.analyzers import BitCongruenceNgramStd, MessageAnalyzer, Value
from nemere.inference.fieldTypes import (
    BaseTypeMemento,
    FieldTypeMemento,
    RecognizedField,
    RecognizedVariableLengthField,
    ValueFieldTypeRecognizer,
)
from nemere.inference.formatRefinement import CropDistinct, RelocatePCA
from nemere.inference.segments import MessageSegment, TypedSegment
from nemere.inference.templates import (
    ClusterAutoconfException,
    DBSCANsegmentClusterer,
    DistanceCalculator,
    FieldTypeTemplate,
)
from nemere.inference.trackingBIDE import BIDEracker, HashableByteSequence
from nemere.validation.dissectorMatcher import BaseDissectorMatcher, MessageComparator
from nemere.validation.protocols import icmp, ipv6, irc, sll, smtp


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_segment(data: bytes, offset: int = 0, length: int | None = None) -> MessageSegment:
    msg = RawMessage(data)
    analyzer = Value(msg)
    return MessageSegment(analyzer, offset, len(data) if length is None else length)


def test_field_type_template_deterministic_zero_stdev_covariance():
    """
    FieldTypeTemplate.cov must be strictly deterministic when one or more byte positions
    have zero standard deviation (constant bytes), with analytical scintillation variance
    0.25 / 12.0 on the diagonal and 0.0 off-diagonal covariance for constant positions.
    """
    segs = [
        _make_segment(bytes([0xAA, 10, 20, 0xFF])),
        _make_segment(bytes([0xAA, 20, 40, 0xFF])),
        _make_segment(bytes([0xAA, 30, 60, 0xFF])),
        _make_segment(bytes([0xAA, 40, 80, 0xFF])),
    ]
    ft1 = FieldTypeTemplate(segs)
    ft2 = FieldTypeTemplate(segs)

    assert numpy.array_equal(ft1.cov, ft2.cov)
    # Positions 0 and 3 are constant across all segments
    assert ft1.stdev[0] == 0.0
    assert ft1.stdev[3] == 0.0
    expected_const_var = 0.25 / 12.0
    assert numpy.isclose(ft1.cov[0, 0], expected_const_var)
    assert numpy.isclose(ft1.cov[3, 3], expected_const_var)
    # Off-diagonal entries involving constant columns 0 or 3 must be exactly 0.0
    for j in range(1, 4):
        assert ft1.cov[0, j] == 0.0
        assert ft1.cov[j, 0] == 0.0
    for j in range(0, 3):
        assert ft1.cov[3, j] == 0.0
        assert ft1.cov[j, 3] == 0.0


def test_largest_cluster_exceeds_ignores_dbscan_noise():
    """
    DBSCANsegmentClusterer.largest_cluster_exceeds must ignore the noise label (-1)
    and evaluate the largest true cluster against non-noise segments.
    """
    # 80 noise points (-1), and two balanced clusters of size 10 each (0 and 1).
    # Each real cluster is 10 / 20 = 50% of non-noise, which does NOT exceed 60%.
    labels = numpy.array([-1] * 80 + [0] * 10 + [1] * 10)
    assert not DBSCANsegmentClusterer.largest_cluster_exceeds(labels, 0.6)

    # All noise points -> no valid cluster can exceed the threshold
    all_noise = numpy.array([-1] * 20)
    assert not DBSCANsegmentClusterer.largest_cluster_exceeds(all_noise, 0.6)

    # One real cluster of 15 and one of 5 -> 15 / 20 = 75% > 60%
    dominant_real = numpy.array([-1] * 50 + [0] * 15 + [1] * 5)
    assert DBSCANsegmentClusterer.largest_cluster_exceeds(dominant_real, 0.6)


def test_kneedle_empty_knees_raises_cluster_autoconf_exception(tmp_path):
    """
    When KneeLocator finds no knees (all_knees_y is empty), _autoconfigure_ecdf_kneedle
    must cleanly fall back or raise ClusterAutoconfException without leaking
    ValueError('max() arg is an empty sequence'), and route knee-exception.pdf
    to report_folder without leaking open matplotlib figures.
    """
    import matplotlib.pyplot as plt

    plt.close("all")
    # 5 segments with linearly spaced distances that produce no concave knee
    segs = [_make_segment(bytes([i, i])) for i in range(5)]
    dc = DistanceCalculator(segs, thresholdFunction=DistanceCalculator.neutral_threshold)
    with pytest.raises(ClusterAutoconfException) as exc_info:
        DBSCANsegmentClusterer(dc, S=10.0, report_folder=str(tmp_path))
    assert "max() arg is an empty sequence" not in str(exc_info.value)
    assert len(plt.get_fignums()) == 0


def test_crop_distinct_splits_multiple_common_occurrences_in_single_segment():
    """
    CropDistinct.split must split all non-overlapping occurrences of frequent byte sequences
    within a single segment in offset order, not stop after the first match.
    """
    # Segment has TWO occurrences of b"\xaa\xbb" inside one segment:
    # 0x11 0xAA 0xBB 0x22 0xAA 0xBB 0x33
    m0 = _make_segment(b"\x11\xaa\xbb\x22\xaa\xbb\x33")
    cropper = CropDistinct([m0], [b"\xaa\xbb"])
    refined = cropper.split()

    m0_bytes = [seg.bytes for seg in refined]
    assert m0_bytes == [b"\x11", b"\xaa\xbb", b"\x22", b"\xaa\xbb", b"\x33"]
    # Verify contiguous partition of the original message
    assert b"".join(m0_bytes) == m0.bytes
    expected_offset = 0
    for seg in refined:
        assert seg.offset == expected_offset
        expected_offset = seg.next_offset


def test_bide_tracker_does_not_double_decrement_supporter_counts():
    """
    BIDEracker must only decrement a supporter's occurrence count when the supporting offset
    is actually present and removed from that sequence's offset list.
    """
    sequences = [
        HashableByteSequence(b"\x81\x82\x00\x01\xaa\x81\x82\x00\x01"),
        HashableByteSequence(b"\x81\x82\x00\x01\xbb"),
        HashableByteSequence(b"\x81\x82\x00\x01\xcc"),
    ]
    tracker = BIDEracker(sequences)
    for loc_k, bco in tracker._subsequenceLookup.items():
        for byte_val, (count, occurrences) in bco.items():
            actual_total = sum(len(offs) for offs in occurrences.values())
            assert count == actual_total
            assert count > 0


def test_recognized_variable_length_field_overlap_and_greedy_selection():
    """
    RecognizedVariableLengthField.is_overlapping must detect strict containment in both
    directions, and ValueFieldTypeRecognizer.recognized_fields must greedily filter out
    lower-confidence overlapping fields.
    """
    msg = RawMessage(b"ABCD" + b"\x01\x01\x01\x01")
    outer = RecognizedVariableLengthField(msg, BaseTypeMemento("chars"), position=0, end=8, confidence=1.0)
    inner = RecognizedVariableLengthField(msg, BaseTypeMemento("flags"), position=2, end=5, confidence=2.0)
    disjoint = RecognizedVariableLengthField(msg, BaseTypeMemento("flags"), position=8, end=10, confidence=1.0)

    assert outer.is_overlapping(inner)
    assert inner.is_overlapping(outer)
    assert not outer.is_overlapping(disjoint)

    # Verify greedy non-overlapping selection in ValueFieldTypeRecognizer.recognized_fields
    ft_high_conf = FieldTypeMemento(
        numpy.array([1.0, 1.0]),
        numpy.array([10.0, 10.0]),
        numpy.eye(2),
        "int",
    )
    ft_low_conf = FieldTypeMemento(
        numpy.array([1.0, 1.0]),
        numpy.array([10.0, 10.0]),
        numpy.eye(2),
        "enum",
    )

    class _TestRecognizer(ValueFieldTypeRecognizer):
        fieldtype_templates = [ft_high_conf, ft_low_conf]

    analyzer = Value(msg)
    recognizer = _TestRecognizer(analyzer)
    recognizer.find_in_message = lambda memento: (
        [0.5, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
        if memento is ft_high_conf
        else [2.0, 1.5, 0.8, 50.0, 50.0, 50.0, 50.0]
    )
    recognizer.chars_in_message = lambda: [
        RecognizedVariableLengthField(msg, BaseTypeMemento("chars"), position=1, end=5, confidence=3.0)
    ]
    recognizer.flags_in_message = lambda: []

    selected = recognizer.recognized_fields(confidenceThreshold=5.0)
    # ft_high_conf at [0, 2) has confidence 0.5 -> accepted
    assert [(f.position, f.end) for f in selected[ft_high_conf]] == [(0, 2)]
    # ft_low_conf candidates at [0, 2) (conf 2.0) and [1, 3) (conf 1.5) overlap [0, 2),
    # while [2, 4) (conf 0.8) does not overlap [0, 2) -> accepted
    assert [(f.position, f.end) for f in selected[ft_low_conf]] == [(2, 4)]
    # chars candidate at [1, 5) overlaps both [0, 2) and [2, 4) -> rejected
    chars_keys = [k for k in selected if k.fieldtype == "chars"]
    assert len(chars_keys) == 1
    assert selected[chars_keys[0]] == []


def test_bit_congruence_ngram_std_message_segmentation():
    """
    BitCongruenceNgramStd.message_segmentation must segment messages without raising
    NotImplementedError or NameError.
    """
    msg = RawMessage(bytes([0x00, 0x00, 0x00, 0x00, 0xFF, 0x0F, 0xF0, 0x55, 0xAA, 0x00, 0x00, 0x00]))
    analyzer = BitCongruenceNgramStd(msg)
    analyzer.set_analysis_params((3,))
    segments = analyzer.message_segmentation()

    assert len(segments) >= 1
    assert segments[0].offset == 0
    assert segments[-1].next_offset == len(msg.data)
    assert sum(s.length for s in segments) == len(msg.data)


def test_hirschberg_forwards_custom_gap_score_to_nw_base_case():
    """
    HirschbergOnSegmentSimilarity must forward custom score_gap, score_mismatch, and
    score_match to NWonSegmentSimilarity in its len == 1 base case.
    """
    # Similarity matrix where matching token 0 with token 1 has score -0.5.
    # With default score_gap = -1, aligning (0, 1) directly (-0.5) beats two gaps (-2.0).
    # With custom score_gap = 0, two gaps (0.0) beat the negative substitution (-0.5).
    sim = numpy.array([
        [5.0, -0.5],
        [-0.5, 5.0],
    ])
    hirsch = HirschbergOnSegmentSimilarity(sim, score_gap=0, score_mismatch=-1, score_match=5)
    aligned_a, aligned_b = hirsch.align([0], [1])
    assert (aligned_a, aligned_b) == ([-1, 0], [1, -1])


def test_calc_fms_selects_smallest_absolute_near_match_distance():
    """
    AbstractDissectorMatcher.calc_fms must select the closest near-match boundary by
    magnitude (min(dists, key=abs)), not the most negative signed distance (min(dists)).
    """
    msg = RawMessage(b"\x00" * 30)
    analyzer = Value(msg)
    # 3 true fields of length 10 each -> _dissectionFields = [10, 20, 30].
    # At idxl=1 (center=20), left=10, right=30 -> scope is [15, 24].
    # Inferred boundaries at 10 (exact match for 10), 16 (signed distance -4 to 20),
    # 19 (signed distance -1 to 20), and 30.
    parsed_msg = MagicMock()
    parsed_msg.get_type_sequence.return_value = [("bytes", 10), ("bytes", 10), ("bytes", 10)]
    mc_stub = MagicMock()
    mc_stub.messages = {msg: msg}
    mc_stub.parsed_messages = {msg: parsed_msg}

    segs_two = [
        MessageSegment(analyzer, 0, 10),
        MessageSegment(analyzer, 10, 6),
        MessageSegment(analyzer, 16, 3),
        MessageSegment(analyzer, 19, 11),
    ]
    segs_far_only = [
        MessageSegment(analyzer, 0, 10),
        MessageSegment(analyzer, 10, 6),
        MessageSegment(analyzer, 16, 14),
    ]

    matcher_two = BaseDissectorMatcher(mc_stub, segs_two)
    matcher_far_only = BaseDissectorMatcher(mc_stub, segs_far_only)

    dists = matcher_two.distances_from_dissector_field_ends()[20]
    assert dists == [-4, -1]
    assert min(dists, key=abs) == -1
    # Verify near-match distance component uses -1 rather than -4:
    assert matcher_two.calc_fms().score > matcher_far_only.calc_fms().score


def test_field_overlap_returns_4_tuple_when_true_field_exceeds_twice_segment():
    """
    MessageComparator.field_overlap must always return a 4-tuple (returning overlapIndex=None
    when more than half of the overlapping true field lies outside the segment), and
    segment_to_typed / lookup_field must handle overlapIndex=None without crashing.
    """
    seg = _make_segment(b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a", offset=0, length=2)
    msg = seg.message

    parsed_msg = MagicMock()
    parsed_msg.messagetype = "test_proto"
    # True field is 10 bytes long, so a 2-byte segment at [0, 2) only covers 2/10 = 0.2 <= 0.5 of the true field
    parsed_msg.get_field_sequence.return_value = [("big_field", 10)]
    parsed_msg.get_type_sequence.return_value = [("bytes", 10)]

    mc = object.__new__(MessageComparator)
    mc.messages = {msg: msg}
    mc._dissections = {msg: parsed_msg}

    overlap = mc.field_overlap(seg)
    assert len(overlap) == 4
    overlap_ratio, overlap_index, overlap_start, overlap_end = overlap
    assert overlap_ratio == 0.0
    assert overlap_index is None
    assert (overlap_start, overlap_end) == (0, 2)

    typed_ratio, typed_seg = mc.segment_to_typed(seg)
    assert typed_ratio == 0.0
    assert typed_seg is seg
    assert not isinstance(typed_seg, TypedSegment)

    assert mc.lookup_field(seg) == ("test_proto", "unknown", "unknown")


def test_protocol_definitions_consistency():
    """
    Verify protocol dissector classes for IPv6, SLL, ICMP, IRC, and SMTP have valid
    TYPELOOKUP and MESSAGE_TYPE_IDS definitions.
    """
    assert hasattr(ipv6, "IPv6") and hasattr(ipv6, "MTID_IPv6")
    assert "ipv6.src" in ipv6.IPv6.TYPELOOKUP
    assert "sll.pkttype" in sll.SLL.TYPELOOKUP
    assert all(v != "???" for v in icmp.ICMP.TYPELOOKUP.values())
    assert irc.IRC.MESSAGE_TYPE_IDS is irc.MTID_IRC
    assert smtp.SMTP.MESSAGE_TYPE_IDS is smtp.MTID_SMTP


def test_cosine_commonality_filter_handles_zero_only_segments():
    """
    cosine_commonality_filter in scripts/prep_filter-maxdiff-trace.py must exclude
    zero-only segments from valCounter without raising KeyError when iterating over
    messages containing zero-only segments.
    """
    script_path = PROJECT_ROOT / "scripts" / "prep_filter-maxdiff-trace.py"
    spec = importlib.util.spec_from_file_location("prep_filter_maxdiff_trace", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    m0 = [_make_segment(b"\x00\x00\x01\x02", 0, 2), _make_segment(b"\x00\x00\x01\x02", 2, 2)]
    m1 = [_make_segment(b"\x00\x00\x03\x04", 0, 2), _make_segment(b"\x00\x00\x03\x04", 2, 2)]
    # Enforce sharing the same RawMessage per message list
    m0[1].analyzer._message = m0[0].message
    m1[1].analyzer._message = m1[0].message

    filtered = module.cosine_commonality_filter([m0, m1], packetcount=1)
    assert len(filtered) == 1


def test_relocate_pca_remove_superfluous_bounds_scope_and_range():
    """
    RelocatePCA.remove_superfluous_bounds must:
    1. Resolve a bound referenced by multiple segments that are all strictly to its left
       (bound >= seg.next_offset) without raising BoundaryConflictError, retaining one reference.
    2. Prefer the single segment that actually contains the bound (offset <= bound < next_offset)
       when another referencing segment does not contain it.
    3. Remove out-of-range bounds (bound <= 0 or bound >= len(message.data)).
    """
    msg = RawMessage(bytes(range(48)))
    analyzer = Value(msg)

    # Case 1: reproduces ntp-1000 s=0.4 failure where bound=40 is past both (14, 25) and (33, 39)
    seg_left_a = MessageSegment(analyzer, 14, 11)   # [14, 25)
    seg_left_b = MessageSegment(analyzer, 33, 6)    # [33, 39)
    bounds_both_out = {msg: {seg_left_a: [40], seg_left_b: [40]}}
    RelocatePCA.remove_superfluous_bounds(bounds_both_out)
    refs_40 = [s for s, bs in bounds_both_out[msg].items() if 40 in bs]
    assert len(refs_40) == 1

    # Case 2: bound=20 is in scope of [14, 25) and out of scope of [5, 10) and [33, 39)
    seg_early = MessageSegment(analyzer, 5, 5)      # [5, 10)
    seg_mid = MessageSegment(analyzer, 14, 11)      # [14, 25)
    seg_late = MessageSegment(analyzer, 33, 6)      # [33, 39)
    bounds_one_in = {msg: {seg_early: [20], seg_mid: [20], seg_late: [20]}}
    RelocatePCA.remove_superfluous_bounds(bounds_one_in)
    assert bounds_one_in[msg][seg_mid] == [20]
    assert bounds_one_in[msg][seg_early] == []
    assert bounds_one_in[msg][seg_late] == []

    # Case 3: negative, zero, and >= len(message.data) bounds are removed
    seg_any = MessageSegment(analyzer, 10, 10)      # [10, 20)
    bounds_oob = {msg: {seg_any: [-3, 0, 15, 48, 52]}}
    RelocatePCA.remove_superfluous_bounds(bounds_oob)
    assert bounds_oob[msg][seg_any] == [15]

