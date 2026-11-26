import numpy as np
import pytest

from nemere.core.message import RawMessage
from nemere.inference.analyzers import (
    BitCongruence,
    BitCongruence2ndDelta,
    BitCongruenceBetweenNgrams,
    BitCongruenceDelta,
    BitCongruenceDeltaGauss,
    BitCongruenceDeltaGaussLE,
    BitCongruenceDeltaLE,
    BitCongruenceGauss,
    BitCongruenceLE,
    BitCongruenceNgramMean,
    BitCongruenceNgramStd,
    CumulatedProgressionGradient,
    CumulatedValueProgression,
    EntropyWithinNgrams,
    HorizonBitcongruence,
    HorizonBitcongruence2ndDelta,
    HorizonBitcongruenceDelta,
    HorizonBitcongruenceGauss,
    HorizonBitcongruenceGradient,
    SlidingNbc2ndDelta,
    SlidingNbcDelta,
    SlidingNbcDeltaGauss,
    SlidingNbcGradient,
    SlidingNmeanBitCongruence,
    Value,
    ValueVariance,
    VarianceAmplitude,
)
from nemere.inference.segments import MessageAnalyzer, MessageSegment


@pytest.fixture
def sample_message() -> RawMessage:
    return RawMessage(bytes.fromhex("19040aec0000027b000012850a6400c8d23d06a2535ed71e"))


class TestAnalyzerMargins:
    """
    Verify that all sequence-based MessageAnalyzer subclasses properly define head/tail
    margins (startskip, endskip) and produce values aligned with the message length.
    """

    @pytest.mark.parametrize(
        "analyzer_cls,params,expected_margins",
        [
            (Value, (), (0, 0)),
            (BitCongruence, (), (1, 0)),
            (BitCongruenceGauss, (1.5,), (1, 0)),
            (BitCongruenceDelta, (), (2, 0)),
            (BitCongruenceDeltaGauss, (1.5,), (2, 0)),
            (BitCongruence2ndDelta, (), (3, 0)),
            (BitCongruenceLE, (), (0, 1)),
            (BitCongruenceDeltaLE, (), (0, 2)),
            (BitCongruenceDeltaGaussLE, (1.5,), (0, 2)),
            (BitCongruenceBetweenNgrams, (3,), (2, 1)),
            (BitCongruenceBetweenNgrams, (4,), (2, 2)),
            (BitCongruenceNgramMean, (3,), (2, 1)),
            (BitCongruenceNgramStd, (3,), (2, 1)),
            (SlidingNmeanBitCongruence, (2,), (1, 0)),
            (SlidingNbcGradient, (2,), (1, 0)),
            (SlidingNbcDelta, (2,), (1, 2)),
            (SlidingNbcDelta, (3,), (1, 3)),
            (SlidingNbcDeltaGauss, (2, 1.5), (2, 2)),
            (SlidingNbcDeltaGauss, (3, 1.5), (3, 3)),
            (SlidingNbc2ndDelta, (2,), (2, 1)),
            (HorizonBitcongruence, (2,), (3, 0)),
            (HorizonBitcongruenceGauss, (2, 1.5), (3, 0)),
            (HorizonBitcongruenceGradient, (2,), (3, 0)),
            (HorizonBitcongruenceDelta, (2,), (4, 0)),
            (HorizonBitcongruence2ndDelta, (2,), (4, 1)),
            (CumulatedValueProgression, (), (0, 0)),
            (CumulatedProgressionGradient, (), (0, 0)),
            (EntropyWithinNgrams, (3,), (1, 1)),
            (EntropyWithinNgrams, (4,), (2, 1)),
            (ValueVariance, (), (1, 0)),
            (VarianceAmplitude, (), (2, 0)),
        ],
    )
    def test_byte_unit_value_length_and_margins(
        self, sample_message: RawMessage, analyzer_cls, params, expected_margins
    ):
        analyzer = MessageAnalyzer.find_existing_analysis(
            analyzer_cls, MessageAnalyzer.U_BYTE, sample_message, params
        )
        assert analyzer.margins == expected_margins
        assert analyzer.startskip == expected_margins[0]
        assert analyzer.endskip == expected_margins[1]
        assert len(analyzer.values) == len(sample_message.data)

        head, tail = analyzer.margins
        if head > 0:
            assert all(np.isnan(v) for v in analyzer.values[:head])
        if tail > 0:
            assert all(np.isnan(v) for v in analyzer.values[-tail:])


class TestNibbleUnitScaling:
    """
    Verify that U_NIBBLE analyzers and MessageSegment properly scale offsets and lengths
    by analyzer.unit_factor (2 values per byte).
    """

    @pytest.mark.parametrize(
        "analyzer_cls",
        [
            Value,
            ValueVariance,
            VarianceAmplitude,
            CumulatedValueProgression,
            CumulatedProgressionGradient,
        ],
    )
    def test_nibble_analyzer_and_segment_slicing(self, sample_message: RawMessage, analyzer_cls):
        analyzer = MessageAnalyzer.find_existing_analysis(
            analyzer_cls, MessageAnalyzer.U_NIBBLE, sample_message
        )
        assert analyzer.unit_factor == 2
        assert len(analyzer.values) == 2 * len(sample_message.data)

        seg = MessageSegment(analyzer, offset=2, length=4)
        assert len(seg.bytes) == 4
        assert len(seg.values) == 8
        assert seg.values == tuple(analyzer.values[4:12])
        assert seg.valueat(2) == tuple(analyzer.values[4:6])
