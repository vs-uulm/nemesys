"""
Unit tests for nemere.visualization.plotter.MessagePlotter.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value
from nemere.inference.segments import MessageSegment, TypedSegment
from nemere.inference.templates import Template, TypedTemplate
from nemere.visualization.distancesPlotter import DistancesPlotter
from nemere.visualization.plotter import MessagePlotter


class TestMessagePlotter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.plot_folder = self.temp_dir.name
        self.mock_specimens = MagicMock()
        self.mock_specimens.pcap_file_name = "test_traffic.pcap"

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("matplotlib.pyplot.savefig")
    @patch("matplotlib.pyplot.show")
    def test_write_figure_when_not_exists(self, mock_show, mock_savefig):
        plotter = MessagePlotter(self.mock_specimens, "test_analysis", isInteractive=False)
        plotter.write_or_show_figure(self.plot_folder)

        expected_file = os.path.join(self.plot_folder, "test_analysis_test_traffic.pdf")
        mock_savefig.assert_called_once_with(expected_file)
        mock_show.assert_not_called()

    @patch("matplotlib.pyplot.savefig")
    @patch("matplotlib.pyplot.show")
    def test_do_not_overwrite_when_file_exists(self, mock_show, mock_savefig):
        expected_file = os.path.join(self.plot_folder, "test_analysis_test_traffic.pdf")
        # Create existing file
        with open(expected_file, "w") as f:
            f.write("existing plot content")

        plotter = MessagePlotter(self.mock_specimens, "test_analysis", isInteractive=False)
        plotter.write_or_show_figure(self.plot_folder, overwrite=False)

        # Should not save/overwrite, and should NOT call plt.show()
        mock_savefig.assert_not_called()
        mock_show.assert_not_called()

        with open(expected_file, "r") as f:
            self.assertEqual(f.read(), "existing plot content")

    @patch("matplotlib.pyplot.savefig")
    @patch("matplotlib.pyplot.show")
    def test_overwrite_when_requested(self, mock_show, mock_savefig):
        expected_file = os.path.join(self.plot_folder, "test_analysis_test_traffic.pdf")
        with open(expected_file, "w") as f:
            f.write("existing plot content")

        plotter = MessagePlotter(self.mock_specimens, "test_analysis", isInteractive=False)
        plotter.write_or_show_figure(self.plot_folder, overwrite=True)

        mock_savefig.assert_called_once_with(expected_file)
        mock_show.assert_not_called()

    @patch("matplotlib.pyplot.savefig")
    @patch("matplotlib.pyplot.show")
    def test_interactive_mode(self, mock_show, mock_savefig):
        plotter = MessagePlotter(self.mock_specimens, "test_analysis", isInteractive=True)
        plotter.write_or_show_figure(self.plot_folder)

        mock_show.assert_called_once()
        mock_savefig.assert_not_called()


class TestDistancesPlotterMarkerCounts(unittest.TestCase):
    def setUp(self):
        self.mock_specimens = MagicMock()
        self.mock_specimens.pcap_file_name = "test_traffic.pcap"

    def test_count_markers_uses_base_segments_for_templates(self):
        msgs = [RawMessage(bytes([1, 2, 3, 4])) for _ in range(5)]
        segs = [MessageSegment(Value(m), 0, 4) for m in msgs]
        t1 = Template(segs[0], segs[:3])
        t2 = Template(segs[3], segs[3:])
        distances = np.zeros((2, 2))
        labels = np.array(["cluster0", "cluster0"])

        plotter = DistancesPlotter(self.mock_specimens, "test_tpl", isInteractive=False)
        with patch.object(DistancesPlotter, "manifold_positions", return_value=np.array([[0.0, 0.0], [0.0, 0.0]])):
            with patch.object(plotter._axes[0], "text") as mock_text:
                plotter.plot_manifold_distances([t1, t2], distances, labels, countMarkers=True)

        mock_text.assert_called_once()
        self.assertEqual(mock_text.call_args[0][2], "cluster0: 5")

    def test_count_markers_uses_base_segments_for_typed_templates(self):
        msgs = [RawMessage(bytes([1, 2, 3, 4])) for _ in range(4)]
        t_segs = [TypedSegment(Value(m), 0, 4) for m in msgs]
        for s in t_segs:
            s.fieldtype = "flags"
        tt1 = TypedTemplate(t_segs[0], t_segs[:3])
        tt2 = TypedTemplate(t_segs[3], t_segs[3:])
        distances = np.zeros((2, 2))
        labels = np.array(["c0", "c1"])

        plotter = DistancesPlotter(self.mock_specimens, "test_ttpl", isInteractive=False)
        with patch.object(DistancesPlotter, "manifold_positions", return_value=np.array([[1.0, 2.0], [1.0, 2.0]])):
            with patch.object(plotter._axes[0], "text") as mock_text:
                plotter.plot_manifold_distances([tt1, tt2], distances, labels, countMarkers=True)

        mock_text.assert_called_once()
        self.assertEqual(mock_text.call_args[0][2], "flags: 4")


class TestPlotSegmentDistanceDistributionAndCorrelations(unittest.TestCase):
    def setUp(self):
        self.mock_specimens = MagicMock()
        self.mock_specimens.pcap_file_name = "test_traffic.pcap"

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close("all")

    @patch("matplotlib.pyplot.show")
    def test_plot_segment_distance_distribution_non_interactive_and_interactive(self, mock_show):
        from nemere.inference.templates import DistanceCalculator

        msgs = [RawMessage(bytes([i, (i + 1) % 256, (i + 2) % 256, (i + 3) % 256])) for i in range(6)]
        segs = [MessageSegment(Value(m), 0, 4) for m in msgs]
        dc = DistanceCalculator(segs)

        fig = DistancesPlotter.plot_segment_distance_distribution(dc, isInteractive=False)
        self.assertIsNotNone(fig)
        mock_show.assert_not_called()

        fig2 = DistancesPlotter.plot_segment_distance_distribution(dc, isInteractive=True)
        self.assertIsNotNone(fig2)
        mock_show.assert_called_once()

    def test_plot_correlations_multiple_best_matches(self):
        from nemere.inference.segments import CorrelatedSegment
        from nemere.visualization.multiPlotter import MultiMessagePlotter

        msg_feat = RawMessage(bytes([10, 20]))
        msg_hay = RawMessage(bytes([10, 20, 99, 10, 20]))
        feat_seg = MessageSegment(Value(msg_feat), 0, 2)
        hay_seg = MessageSegment(Value(msg_hay), 0, 5)

        # Correlation values with two equal optimal matches at indices 0 and 2
        corr_seg = CorrelatedSegment(
            (1.0, -0.5, 1.0, 0.2),
            feat_seg,
            hay_seg,
            measure=CorrelatedSegment.MEASURE_SIMILARITY,
        )
        self.assertEqual(corr_seg.best_matches(), [0, 2])
        self.assertEqual([c.offset for c in corr_seg.field_candidates()], [0, 2])

        mmp = MultiMessagePlotter(self.mock_specimens, "test_corr", nrows=1, ncols=1, isInteractive=False)
        mmp.plot_correlations([corr_seg])

    def test_heat_map_field_comparison_multiple_segmented_messages(self):
        from nemere.inference.analyzers import NoneAnalysis
        from nemere.inference.segments import MessageSegment
        from nemere.visualization.singlePlotter import SingleMessagePlotter

        msg1 = RawMessage(b"\x01\x02\x03\x04\x05\x06")
        msg2 = RawMessage(b"\x11\x22\x33\x44\x55\x66")
        segs1 = [MessageSegment(NoneAnalysis(msg1), 0, 2), MessageSegment(NoneAnalysis(msg1), 2, 4)]
        segs2 = [MessageSegment(NoneAnalysis(msg2), 0, 2), MessageSegment(NoneAnalysis(msg2), 2, 4)]

        mock_comparator = MagicMock()
        mock_comparator.messages = {msg1: msg1, msg2: msg2}
        mock_comparator.dissections = {
            msg1: (("int", 2), ("bytes", 4)),
            msg2: (("int", 2), ("bytes", 4)),
        }

        smp = SingleMessagePlotter(self.mock_specimens, "test_heatmap", isInteractive=False)
        with patch("nemere.visualization.singlePlotter.BaseDissectorMatcher", wraps=None) as mock_dm_cls:
            def make_dm(comp, segs):
                dm_inst = MagicMock()
                dm_inst.inferred_fields = [0, 2, 6]
                dm_inst.dissection_fields = [2, 6]
                dm_inst.distances_from_dissector_field_ends.return_value = {2: [0]}
                return dm_inst

            mock_dm_cls.side_effect = make_dm
            smp.heat_map_field_comparison(mock_comparator, [segs1, segs2])
            self.assertEqual(mock_dm_cls.call_count, 2)
            mock_dm_cls.assert_any_call(mock_comparator, segs1)
            mock_dm_cls.assert_any_call(mock_comparator, segs2)


if __name__ == "__main__":
    unittest.main()
