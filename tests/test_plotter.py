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


if __name__ == "__main__":
    unittest.main()
