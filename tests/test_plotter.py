"""
Unit tests for nemere.visualization.plotter.MessagePlotter.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from nemere.visualization.plotter import MessagePlotter


class TestMessagePlotter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.plot_folder = self.temp_dir.name
        self.mock_specimens = MagicMock()
        self.mock_specimens.pcapFileName = "test_traffic.pcap"

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("matplotlib.pyplot.savefig")
    @patch("matplotlib.pyplot.show")
    def test_write_figure_when_not_exists(self, mock_show, mock_savefig):
        plotter = MessagePlotter(self.mock_specimens, "test_analysis", isInteractive=False)
        plotter.writeOrShowFigure(self.plot_folder)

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
        plotter.writeOrShowFigure(self.plot_folder, overwrite=False)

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
        plotter.writeOrShowFigure(self.plot_folder, overwrite=True)

        mock_savefig.assert_called_once_with(expected_file)
        mock_show.assert_not_called()

    @patch("matplotlib.pyplot.savefig")
    @patch("matplotlib.pyplot.show")
    def test_interactive_mode(self, mock_show, mock_savefig):
        plotter = MessagePlotter(self.mock_specimens, "test_analysis", isInteractive=True)
        plotter.writeOrShowFigure(self.plot_folder)

        mock_show.assert_called_once()
        mock_savefig.assert_not_called()
