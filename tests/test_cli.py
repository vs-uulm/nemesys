"""
Unit tests for nemere.core.cli argument parsing and bootstrap helpers.
"""

import argparse
import unittest
from unittest.mock import MagicMock, patch

from nemere.core.cli import (
    build_argument_parser,
    normalize_tokenizer_name,
    resolve_sigma,
    configure_refinement_by_name,
    bootstrap_runner,
    DEFAULT_TOKENIZERS,
    DEFAULT_REFINEMENT_METHODS,
    PCA_REFINEMENT_METHODS,
)


class TestCli(unittest.TestCase):

    def test_build_argument_parser_full(self):
        parser = build_argument_parser(
            description="Test parser",
            pcap=True,
            layer=True,
            interactive=True,
            endian=True,
            sigma=True,
            tokenizer=DEFAULT_TOKENIZERS,
            refinement=DEFAULT_REFINEMENT_METHODS,
            plots=True,
            eps=True,
            relative_distances=True,
            write_segments=True,
            disable_cache=True,
        )
        args = parser.parse_args([
            "dummy.pcap",
            "-l", "2",
            "-i",
            "-e",
            "-s", "0.8",
            "-t", "nemesys",
            "-f", "base",
            "-p",
            "-E", "1.5",
            "-r",
            "-w",
            "-c"
        ])
        self.assertEqual(args.pcapfilename, "dummy.pcap")
        self.assertEqual(args.layer, 2)
        self.assertTrue(args.interactive)
        self.assertTrue(args.littleendian)
        self.assertEqual(args.sigma, 0.8)
        self.assertEqual(args.tokenizer, "nemesys")
        self.assertEqual(args.refinement, "base")
        self.assertTrue(args.with_plots)
        self.assertEqual(args.eps, 1.5)
        self.assertTrue(args.relative_distances)
        self.assertTrue(args.write_segments)
        self.assertTrue(args.disable_cache)

    def test_normalize_tokenizer_name(self):
        self.assertEqual(normalize_tokenizer_name("nemesys", False), "nemesys")
        self.assertEqual(normalize_tokenizer_name("nemesys", True), "nemesysle")
        self.assertEqual(normalize_tokenizer_name("nemesysle", True), "nemesysle")
        self.assertEqual(normalize_tokenizer_name("zeros", True), "zerosle")

    def test_resolve_sigma(self):
        # Known trace in sigmapertrace
        known = "dns_ictf2010-new_maxdiff-1000.pcap"
        self.assertEqual(resolve_sigma(known, None), 0.9)
        # Unknown trace fallback
        self.assertEqual(resolve_sigma("unknown.pcap", None, default=0.6), 0.6)
        # Explicit override
        self.assertEqual(resolve_sigma(known, 1.4), 1.4)

    def test_configure_refinement_by_name(self):
        cache_mock = MagicMock()
        configure_refinement_by_name(cache_mock, "original", "nemesys", False)
        cache_mock.configureRefinement.assert_called()

        cache_mock.reset_mock()
        configure_refinement_by_name(cache_mock, "PCA1", "nemesys", True)
        cache_mock.configureRefinement.assert_called_with(unittest.mock.ANY, littleEndian=True)

        cache_mock.reset_mock()
        configure_refinement_by_name(cache_mock, "zero", "zeros", False)
        cache_mock.configureRefinement.assert_called()

        cache_mock.reset_mock()
        configure_refinement_by_name(cache_mock, "none", "nemesys", False)
        cache_mock.configureRefinement.assert_not_called()

    @patch("nemere.core.cli.StartupFilecheck")
    def test_bootstrap_runner(self, mock_startup):
        mock_filecheck_inst = MagicMock()
        mock_filecheck_inst.pcapbasename = "test.pcap"
        mock_filecheck_inst.pcapstrippedname = "test"
        mock_startup.return_value = mock_filecheck_inst

        parser = build_argument_parser(
            description="Test bootstrap",
            pcap=True,
            interactive=True,
            endian=True,
            sigma=True,
            tokenizer=DEFAULT_TOKENIZERS,
            refinement=DEFAULT_REFINEMENT_METHODS,
        )
        args = parser.parse_args(["test.pcap", "-e", "-t", "nemesys", "-f", "nemetyl"])

        with patch("nemere.core.cli.CachedDistances") as mock_cached_dc:
            mock_dc_inst = MagicMock()
            mock_cached_dc.return_value = mock_dc_inst

            ctx = bootstrap_runner(
                args,
                analysis_title="value",
                init_cached_distances=True,
                load_specimens=False,
            )
            self.assertEqual(ctx.tokenizer, "nemesysle")
            self.assertTrue(ctx.little_endian)
            self.assertEqual(ctx.from_cache, mock_dc_inst)
            mock_dc_inst.configureTokenizer.assert_called()
            mock_dc_inst.configureRefinement.assert_called()


if __name__ == '__main__':
    unittest.main()
