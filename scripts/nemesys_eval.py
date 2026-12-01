#!/usr/bin/env python3
"""
Unified evaluation and paper-figure CLI for NEMESYS / NEMEPCA dissertation reproducibility.

Consolidates the former standalone evaluation and visualization scripts in ``scripts/``:
  - ``nemesys_pca-refinement.py``     -> subcommand ``full`` (default ``--tokenizer nemesys``)
  - ``nemezero_pca-refinement.py``    -> subcommand ``full --tokenizer zeros``
  - ``nemesys_fms.py``                -> subcommand ``direct`` (default ``--analyzer bcdg``)
  - ``nemesys_vd.py``                 -> subcommand ``direct --analyzer value-variance``
  - ``nemesys_field-deviation-plot.py`` -> subcommand ``deviation-plot``

For clean production inference on unknown protocols (without ground truth), see
``scripts/nemesys.py``.
"""
from __future__ import annotations

import argparse
import os
import sys
from os.path import isfile
from typing import List, Optional, Sequence

import numpy

from nemere.core import reportFolder as defaultReportFolder
from nemere.core import reportWriter
from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    TrueDataTypeOverlays,
    TrueFieldNameOverlays,
    analyses,
    annotate_field_types,
)
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TOP_LAYER
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.pipeline import (
    REFINEMENT_METHODS,
    TOKENIZER_METHODS,
    add_common_cli_args,
    resolve_sigma,
    run_cached_pipeline,
    run_direct_segmentation,
)
from nemere.inference.segmentHandler import symbols_from_segments
from nemere.inference.templates import ClusterAutoconfException
from nemere.validation.dissectorMatcher import BaseDissectorMatcher, MessageComparator
from nemere.visualization.evalPlotter import (
    plot_component_analysis,
    plot_field_deviation_heatmap,
    plot_min_mean_max_signals,
)
from nemere.visualization.simplePrint import ComparingPrinter


def _run_full_eval(args: argparse.Namespace) -> int:
    """Execute the ``full`` subcommand (replaces nemesys_pca-refinement.py and nemezero_pca-refinement.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    analysis_title = "value"
    analyzer_type = analyses[analysis_title]
    analysis_args = None
    is_zeros_tokenizer = args.tokenizer == "zeros"

    try:
        result = run_cached_pipeline(
            args.pcapfilename,
            filechecker,
            tokenizer=args.tokenizer,
            sigma=args.sigma,
            layer=args.layer,
            refinement=args.refinement,
            little_endian=args.littleendian,
            dissect_groundtruth=not args.no_groundtruth,
            analysis_title=analysis_title,
            analysis_args=analysis_args,
            disable_cache=args.no_cache,
            debug=args.debug,
            collect_clusterers=is_zeros_tokenizer,
            header_only=args.header_only,
        )
    except ClusterAutoconfException as exc:
        print(
            "Initial clustering of the segments in the trace failed. "
            "The protocol in this trace cannot be inferred. "
            "The original exception message was:\n",
            exc,
            file=sys.stderr,
        )
        return 10

    refinedSM = result.refined_messages
    inferredSegmentedMessages = result.raw_messages
    specimens = result.specimens
    comparator = result.comparator
    dc = result.dc
    collectedSubclusters = result.collected_subclusters
    pcaClusterer = result.pca_clusterers
    inferenceTitle = result.inference_title
    refinementTitle = result.refinement_title
    runtimeRefinement = result.refinement_time

    if result.from_cache.dissect_groundtruth:
        trueSegmentedMessages = {
            msgseg[0].message: msgseg
            for msgseg in annotate_field_types(analyzer_type, analysis_args, comparator)
        }
    else:
        trueSegmentedMessages = None

    cprinter = ComparingPrinter(comparator, refinedSM)
    cprinter.to_console()

    pca_relocators = [a for a in collectedSubclusters if isinstance(a, RelocatePCA)]
    relevantSubclusters: List[int] = []
    eigenVnV = {}
    if pca_relocators:
        relevantSubclusters, eigenVnV, _screeKnees = RelocatePCA.filter_relevant_clusters(
            [a.similar_segments for a in pca_relocators]
        )

    report_ts_dir = filechecker.report_with_timestamp(refinementTitle)

    if args.with_plots and result.from_cache.dissect_groundtruth and isinstance(comparator, MessageComparator):
        if is_zeros_tokenizer and not pcaClusterer:
            print("No PCA clusterer runs recorded; skipping component analysis plots.")
        elif pca_relocators:
            print("Plot component analyses...")
            for cid, sc in enumerate(pca_relocators):
                if is_zeros_tokenizer or cid in relevantSubclusters:
                    relocate = sc.relocate_offsets(report_ts_dir, filechecker.pcapstrippedname, comparator)
                    eig = getattr(sc, "eigen", None) if is_zeros_tokenizer else eigenVnV.get(cid)
                    if eig is None:
                        eig = numpy.linalg.eigh(sc.similar_segments.cov)
                    plot_component_analysis(sc, eig, relocate, comparator, filechecker.report_full_path)

    if collectedSubclusters:
        reportWriter.write_subcluster_overview(
            collectedSubclusters,
            dc,
            report_ts_dir,
            filechecker.pcapstrippedname,
            relevant_subclusters=None if is_zeros_tokenizer else relevantSubclusters,
            include_non_pca=is_zeros_tokenizer,
        )
        reportWriter.write_segment_clusters_csv(
            collectedSubclusters,
            report_ts_dir,
            filechecker.pcapstrippedname,
        )

    if result.from_cache.dissect_groundtruth and isinstance(comparator, MessageComparator):
        print("Prepare writing of FMS statistics...")
        if inferredSegmentedMessages is not None:
            reportWriter.write_and_print_fms_report(
                comparator,
                inferredSegmentedMessages,
                runtimeRefinement,
                inferenceTitle,
                filechecker.report_with_timestamp(inferenceTitle),
                label="Format Match Scores",
            )

        reportWriter.write_and_print_fms_report(
            comparator,
            refinedSM,
            -1.0,
            refinementTitle,
            report_ts_dir,
            label="Format Match Scores (refined)",
        )
        filechecker.write_report_metadata(result.from_cache.dccachefn if result.from_cache.is_loaded else None)

        if trueSegmentedMessages is not None:
            trueFieldNames = TrueFieldNameOverlays(trueSegmentedMessages, refinedSM, comparator, 2)
            trueDataTypes = TrueDataTypeOverlays(trueSegmentedMessages, refinedSM, comparator, 2)

            print("\n" * 2)
            print(trueFieldNames)
            trueFieldNames.to_csv(report_ts_dir)
            print("\n" * 2)
            print(trueDataTypes)
            trueDataTypes.to_csv(report_ts_dir)

            if args.print_overlay_contexts:
                print("\n# FieldNames underspecific")
                trueFieldNames.print_segment_contexts(trueFieldNames.filter_underspecific())
                print("\n# FieldNames overspecific")
                trueFieldNames.print_segment_contexts(trueFieldNames.filter_overspecific(2))
                print("\n\n# DataTypes underspecific")
                trueDataTypes.print_segment_contexts(trueDataTypes.filter_underspecific())
                print("\n# DataTypes overspecific")
                trueDataTypes.print_segment_contexts(trueDataTypes.filter_overspecific(2))
    else:
        print("\nGround truth checks, FMS statistics, and True overlays skipped (--no-groundtruth active).")
        filechecker.write_report_metadata(result.from_cache.dccachefn if result.from_cache.is_loaded else None)

    if args.interactive:
        import IPython
        from tabulate import tabulate  # noqa: F401 - exposed in interactive session

        print("\nAvailable variables: specimens, comparator, dc, refinedSM, inferredSegmentedMessages, trueSegmentedMessages")
        IPython.embed()

    return 0


def _run_direct_eval(args: argparse.Namespace) -> int:
    """Execute the ``direct`` subcommand (replaces nemesys_fms.py and nemesys_vd.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)

    sigma = resolve_sigma(args.pcapfilename, args.sigma, default=0.6)
    refinement = args.refinement
    if refinement is None:
        refinement = "original" if args.analyzer == "bcdg" else "char"

    print("Load messages...")
    if args.header_only:
        from nemere.core.headerOnlyLoader import HeaderOnlySpecimenLoader
        from nemere.validation.headerOnlyDissection import HeaderOnlyMessageComparator

        specimens = HeaderOnlySpecimenLoader(args.pcapfilename, layer=args.layer)
        comparator = HeaderOnlyMessageComparator(
            specimens,
            layer=args.layer,
            failOnUndissectable=False,
            debug=args.debug,
        )
    else:
        specimens = SpecimenLoader(args.pcapfilename, layer=args.layer)
        comparator = MessageComparator(
            specimens,
            layer=args.layer,
            failOnUndissectable=False,
            debug=args.debug,
        )

    print("Segment messages...")
    direct = run_direct_segmentation(
        specimens,
        analyzer=args.analyzer,
        sigma=sigma,
        steepness=args.steepness,
        little_endian=args.littleendian,
        refinement=refinement,
    )
    print(f"Segmented and refined in {direct.refinement_time:.3f}s")

    symbols = symbols_from_segments(direct.raw_messages)
    refinedSymbols = symbols_from_segments(direct.refined_messages)

    comparator.pprint_interleaved(refinedSymbols)

    print("Calculate FMS...")
    message2quality = BaseDissectorMatcher.segment_list_fms(comparator, direct.refined_messages)
    quality2messages = reportWriter.map_qualities_to_messages(message2quality)
    msg2analyzer = {segs[0].message: segs[0].analyzer for segs in direct.refined_messages}
    minmeanmax = reportWriter.get_min_mean_max_fms([round(q.score, 3) for q in message2quality.values()])

    header_suffix = "-headeronly" if args.header_only else ""
    has_refinement = bool(refinement and refinement != "none")
    refined_title = (
        f"{direct.inference_title}_{refinement}-refined{header_suffix}"
        if has_refinement
        else f"{direct.inference_title}{header_suffix}"
    )
    refined_dir = None if args.interactive else filechecker.report_with_timestamp(refined_title)

    if not args.no_plot and quality2messages:
        available_scores = sorted(quality2messages.keys())

        def _closest_score(target: float) -> float:
            if target in quality2messages:
                return target
            return min(available_scores, key=lambda s: abs(s - target))

        analyzers_mmm = [msg2analyzer[quality2messages[_closest_score(q)][0]] for q in minmeanmax]
        plot_title = "bitCongruenceDeltaGauss" if args.analyzer == "bcdg" else "valueDelta"
        plot_min_mean_max_signals(
            specimens,
            comparator,
            analyzers_mmm,
            plot_title,
            interactive=args.interactive,
            mark_inflections=(args.analyzer == "bcdg"),
            plot_folder=refined_dir or filechecker.report_full_path,
        )

    if args.interactive:
        import IPython

        print("Loaded PCAP in: specimens, comparator")
        print("Inferred messages in: symbols, refinedSymbols")
        print("FMS of messages in: message2quality, quality2messages, minmeanmax")
        IPython.embed()
    else:
        assert refined_dir is not None
        reportWriter.write_report(
            message2quality,
            direct.refinement_time,
            comparator,
            refined_title,
            folder=refined_dir,
        )
        if has_refinement:
            raw_title = f"{direct.inference_title}_withoutRefinement{header_suffix}"
            reportWriter.write_report(
                BaseDissectorMatcher.segment_list_fms(comparator, direct.raw_messages),
                direct.segmentation_time,
                comparator,
                raw_title,
                folder=filechecker.report_with_timestamp(raw_title),
            )
        filechecker.write_report_metadata()

    return 0


def _run_deviation_plot(args: argparse.Namespace) -> int:
    """Execute the ``deviation-plot`` subcommand (replaces nemesys_field-deviation-plot.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    plot_dir = args.output_dir or defaultReportFolder
    os.makedirs(plot_dir, exist_ok=True)

    sigma = args.sigma if args.sigma is not None else 0.6

    print("Load messages...")
    if args.header_only:
        from nemere.core.headerOnlyLoader import HeaderOnlySpecimenLoader
        from nemere.validation.headerOnlyDissection import HeaderOnlyMessageComparator

        specimens = HeaderOnlySpecimenLoader(args.pcapfilename, layer=args.layer)
        comparator = HeaderOnlyMessageComparator(
            specimens,
            layer=args.layer,
            failOnUndissectable=False,
            debug=args.debug,
        )
    else:
        specimens = SpecimenLoader(args.pcapfilename, layer=args.layer)
        comparator = MessageComparator(
            specimens,
            layer=args.layer,
            failOnUndissectable=False,
            debug=args.debug,
        )

    print("Segment messages...")
    direct = run_direct_segmentation(
        specimens,
        analyzer="bcdg",
        sigma=sigma,
        little_endian=args.littleendian,
        refinement="original",
    )
    print(f"Segmented and refined in {direct.refinement_time:.3f}s")

    plot_title = f"{direct.inference_title}-headeronly" if args.header_only else direct.inference_title
    plot_field_deviation_heatmap(
        specimens,
        comparator,
        direct.refined_messages,
        plot_title,
        columns=args.columns,
        interactive=args.interactive,
        plot_folder=plot_dir,
    )

    if args.interactive:
        import IPython

        print("Available variables: specimens, comparator, direct")
        IPython.embed()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Dissertation evaluation and visualization CLI for NEMESYS / NEMEPCA. "
            "Use a subcommand (full, direct, deviation-plot) to run specific evaluations or paper figures."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. full subcommand (nemesys_pca-refinement.py + nemezero_pca-refinement.py)
    full_parser = subparsers.add_parser(
        "full",
        help="Run full cached NEMESYS / NEMEPCA / NEMEZERO pipeline evaluation (FMS, overlays, optional PCA plots).",
        description=(
            "Segment and refine messages using CachedDistances, evaluate against tshark dissectors "
            "(unless --no-groundtruth is set), and optionally plot PCA component analyses."
        ),
    )
    add_common_cli_args(
        full_parser,
        default_layer=TOP_LAYER,
        default_sigma=None,
        sigma_help="Sigma for Gaussian smoothing in NEMESYS (default: per-trace lookup or 0.9).",
        interactive_help=(
            "Show interactive output where applicable and open an IPython prompt after finishing."
        ),
    )
    full_parser.add_argument(
        "-t", "--tokenizer",
        choices=TOKENIZER_METHODS,
        default="nemesys",
        help="Segmentation tokenizer to use (default: nemesys; use 'zeros' for NEMEZERO).",
    )
    full_parser.add_argument(
        "-f", "--refinement",
        choices=REFINEMENT_METHODS,
        default=None,
        help="Select segment refinement method.",
    )
    full_parser.add_argument(
        "-p", "--with-plots",
        action="store_true",
        help="Generate PCA eigenvector and covariance heatmap plots.",
    )
    full_parser.add_argument(
        "-r", "--no-groundtruth", "--no-ground-truth",
        dest="no_groundtruth",
        action="store_true",
        help="Do not parse ground-truth dissection from tshark (skip verification/FMS/overlays).",
    )
    full_parser.add_argument(
        "--print-overlay-contexts",
        action="store_true",
        help="Also print underspecific and overspecific field/datatype segment contexts.",
    )
    full_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable DistanceCalculator filesystem caching.",
    )
    full_parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Optional output directory for reports (default: reports/<trace>).",
    )
    full_parser.add_argument("--debug", action="store_true", help="Enable verbose debug output.")
    full_parser.set_defaults(func=_run_full_eval)

    # 2. direct subcommand (nemesys_fms.py + nemesys_vd.py)
    direct_parser = subparsers.add_parser(
        "direct",
        help="Run direct single-pass WOOT 2018 evaluation (BCDG or ValueVariance) and min/mean/max signal plot.",
        description=(
            "Segment messages with BCDG or ValueVariance, evaluate FMS against tshark dissectors, "
            "write FMS reports, and plot the min/mean/max FMS messages."
        ),
    )
    add_common_cli_args(
        direct_parser,
        default_layer=TOP_LAYER,
        default_sigma=None,
        sigma_help="Sigma for Gaussian smoothing when --analyzer=bcdg (default: per-trace lookup or 0.6).",
    )
    direct_parser.add_argument(
        "-a", "--analyzer",
        choices=("bcdg", "value-variance"),
        default="bcdg",
        help="Segmentation analyzer to evaluate (default: bcdg).",
    )
    direct_parser.add_argument(
        "--steepness",
        type=int,
        default=200,
        help="Steepness threshold when --analyzer=value-variance (default: 200).",
    )
    direct_parser.add_argument(
        "-f", "--refinement",
        choices=("none", "original", "char", "base", "nemetyl"),
        default=None,
        help="Refinement step (default: 'original' for bcdg, 'char' for value-variance).",
    )
    direct_parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the min/mean/max analyzer signal plot.",
    )
    direct_parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Optional output directory for FMS reports and plots (default: reports/<trace>).",
    )
    direct_parser.add_argument("--debug", action="store_true", help="Enable verbose debug output.")
    direct_parser.set_defaults(func=_run_direct_eval)

    # 3. deviation-plot subcommand (nemesys_field-deviation-plot.py)
    dev_parser = subparsers.add_parser(
        "deviation-plot",
        help="Plot WOOT 2018 field-boundary deviation histogram against tshark dissectors.",
        description=(
            "Segment messages using NEMESYS BCDG and plot the histogram of deviating inferred "
            "boundaries aligned to true dissector field ends."
        ),
    )
    add_common_cli_args(
        dev_parser,
        default_layer=TOP_LAYER,
        default_sigma=0.6,
        sigma_help="Sigma for Gaussian smoothing in NEMESYS BCDG segmentation (default: 0.6).",
    )
    dev_parser.add_argument(
        "-c", "--columns",
        type=int,
        choices=(1, 2),
        default=2,
        help=(
            "Adjust figure width/aspect ratio for a 1-column USENIX plot (1) or "
            "a sideways full-width plot leaving space for caption (2, default)."
        ),
    )
    dev_parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Optional output directory for the generated plot PDF (default: reports).",
    )
    dev_parser.add_argument("--debug", action="store_true", help="Enable verbose debug output.")
    dev_parser.set_defaults(func=_run_deviation_plot)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
