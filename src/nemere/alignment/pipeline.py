"""
Shared message-type identification (NEMETYL) pipeline orchestration, reporting,
and CLI helpers for production and evaluation entry points.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from math import log
from os.path import exists, isfile, join
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple, Union

import numpy

from nemere.alignment.alignMessages import TypeIdentificationByAlignment
from nemere.core.cli import (
    add_debug_argument,
    add_endian_argument,
    add_header_only_argument,
    add_interactive_argument,
    add_layer_argument,
    add_merging_arguments,
    add_no_cache_argument,
    add_output_dir_argument,
    add_pcap_argument,
    add_plots_argument,
    add_refinement_argument,
    add_sigma_argument,
    add_tokenizer_argument,
    extract_merging_params,
)
from nemere.core.evaluationHelpers import (
    CachedDistances,
    StartupFilecheck,
    TitleBuilder,
)
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TOP_LAYER
from nemere.core.reportWriter import CombinatorialClustersReport, IndividualClusterReport
from nemere.inference.pipeline import (
    REFINEMENT_METHODS,
    configure_refinement,
    create_cached_distances,
    format_tokenizer_base,
    print_cluster_autoconf_error,
    resolve_sigma,
    resolve_tokenizer,
)
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import ClusterAutoconfException, DistanceCalculator
from nemere.validation.dissectorMatcher import BaseComparator


NEMETYL_PRODUCTION_TOKENIZERS: Tuple[str, ...] = ("nemesys", "zeros", "4bytesfixed")
NEMETYL_EVAL_TOKENIZERS: Tuple[str, ...] = ("tshark", "4bytesfixed", "nemesys", "zeros")
DEFAULT_NEMETYL_REFINEMENT: str = "zerocharPCAmocoSF"
ANALYSIS_METHOD: str = "value"


@dataclass
class NemetylSegmentsResult:
    """Segmented messages and cached distance calculator prepared for NEMETYL."""

    specimens: SpecimenLoader
    comparator: BaseComparator
    dc: DistanceCalculator
    segmented_messages: Sequence[Tuple[MessageSegment, ...]]
    resolved_tokenizer: str
    sigma: Optional[float]
    refinement: Optional[str]
    segmentation_time: Optional[float]
    dist_calc_segments_time: Optional[float]
    from_cache: CachedDistances


def add_nemetyl_common_args(
    parser: argparse.ArgumentParser,
    *,
    tokenizers: Sequence[str] = NEMETYL_EVAL_TOKENIZERS,
    default_tokenizer: str = "nemesys",
    default_refinement: str = DEFAULT_NEMETYL_REFINEMENT,
    default_sigma: float = 0.9,
    include_plots: bool = True,
    interactive_help: str = "Open an IPython prompt after finishing the analysis.",
) -> None:
    """Register common CLI arguments shared across NEMETYL entry points."""
    add_pcap_argument(parser, help_text="Filename of the PCAP/PCAPNG trace to analyze.")
    add_interactive_argument(parser, help_text=interactive_help)
    add_layer_argument(parser, default=TOP_LAYER, help_text="Protocol layer to extract (default: top layer -1).")
    add_header_only_argument(parser)
    add_endian_argument(parser, help_text="Toggle presumed endianness to little-endian.")
    add_tokenizer_argument(
        parser,
        choices=tuple(tokenizers),
        default=default_tokenizer,
        help_text=f"Segmentation tokenizer to use (default: {default_tokenizer}).",
    )
    add_sigma_argument(
        parser,
        default=default_sigma,
        help_text=f"Sigma for Gaussian smoothing in NEMESYS segmentation (default: {default_sigma}).",
    )
    add_refinement_argument(
        parser,
        choices=REFINEMENT_METHODS,
        default=default_refinement,
        help_text=f"Segment refinement method (default: {default_refinement}).",
    )
    if include_plots:
        add_plots_argument(parser, help_text="Generate message-distance manifold and diagnostic plots.")
    add_no_cache_argument(parser)
    add_output_dir_argument(parser)
    add_debug_argument(parser)
    add_merging_arguments(parser)


def build_nemetyl_run_title(
    resolved_tokenizer: str,
    sigma: Optional[float],
    refinement: Optional[str],
    header_only: bool = False,
) -> str:
    """Build a compact filesystem-safe run title for timestamped NEMETYL report folders."""
    base = format_tokenizer_base(resolved_tokenizer, sigma)
    if resolved_tokenizer.startswith(("nemesys", "zeros")):
        ref_label = refinement if refinement else "none"
        title = f"{base}_{ref_label}"
    else:
        title = base
    return f"{title}_headeronly" if header_only else title


def load_nemetyl_segments(
    pcap_filename: str,
    filechecker: StartupFilecheck,
    *,
    tokenizer: str = "nemesys",
    sigma: Optional[float] = 0.9,
    layer: int = TOP_LAYER,
    refinement: Optional[str] = DEFAULT_NEMETYL_REFINEMENT,
    little_endian: bool = False,
    dissect_groundtruth: bool = True,
    disable_cache: bool = False,
    debug: bool = False,
    report_folder: Optional[str] = None,
    header_only: bool = False,
) -> NemetylSegmentsResult:
    """Load/cache segmented messages and segment DistanceCalculator for NEMETYL."""
    resolved_tok = resolve_tokenizer(tokenizer, little_endian)
    resolved_sig = resolve_sigma(pcap_filename, sigma, default=0.9)

    from_cache = create_cached_distances(
        pcap_filename,
        ANALYSIS_METHOD,
        layer,
        resolved_tokenizer=resolved_tok,
        sigma=resolved_sig,
        dissect_groundtruth=dissect_groundtruth,
        disable_cache=disable_cache,
        debug=debug,
        header_only=header_only,
    )

    effective_refinement = refinement if tokenizer in ("nemesys", "zeros") else None
    if effective_refinement is not None:
        configure_refinement(
            from_cache,
            effective_refinement,
            little_endian=little_endian,
            forward_comparator=False,
            report_folder=report_folder,
            trace=filechecker.pcapstrippedname,
        )

    from_cache.get()

    assert from_cache.specimens is not None
    assert from_cache.comparator is not None
    assert from_cache.dc is not None
    assert from_cache.segmented_messages is not None

    return NemetylSegmentsResult(
        specimens=from_cache.specimens,
        comparator=from_cache.comparator,
        dc=from_cache.dc,
        segmented_messages=from_cache.segmented_messages,
        resolved_tokenizer=resolved_tok,
        sigma=from_cache.sigma,
        refinement=effective_refinement,
        segmentation_time=from_cache.segmentation_time,
        dist_calc_segments_time=from_cache.dist_calc_segments_time,
        from_cache=from_cache,
    )


def bootstrap_nemetyl_run(
    args: argparse.Namespace,
    *,
    dissect_groundtruth: bool,
    run_title_suffix: str = "",
    reject_tshark_without_gt: bool = False,
) -> Union[int, Tuple[StartupFilecheck, str, NemetylSegmentsResult]]:
    """
    Validate inputs, create the run report folder, and load segmented messages for a NEMETYL CLI run.

    Returns ``(filechecker, run_dir, seg_res)`` on success, or a process exit code on failure.
    """
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if reject_tshark_without_gt and args.tokenizer == "tshark" and not dissect_groundtruth:
        print(
            "Error: --tokenizer tshark requires ground truth (cannot combine with --no-groundtruth).",
            file=sys.stderr,
        )
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    resolved_tok = resolve_tokenizer(args.tokenizer, args.littleendian)
    resolved_sig = resolve_sigma(args.pcapfilename, args.sigma, default=0.9)
    effective_ref = args.refinement if args.tokenizer in ("nemesys", "zeros") else None
    run_title = build_nemetyl_run_title(
        resolved_tok, resolved_sig, effective_ref, header_only=args.header_only
    ) + run_title_suffix
    run_dir = filechecker.report_with_timestamp(run_title)

    try:
        seg_res = load_nemetyl_segments(
            args.pcapfilename,
            filechecker,
            tokenizer=args.tokenizer,
            sigma=args.sigma,
            layer=args.layer,
            refinement=args.refinement,
            little_endian=args.littleendian,
            dissect_groundtruth=dissect_groundtruth,
            disable_cache=args.no_cache,
            debug=args.debug,
            report_folder=run_dir,
            header_only=args.header_only,
        )
    except ClusterAutoconfException as exc:
        print_cluster_autoconf_error(exc)
        return 10

    return filechecker, run_dir, seg_res


def extract_groundtruth(comparator: BaseComparator, *, enabled: bool = True) -> Optional[Dict[Any, str]]:
    """Build a mapping of RawMessage -> true message type string if dissector ground truth is available."""
    if not enabled or not hasattr(comparator, "parsed_messages") or not comparator.parsed_messages:
        return None
    groundtruth = {msg: pm.messagetype for msg, pm in comparator.parsed_messages.items()}
    for msg, mtype in groundtruth.items():
        msg.messageType = mtype
    return groundtruth


def filter_min_cluster_size(
    clusters: Dict[Hashable, List[Any]],
    min_csize: float,
) -> Dict[Hashable, List[Any]]:
    """Reassign messages from clusters smaller than ``min_csize`` into the noise bucket."""
    noisekey: Hashable = "Noise" if "Noise" in clusters else -1
    filtered: Dict[Hashable, List[Any]] = {
        k: list(v) for k, v in clusters.items() if k == noisekey or len(v) >= min_csize
    }
    filtered.setdefault(noisekey, [])
    for k, v in clusters.items():
        if k != noisekey and len(v) < min_csize:
            filtered[noisekey].extend(v)
    return filtered


def write_stage_cluster_reports(
    groundtruth: Dict[Any, str],
    filechecker: StartupFilecheck,
    clusters: Dict[Hashable, List[Any]],
    inference_params: TitleBuilder,
    report_dir: str,
    *,
    min_csize: Optional[float] = None,
    write_individual: bool = True,
) -> Optional[IndividualClusterReport]:
    """
    Write IndividualClusterReport and CombinatorialClustersReport (plus optional
    ``minCsize``-filtered combinatorial report) for one NEMETYL clustering stage into ``report_dir``.
    """
    indiv_report: Optional[IndividualClusterReport] = None
    if write_individual:
        indiv_report = IndividualClusterReport(groundtruth, filechecker, reportPath=report_dir)
        indiv_report.write(clusters, inference_params.dict)

    combin_report = CombinatorialClustersReport(groundtruth, filechecker, reportPath=report_dir)
    combin_report.write(clusters, inference_params.dict)

    if min_csize is not None:
        orig_post = inference_params.post_process
        inference_params.post_process = f"{orig_post}-minCsize" if orig_post else "minCsize"
        try:
            filtered_clusters = filter_min_cluster_size(clusters, min_csize)
            filtered_report = CombinatorialClustersReport(groundtruth, filechecker, reportPath=report_dir)
            filtered_report.write(filtered_clusters, inference_params.dict)
        finally:
            inference_params.post_process = orig_post

    return indiv_report


def plot_message_distances(
    specimens: SpecimenLoader,
    segmented_messages: Sequence[Tuple[MessageSegment, ...]],
    tyl: TypeIdentificationByAlignment,
    plot_title: str,
    output_dir: str,
) -> None:
    """Plot manifold message distances colored by current NEMETYL cluster labels."""
    print("Plot distances...")
    from nemere.visualization.distancesPlotter import DistancesPlotter

    os.makedirs(output_dir, exist_ok=True)
    dp = DistancesPlotter(specimens, "message-distances_" + plot_title, False)
    dp.plot_manifold_distances(
        [specimens.message_pool[seglist[0].message] for seglist in segmented_messages],
        tyl.sm.distances,
        tyl.labels,
    )
    dp.write_or_show_figure(output_dir)


def plot_eps_autoconf_eval(
    epsilon: float,
    plot_title: str,
    tyl: TypeIdentificationByAlignment,
    specimens: SpecimenLoader,
    output_dir: str,
) -> float:
    """
    Plot k-nearest-neighbor distance distributions and second-derivative curvature knee
    for DBSCAN epsilon autoconfiguration diagnostics.
    """
    from scipy.ndimage import gaussian_filter1d
    from nemere.visualization.multiPlotter import MultiMessagePlotter

    neighbors = tyl.sm.neighbors()
    os.makedirs(output_dir, exist_ok=True)

    mmp = MultiMessagePlotter(
        specimens, "knn-distance-funtion_" + plot_title, 1, 2, isInteractive=False
    )
    mmp.axes[0].axhline(epsilon, label="manually determined eps={:0.2f}".format(epsilon), c="red")
    mmp.axes[1].axhline(epsilon, label="manually determined eps={:0.2f}".format(epsilon), c="red")

    max_k_plot = min(16, len(neighbors[0])) if neighbors else 0
    for k in range(0, max_k_plot):
        knearest = sorted([nfori[k][1] for nfori in neighbors])
        mmp.plot_to_subfig(1, knearest, alpha=0.4, label="k={}".format(k))

    sigma = log(len(neighbors)) if len(neighbors) > 1 else 1.0
    knearest_map: Dict[int, List[float]] = {}
    smoothknearest: Dict[int, numpy.ndarray] = {}
    seconddiff: Dict[int, numpy.ndarray] = {}
    seconddiff_max = (0, 0, 0.0)

    max_k = max(1, len(neighbors) // 10)
    for k in range(0, min(max_k, len(neighbors[0]) if neighbors else 0)):
        knearest_map[k] = sorted([nfori[k][1] for nfori in neighbors])
        smoothknearest[k] = gaussian_filter1d(knearest_map[k], sigma)
        seconddiff[k] = numpy.diff(smoothknearest[k], 2)
        if seconddiff[k].size == 0:
            continue
        seconddiffargmax = int(seconddiff[k].argmax())
        denom = smoothknearest[k][seconddiffargmax]
        diffrelmax = float(seconddiff[k].max() / denom) if denom != 0 else 0.0
        if 2 * sigma < seconddiffargmax < len(neighbors) - 2 * sigma and diffrelmax > seconddiff_max[2]:
            seconddiff_max = (k, seconddiffargmax, diffrelmax)

    k = seconddiff_max[0]
    x = seconddiff_max[1] + 1
    if k in smoothknearest and x < len(smoothknearest[k]):
        mmp.plot_to_subfig(0, smoothknearest[k], label="smooth k={}, sigma={:.2f}".format(k, sigma), alpha=0.4)
        mmp.plot_to_subfig(
            1, smoothknearest[k], label="smooth k={}, sigma={:.2f}".format(k, sigma), alpha=1, color="blue"
        )
        mmp.plot_to_subfig(0, knearest_map[k], alpha=0.4)

        ax0twin = mmp.axes[0].twinx()
        mmp.plot_to_subfig(
            ax0twin, [None] + seconddiff[k].tolist(), linestyle="dotted", color="magenta", alpha=0.4
        )

        epsilon = float(smoothknearest[k][x])
        mmp.axes[0].axhline(
            epsilon,
            linestyle="dashed",
            color="blue",
            alpha=0.4,
            label="curvature max {:.2f} of k={}".format(epsilon, k),
        )
        mmp.axes[0].axvline(x, linestyle="dashed", color="blue", alpha=0.4)

    mmp.write_or_show_figure(output_dir)
    del mmp
    return epsilon


def write_alignments_csv(
    tyl: TypeIdentificationByAlignment,
    output_dir: str,
    plot_title: str,
    trace_name: str,
    *,
    groundtruth: Optional[Dict[Any, str]] = None,
    comparator: Optional[BaseComparator] = None,
    overwrite: bool = False,
) -> str:
    """Write aligned message clusters to ``NEMETYL-symbols-<plotTitle>-<trace>.csv``."""
    os.makedirs(output_dir, exist_ok=True)
    csvpath = join(output_dir, f"NEMETYL-symbols-{plot_title}-{trace_name}.csv")
    if exists(csvpath) and not overwrite:
        print(f"Symbols not saved. File {csvpath} already exists.")
        return csvpath

    print(f"Write alignments to {csvpath}...")
    with open(csvpath, "w", newline="", encoding="utf-8") as csvfile:
        symbolcsv = csv.writer(csvfile)
        symbolcsv.writerow(["Cluster", "Type", "frame.time_epoch", "Field", "Alignment"])
        for clunu, clusg in tyl.aligned_clusters.items():
            rows = []
            for msg in clusg:
                first_seg = next(seg for seg in msg if seg is not None)
                msg_type = "unknown"
                if groundtruth is not None and comparator is not None and hasattr(comparator, "messages"):
                    raw_msg = comparator.messages.get(first_seg.message)
                    if raw_msg in groundtruth:
                        msg_type = groundtruth[raw_msg]
                rows.append(
                    [clunu, msg_type, first_seg.message.date]
                    + [sg.bytes.hex() if sg is not None else "" for sg in msg]
                )
            symbolcsv.writerows(rows)
    return csvpath
