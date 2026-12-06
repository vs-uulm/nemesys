"""
Shared field-type recognition (NEMEFTR) pipeline orchestration, reporting,
and CLI helpers for production and evaluation entry points.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from dataclasses import dataclass
from os.path import exists, isfile, join
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy

from nemere.core.cli import (
    add_debug_argument,
    add_endian_argument,
    add_header_only_argument,
    add_interactive_argument,
    add_layer_argument,
    add_no_cache_argument,
    add_output_dir_argument,
    add_pcap_argument,
    add_plots_argument,
    add_refinement_argument,
    add_sigma_argument,
    add_tokenizer_argument,
)
from nemere.core.evaluationHelpers import CachedDistances, StartupFilecheck
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TOP_LAYER
from nemere.inference.pipeline import (
    REFINEMENT_METHODS,
    configure_refinement,
    create_cached_distances,
    format_tokenizer_base,
    print_cluster_autoconf_error,
    resolve_sigma,
    resolve_tokenizer,
)
from nemere.inference.segmentHandler import is_extended_char_seq
from nemere.inference.segments import AbstractSegment, MessageSegment
from nemere.inference.templates import ClusterAutoconfException, DistanceCalculator
from nemere.validation.dissectorMatcher import BaseComparator


NEMEFTR_TOKENIZERS: Tuple[str, ...] = ("nemesys", "zeros", "4bytesfixed")
DEFAULT_NEMEFTR_REFINEMENT: str = "zerocharPCAmocoSF"
DEFAULT_KNEEDLE_SENSITIVITY: float = 24.0
ANALYSIS_METHOD: str = "value"
DISTANCE_METHOD: str = "canberra"

BEST_TRUEFIELD_EPS: Dict[str, float] = {
    "dhcp_SMIA2011101X_deduped-100.pcap": 0.188,
    "dhcp_SMIA2011101X_deduped-1000.pcap": 0.251,
    "dns_ictf2010_deduped-100.pcap": 0.483,
    "dns_ictf2010_deduped-982-1000.pcap": 0.167,
    "nbns_SMIA20111010-one_deduped-100.pcap": 0.346,
    "nbns_SMIA20111010-one_deduped-1000.pcap": 0.400,
    "ntp_SMIA-20111010_deduped-100.pcap": 0.340,
    "ntp_SMIA-20111010_deduped-1000.pcap": 0.351,
    "smb_SMIA20111010-one_deduped-100.pcap": 0.259,
    "smb_SMIA20111010-one_deduped-1000.pcap": 0.242,
}


@dataclass
class NemeftrSegmentsResult:
    """Segmented messages and cached DistanceCalculator prepared for NEMEFTR."""

    specimens: SpecimenLoader
    comparator: BaseComparator
    dc: DistanceCalculator
    segmented_messages: Sequence[Tuple[MessageSegment, ...]]
    resolved_tokenizer: str
    sigma: Optional[float]
    refinement: Optional[str]
    refinement_label: Optional[str]
    segmentation_time: Optional[float]
    dist_calc_segments_time: Optional[float]
    from_cache: CachedDistances


def format_refinement_label(refinement: Optional[str], little_endian: bool) -> Optional[str]:
    """Return the refinement title suffix, appending ``le`` for little-endian PCA refinements."""
    if refinement is None:
        return None
    if little_endian and refinement not in ("none", "original", "base", "nemetyl", "zero"):
        return f"{refinement}le"
    return refinement


def add_nemeftr_common_args(
    parser: argparse.ArgumentParser,
    *,
    include_tokenizer: bool = True,
    tokenizers: Sequence[str] = NEMEFTR_TOKENIZERS,
    default_tokenizer: str = "nemesys",
    default_refinement: str = DEFAULT_NEMEFTR_REFINEMENT,
    default_sigma: float = 0.9,
    include_plots: bool = True,
    plots_help: str = "Generate plots of field types and segment distances.",
    include_sensitivity: bool = False,
    interactive_help: str = "Open an IPython prompt after finishing the analysis.",
) -> None:
    """Register common CLI arguments shared across NEMEFTR entry points."""
    add_pcap_argument(parser, help_text="Filename of the PCAP/PCAPNG trace to analyze.")
    add_interactive_argument(parser, help_text=interactive_help)
    add_layer_argument(parser, default=TOP_LAYER, help_text="Protocol layer to extract (default: top layer -1).")
    add_header_only_argument(parser)
    if include_tokenizer:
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
    if include_sensitivity:
        parser.add_argument(
            "-S", "--sensitivity",
            type=float,
            default=DEFAULT_KNEEDLE_SENSITIVITY,
            help=f"Kneedle sensitivity S for DBSCAN epsilon autoconfiguration (default: {DEFAULT_KNEEDLE_SENSITIVITY}).",
        )
    if include_plots:
        add_plots_argument(parser, help_text=plots_help)
    add_no_cache_argument(parser)
    add_output_dir_argument(
        parser,
        help_text="Optional output directory for reports, CSVs, and plots (default: reports/<trace>).",
    )
    add_debug_argument(parser)


def add_eps_range_args(parser: argparse.ArgumentParser) -> None:
    """Register epsilon sweep range flags for NEMEFTR iterate-eps evaluations."""
    parser.add_argument(
        "--eps-min",
        type=float,
        default=0.05,
        help="Starting DBSCAN epsilon value (default: 0.05).",
    )
    parser.add_argument(
        "--eps-max",
        type=float,
        default=0.49,
        help="Ending DBSCAN epsilon value inclusive (default: 0.49).",
    )
    parser.add_argument(
        "--eps-step",
        type=float,
        default=0.01,
        help="DBSCAN epsilon step size (default: 0.01).",
    )


def generate_eps_grid(eps_min: float = 0.05, eps_max: float = 0.49, eps_step: float = 0.01) -> List[float]:
    """Return a deterministic list of epsilon values from ``eps_min`` to ``eps_max`` (inclusive)."""
    if eps_step <= 0:
        raise ValueError(f"eps_step must be positive, got {eps_step}")
    if eps_max < eps_min:
        raise ValueError(f"eps_max ({eps_max}) must be >= eps_min ({eps_min})")
    steps = int(round((eps_max - eps_min) / eps_step))
    values = [round(eps_min + i * eps_step, 6) for i in range(steps + 1)]
    return [v for v in values if v <= eps_max + 1e-9]


def build_nemeftr_run_title(
    mode: str,
    resolved_tokenizer: Optional[str] = None,
    sigma: Optional[float] = None,
    refinement: Optional[str] = None,
    header_only: bool = False,
) -> str:
    """Build a compact filesystem-safe run title for timestamped NEMEFTR report folders."""
    if not resolved_tokenizer:
        title = mode
    else:
        base = format_tokenizer_base(resolved_tokenizer, sigma)
        if resolved_tokenizer.startswith(("nemesys", "zeros")):
            ref_label = refinement if refinement else "none"
            title = f"{mode}_{base}_{ref_label}"
        else:
            title = f"{mode}_{base}"
    return f"{title}_headeronly" if header_only else title


def load_nemeftr_segments(
    pcap_filename: str,
    filechecker: StartupFilecheck,
    *,
    tokenizer: str = "nemesys",
    sigma: Optional[float] = 0.9,
    layer: int = TOP_LAYER,
    refinement: Optional[str] = DEFAULT_NEMEFTR_REFINEMENT,
    little_endian: bool = False,
    dissect_groundtruth: bool = True,
    filter_segments: bool = False,
    disable_cache: bool = False,
    debug: bool = False,
    report_folder: Optional[str] = None,
    header_only: bool = False,
) -> NemeftrSegmentsResult:
    """Load/cache segmented messages and segment DistanceCalculator for NEMEFTR."""
    resolved_tok = resolve_tokenizer(tokenizer, little_endian)
    resolved_sig = resolve_sigma(pcap_filename, sigma, default=0.9) if tokenizer == "nemesys" else None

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
        filter_segments=filter_segments,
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

    return NemeftrSegmentsResult(
        specimens=from_cache.specimens,
        comparator=from_cache.comparator,
        dc=from_cache.dc,
        segmented_messages=from_cache.segmented_messages,
        resolved_tokenizer=resolved_tok,
        sigma=from_cache.sigma,
        refinement=effective_refinement,
        refinement_label=format_refinement_label(effective_refinement, little_endian),
        segmentation_time=from_cache.segmentation_time,
        dist_calc_segments_time=from_cache.dist_calc_segments_time,
        from_cache=from_cache,
    )


def bootstrap_nemeftr_run(
    args: argparse.Namespace,
    mode: str,
    *,
    dissect_groundtruth: bool,
    filter_segments: bool,
    tokenizer: Optional[str] = None,
    sigma: Optional[float] = None,
    refinement: Optional[str] = None,
    little_endian: Optional[bool] = None,
) -> Union[int, Tuple[StartupFilecheck, str, NemeftrSegmentsResult]]:
    """
    Validate inputs, create the run report folder, and load segmented messages for a NEMEFTR CLI run.

    Returns ``(filechecker, run_dir, seg_res)`` on success, or a process exit code on failure.
    """
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)

    tok = tokenizer if tokenizer is not None else args.tokenizer
    le = little_endian if little_endian is not None else bool(getattr(args, "littleendian", False))
    if tokenizer == "tshark":
        sig_arg = None
        ref_arg = None
        run_title = build_nemeftr_run_title(mode, "tshark", header_only=args.header_only)
    else:
        sig_arg = sigma if sigma is not None else getattr(args, "sigma", None)
        ref_arg = refinement if refinement is not None else getattr(args, "refinement", None)
        resolved_tok = resolve_tokenizer(tok, le)
        resolved_sig = resolve_sigma(args.pcapfilename, sig_arg, default=0.9) if tok == "nemesys" else None
        effective_ref = ref_arg if tok in ("nemesys", "zeros") else None
        ref_label = format_refinement_label(effective_ref, le)
        run_title = build_nemeftr_run_title(
            mode, resolved_tok, resolved_sig, ref_label, header_only=args.header_only
        )
    run_dir = filechecker.report_with_timestamp(run_title)

    try:
        seg_res = load_nemeftr_segments(
            args.pcapfilename,
            filechecker,
            tokenizer=tok,
            sigma=sig_arg,
            layer=args.layer,
            refinement=ref_arg,
            little_endian=le,
            dissect_groundtruth=dissect_groundtruth,
            filter_segments=filter_segments,
            disable_cache=args.no_cache,
            debug=args.debug,
            report_folder=run_dir,
            header_only=args.header_only,
        )
    except ClusterAutoconfException as exc:
        print_cluster_autoconf_error(exc)
        return 10

    return filechecker, run_dir, seg_res


def split_char_segments(
    segments: Sequence[AbstractSegment],
) -> Tuple[List[AbstractSegment], List[AbstractSegment]]:
    """Partition segments into ``(char_segments, non_char_segments)`` via ``isExtendedCharSeq``."""
    char_segments: List[AbstractSegment] = []
    non_char_segments: List[AbstractSegment] = []
    for seg in segments:
        if is_extended_char_seq(seg.bytes):
            char_segments.append(seg)
        else:
            non_char_segments.append(seg)
    return char_segments, non_char_segments


def deduplicate_clusters(
    dc: DistanceCalculator,
    clusters: Sequence[Sequence[AbstractSegment]],
    noise: Sequence[AbstractSegment],
) -> Tuple[List[List[AbstractSegment]], List[AbstractSegment]]:
    """
    Represent identical segment values once per cluster using ``dc.segments`` representatives,
    returning ``(unique_clusters, unique_noise)``.
    """
    unique_all: List[List[AbstractSegment]] = []
    for elements in list(clusters) + [list(noise)]:
        unique_segs = {dc.segments[dc.segments_to_index([seg])[0]] for seg in elements}
        unique_all.append(sorted(unique_segs, key=lambda s: s.values))

    counts = Counter(seg for group in unique_all for seg in group)
    mixed_segs = [seg for seg, cnt in counts.items() if cnt > 1]
    if mixed_segs:
        mixed_set = set(mixed_segs)
        for group in unique_all[:-1]:
            group[:] = [seg for seg in group if seg not in mixed_set]
        for seg in mixed_segs:
            if seg not in unique_all[-1]:
                unique_all[-1].append(seg)

    return unique_all[:-1], unique_all[-1]


def plot_knee_diagnostics(
    clusterer: Any,
    filechecker: StartupFilecheck,
    output_dir: str,
    *,
    title_format: Optional[str] = None,
    write_normalized: bool = False,
    write_csv: bool = False,
) -> None:
    """Write Kneedle knee detection diagnostic plots and optional ``knee-statistics.csv``."""
    kneelocator = getattr(clusterer, "kneelocator", None)
    if kneelocator is None:
        return
    os.makedirs(output_dir, exist_ok=True)

    autoeps = max(kneelocator.all_knees) if getattr(kneelocator, "all_knees", None) else clusterer.eps
    adjeps = clusterer.eps

    kneelocator.plot_knee()
    if write_normalized:
        plt.text(
            0.5, 0.2,
            f"S = {clusterer.S:.1f}\nautoeps = {autoeps:.3f}\nadjeps = {adjeps:.3f}\nk = {clusterer.k:.0f}",
        )
        plt.axvline(adjeps, linestyle="dotted", color="blue", alpha=0.4)
    else:
        plt.text(
            0.5, 0.2,
            f"S = {clusterer.S:.1f}\neps = {adjeps:.3f}\nk = {clusterer.k:.0f}",
        )
    plt.savefig(
        join(output_dir, f"knee-{filechecker.pcapstrippedname}-S{clusterer.S:.1f}-eps{adjeps:.3f}.pdf")
    )
    plt.close()

    if write_normalized:
        kneelocator.plot_knee_normalized()
        max_ydiff = max(kneelocator.y_difference_maxima) if getattr(kneelocator, "y_difference_maxima", None) else 0.0
        knee_y = kneelocator.knee_y if kneelocator.knee_y is not None else 0.0
        plt.text(
            0.7, 0.5,
            f"S = {clusterer.S:.1f}\nautoeps = {autoeps:.3f}\nknee_y = {knee_y:.3f}\nnorm_dmax = {max_ydiff:.3f}",
        )
        plt.savefig(
            join(
                output_dir,
                f"knee_normalized-{filechecker.pcapstrippedname}-S{clusterer.S:.1f}-eps{adjeps:.3f}.pdf",
            )
        )
        plt.close()

    if write_csv:
        knee_path = join(output_dir, "knee-statistics.csv")
        write_header = not exists(knee_path)
        with open(knee_path, "a", newline="", encoding="utf-8") as knee_stats:
            kneecsv = csv.writer(knee_stats)
            if write_header:
                kneecsv.writerow(
                    ["run_title", "trace", "autoeps", "adjeps", "k", "polydeg", "knee_y", "y_dmax", "norm_knees"]
                )
            kneecsv.writerow([
                title_format or "",
                filechecker.pcapstrippedname,
                autoeps,
                adjeps,
                clusterer.k,
                kneelocator.polynomial_degree,
                ";".join(f"{v:.5f}" for v in kneelocator.all_knees_y),
                ";".join(f"{v:.5f}" for v in kneelocator.y_difference_maxima),
                ";".join(f"{v:.5f}" for v in kneelocator.all_norm_knees),
            ])


def plot_1nn_histogram(
    specimens: SpecimenLoader,
    dc: DistanceCalculator,
    clusterer: Any,
    title_format: str,
    filechecker: StartupFilecheck,
    output_dir: str,
    *,
    show_best_eps: bool = False,
) -> None:
    """Plot histogram of 1-nearest-neighbor distances with clusterer epsilon marker."""
    from nemere.visualization.singlePlotter import SingleMessagePlotter

    os.makedirs(output_dir, exist_ok=True)
    hstplt = SingleMessagePlotter(specimens, "histo-distance-1nn-" + title_format, False)
    knn = [dc.neighbors(seg)[0][1] for seg in dc.segments]
    hstplt.histogram(knn, bins=[x / 50 for x in range(50)])
    if show_best_eps and filechecker.pcapbasename in BEST_TRUEFIELD_EPS:
        best_val = BEST_TRUEFIELD_EPS[filechecker.pcapbasename]
        plt.axvline(best_val, label=best_val, color="orchid", linestyle="dotted")
    plt.axvline(clusterer.eps, label=f"{clusterer.eps:.3f}", color="darkmagenta")
    hstplt.write_or_show_figure(output_dir)
    plt.clf()
