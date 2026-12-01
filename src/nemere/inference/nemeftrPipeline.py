"""
Shared field-type recognition (NEMEFTR) pipeline orchestration, reporting,
and CLI helpers for production and evaluation entry points.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from dataclasses import dataclass
from os.path import exists, join
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy

from nemere.core.evaluationHelpers import CachedDistances, StartupFilecheck
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TOP_LAYER
from nemere.inference.pipeline import (
    REFINEMENT_METHODS,
    configure_refinement,
    resolve_sigma,
    resolve_tokenizer,
)
from nemere.inference.segmentHandler import is_extended_char_seq
from nemere.inference.segments import AbstractSegment, MessageSegment
from nemere.inference.templates import DistanceCalculator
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
    parser.add_argument("pcapfilename", help="Filename of the PCAP/PCAPNG trace to analyze.")
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help=interactive_help,
    )
    parser.add_argument(
        "-l", "--layer",
        type=int,
        default=TOP_LAYER,
        help="Protocol layer to extract (default: top layer -1).",
    )
    parser.add_argument(
        "--header-only",
        dest="header_only",
        action="store_true",
        help=(
            "Analyze and validate only the header of the selected L2-L4 layer "
            "(layers 1, 2, or 3), omitting all encapsulated payloads."
        ),
    )
    if include_tokenizer:
        parser.add_argument(
            "-e", "--littleendian",
            action="store_true",
            help="Toggle presumed endianness to little-endian.",
        )
        parser.add_argument(
            "-t", "--tokenizer",
            choices=tuple(tokenizers),
            default=default_tokenizer,
            help=f"Segmentation tokenizer to use (default: {default_tokenizer}).",
        )
        parser.add_argument(
            "-s", "--sigma",
            type=float,
            default=default_sigma,
            help=f"Sigma for Gaussian smoothing in NEMESYS segmentation (default: {default_sigma}).",
        )
        parser.add_argument(
            "-f", "--refinement",
            choices=REFINEMENT_METHODS,
            default=default_refinement,
            help=f"Segment refinement method (default: {default_refinement}).",
        )
    if include_sensitivity:
        parser.add_argument(
            "-S", "--sensitivity",
            type=float,
            default=DEFAULT_KNEEDLE_SENSITIVITY,
            help=f"Kneedle sensitivity S for DBSCAN epsilon autoconfiguration (default: {DEFAULT_KNEEDLE_SENSITIVITY}).",
        )
    if include_plots:
        parser.add_argument(
            "-p", "--with-plots",
            dest="with_plots",
            action="store_true",
            help=plots_help,
        )
    parser.add_argument(
        "--no-cache", "-c", "--disable-cache",
        dest="no_cache",
        action="store_true",
        help="Disable DistanceCalculator filesystem caching.",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Optional output directory for reports, CSVs, and plots (default: reports/<trace>).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug output.",
    )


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
        if resolved_tokenizer.startswith("nemesys") and sigma is not None:
            base = f"{resolved_tokenizer}-s{sigma:.1f}"
        else:
            base = resolved_tokenizer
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

    if header_only:
        from nemere.core.headerOnlyEvaluation import HeaderOnlyCachedDistances
        from_cache: CachedDistances = HeaderOnlyCachedDistances(pcap_filename, ANALYSIS_METHOD, layer)
    else:
        from_cache = CachedDistances(pcap_filename, ANALYSIS_METHOD, layer)
    from_cache.dissect_groundtruth = dissect_groundtruth
    from_cache.disable_cache = disable_cache
    from_cache.debug = debug
    from_cache.filter = filter_segments
    from_cache.configure_tokenizer(resolved_tok, resolved_sig)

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
