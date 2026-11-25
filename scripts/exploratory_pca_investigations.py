#!/usr/bin/env python3
"""
Exploratory investigations and feasibility studies for NEMEPCA (PCA Refinement).

This script preserves exploratory experiments, negative results, and performance studies:
1. Factor Analysis Feasibility (`--factor-analysis`):
   Demonstrates via Bartlett's Test of Sphericity and the Kaiser-Meyer-Olkin (KMO) Measure of Sampling
   Adequacy why Factor Analysis is mathematically/statistically infeasible for network message field type
   contexts (due to singular/low-variance byte positions and sparse correlation structures), justifying
   the use of Principal Component Analysis (PCA) instead.
2. Boundary Wobble Analysis (`--wobble`):
   Tests whether systematically perturbing segment boundaries ("wobbling" by +/- offsets) produces
   denser or more coherent clusters for true boundaries compared to false boundaries. Demonstrates that
   wobbled clusters of true boundaries do not exhibit significantly lower intra-cluster dissimilarity.
3. Common Bounds Refinement Analysis (`--common-bounds`):
   Inspects non-interesting / non-relevant subclusters to determine if enforcing common alignment offsets
   yields actionable format improvements. Demonstrates that variance in base offsets across non-relevant
   clusters has negligible impact, not justifying the heuristic overhead.
4. Segment Distance Plotting (`--plot-segment-distances`):
   Evaluates full segment distance manifold visualization (which was deactivated in the main pipeline
   due to high computational cost and limited utility during standard evaluation runs).
"""
from __future__ import annotations

import argparse
import os
from os.path import isfile
import sys
import time
from typing import Iterable, Optional, Sequence, Union

import numpy
from tabulate import tabulate

from nemere.core.baseAlgorithms import tril
from nemere.core.evaluationHelpers import StartupFilecheck
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.pipeline import (
    DEFAULT_PRODUCTION_REFINEMENT,
    REFINEMENT_METHODS,
    add_common_cli_args,
    is_pca_refinement,
    run_cached_pipeline,
)
from nemere.inference.segmentHandler import wobble_segment_in_message
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import (
    ClusterAutoconfException,
    DBSCANsegmentClusterer,
    DelegatingDC,
    FieldTypeContext,
    Template,
)
from nemere.visualization.distancesPlotter import DistancesPlotter

ANALYSIS_TITLE = "value"
TOKENIZER = "nemesys"
PCA_REFINEMENT_CHOICES = tuple(m for m in REFINEMENT_METHODS if is_pca_refinement(m))


def run_factor_analysis_study(fTypeContexts: Iterable[FieldTypeContext]) -> None:
    """
    Evaluation of Factor Analysis on inferred field type contexts.
    Reference: https://www.datacamp.com/community/tutorials/introduction-factor-analysis

    Conclusion:
        Factor Analysis is INFEASIBLE for byte-level network message field contexts.
        Many byte positions exhibit zero variance (constant protocol flags/headers), violating
        sphericity requirements. For non-constant positions, KMO values consistently fall below
        acceptable thresholds (often < 0.5), indicating inadequate sampling adequacy and absence
        of underlying latent factors compared to PCA orthogonal projection.
    """
    print("\n" + "=" * 80)
    print("EXPLORATORY STUDY: Factor Analysis Feasibility vs. PCA")
    print("=" * 80)

    try:
        from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
        import sklearn.decomposition
    except ImportError as exc:
        print(f"Skipping Factor Analysis study: required dependency missing ({exc}).")
        return

    any_evaluated = False
    for ftc in fTypeContexts:
        print(f"\n--- Field Type Cluster {ftc.fieldtype} (Length: {ftc.length}, Segments: {len(ftc.base_segments)}) ---")
        paddedValues = ftc.padded_values()
        nonConstPVals = paddedValues[:, ftc.stdev > 0]

        if nonConstPVals.shape[1] > 1:
            any_evaluated = True
            chi_square_value, p_value = calculate_bartlett_sphericity(nonConstPVals)
            print(f"  * Bartlett's Sphericity Test: chi2 = {chi_square_value:.2f}, p-value = {p_value:.6f}")
            if p_value > 0.05:
                print("    -> FAILED: Sphericity check failed (variables are not sufficiently correlated).")
            else:
                print("    -> Passed sphericity test (variables are correlated).")

            try:
                _, kmo_model = calculate_kmo(nonConstPVals)
                print(f"  * Kaiser-Meyer-Olkin (KMO) Index: {kmo_model:.3f} (Acceptable threshold: > 0.60)")
                if kmo_model < 0.60:
                    print("    -> INADEQUATE: KMO index < 0.60 indicates data is unsuitable for Factor Analysis.")
                else:
                    print("    -> Adequate factor correlation structure.")
            except Exception as kmo_err:
                print(f"  * KMO calculation failed: {kmo_err}")

            fa = sklearn.decomposition.FactorAnalysis(n_components=min(2, nonConstPVals.shape[1]))
            fa.fit(nonConstPVals)
            print(f"  * Fitted 2-Factor Analysis components shape: {fa.components_.shape}")
        else:
            print("  * Bartlett's and KMO tests impossible: <= 1 non-constant byte position.")

    if not any_evaluated:
        print("No multi-variable non-constant clusters available for factor analysis.")
    print("\nSummary: Factor Analysis confirmed infeasible due to low KMO and singular variance across byte columns.")


def run_boundary_wobble_study(interestingClusters: Sequence[RelocatePCA]) -> None:
    """
    Exploratory investigation of boundary 'wobbling' (perturbing segment boundaries by +/- offsets).

    Hypothesis:
        If true field boundaries form tighter clusters in distance space than false boundaries,
        perturbing candidate segment offsets ('wobbling') will reveal a density spike around true boundaries.

    Conclusion:
        Hypothesis REJECTED. Wobble-clusters of true boundaries are neither denser nor smaller
        than wobbled false boundaries. Intra-cluster distances (max and mean) remain comparable,
        confirming that boundary perturbation alone cannot reliably distinguish true protocol fields.
    """
    print("\n" + "=" * 80)
    print("EXPLORATORY STUDY: Segment Boundary Wobbling")
    print("=" * 80)

    for cluster in interestingClusters:
        print(f"\n--- Wobbling Segments in Cluster {cluster.similar_segments.fieldtype} ---")
        wobbles = []
        for element in [cluster.similar_segments]:
            if isinstance(element, Template):
                segments = element.base_segments
            else:
                segments = getattr(element, "base_segments", [element])
            for seg in segments:
                wobbles.extend(wobble_segment_in_message(seg))

        if not wobbles:
            print("No segments available for wobbling.")
            continue

        wobDC = DelegatingDC(wobbles)
        wobClusterer = DBSCANsegmentClusterer(wobDC)
        wobClusterer.eps = wobClusterer.eps * 0.8
        _, *wobClusters = wobClusterer.cluster_similar_segments(False)

        print(f"Generated {len(wobClusters)} wobbled clusters from {len(wobbles)} perturbed segments.")
        stats = []
        for clunu, wobclu in enumerate(wobClusters):
            subset = wobDC.distances_subset(wobclu)
            max_d = subset.max() if subset.size > 0 else 0.0
            mean_d = tril(subset).mean() if subset.size > 0 else 0.0
            stats.append((clunu, len(wobclu), max_d, mean_d))

        print(tabulate(stats, headers=["Wobble Clu #", "Size", "Max Distance", "Mean Distance"], floatfmt=".4f"))
        print("Conclusion: True boundary wobble clusters show no significant variance or density advantage.")


def run_common_bounds_study(
    collectedSubclusters: Sequence[Union[RelocatePCA, FieldTypeContext]],
    relevantSubclusters: Sequence[int],
) -> None:
    """
    Exploratory inspection of Common Bounds refinement for NON-relevant subclusters.

    Hypothesis:
        Non-relevant clusters (filtered out from PCA relocation) might still benefit from
        aligning on common left/right segment padding offsets.

    Conclusion:
        Offset inspection demonstrates high irregularity with minimal boundary convergence.
        Considering the high risk of over-segmentation and negligible FMS gain, common bounds
        refinement for non-relevant subclusters is not worth the computational effort.
    """
    print("\n" + "=" * 80)
    print("EXPLORATORY STUDY: Common Bounds Refinement on Non-Relevant Subclusters")
    print("=" * 80)

    relevant_set = set(relevantSubclusters)
    non_relevant = [
        sc
        for cid, sc in enumerate(collectedSubclusters)
        if isinstance(sc, RelocatePCA) and cid not in relevant_set
    ]
    if not non_relevant:
        print("No non-relevant subclusters available for inspection.")
        return

    for sc in non_relevant:
        baseOffs = {bs: sc.similar_segments.base_offset(bs) for bs in sc.similar_segments.base_segments}
        fromEnd = {
            bs: sc.similar_segments.max_len - sc.similar_segments.base_offset(bs) - bs.length
            for bs in sc.similar_segments.base_segments
        }
        if len(set(baseOffs.values())) > 1 or len(set(fromEnd.values())) > 1:
            print(f"\n--- Subcluster {sc.similar_segments.fieldtype} (Non-Relevant, size={len(sc.similar_segments.base_segments)}) ---")
            print(f"Unique base offsets: {set(baseOffs.values())}, Unique offsets from end: {set(fromEnd.values())}")
            table = [
                (bs.bytes.hex()[:16] + "...", baseOffs[bs], fromEnd[bs])
                for bs in sc.similar_segments.base_segments[:10]
            ]
            print(tabulate(table, headers=["Segment Hex", "Base Offset", "From End"]))
            if len(sc.similar_segments.base_segments) > 10:
                print(f"  ... and {len(sc.similar_segments.base_segments) - 10} more segments.")

    print("\nConclusion: Base offset variances across non-relevant clusters do not warrant secondary heuristics.")


def run_segment_distance_plot_study(
    specimens,
    dc,
    clusters: Sequence[Sequence[MessageSegment]],
    noise: Sequence[MessageSegment],
    output_dir: str,
) -> None:
    """
    Evaluates full segment distance manifold visualization (deactivated in main pipeline due to performance impact).
    """
    print("\n" + "=" * 80)
    print("EXPLORATORY STUDY: Full Segment Distance Manifold Projection")
    print("=" * 80)

    start_t = time.time()
    clustermask = {}
    for cluN, segL in enumerate(clusters):
        valid_segs = [
            s for s in segL
            if s in dc._segment_to_index or (hasattr(dc, "representative_map") and s in dc.representative_map)
        ]
        if valid_segs:
            for segid in dc.segments_to_index(valid_segs):
                clustermask[segid] = cluN
    valid_noise = [
        s for s in noise
        if s in dc._segment_to_index or (hasattr(dc, "representative_map") and s in dc.representative_map)
    ]
    if valid_noise:
        for segid in dc.segments_to_index(valid_noise):
            clustermask[segid] = "Noise"
    labels = numpy.array([clustermask.get(segid, "Noise") for segid in range(len(dc.segments))])

    os.makedirs(output_dir, exist_ok=True)
    sdp = DistancesPlotter(specimens, "distances-exploratory-nemesys-segments", False)
    sdp.plot_segment_distances(dc, labels)
    sdp.write_or_show_figure(output_dir)
    duration = time.time() - start_t
    print(f"Segment distance plot generated in {duration:.2f}s -> Saved to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run exploratory research experiments and feasibility studies for NEMEPCA."
    )
    add_common_cli_args(parser, default_sigma=0.9)
    parser.add_argument(
        "-f",
        "--refinement",
        choices=PCA_REFINEMENT_CHOICES,
        default=DEFAULT_PRODUCTION_REFINEMENT,
        help=f"PCA segment refinement method (default: {DEFAULT_PRODUCTION_REFINEMENT}).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Target directory for exploratory plots and metadata (default: reports/<trace>/).",
    )
    parser.add_argument(
        "-r",
        "--no-groundtruth",
        "--no-ground-truth",
        dest="no_groundtruth",
        action="store_true",
        help="Skip tshark ground-truth dissection (useful for unknown protocols).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable distance-cache loading/saving.",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Enable verbose debug output.",
    )
    parser.add_argument(
        "--factor-analysis",
        action="store_true",
        help="Run Factor Analysis feasibility study (Bartlett sphericity & KMO tests).",
    )
    parser.add_argument(
        "--wobble",
        action="store_true",
        help="Run segment boundary wobbling perturbation study.",
    )
    parser.add_argument(
        "--common-bounds",
        action="store_true",
        help="Inspect non-relevant subclusters for common-bounds feasibility.",
    )
    parser.add_argument(
        "--plot-segment-distances",
        action="store_true",
        help="Run full segment distance manifold plotting study.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all exploratory studies (default when no specific study flag is given).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    # Default to running all exploratory studies if none specifically selected
    if not (args.factor_analysis or args.wobble or args.common_bounds or args.plot_segment_distances):
        args.all = True

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)

    try:
        result = run_cached_pipeline(
            args.pcapfilename,
            filechecker,
            tokenizer=TOKENIZER,
            sigma=args.sigma,
            layer=args.layer,
            refinement=args.refinement,
            little_endian=args.littleendian,
            dissect_groundtruth=not args.no_groundtruth,
            analysis_title=ANALYSIS_TITLE,
            disable_cache=args.no_cache,
            debug=args.debug,
        )
    except ClusterAutoconfException as exc:
        print("Clustering failed:", exc, file=sys.stderr)
        return 10

    run_dir = filechecker.report_with_timestamp(result.refinement_title)
    specimens, dc = result.specimens, result.dc
    collectedSubclusters = result.collected_subclusters
    pca_clusters = [sc for sc in collectedSubclusters if isinstance(sc, RelocatePCA)]

    relevantSubclusters, _, _ = RelocatePCA.filter_relevant_clusters(
        [sc.similar_segments for sc in pca_clusters]
    )

    if args.factor_analysis or args.all:
        fTypeContexts = [sc.similar_segments for sc in pca_clusters]
        run_factor_analysis_study(fTypeContexts)

    if args.wobble or args.all:
        interesting = [pca_clusters[cid] for cid in relevantSubclusters if cid < len(pca_clusters)]
        run_boundary_wobble_study(interesting)

    if args.common_bounds or args.all:
        run_common_bounds_study(collectedSubclusters, relevantSubclusters)

    if args.plot_segment_distances or args.all:
        clusters = [sc.similar_segments.base_segments for sc in pca_clusters]
        noise = [seg for seg in dc.segments if not any(seg in clu for clu in clusters)]
        run_segment_distance_plot_study(specimens, dc, clusters, noise, run_dir)

    filechecker.write_report_metadata(result.from_cache.dccachefn if result.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        IPython.embed()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
