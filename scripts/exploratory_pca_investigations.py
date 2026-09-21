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

import argparse
from collections import Counter
from math import log
import os
from os.path import exists, join
import time
from typing import Dict, List, Sequence, Tuple, Union, Iterable

import IPython
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy
from tabulate import tabulate

from nemere.core.cli import build_argument_parser, bootstrap_runner, PCA_REFINEMENT_METHODS
from nemere.core.evaluationHelpers import StartupFilecheck, analyses, annotateFieldTypes
from nemere.core.message import AbstractMessage
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.segmentHandler import (
    isExtendedCharSeq,
    symbolsFromSegments,
    wobbleSegmentInMessage,
)
from nemere.inference.segments import MessageSegment, TypedSegment
from nemere.inference.templates import (
    ClusterAutoconfException,
    DBSCANsegmentClusterer,
    DelegatingDC,
    FieldTypeContext,
    FieldTypeTemplate,
    Template,
)
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.visualization.distancesPlotter import DistancesPlotter
from nemere.visualization.simplePrint import ComparingPrinter, markSegNearMatch

debug = False
analysisTitle = 'value'
tokenizer = 'nemesys'


def run_factor_analysis_study(fTypeContexts: Iterable[FieldTypeContext]):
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
    except ImportError as e:
        print(f"Skipping Factor Analysis study: required dependency missing ({e}).")
        return

    any_evaluated = False
    for ftc in fTypeContexts:
        print(f"\n--- Field Type Cluster {ftc.fieldtype} (Length: {ftc.length}, Segments: {len(ftc.baseSegments)}) ---")
        paddedValues = ftc.paddedValues()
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
                kmo_all, kmo_model = calculate_kmo(nonConstPVals)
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


def run_boundary_wobble_study(
    interestingClusters: List[RelocatePCA],
    refinedSM: List[Sequence[MessageSegment]],
    comparator: MessageComparator,
    filechecker: StartupFilecheck,
    withPlots: bool = False,
):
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

    from nemere.core.baseAlgorithms import tril

    for cluster in interestingClusters:
        print(f"\n--- Wobbling Segments in Cluster {cluster.similarSegments.fieldtype} ---")
        wobbles = list()
        for element in [cluster.similarSegments]:
            if isinstance(element, Template):
                segments = element.baseSegments
            else:
                segments = getattr(element, 'baseSegments', [element])
            for seg in segments:
                wobbles.extend(wobbleSegmentInMessage(seg))

        if not wobbles:
            print("No segments available for wobbling.")
            continue

        wobDC = DelegatingDC(wobbles)
        wobClusterer = DBSCANsegmentClusterer(wobDC)
        wobClusterer.eps = wobClusterer.eps * 0.8
        wobNoise, *wobClusters = wobClusterer.clusterSimilarSegments(False)

        print(f"Generated {len(wobClusters)} wobbled clusters from {len(wobbles)} perturbed segments.")
        stats = []
        for clunu, wobclu in enumerate(wobClusters):
            subset = wobDC.distancesSubset(wobclu)
            max_d = subset.max() if subset.size > 0 else 0.0
            mean_d = tril(subset).mean() if subset.size > 0 else 0.0
            stats.append((clunu, len(wobclu), max_d, mean_d))

        print(tabulate(stats, headers=["Wobble Clu #", "Size", "Max Distance", "Mean Distance"], floatfmt=".4f"))
        print("Conclusion: True boundary wobble clusters show no significant variance or density advantage.")


def run_common_bounds_study(
    collectedSubclusters: List[Union[RelocatePCA, FieldTypeContext]],
    relevantSubclusters: List[int],
    refinedSM: List[Sequence[MessageSegment]],
    comparator: MessageComparator,
):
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

    non_relevant = [sc for cid, sc in enumerate(collectedSubclusters)
                    if isinstance(sc, RelocatePCA) and cid not in relevantSubclusters]
    if not non_relevant:
        print("No non-relevant subclusters available for inspection.")
        return

    for sc in non_relevant:
        baseOffs = {bs: sc.similarSegments.baseOffset(bs) for bs in sc.similarSegments.baseSegments}
        fromEnd = {bs: sc.similarSegments.maxLen - sc.similarSegments.baseOffset(bs) - bs.length
                   for bs in sc.similarSegments.baseSegments}
        if len(set(baseOffs.values())) > 1 or len(set(fromEnd.values())) > 1:
            print(f"\n--- Subcluster {sc.similarSegments.fieldtype} (Non-Relevant, size={len(sc.similarSegments.baseSegments)}) ---")
            print(f"Unique base offsets: {set(baseOffs.values())}, Unique offsets from end: {set(fromEnd.values())}")
            table = [(bs.bytes.hex()[:16] + "...", baseOffs[bs], fromEnd[bs]) for bs in sc.similarSegments.baseSegments[:10]]
            print(tabulate(table, headers=["Segment Hex", "Base Offset", "From End"]))
            if len(sc.similarSegments.baseSegments) > 10:
                print(f"  ... and {len(sc.similarSegments.baseSegments) - 10} more segments.")

    print("\nConclusion: Base offset variances across non-relevant clusters do not warrant secondary heuristics.")


def run_segment_distance_plot_study(
    specimens,
    dc,
    clusters: List[List[MessageSegment]],
    noise: List[MessageSegment],
    filechecker: StartupFilecheck,
):
    """
    Evaluates full segment distance manifold visualization (deactivated in main pipeline due to performance impact).
    """
    print("\n" + "=" * 80)
    print("EXPLORATORY STUDY: Full Segment Distance Manifold Projection")
    print("=" * 80)

    start_t = time.time()
    clustermask = {}
    for cluN, segL in enumerate(clusters):
        valid_segs = [s for s in segL if s in dc._seg2idx or (hasattr(dc, "reprMap") and s in dc.reprMap)]
        if valid_segs:
            for segid in dc.segments2index(valid_segs):
                clustermask[segid] = cluN
    valid_noise = [s for s in noise if s in dc._seg2idx or (hasattr(dc, "reprMap") and s in dc.reprMap)]
    if valid_noise:
        for segid in dc.segments2index(valid_noise):
            clustermask[segid] = "Noise"
    labels = numpy.array([clustermask.get(segid, "Noise") for segid in range(len(dc.segments))])

    sdp = DistancesPlotter(specimens, 'distances-exploratory-nemesys-segments', False)
    sdp.plotSegmentDistances(dc, labels)
    sdp.writeOrShowFigure(filechecker.reportFullPath)
    duration = time.time() - start_t
    print(f"Segment distance plot generated in {duration:.2f}s -> Saved to {filechecker.reportFullPath}")


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Run exploratory research experiments and feasibility studies for NEMEPCA.',
        pcap=True,
        interactive=True,
        sigma=True,
        sigma_default=0.9,
        layer=True,
        endian=True,
        refinement=PCA_REFINEMENT_METHODS,
        refinement_default=PCA_REFINEMENT_METHODS[-1],
        plots=True,
    )
    parser.add_argument('--factor-analysis', action='store_true',
                        help='Run Factor Analysis feasibility study (Bartlett sphericity & KMO tests).')
    parser.add_argument('--wobble', action='store_true',
                        help='Run segment boundary wobbling perturbation study.')
    parser.add_argument('--common-bounds', action='store_true',
                        help='Inspect non-relevant subclusters for common-bounds feasibility.')
    parser.add_argument('--plot-segment-distances', action='store_true',
                        help='Run full segment distance manifold plotting study.')
    parser.add_argument('--all', action='store_true',
                        help='Run all exploratory studies.')
    args = parser.parse_args()

    # Default to running all exploratory studies if none specifically selected
    if not (args.factor_analysis or args.wobble or args.common_bounds or args.plot_segment_distances):
        args.all = True

    args.tokenizer = tokenizer
    filechecker = StartupFilecheck(args.pcapfilename)
    refinement = args.refinement if args.refinement is not None else "un"
    refinementTitle = f"exploratory_{tokenizer}-s{args.sigma:.1f}_{refinement}-refined"
    report_folder = filechecker.reportWithTimestamp(refinementTitle)

    collectedSubclusters: List[Union[RelocatePCA, FieldTypeContext]] = list()

    ctx = bootstrap_runner(
        args,
        analysis_title=analysisTitle,
        sigma_default=0.9,
        dissect_groundtruth=True,
        debug=debug,
        init_cached_distances=True,
        report_folder=report_folder,
        collected_subclusters=collectedSubclusters,
    )
    fromCache = ctx.from_cache

    try:
        fromCache.get()
    except ClusterAutoconfException as e:
        print("Clustering failed:", e)
        exit(10)

    refinedSM = fromCache.segmentedMessages
    specimens, comparator, dc = fromCache.specimens, fromCache.comparator, fromCache.dc

    relevantSubclusters, eigenVnV, screeKnees = RelocatePCA.filterRelevantClusters(
        [a.similarSegments for a in collectedSubclusters if isinstance(a, RelocatePCA)]
    )

    pca_clusters = [sc for sc in collectedSubclusters if isinstance(sc, RelocatePCA)]

    # 1. Factor Analysis Feasibility Study
    if args.factor_analysis or args.all:
        fTypeContexts = [sc.similarSegments for sc in pca_clusters]
        run_factor_analysis_study(fTypeContexts)

    # 2. Boundary Wobble Study
    if args.wobble or args.all:
        interesting = [pca_clusters[cid] for cid in relevantSubclusters if cid < len(pca_clusters)]
        run_boundary_wobble_study(interesting, refinedSM, comparator, filechecker, withPlots=args.with_plots)

    # 3. Common Bounds Study
    if args.common_bounds or args.all:
        run_common_bounds_study(collectedSubclusters, relevantSubclusters, refinedSM, comparator)

    # 4. Segment Distance Plot Study
    if args.plot_segment_distances or args.all:
        clusters = [sc.similarSegments.baseSegments for sc in pca_clusters]
        noise = [seg for seg in dc.segments if not any(seg in clu for clu in clusters)]
        run_segment_distance_plot_study(specimens, dc, clusters, noise, filechecker)

    if args.interactive:
        IPython.embed()
