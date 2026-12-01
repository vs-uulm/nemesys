#!/usr/bin/env python3
"""
Unified evaluation CLI for NEMETYL (NEtwork MEssage TYpe identification by aLignment, INFOCOM 2020).

Consolidates the former standalone NEMETYL evaluation and exploratory scripts in ``scripts/``:
  - ``research_nemetyl_align-segments.py``     -> subcommand ``full``
  - ``exploratory_nemetyl_cluster_merging.py`` -> subcommand ``meta-merge``

For clean production message-type inference on unknown protocols (without ground truth), see
``scripts/nemetyl.py``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import chain
import os
from os.path import isfile
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy
from tabulate import tabulate

from nemere.alignment.alignMessages import TypeIdentificationByAlignment
from nemere.alignment.clusterMerging import ClusterClusterer
from nemere.alignment.hirschbergAlignSegments import HirschbergOnSegmentSimilarity
from nemere.alignment.pipeline import (
    DEFAULT_NEMETYL_REFINEMENT,
    NEMETYL_EVAL_TOKENIZERS,
    add_nemetyl_common_args,
    build_nemetyl_run_title,
    extract_groundtruth,
    extract_merging_params,
    load_nemetyl_segments,
    plot_eps_autoconf_eval,
    plot_message_distances,
    write_alignments_csv,
    write_stage_cluster_reports,
)
from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    TitleBuilder,
    write_performance_statistics,
)
from nemere.core.message import RawMessage
from nemere.core.reportWriter import IndividualClusterReport
from nemere.inference.pipeline import resolve_sigma, resolve_tokenizer
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import ClusterAutoconfException, DistanceCalculator


# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # Interactive inspection helpers  # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #


def delign(segseqA):
    return [s for s in segseqA if s >= -1]


def relign(segseqA, segseqB, dc: DistanceCalculator):
    hirsch = HirschbergOnSegmentSimilarity(dc.similarity_matrix())
    return hirsch.align(
        dc.segments_to_index([s for s in segseqA if isinstance(s, MessageSegment)]),
        dc.segments_to_index([s for s in segseqB if isinstance(s, MessageSegment)]),
    )


def column_of_alignment(alignedSegments: List[List[MessageSegment]], colnum: int):
    return [msg[colnum] for msg in alignedSegments]


def column_to_first(dc: DistanceCalculator, alignedSegments: List[List[MessageSegment]], colnum: int):
    """Similarities of entries 1 to n of one column to its first (not None) entry."""
    column = [msg[colnum] for msg in alignedSegments]
    nonepos = [idx for idx, seg in enumerate(column) if seg is None]
    stripedcol = [seg for seg in column if seg is not None]
    disulist = list(dc.distances_subset(stripedcol[0:1], stripedcol[1:]).tolist())
    dists2first: List[Union[str, float, None]] = ["- (reference)"] + disulist[0]
    for idx in nonepos:
        dists2first.insert(idx, None)
    return list(map(list, zip(column, dists2first)))


def print_seg_dist(d2ft: List[Tuple[MessageSegment, float]]):
    print(
        tabulate(
            [(s.bytes.hex() if isinstance(s, MessageSegment) else "-", d) for s, d in d2ft],
            headers=["Seg (hex)", "Distance"],
            floatfmt=".4f",
        )
    )


def seg_to_seg(
    dc: DistanceCalculator,
    alignedSegments: List[List[MessageSegment]],
    coordA: Tuple[int, int],
    coordB: Tuple[int, int],
):
    """Distance between segments selected by coordinates in an alignment."""
    segA = alignedSegments[coordA[0]][coordA[1]]
    print(segA)
    segB = alignedSegments[coordB[0]][coordB[1]]
    print(segB)
    return dc.pair_distance(segA, segB)


def quick_segment_tuple(dc: DistanceCalculator, segment: MessageSegment):
    return dc.segments_to_index([segment])[0], segment.length, tuple(segment.values)


def print_messages_for_clusters(clusters, selected, printer):
    """Print messages for selected clusters."""
    for lab, msgs in clusters.items():
        if lab in selected:
            print("\n\nCluster", lab, "\n")
            for msg in msgs:
                printer(msg)


def select_field(comparator, specimens, field, clusters, selected):
    valCounter = {}
    for lab, msgs in clusters.items():
        if lab in selected:
            print("\n\nCluster", lab, "\n")
            valCounter[lab] = Counter(
                chain.from_iterable(
                    comparator.parsed_messages[specimens.message_pool[msg[0].message]].get_values_by_name(field)
                    for msg in msgs
                )
            )
            print(valCounter[lab])
    return valCounter


def singular_fields(clusters, cmp):
    fields = defaultdict(lambda: defaultdict(set))
    for lab, msgs in clusters.items():
        for msg in msgs:
            pm = cmp.parsed_messages[cmp.specimens.message_pool[msg[0].message]]
            for fn in pm.get_field_names():
                fields[lab][fn].update(pm.get_values_by_name(fn))
    single = {
        lab: {fn: next(iter(val)) for fn, val in fnval.items() if len(val) == 1}
        for lab, fnval in fields.items()
    }
    return fields, single


def discriminators(single, selectcount):
    elgnis = defaultdict(dict)
    for lab, fnval in single.items():
        for fn, val in fnval.items():
            elgnis[fn][lab] = val
    return elgnis, {
        fn: {lab: val for lab, val in labval.items()}
        for fn, labval in elgnis.items()
        if selectcount * 0.5 == len(set(labval.values()))
    }


def _run_full_eval(args: argparse.Namespace) -> int:
    """Execute the ``full`` subcommand (replaces research_nemetyl_align-segments.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.tokenizer == "tshark" and args.no_groundtruth:
        print("Error: --tokenizer tshark requires ground truth (cannot combine with --no-groundtruth).", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    resolved_tok = resolve_tokenizer(args.tokenizer, args.littleendian)
    resolved_sig = resolve_sigma(args.pcapfilename, args.sigma, default=0.9)
    effective_ref = args.refinement if args.tokenizer in ("nemesys", "zeros") else None
    run_dir = filechecker.report_with_timestamp(
        build_nemetyl_run_title(resolved_tok, resolved_sig, effective_ref, header_only=args.header_only)
    )

    try:
        seg_res = load_nemetyl_segments(
            args.pcapfilename,
            filechecker,
            tokenizer=args.tokenizer,
            sigma=args.sigma,
            layer=args.layer,
            refinement=args.refinement,
            little_endian=args.littleendian,
            dissect_groundtruth=not args.no_groundtruth,
            disable_cache=args.no_cache,
            debug=args.debug,
            report_folder=run_dir,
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

    specimens = seg_res.specimens
    comparator = seg_res.comparator
    dc = seg_res.dc
    segmentedMessages = seg_res.segmented_messages
    tokenizer = seg_res.resolved_tokenizer

    tyl = TypeIdentificationByAlignment(
        dc,
        segmentedMessages,
        tokenizer,
        specimens.message_pool,
        **extract_merging_params(args),
    )

    # 1. Calculate alignment scores and cluster messages
    tyl.cluster_messages()
    inferenceParams = TitleBuilder(tokenizer, seg_res.refinement, seg_res.sigma, tyl.clusterer)

    if args.with_plots:
        plot_message_distances(specimens, segmentedMessages, tyl, inferenceParams.plot_title, run_dir)
        eps_plot_title = tokenizer + (
            f"-s{seg_res.sigma}-{seg_res.refinement}" if tokenizer.startswith("nemesys") else ""
        )
        plot_eps_autoconf_eval(tyl.eps, eps_plot_title, tyl, specimens, run_dir)

    groundtruth = extract_groundtruth(comparator, enabled=not args.no_groundtruth)
    min_csize = float(numpy.log(len(segmentedMessages))) if segmentedMessages else 0.0

    fullClusterReport: Optional[IndividualClusterReport] = None
    if groundtruth is not None:
        fullClusterReport = write_stage_cluster_reports(
            groundtruth,
            filechecker,
            tyl.message_obj_clusters,
            inferenceParams,
            run_dir,
            min_csize=min_csize,
        )

    # 2. Align cluster members
    tyl.align_cluster_members()

    # 3. Split clusters based on fields without rare values
    if groundtruth is not None and fullClusterReport is not None:
        inferenceParams.post_process = tyl.split_clusters(
            runtitle=inferenceParams.dict,
            trace=filechecker.pcapstrippedname,
            clusterPrecisions={
                cs[0]: cs[2] for cs in fullClusterReport.precision_recall_list if cs is not None
            },
            output_dir=run_dir,
        )
    else:
        inferenceParams.post_process = tyl.split_clusters()

    if args.with_plots:
        plot_message_distances(specimens, segmentedMessages, tyl, inferenceParams.plot_title, run_dir)

    if groundtruth is not None:
        write_stage_cluster_reports(
            groundtruth,
            filechecker,
            tyl.message_obj_clusters,
            inferenceParams,
            run_dir,
            min_csize=min_csize,
        )

    # 4. Merge clusters based on alignment heuristics
    inferenceParams.post_process = tyl.merge_clusters()

    if args.with_plots:
        plot_message_distances(specimens, segmentedMessages, tyl, inferenceParams.plot_title, run_dir)

    if groundtruth is not None:
        write_stage_cluster_reports(
            groundtruth,
            filechecker,
            tyl.message_obj_clusters,
            inferenceParams,
            run_dir,
            min_csize=min_csize,
        )

    write_performance_statistics(
        specimens,
        tyl.clusterer,
        inferenceParams.plot_title,
        seg_res.segmentation_time,
        seg_res.dist_calc_segments_time,
        tyl.dist_calc_messages_time,
        tyl.cluster_params_autoconf_time,
        tyl.cluster_messages_time,
        tyl.align_messages_time,
        report_folder=run_dir,
        script_name="nemetyl_eval.py",
    )
    write_alignments_csv(
        tyl,
        run_dir,
        inferenceParams.plot_title,
        filechecker.pcapstrippedname,
        groundtruth=groundtruth,
        comparator=comparator,
        overwrite=True,
    )
    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        print("\nAvailable variables: tyl, dc, specimens, comparator, segmentedMessages, groundtruth, inferenceParams")
        IPython.embed()

    return 0


def _run_meta_merge_eval(args: argparse.Namespace) -> int:
    """
    Execute the ``meta-merge`` subcommand (replaces exploratory_nemetyl_cluster_merging.py).

    Evaluates alternative cluster-of-clusters secondary DBSCAN meta-merging via ``ClusterClusterer``.
    """
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.tokenizer == "tshark" and args.no_groundtruth:
        print("Error: --tokenizer tshark requires ground truth (cannot combine with --no-groundtruth).", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    resolved_tok = resolve_tokenizer(args.tokenizer, args.littleendian)
    resolved_sig = resolve_sigma(args.pcapfilename, args.sigma, default=0.9)
    effective_ref = args.refinement if args.tokenizer in ("nemesys", "zeros") else None
    run_dir = filechecker.report_with_timestamp(
        f"{build_nemetyl_run_title(resolved_tok, resolved_sig, effective_ref, header_only=args.header_only)}_meta-merge"
    )

    try:
        seg_res = load_nemetyl_segments(
            args.pcapfilename,
            filechecker,
            tokenizer=args.tokenizer,
            sigma=args.sigma,
            layer=args.layer,
            refinement=args.refinement,
            little_endian=args.littleendian,
            dissect_groundtruth=not args.no_groundtruth,
            disable_cache=args.no_cache,
            debug=args.debug,
            report_folder=run_dir,
            header_only=args.header_only,
        )
    except ClusterAutoconfException as exc:
        print("Clustering failed:", exc, file=sys.stderr)
        return 10

    specimens = seg_res.specimens
    comparator = seg_res.comparator
    dc = seg_res.dc
    segmentedMessages = seg_res.segmented_messages
    tokenizer = seg_res.resolved_tokenizer

    tyl = TypeIdentificationByAlignment(
        dc,
        segmentedMessages,
        tokenizer,
        specimens.message_pool,
        **extract_merging_params(args),
    )
    tyl.cluster_messages()
    inferenceParams = TitleBuilder(tokenizer, seg_res.refinement, seg_res.sigma, tyl.clusterer)
    tyl.align_cluster_members()

    groundtruth = extract_groundtruth(comparator, enabled=not args.no_groundtruth)
    splitClusterReport: Optional[IndividualClusterReport] = None
    if groundtruth is not None:
        fullClusterReport = IndividualClusterReport(groundtruth, filechecker, reportPath=run_dir)
        fullClusterReport.write(tyl.message_obj_clusters, inferenceParams.dict)
        inferenceParams.post_process = tyl.split_clusters(
            runtitle=inferenceParams.dict,
            trace=filechecker.pcapstrippedname,
            clusterPrecisions={
                cs[0]: cs[2] for cs in fullClusterReport.precision_recall_list if cs is not None
            },
            output_dir=run_dir,
        )
        splitClusterReport = IndividualClusterReport(groundtruth, filechecker, reportPath=run_dir)
        splitClusterReport.write(tyl.message_obj_clusters, inferenceParams.dict)
    else:
        inferenceParams.post_process = tyl.split_clusters()

    print("\n" + "=" * 80)
    print("EXPLORATORY STUDY: Cluster-of-Clusters Meta-Clustering via DBSCAN")
    print("=" * 80)

    clusterclusterer = ClusterClusterer(tyl.aligned_clusters, dc)
    mergeEps, mergeMpts = clusterclusterer.autoconfigure_dbscan()
    print(f"ClusterClusterer autoconfigured parameters: eps = {mergeEps:.3f}, min_samples = {mergeMpts}")

    cluclu, labels, mergeclusterer = clusterclusterer.cluster_message_types_dbscan(mergeEps, min_samples=2)
    clusterClustersNoiseless = {k: v for k, v in cluclu.items() if k > -1}
    mergedClusters = ClusterClusterer.merge_clustered_clusters(clusterClustersNoiseless, tyl.message_obj_clusters)

    if splitClusterReport is not None:
        ClusterClusterer.print_should_merge(
            list(clusterClustersNoiseless.values()), splitClusterReport.precision_recall_list
        )

    inferenceParams.post_process = (inferenceParams.post_process or "") + (
        f"-split+mergedAlt-{type(mergeclusterer).__name__}-eps={mergeclusterer.eps:.2f}"
        f"-min_samples={mergeclusterer.min_samples}"
    )

    clusteredClusterReport: Optional[IndividualClusterReport] = None
    if groundtruth is not None:
        clusteredClusterReport = IndividualClusterReport(groundtruth, filechecker, reportPath=run_dir)
        clusteredClusterReport.write(mergedClusters, inferenceParams.dict)
        print("Clustered cluster evaluation report written.")

    if args.with_plots:
        from nemere.visualization.distancesPlotter import DistancesPlotter

        typedClusterDummys = []
        for clun in clusterclusterer.cluster_order:
            clusta = None
            if clusteredClusterReport is not None:
                for stats in clusteredClusterReport.precision_recall_list:
                    if stats is not None and stats[0] == clun:
                        clusta = stats[1] if stats[2] == 1.0 else f"({stats[1]})"
                        break
            typedClusterDummys.append(RawMessage(messageType=clusta))

        dipl = DistancesPlotter(specimens, "cluster-clustering-" + inferenceParams.plot_title, False)
        dipl.plot_manifold_distances(typedClusterDummys, clusterclusterer.distances, labels)
        dipl.write_or_show_figure(run_dir)

    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        print("\nAvailable variables: tyl, clusterclusterer, mergedClusters, dc, specimens, comparator, groundtruth")
        IPython.embed()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluation and exploratory study CLI for NEMETYL (INFOCOM 2020). "
            "Use a subcommand (full, meta-merge) to run message-type clustering evaluations."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. full subcommand (research_nemetyl_align-segments.py)
    full_parser = subparsers.add_parser(
        "full",
        help="Run full NEMETYL evaluation (cluster, align, split, merge) against tshark ground truth.",
        description=(
            "Tokenize and align messages, cluster message types, evaluate cluster/split/merge stages "
            "against tshark dissectors (unless --no-groundtruth is set), and write per-run reports."
        ),
    )
    add_nemetyl_common_args(
        full_parser,
        tokenizers=NEMETYL_EVAL_TOKENIZERS,
        default_tokenizer="tshark",
        default_refinement=DEFAULT_NEMETYL_REFINEMENT,
        default_sigma=0.9,
    )
    full_parser.add_argument(
        "-r", "--no-groundtruth", "--no-ground-truth",
        dest="no_groundtruth",
        action="store_true",
        help="Do not load/parse ground-truth dissections via tshark (skip cluster quality CSVs).",
    )
    full_parser.set_defaults(func=_run_full_eval)

    # 2. meta-merge subcommand (exploratory_nemetyl_cluster_merging.py)
    meta_parser = subparsers.add_parser(
        "meta-merge",
        help="Run exploratory cluster-of-clusters DBSCAN meta-merging evaluation (ClusterClusterer).",
        description=(
            "Evaluate secondary DBSCAN clustering of aligned message clusters (ClusterClusterer) "
            "as an alternative to heuristic pairwise cluster merging."
        ),
    )
    add_nemetyl_common_args(
        meta_parser,
        tokenizers=NEMETYL_EVAL_TOKENIZERS,
        default_tokenizer="tshark",
        default_refinement=DEFAULT_NEMETYL_REFINEMENT,
        default_sigma=0.9,
    )
    meta_parser.add_argument(
        "-r", "--no-groundtruth", "--no-ground-truth",
        dest="no_groundtruth",
        action="store_true",
        help="Do not load/parse ground-truth dissections via tshark.",
    )
    meta_parser.set_defaults(func=_run_meta_merge_eval)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
