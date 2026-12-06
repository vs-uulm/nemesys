#!/usr/bin/env python3
"""
Production CLI for running NEMEFTR (NEtwork MEssage Field Type Recognition, DSN 2022)
on unknown protocols without ground truth.

Replaces the former ``scripts/nemeftr-prod_cluster-segments.py`` reference script.
Segments are created from messages by NEMESYS (or ``zeros`` / ``4bytesfixed``), refined,
and clustered with ``DBSCANadjepsClusterer`` to identify field data types without invoking
``tshark`` dissectors.

For ground-truth evaluation, epsilon sweeps, and field-type separation plots, see
``scripts/nemeftr_eval.py``.
"""
from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy

from nemere.core.evaluationHelpers import TitleBuilderSens
from nemere.core.reportWriter import SegmentClusterReport
from nemere.inference.nemeftrPipeline import (
    DEFAULT_NEMEFTR_REFINEMENT,
    NEMEFTR_TOKENIZERS,
    add_nemeftr_common_args,
    bootstrap_nemeftr_run,
    plot_knee_diagnostics,
    split_char_segments,
)
from nemere.inference.pipeline import print_cluster_autoconf_error
from nemere.inference.templates import (
    ClusterAutoconfException,
    DBSCANadjepsClusterer,
    FieldTypeTemplate,
)
from nemere.visualization.distancesPlotter import DistancesPlotter
from nemere.visualization.simplePrint import FieldClassesPrinter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cluster inferred message segments by similarity to recognize field types "
            "for an unknown protocol (NEMEFTR, without ground truth)."
        )
    )
    add_nemeftr_common_args(
        parser,
        include_tokenizer=True,
        tokenizers=NEMEFTR_TOKENIZERS,
        default_tokenizer="nemesys",
        default_refinement=DEFAULT_NEMEFTR_REFINEMENT,
        default_sigma=0.9,
        include_plots=True,
        plots_help="Generate knee detection and segment-dissimilarity topology plots.",
        include_sensitivity=True,
    )
    parser.add_argument(
        "--no-tikz",
        action="store_true",
        help="Skip writing TikZ visualization of field type classes.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    boot = bootstrap_nemeftr_run(
        args,
        "nemeftr",
        dissect_groundtruth=False,
        filter_segments=False,
    )
    if isinstance(boot, int):
        return boot
    filechecker, run_dir, seg_res = boot

    specimens = seg_res.specimens
    dc = seg_res.dc
    tokenizer = seg_res.resolved_tokenizer

    charSegments, nonCharSegs = split_char_segments(dc.segments)

    try:
        clusterer = DBSCANadjepsClusterer(dc, nonCharSegs, S=args.sensitivity)
        clusterer.prevent_large_cluster()
    except ClusterAutoconfException as exc:
        print_cluster_autoconf_error(exc)
        return 10

    if args.with_plots:
        plot_knee_diagnostics(clusterer, filechecker, run_dir)

    noise, *clusters = clusterer.cluster_similar_segments(False)
    inferenceParams = TitleBuilderSens(tokenizer, seg_res.refinement_label, seg_res.sigma, clusterer)
    print(f"{len(clusters)} clusters generated from {len(dc.segments)} distinct segments")

    if charSegments:
        clusters.append(charSegments)

    ftclusters = {f"tf{cLabel:02d}": segments for cLabel, segments in enumerate(clusters)}
    ftclusters["Noise"] = noise

    ftTemplates = []
    for cLabel, segments in ftclusters.items():
        ftype = FieldTypeTemplate(segments)
        ftype.fieldtype = cLabel
        ftTemplates.append(ftype)

    elementsReport = SegmentClusterReport(filechecker, run_dir)
    elementsReport.write(ftclusters)

    if args.with_plots:
        clusterCutoff = 20
        print("Plot distances...")
        clusterStatsLookup = {cLabel: len(segments) for cLabel, segments in ftclusters.items()}
        sortedClusters = sorted(
            [cLabel for cLabel in ftclusters.keys() if cLabel != "Noise"],
            key=lambda x: -clusterStatsLookup[x],
        )
        if clusterCutoff > 0:
            selectedClusters = sortedClusters[:clusterCutoff]
            inferenceParams.post_process = f"largest{clusterCutoff}clusters"
        else:
            selectedClusters = sortedClusters
        atitle = "segment-distances_" + inferenceParams.plot_title

        omittedClusters = [ftt for ftt in sortedClusters if ftt not in selectedClusters] + ["Noise"]
        clustermask = {
            segid: f"{ftt}: {clusterStatsLookup[ftt]} seg.s"
            for ftt in selectedClusters
            for segid in dc.segments_to_index(ftclusters[ftt])
        }
        clustermask.update({
            segid: "Noise"
            for segid in dc.segments_to_index([bs for ftt in omittedClusters for bs in ftclusters[ftt]])
        })
        labels = numpy.array([clustermask[segid] for segid in range(len(dc.segments))])

        sdp = DistancesPlotter(specimens, atitle, False)
        sdp.plot_manifold_distances(dc.segments, dc.distance_matrix, labels)
        sdp.write_or_show_figure(run_dir)
        del sdp

    if not args.no_tikz:
        cp = FieldClassesPrinter(ftTemplates)
        msgsupto400bytes = [msg for msg in specimens.message_pool.keys() if len(msg.data) <= 400]
        cp.to_tikz_file(msgsupto400bytes[:100], folder=run_dir)

    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        print("\nAccess inferred field types via variables: ftclusters, ftTemplates, clusterer, dc\n")
        IPython.embed()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
