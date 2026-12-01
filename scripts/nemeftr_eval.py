#!/usr/bin/env python3
"""
Unified evaluation CLI for NEMEFTR (NEtwork MEssage Field Type Recognition, DSN 2022).

Consolidates the former standalone NEMEFTR research scripts in ``scripts/``:
  - ``research_nemeftr_cluster-segments.py``             -> subcommand ``cluster``
  - ``research_nemeftr_cluster-segments_iterate-eps.py`` -> subcommand ``cluster-eps``
  - ``research_nemeftr_cluster-true-fields.py``          -> subcommand ``true-fields``
  - ``research_nemeftr_cluster-true-fields_iterate-eps.py`` -> subcommand ``true-fields-eps``
  - ``research_visualize_fieldtype_separation.py``       -> subcommand ``visualize``

For clean production field-type recognition on unknown protocols (without ground truth), see
``scripts/nemeftr.py``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import chain
import math
import os
from os.path import isfile
import sys
from typing import List, Optional, Sequence

import numpy

from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    TitleBuilder,
    TitleBuilderSens,
    annotate_field_types,
    consolidate_labels,
    label_for_segment,
)
from nemere.core.loader import SpecimenLoader
from nemere.core.reportWriter import (
    CombinatorialClustersReport,
    IndividualClusterReport,
    SegmentClusterGroundtruthReport,
    SegmentClusterReport,
    plot_multi_segment_lines,
    write_field_types_tikz,
    write_semantic_type_hypotheses,
)
from nemere.inference.analyzers import Value
from nemere.inference.nemeftrPipeline import (
    ANALYSIS_METHOD,
    DEFAULT_NEMEFTR_REFINEMENT,
    DISTANCE_METHOD,
    NEMEFTR_TOKENIZERS,
    add_eps_range_args,
    add_nemeftr_common_args,
    build_nemeftr_run_title,
    deduplicate_clusters,
    format_refinement_label,
    generate_eps_grid,
    load_nemeftr_segments,
    plot_1nn_histogram,
    plot_knee_diagnostics,
    split_char_segments,
)
from nemere.inference.pipeline import resolve_sigma, resolve_tokenizer
from nemere.inference.segmentHandler import segments_to_types
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import (
    ClusterAutoconfException,
    DBSCANadjepsClusterer,
    DBSCANsegmentClusterer,
    FieldTypeTemplate,
    MemmapDC,
    OPTICSsegmentClusterer,
    Template,
    TemplateGenerator,
)
from nemere.validation.clusterInspector import SegmentClusterCauldron, TypedSegmentClusterCauldron
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.visualization.distancesPlotter import DistancesPlotter, SegmentTopology
from nemere.visualization.multiPlotter import MultiMessagePlotter


def inferred_for_segment(
    segment: MessageSegment,
    segmentedMessages: Sequence[Sequence[MessageSegment]],
) -> Sequence[MessageSegment]:
    """Return all inferred segments for the message containing ``segment``."""
    return next(msegs for msegs in segmentedMessages if msegs[0].message == segment.message)


def inferred_fes_for_segment(
    segment: MessageSegment,
    segmentedMessages: Sequence[Sequence[MessageSegment]],
) -> List[int]:
    """Return inferred field end offsets for the message containing ``segment``."""
    return [infs.next_offset for infs in inferred_for_segment(segment, segmentedMessages)]


def _run_cluster(args: argparse.Namespace) -> int:
    """Execute the ``cluster`` subcommand (replaces research_nemeftr_cluster-segments.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    resolved_tok = resolve_tokenizer(args.tokenizer, args.littleendian)
    resolved_sig = resolve_sigma(args.pcapfilename, args.sigma, default=0.9) if args.tokenizer == "nemesys" else None
    effective_ref = args.refinement if args.tokenizer in ("nemesys", "zeros") else None
    ref_label = format_refinement_label(effective_ref, args.littleendian)
    run_dir = filechecker.report_with_timestamp(
        build_nemeftr_run_title("cluster", resolved_tok, resolved_sig, ref_label, header_only=args.header_only)
    )

    try:
        seg_res = load_nemeftr_segments(
            args.pcapfilename,
            filechecker,
            tokenizer=args.tokenizer,
            sigma=args.sigma,
            layer=args.layer,
            refinement=args.refinement,
            little_endian=args.littleendian,
            dissect_groundtruth=not args.no_groundtruth,
            filter_segments=True,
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

    separateChars = True
    segments2cluster = dc.raw_segments
    charSegments, nonCharSegs = split_char_segments(segments2cluster)

    try:
        if tokenizer[:7] == "nemesys":
            clusterer = DBSCANadjepsClusterer(dc, nonCharSegs, S=args.sensitivity)
            if args.refinement in ("emzcPCAmocoSF", "zerocharPCAmocoSF"):
                clusterer.eps *= 1.3
        else:
            clusterer = DBSCANsegmentClusterer(dc, nonCharSegs, S=args.sensitivity)
        if isinstance(clusterer, DBSCANsegmentClusterer):
            clusterer.prevent_large_cluster()
    except ClusterAutoconfException as exc:
        print(
            "Initial clustering of the segments in the trace failed using DBSCAN."
            " The original exception message was:\n ",
            exc,
            "\nFalling back to OPTICS clusterer.",
        )
        ms = max(2, round(math.sqrt(len(nonCharSegs))))
        clusterer = OPTICSsegmentClusterer(dc, nonCharSegs, min_samples=ms)

    inferenceParams = TitleBuilderSens(tokenizer, seg_res.refinement_label, seg_res.sigma, clusterer)

    cauldron = SegmentClusterCauldron(clusterer, ANALYSIS_METHOD)
    if separateChars:
        cauldron.append_char_segments(charSegments)
    cauldron.clusters_of_unique_segments()

    fTypeTemplates = cauldron.export_as_templates()
    ftclusters = {ftc.fieldtype: ftc.base_segments for ftc in fTypeTemplates}
    ftclusters["Noise"] = cauldron.noise

    has_gt = isinstance(comparator, MessageComparator) and not args.no_groundtruth
    if has_gt:
        elementsReport = SegmentClusterGroundtruthReport(comparator, dc.segments, filechecker, reportPath=run_dir)
        elementsReport.write(ftclusters)

        combin_report = CombinatorialClustersReport(elementsReport.groundtruth, filechecker, reportPath=run_dir)
        combin_report.write(ftclusters, inferenceParams.dict)

        indiv_report = IndividualClusterReport(elementsReport.groundtruth, filechecker, reportPath=run_dir)
        cluDists = {lab: clusterer.distance_calculator.distances_subset(clu) for lab, clu in ftclusters.items()}
        cluDistsMax = {lab: clu.max() if clu.size > 0 else 0.0 for lab, clu in cluDists.items()}
        indiv_report.add_column(cluDistsMax, "$d_max$")
        indiv_report.write(ftclusters, inferenceParams.dict)
        clusterStats = indiv_report.precision_recall_list

        if args.with_plots:
            topoplot = SegmentTopology(clusterStats, fTypeTemplates, cauldron.noise, dc)
            topoplot.write_figure(specimens, inferenceParams, elementsReport, filechecker, output_dir=run_dir)

        write_field_types_tikz(comparator, segmentedMessages, fTypeTemplates, filechecker, output_dir=run_dir)
    else:
        elementsReport = SegmentClusterReport(filechecker, run_dir)
        elementsReport.write(ftclusters)

    write_semantic_type_hypotheses(cauldron, filechecker, output_dir=run_dir)
    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        IPython.embed()

    return 0


def _run_cluster_eps(args: argparse.Namespace) -> int:
    """Execute the ``cluster-eps`` subcommand (replaces research_nemeftr_cluster-segments_iterate-eps.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    eps_grid = generate_eps_grid(args.eps_min, args.eps_max, args.eps_step)
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    resolved_tok = resolve_tokenizer(args.tokenizer, args.littleendian)
    resolved_sig = resolve_sigma(args.pcapfilename, args.sigma, default=0.9) if args.tokenizer == "nemesys" else None
    effective_ref = args.refinement if args.tokenizer in ("nemesys", "zeros") else None
    ref_label = format_refinement_label(effective_ref, args.littleendian)
    run_dir = filechecker.report_with_timestamp(
        build_nemeftr_run_title("cluster-eps", resolved_tok, resolved_sig, ref_label, header_only=args.header_only)
    )

    try:
        seg_res = load_nemeftr_segments(
            args.pcapfilename,
            filechecker,
            tokenizer=args.tokenizer,
            sigma=args.sigma,
            layer=args.layer,
            refinement=args.refinement,
            little_endian=args.littleendian,
            dissect_groundtruth=not args.no_groundtruth,
            filter_segments=False,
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
    tokenizer = seg_res.resolved_tokenizer

    charSegments, nonCharSegs = split_char_segments(dc.raw_segments)
    has_gt = isinstance(comparator, MessageComparator) and not args.no_groundtruth

    for eps in eps_grid:
        print(f"Clustering eps={eps:.2f}...")
        try:
            min_samples = max(2, round(math.log(max(len(nonCharSegs), 2))))
            clusterer = DBSCANsegmentClusterer(dc, nonCharSegs, min_samples=min_samples, eps=eps)
        except ClusterAutoconfException as exc:
            print(f"Clustering with eps={eps:.2f} failed. Original exception:\n", exc)
            continue

        inferenceParams = TitleBuilderSens(tokenizer, seg_res.refinement_label, seg_res.sigma, clusterer)
        noise, *clusters = clusterer.cluster_similar_segments(False)
        print(f"{len(clusters)} clusters generated from {len(dc.segments)} distinct segments")

        if charSegments:
            clusters.append(charSegments)

        uniqueClusters, uniqueNoise = deduplicate_clusters(dc, clusters, noise)
        fTypeTemplates = []
        for cLabel, segments in enumerate(uniqueClusters):
            ftype = FieldTypeTemplate(segments)
            ftype.fieldtype = f"tf{cLabel:02d}"
            fTypeTemplates.append(ftype)

        ftclusters = {ftc.fieldtype: ftc.base_segments for ftc in fTypeTemplates}
        ftclusters["Noise"] = uniqueNoise

        if has_gt:
            elementsReport = SegmentClusterGroundtruthReport(comparator, dc.segments, filechecker, reportPath=run_dir)
            elementsReport.write(ftclusters)

            combin_report = CombinatorialClustersReport(elementsReport.groundtruth, filechecker, reportPath=run_dir)
            combin_report.write(ftclusters, inferenceParams.dict)

            indiv_report = IndividualClusterReport(elementsReport.groundtruth, filechecker, reportPath=run_dir)
            cluDists = {lab: clusterer.distance_calculator.distances_subset(clu) for lab, clu in ftclusters.items()}
            cluDistsMax = {lab: clu.max() if clu.size > 0 else 0.0 for lab, clu in cluDists.items()}
            indiv_report.add_column(cluDistsMax, "$d_max$")
            indiv_report.write(ftclusters, inferenceParams.dict)
            clusterStats = indiv_report.precision_recall_list

            if args.with_plots:
                topoplot = SegmentTopology(clusterStats, fTypeTemplates, uniqueNoise, dc)
                topoplot.write_figure(specimens, inferenceParams, elementsReport, filechecker, output_dir=run_dir)
        else:
            elementsReport = SegmentClusterReport(filechecker, run_dir)
            elementsReport.write(ftclusters)

    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        IPython.embed()

    return 0


def _run_true_fields(args: argparse.Namespace) -> int:
    """Execute the ``true-fields`` subcommand (replaces research_nemeftr_cluster-true-fields.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    run_dir = filechecker.report_with_timestamp(
        build_nemeftr_run_title("true-fields", "tshark", header_only=args.header_only)
    )

    try:
        seg_res = load_nemeftr_segments(
            args.pcapfilename,
            filechecker,
            tokenizer="tshark",
            sigma=None,
            layer=args.layer,
            refinement=None,
            little_endian=False,
            dissect_groundtruth=True,
            filter_segments=True,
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
    assert isinstance(comparator, MessageComparator)

    print("Clustering...")
    clusterer = DBSCANsegmentClusterer(dc, dc.raw_segments, S=args.sensitivity)
    clusterer.prevent_large_cluster()
    clusterer.min_samples = round(math.sqrt(len(clusterer.distance_calculator.segments)))
    inferenceParams = TitleBuilderSens("tshark", None, None, clusterer)

    titleFormat = f"tshark {clusterer} S {args.sensitivity:.1f}"

    if args.with_plots:
        plot_knee_diagnostics(
            clusterer, filechecker, run_dir, title_format=titleFormat, write_normalized=True, write_csv=True
        )
        plot_1nn_histogram(specimens, dc, clusterer, titleFormat, filechecker, run_dir, show_best_eps=True)

    cauldron = TypedSegmentClusterCauldron(clusterer, ANALYSIS_METHOD)
    cauldron.clusters_of_unique_segments()

    titleFormat = "{} ({}, {}-{})".format(
        cauldron.analysis_label(),
        DISTANCE_METHOD,
        dc.threshold_function.__name__,
        "".join(f"{k}{v}" for k, v in dc.threshold_args.items()) if dc.threshold_args else "",
    )

    if args.with_plots:
        print("Plot distances...")
        sdp = DistancesPlotter(specimens, "distances-" + titleFormat, False)
        labels = numpy.array([cauldron.label4segment(seg) for seg in dc.segments])
        if len(set(labels)) > 20:
            consolidate_labels(labels)
        sdp.plot_manifold_distances(dc.segments, dc.distance_matrix, labels)
        sdp.write_or_show_figure(run_dir)
        del sdp

    print("Prepare output...")
    if args.with_plots:
        analysisLabel = cauldron.analysis_label()
        paginatedGroups = [
            (analysisLabel + " (regular clusters)", cauldron.regular_clusters.clusters),
            (analysisLabel + " (singular clusters)", cauldron.singular_clusters.clusters),
        ]
        typeDict = segments_to_types(dc.raw_segments)
        for pagetitle, segmentClusters in paginatedGroups:
            plot_multi_segment_lines(
                segmentClusters,
                specimens,
                pagetitle,
                True,
                typeDict,
                False,
                report_folder=run_dir,
                runtitle=inferenceParams.dict,
            )

    ftclusters = {
        cauldron.uniseg_clusters.cluster_label(i): cauldron.uniseg_clusters.cluster_elements(i)
        for i in range(len(cauldron.uniseg_clusters))
    }
    noisekeys = [ftk for ftk in ftclusters.keys() if ftk.find("Noise") >= 0]
    if noisekeys:
        ftclusters["Noise"] = ftclusters[noisekeys[0]]
        del ftclusters[noisekeys[0]]

    groundtruth = {seg: seg.fieldtype for segs in ftclusters.values() for seg in segs}
    combin_report = CombinatorialClustersReport(groundtruth, filechecker, reportPath=run_dir)
    combin_report.write(ftclusters, inferenceParams.dict)

    indiv_report = IndividualClusterReport(groundtruth, filechecker, reportPath=run_dir)
    indiv_report.write(ftclusters, inferenceParams.dict)

    elementsReport = SegmentClusterGroundtruthReport(comparator, dc.segments, filechecker, reportPath=run_dir)
    elementsReport.write(ftclusters)

    if args.with_plots:
        for i in range(len(cauldron.regular_clusters)):
            cauldron.regular_clusters.plot_distances(i, specimens, report_folder=run_dir)
    write_semantic_type_hypotheses(cauldron, filechecker, output_dir=run_dir)
    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        IPython.embed()

    return 0


def _run_true_fields_eps(args: argparse.Namespace) -> int:
    """Execute the ``true-fields-eps`` subcommand (replaces research_nemeftr_cluster-true-fields_iterate-eps.py)."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    eps_grid = generate_eps_grid(args.eps_min, args.eps_max, args.eps_step)
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    run_dir = filechecker.report_with_timestamp(
        build_nemeftr_run_title("true-fields-eps", "tshark", header_only=args.header_only)
    )

    try:
        seg_res = load_nemeftr_segments(
            args.pcapfilename,
            filechecker,
            tokenizer="tshark",
            sigma=None,
            layer=args.layer,
            refinement=None,
            little_endian=False,
            dissect_groundtruth=True,
            filter_segments=True,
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
    assert isinstance(comparator, MessageComparator)

    print("Clustering...")
    for eps in eps_grid:
        min_samples = max(2, round(math.log(max(len(dc.segments), 2))))
        try:
            clusterer = DBSCANsegmentClusterer(dc, dc.raw_segments, min_samples=min_samples, eps=eps)
        except ClusterAutoconfException as exc:
            print(f"Clustering with eps={eps:.2f} failed. Exception:\n", exc)
            continue

        clusterer.min_samples = round(math.sqrt(len(clusterer.distance_calculator.segments)))
        inferenceParams = TitleBuilder("tshark", None, None, clusterer)
        titleFormat = f"{DISTANCE_METHOD} (eps {eps:.3f}, ms {clusterer.min_samples})"

        if args.with_plots:
            plot_1nn_histogram(specimens, dc, clusterer, titleFormat, filechecker, run_dir)

        cauldron = TypedSegmentClusterCauldron(clusterer, ANALYSIS_METHOD)
        segmentGroups = cauldron.segments_to_clustered_types()
        titleFormat = f"{segmentGroups[0][0]} ({DISTANCE_METHOD}, eps {eps:.3f}, ms {clusterer.min_samples})"

        uniqueClusters = []
        for cLabel, elements in segmentGroups[0][1]:
            uniqueSegments = {(sLabel, dc.segments[dc.segments_to_index([tSegment])[0]]) for sLabel, tSegment in elements}
            uniqueClusters.append((str(cLabel), sorted(uniqueSegments, key=lambda x: x[1].values)))
        mixedSegments = [
            seg
            for seg, cnt in Counter(
                tSegment for _, elements in uniqueClusters for _, tSegment in elements
            ).items()
            if cnt > 1
        ]
        for tSegment in mixedSegments:
            mixedClusters = [
                elements
                for _, elements in uniqueClusters
                if tSegment in (sElem for _, sElem in elements)
            ]
            for mc in mixedClusters:
                toReplace = [sIdx for sIdx, sTuple in enumerate(mc) if sTuple[1] == tSegment]
                for rIdx in reversed(sorted(toReplace)):
                    del mc[rIdx]
                mc.append(("[mixed]", tSegment))
        uniqueGroups = [(segmentGroups[0][0], uniqueClusters)]

        if args.with_plots:
            print("Plot distances...")
            sdp = DistancesPlotter(specimens, "distances-" + titleFormat, False)
            labels = numpy.array([label_for_segment(uniqueGroups, seg) for seg in dc.segments])
            if len(set(labels)) > 20:
                consolidate_labels(labels)
            sdp.plot_manifold_distances(dc.segments, dc.distance_matrix, labels)
            sdp.write_or_show_figure(run_dir)
            del sdp

        print("Prepare output...")
        ftclusters = {label: [e for _, e in elements] for label, elements in uniqueGroups[0][1]}
        noisekeys = [ftk for ftk in ftclusters.keys() if ftk.find("Noise") >= 0]
        if noisekeys:
            ftclusters["Noise"] = ftclusters[noisekeys[0]]
            del ftclusters[noisekeys[0]]
        groundtruth = {seg: seg.fieldtype for segs in ftclusters.values() for seg in segs}

        combin_report = CombinatorialClustersReport(groundtruth, filechecker, reportPath=run_dir)
        combin_report.write(ftclusters, inferenceParams.dict)

        indiv_report = IndividualClusterReport(groundtruth, filechecker, reportPath=run_dir)
        indiv_report.write(ftclusters, inferenceParams.dict)

        elementsReport = SegmentClusterGroundtruthReport(comparator, dc.segments, filechecker, reportPath=run_dir)
        elementsReport.write(ftclusters)

    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        IPython.embed()

    return 0


def _run_visualize(args: argparse.Namespace) -> int:
    """
    Execute the ``visualize`` subcommand (replaces research_visualize_fieldtype_separation.py).

    Write a topology plot to visualize where centers of true field types are and a type-separation
    histogram per true field type.
    """
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    run_dir = filechecker.report_with_timestamp(
        build_nemeftr_run_title("visualize", "tshark", header_only=args.header_only)
    )

    print("Load messages...")
    if args.header_only:
        from nemere.core.headerOnlyLoader import HeaderOnlySpecimenLoader
        from nemere.validation.headerOnlyDissection import HeaderOnlyMessageComparator

        specimens = HeaderOnlySpecimenLoader(args.pcapfilename, layer=args.layer)
        comparator = HeaderOnlyMessageComparator(specimens, layer=args.layer, debug=args.debug)
    else:
        specimens = SpecimenLoader(args.pcapfilename, layer=args.layer)
        comparator = MessageComparator(specimens, layer=args.layer, debug=args.debug)

    print("Segmenting messages...")
    segmentedMessages = annotate_field_types(Value, None, comparator)
    filteredSegments = list(chain.from_iterable(segmentedMessages))

    print("Calculating dissimilarities...")
    dc = MemmapDC(filteredSegments)

    print("Generate type groups and templates...")
    typegroups = segments_to_types(filteredSegments)
    typelabels = list(typegroups.keys())
    templates = TemplateGenerator.generate_templates_for_clusters(dc, [typegroups[ft] for ft in typelabels])

    labels = ["Noise"] * len(dc.segments)
    for label, tmpl in zip(typelabels, templates):
        labels[dc.segments_to_index([tmpl.medoid])[0]] = label

    print("Plot dissimilarities...")
    sdp = DistancesPlotter(specimens, "distances-templatecenters", args.interactive)
    sdp.plot_segment_distances(dc, numpy.array(labels))
    sdp.write_or_show_figure(run_dir)

    print("Plot histograms...")
    mmp = MultiMessagePlotter(specimens, "histo-templatecenters", len(templates), isInteractive=args.interactive)
    for figIdx, (typlabl, typlate) in enumerate(zip(typelabels, templates)):
        match = [di for di, _ in typlate.distances_to_mixed_length(dc)]
        filtermismatch = [typegroups[tl] for tl in typelabels if tl != typlabl]
        mismatchtemplate = Template(typlate.medoid, list(chain.from_iterable(filtermismatch)))
        mismatch = [di for di, _ in mismatchtemplate.distances_to_mixed_length(dc)]
        mmp.histo_to_subfig(figIdx, [match, mismatch], bins=numpy.linspace(0, 1, 20), label=[typlabl, "not " + typlabl])
    mmp.write_or_show_figure(run_dir)

    filechecker.write_report_metadata()

    if args.interactive:
        import IPython

        IPython.embed()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified evaluation CLI for NEMEFTR field-type clustering and separation diagnostics."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_cluster = subparsers.add_parser(
        "cluster",
        help="Evaluate inferred-segment field-type clustering (replaces research_nemeftr_cluster-segments.py).",
    )
    add_nemeftr_common_args(
        p_cluster,
        include_tokenizer=True,
        tokenizers=NEMEFTR_TOKENIZERS,
        default_tokenizer="nemesys",
        default_refinement=DEFAULT_NEMEFTR_REFINEMENT,
        default_sigma=0.9,
        include_plots=True,
        include_sensitivity=True,
    )
    p_cluster.add_argument(
        "-r", "--no-groundtruth", "--no-ground-truth",
        dest="no_groundtruth",
        action="store_true",
        help="Skip tshark dissector ground-truth comparison and evaluation reports.",
    )
    p_cluster.set_defaults(handler=_run_cluster)

    p_cluster_eps = subparsers.add_parser(
        "cluster-eps",
        help="Sweep DBSCAN eps on inferred segments (replaces research_nemeftr_cluster-segments_iterate-eps.py).",
    )
    add_nemeftr_common_args(
        p_cluster_eps,
        include_tokenizer=True,
        tokenizers=NEMEFTR_TOKENIZERS,
        default_tokenizer="nemesys",
        default_refinement=DEFAULT_NEMEFTR_REFINEMENT,
        default_sigma=0.9,
        include_plots=True,
        include_sensitivity=False,
    )
    add_eps_range_args(p_cluster_eps)
    p_cluster_eps.add_argument(
        "-r", "--no-groundtruth", "--no-ground-truth",
        dest="no_groundtruth",
        action="store_true",
        help="Skip tshark dissector ground-truth comparison and evaluation reports.",
    )
    p_cluster_eps.set_defaults(handler=_run_cluster_eps)

    p_true = subparsers.add_parser(
        "true-fields",
        help="Optimal-segmentation ground-truth baseline (replaces research_nemeftr_cluster-true-fields.py).",
    )
    add_nemeftr_common_args(
        p_true,
        include_tokenizer=False,
        include_plots=True,
        plots_help="Write knee detection plots, 1-NN histogram, topology, and cluster distance plots.",
        include_sensitivity=True,
    )
    p_true.set_defaults(handler=_run_true_fields)

    p_true_eps = subparsers.add_parser(
        "true-fields-eps",
        help="Sweep DBSCAN eps on true fields (replaces research_nemeftr_cluster-true-fields_iterate-eps.py).",
    )
    add_nemeftr_common_args(
        p_true_eps,
        include_tokenizer=False,
        include_plots=True,
        plots_help="Write 1-NN histogram and distance topology plots per epsilon.",
        include_sensitivity=False,
    )
    add_eps_range_args(p_true_eps)
    p_true_eps.set_defaults(handler=_run_true_fields_eps)

    p_vis = subparsers.add_parser(
        "visualize",
        help="Visualize true field-type template centers and separation histograms (replaces research_visualize_fieldtype_separation.py).",
    )
    add_nemeftr_common_args(
        p_vis,
        include_tokenizer=False,
        include_plots=False,
        include_sensitivity=False,
    )
    p_vis.set_defaults(handler=_run_visualize)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
