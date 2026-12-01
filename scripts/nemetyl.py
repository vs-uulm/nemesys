#!/usr/bin/env python3
"""
Production CLI for running NEMETYL (NEtwork MEssage TYpe identification by aLignment,
INFOCOM 2020) on unknown protocols without ground truth.

Use different segmenters to tokenize messages and align segments on the similarity of their "personality"
derived from the segments' features. The selected segmenter yields segments from each message. These segments are
analyzed by the given analysis method which is used as feature to determine their similarity.
Similar fields are then aligned to determine a score that is used as affinity value (dissimilarities) of messages
for clustering. The clusters are refined by splitting and merging on heuristics.

For evaluation runs against tshark dissectors and meta-clustering experiments, see
``scripts/nemetyl_eval.py``.
"""
from __future__ import annotations

import argparse
import os
from os.path import isfile
import sys
from typing import Optional, Sequence

from nemere.alignment.alignMessages import TypeIdentificationByAlignment
from nemere.alignment.pipeline import (
    DEFAULT_NEMETYL_REFINEMENT,
    NEMETYL_PRODUCTION_TOKENIZERS,
    add_nemetyl_common_args,
    build_nemetyl_run_title,
    extract_merging_params,
    load_nemetyl_segments,
    plot_message_distances,
    write_alignments_csv,
)
from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    TitleBuilder,
    write_performance_statistics,
)
from nemere.inference.pipeline import resolve_sigma, resolve_tokenizer
from nemere.inference.templates import ClusterAutoconfException


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Analyze fields as segments of messages and align on the similarity of their "personality" '
            "derived from the segments' features (unknown protocol, no ground truth)."
        )
    )
    add_nemetyl_common_args(
        parser,
        tokenizers=NEMETYL_PRODUCTION_TOKENIZERS,
        default_tokenizer="nemesys",
        default_refinement=DEFAULT_NEMETYL_REFINEMENT,
        default_sigma=0.9,
        include_plots=True,
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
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
            dissect_groundtruth=False,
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
    dc = seg_res.dc
    segmentedMessages = seg_res.segmented_messages
    tokenizer = seg_res.resolved_tokenizer

    # Start the NEMETYL inference process
    tyl = TypeIdentificationByAlignment(
        dc,
        segmentedMessages,
        tokenizer,
        specimens.message_pool,
        **extract_merging_params(args),
    )

    # Calculate Alignment-Score and CLUSTER messages
    tyl.cluster_messages()
    inferenceParams = TitleBuilder(tokenizer, seg_res.refinement, seg_res.sigma, tyl.clusterer)
    if args.with_plots:
        plot_message_distances(specimens, segmentedMessages, tyl, inferenceParams.plot_title, run_dir)

    # ALIGN cluster members
    tyl.align_cluster_members()

    # SPLIT clusters based on fields without rare values
    inferenceParams.post_process = tyl.split_clusters()
    if args.with_plots:
        plot_message_distances(specimens, segmentedMessages, tyl, inferenceParams.plot_title, run_dir)

    # Check for cluster MERGE candidates
    inferenceParams.post_process = tyl.merge_clusters()
    if args.with_plots:
        plot_message_distances(specimens, segmentedMessages, tyl, inferenceParams.plot_title, run_dir)

    # Write results to report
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
        script_name="nemetyl.py",
    )
    write_alignments_csv(
        tyl,
        run_dir,
        inferenceParams.plot_title,
        filechecker.pcapstrippedname,
        overwrite=False,
    )
    filechecker.write_report_metadata(seg_res.from_cache.dccachefn if seg_res.from_cache.is_loaded else None)

    if args.interactive:
        import IPython

        print("\nAccess inferred alignments via variables: tyl, dc.rawSegments, segmentedMessages\n")
        IPython.embed()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
