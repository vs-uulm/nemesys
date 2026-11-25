"""
Write Format Match Score report for a list of analysed messages.
"""

import os
import csv
import re
from abc import ABC, abstractmethod

import IPython
import numpy
from typing import Dict, Tuple, Iterable, TypeVar, Hashable, List, Union, Any, Sequence, Optional
from os.path import isdir, splitext, basename, join, exists
from itertools import chain
from collections import Counter, defaultdict, OrderedDict

from nemere.core.message import AbstractMessage
from nemere.core.symbol import Symbol

from nemere.inference.segments import AbstractSegment, TypedSegment, MessageSegment
from nemere.inference.templates import Template, TypedTemplate, FieldTypeTemplate
from nemere.core.evaluationHelpers import StartupFilecheck, reportFolder, seg_is_typed, unknown, write_run_metadata
from nemere.core.loader import SpecimenLoader
from nemere.validation.clusterInspector import SegmentClusterCauldron
from nemere.validation.dissectorMatcher import FormatMatchScore, MessageComparator, DissectorMatcher, BaseDissectorMatcher
from nemere.visualization.simplePrint import FieldtypeComparingPrinter, ComparingPrinter


def calc_score_stats(scores: Iterable[float]) -> Tuple[float, float, float, float, float]:
    """
    :param scores: An Iterable of FMS values.
    :return: min, meankey, max, mediankey, standard deviation of the scores,
        where meankey is the value in scores closest to the mean of its values,
        and median is the value in scores closest to the mean of its values.
    """
    scores = sorted(scores)
    fms_min, fms_mean, fms_max, fms_median, fms_std = (
        numpy.min(scores), numpy.mean(scores), numpy.max(scores), numpy.median(scores), numpy.std(scores)
    )
    # get quality key closest to mean
    fms_mean_key = 1
    if len(scores) > 2:
        for prev_score, next_score in zip(scores[:-1], scores[1:]):
            if next_score < fms_mean:
                continue
            fms_mean_key = prev_score if fms_mean - prev_score < next_score - fms_mean else next_score
            break
    return float(fms_min), float(fms_mean_key), float(fms_max), float(fms_median), float(fms_std)


def get_min_mean_max_fms(scores: Iterable[float]) -> Tuple[float, float, float]:
    """
    :param scores: An Iterable of FMS values.
    :return: min, meankey, and max of the scores,
        where meankey is the value in scores closest to the means of its values.
    """
    return calc_score_stats(scores)[:3]


def count_matches(quality: Iterable[FormatMatchScore]):
    """
    :param quality: List of FormatMatchScores
    :return: Count of exact matches, off-by-one near matches, off-by-more-than-one matches, and true field bounds count
    """
    exact_count = 0
    off_by_one_count = 0
    off_by_more_count = 0
    true_bound_count = 0
    for fms in quality:  # type: FormatMatchScore
        exact_count += fms.exact_count
        off_by_one_count += sum(
            1 for true_pos, inferred_pos in fms.near_matches.items() if abs(true_pos - inferred_pos) == 1
        )
        off_by_more_count += sum(
            1 for true_pos, inferred_pos in fms.near_matches.items() if abs(true_pos - inferred_pos) > 1
        )
        if fms.true_count is not None:
            true_bound_count += fms.true_count
    return exact_count, off_by_one_count, off_by_more_count, true_bound_count


def map_qualities_to_messages(
    message_to_quality: Dict[AbstractMessage, FormatMatchScore],
) -> Dict[float, List[AbstractMessage]]:
    """
    Create a mapping from FMS values (rounded to 3 decimals) to messages with that score.

    :param message_to_quality: A mapping of Messages to their FormatMatchScore objects.
    :return: A mapping of rounded FMS scores to lists of messages.
    """
    quality_to_messages: Dict[float, List[AbstractMessage]] = {}
    for match_score in message_to_quality.values():
        rounded_score = round(match_score.score, 3)
        quality_to_messages.setdefault(rounded_score, []).append(match_score.message)
    return quality_to_messages


def write_and_print_fms_report(
    comparator: MessageComparator,
    segmented_messages: Sequence[Sequence[MessageSegment]],
    runtime: float,
    inference_title: str,
    folder: str,
    label: str = "Format Match Scores",
) -> Dict[AbstractMessage, FormatMatchScore]:
    """
    Compute FMS for segmented messages, write the FMS report files to ``folder``,
    and print a concise console summary (min/mean/max and match counts).
    """
    from nemere.inference.segmentHandler import symbols_from_segments

    message_to_quality = DissectorMatcher.symbol_list_fms(comparator, symbols_from_segments(segmented_messages))
    write_report(message_to_quality, runtime, comparator, inference_title, folder)
    exact_count, off_by_one_count, off_by_more_count, true_bound_count = count_matches(message_to_quality.values())
    min_mean_max = get_min_mean_max_fms([round(match_score.score, 3) for match_score in message_to_quality.values()])
    print(label)
    print("  (min, mean, max): ", *min_mean_max)
    print("near matches")
    print("  off-by-one:", off_by_one_count)
    print("  off-by-more:", off_by_more_count)
    print("exact matches:", exact_count)
    print("true field bounds:", true_bound_count)
    return message_to_quality


def write_subcluster_overview(
    collected_subclusters: Sequence[Any],
    distance_calc: Any,
    report_folder: str,
    trace_name: str,
    relevant_subclusters: Optional[Sequence[int]] = None,
    include_non_pca: bool = False,
) -> str:
    """
    Write ``subcluster-overview.csv`` summarizing PCA subclusters (and optionally
    non-PCA FieldTypeContext subclusters).

    :param collected_subclusters: Collected RelocatePCA / FieldTypeContext objects from refinement.
    :param distance_calc: DistanceCalculator used to compute internal cluster dissimilarities.
    :param report_folder: Target directory for the CSV file.
    :param trace_name: Stripped trace name recorded in the first column.
    :param relevant_subclusters: Indices of relevant RelocatePCA subclusters. When omitted,
        ``isinstance(subcluster, RelocatePCA)`` is used as the ``interesting`` flag.
    :param include_non_pca: If True, also include non-RelocatePCA FieldTypeContext entries.
    :return: Path to the written CSV file.
    """
    from nemere.inference.formatRefinement import RelocatePCA
    from nemere.inference.segmentHandler import is_extended_char_seq

    overview_header = [
        "trace", "cluster label", "cluster size", "max segment length",
        "interesting", "length diff", "# unique", "is char",
        "min dissimilarity", "max dissimilarity", "mean dissimilarity",
    ]
    csv_path = join(report_folder, "subcluster-overview.csv")

    entries = (
        list(collected_subclusters)
        if include_non_pca
        else [subcluster for subcluster in collected_subclusters if isinstance(subcluster, RelocatePCA)]
    )

    relevant_set = set(relevant_subclusters) if relevant_subclusters is not None else None
    for cluster_idx, subcluster in enumerate(entries):
        segment_context = subcluster.similar_segments if isinstance(subcluster, RelocatePCA) else subcluster
        base_segment_lengths = {base_segment.length for base_segment in segment_context.base_segments}
        length_diff = max(base_segment_lengths) - min(base_segment_lengths)
        unique_values = {base_segment.bytes for base_segment in segment_context.base_segments}
        internal_dissimilarities = [
            dissimilarity for dissimilarity, _idx in segment_context.distances_to_mixed_length(distance_calc)
        ]
        is_char_cluster = (
            sum(is_extended_char_seq(base_segment.bytes) for base_segment in segment_context.base_segments)
            > 0.5 * len(segment_context.base_segments)
        )
        interesting = (
            (cluster_idx in relevant_set) if relevant_set is not None else isinstance(subcluster, RelocatePCA)
        )

        write_header = not exists(csv_path)
        with open(csv_path, "a", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            if write_header:
                csv_writer.writerow(overview_header)
            csv_writer.writerow([
                trace_name,
                segment_context.fieldtype,
                len(segment_context.base_segments),
                segment_context.length,
                repr(interesting),
                length_diff,
                len(unique_values),
                is_char_cluster,
                min(internal_dissimilarities) if internal_dissimilarities else 0,
                max(internal_dissimilarities) if internal_dissimilarities else 0,
                numpy.mean(internal_dissimilarities) if internal_dissimilarities else 0,
            ])
    return csv_path


def write_segment_clusters_csv(
    collected_subclusters: Sequence[Any],
    report_folder: str,
    trace_name: str,
) -> str:
    """
    Write ``segmentclusters-<trace_name>.csv`` listing unique segment hex/bytes per collected subcluster.
    """
    from nemere.inference.formatRefinement import RelocatePCA

    csv_path = join(report_folder, f"segmentclusters-{trace_name}.csv")
    with open(csv_path, "a", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        for subcluster in collected_subclusters:
            segment_context = subcluster.similar_segments if isinstance(subcluster, RelocatePCA) else subcluster
            csv_writer.writerows([
                [],
                ["# Cluster", segment_context.fieldtype, "Segments", len(segment_context.base_segments)],
                ["-" * 10] * 4,
            ])
            csv_writer.writerows(
                {(base_segment.bytes.hex(), base_segment.bytes) for base_segment in segment_context.base_segments}
            )
    return csv_path


def write_report(formatmatchmetrics: Dict[AbstractMessage, FormatMatchScore],
                runtime: float, comparator: MessageComparator,
                inferenceTitle: str, folder="reports", withTitle=False):
    """
    Write report of the message segmentation quality measured in FMS to files.

    :param formatmatchmetrics: FMS for each message.
    :param runtime: Runtime of the analysis.
    :param comparator: Comparator to relate the inference to the ground truth.
    :param inferenceTitle: The title to use in the report to refer to the analysis run.
    :param folder: Folder to store the report to.
    :param withTitle: Flag to use the inferenceTitle in the file names of the report.
    """

    if not isdir(folder):
        raise NotADirectoryError("The reports folder {} is not a directory. Reports cannot be written there.".format(
            folder))
    print('Write report to ' + folder)

    # write Format Match Score and Metrics to csv
    metrics_filename = f'FormatMatchMetrics_{inferenceTitle}.csv' if withTitle else 'FormatMatchMetrics.csv'
    with open(os.path.join(folder, metrics_filename), 'w') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["Message", "Score", 'I', 'M', 'N', 'S', 'MG', 'SP'])
        csv_writer.writerows([
            (message.data.hex(), fms.score,
             fms.inferred_count, fms.exact_count, fms.near_count, fms.specificy, fms.match_gain, fms.specificy_penalty)
            for message, fms in formatmatchmetrics.items()])

    score_stats = calc_score_stats([match_score.score for match_score in formatmatchmetrics.values()])
    match_counts = count_matches(formatmatchmetrics.values())

    stats_csv_path = os.path.join(folder, 'ScoreStatistics.csv')
    write_header = not exists(stats_csv_path)
    with open(stats_csv_path, 'a') as csv_file:
        csv_writer = csv.writer(csv_file)
        if write_header:
            csv_writer.writerow(["inference", "min", "mean", "max", "median", "std",
                                 "exactcount", "offbyonecount", "offbymorecount", "trueboundcount", "runtime"])
        csv_writer.writerow([inferenceTitle,
                             *score_stats, *match_counts,
                             runtime])

    # write Symbols to csvs
    if all(isinstance(quality.symbol, Symbol) or quality.symbol is None for quality in formatmatchmetrics.values()):
        multiple_symbol_csvs = False  # Has no effect if not using Netzob Symbols
        if multiple_symbol_csvs:
            for count, symbol in enumerate(  # by the set comprehension,
                    {quality.symbol  # remove identical symbols due to multiple formats
                     for quality
                     in formatmatchmetrics.values()}):
                symbol_filename = 'Symbol_{:s}_{:d}'.format(symbol.name, count)
                with open(os.path.join(folder, symbol_filename + '.csv'), 'w') as csv_file:
                    symbol_writer = csv.writer(csv_file)
                    symbol_writer.writerow([field.name for field in symbol.fields])
                    symbol_writer.writerows([val.hex() for val in message] for message in symbol.get_cells())
        else:
            symbol_filename = f'Symbols_{inferenceTitle}' if withTitle else 'Symbols'
            with open(os.path.join(folder, symbol_filename + '.csv'), 'w') as csv_file:
                symbol_writer = csv.writer(csv_file)
                message_cells = chain.from_iterable([symbol.get_cells() for symbol in  # unique symbols by set
                    {fms.symbol for fms in formatmatchmetrics.values()} if symbol is not None])
                symbol_writer.writerows(
                    [val.hex() for val in message] for message in message_cells
                )
    elif all(isinstance(quality.symbol, Sequence) for quality in formatmatchmetrics.values()):
        if all(isinstance(segment, int) for quality in formatmatchmetrics.values() for segment in quality.symbol):
            # in case we have inferred field bounds (0, ..., n-1) in symbol
            symbol_filename = f'Symbols_{inferenceTitle}' if withTitle else 'Symbols'
            with open(os.path.join(folder, symbol_filename + '.csv'), 'w') as csv_file:
                symbol_writer = csv.writer(csv_file)
                message_cells = [
                    [fms.message.data[offset_start:offset_end].hex() for offset_start, offset_end
                     in zip(fms.symbol[:-1], fms.symbol[0])] for fms in formatmatchmetrics.values()
                ]
                symbol_writer.writerows(message_cells)
        elif all(isinstance(segment, MessageSegment) for quality
                 in formatmatchmetrics.values() for segment in quality.symbol):
            # in case we have segment objects in symbol
            symbol_filename = f'Symbols_{inferenceTitle}' if withTitle else 'Symbols'
            with open(os.path.join(folder, symbol_filename + '.csv'), 'w') as csv_file:
                symbol_writer = csv.writer(csv_file)
                message_cells = [[segment.bytes.hex() for segment in fms.symbol] for fms in formatmatchmetrics.values()]
                symbol_writer.writerows(message_cells)
        else:
            print("Inconsistent inference information for reporting. Omitting symbol writing.")
    else:
        print("No Symbols of inference information found for reporting. Omitting symbol writing.")

    # FMS : Symbol (we just need one example for each score, so we do not care overwriting multiple identical ones)
    score_to_symbol = {fms.score: fms.symbol for fms in formatmatchmetrics.values() if fms.symbol is not None}
    if score_stats[1] in score_to_symbol.keys():
        # add some context symbols
        sorted_scores = sorted(score_to_symbol.keys())
        mean_index = sorted_scores.index(score_stats[1])
        selected_scores = (
            sorted_scores[-3:][::-1] + sorted_scores[mean_index:mean_index + 3][::-1] + sorted_scores[:3][::-1]
        )
        example_symbols = [score_to_symbol[score_value] for score_value in selected_scores]
        tikz_code = None
        if all(isinstance(symbol, Symbol) for symbol in example_symbols):
            tikz_code = "FMS values: " + ", ".join(f"{fms:0.2f}" for fms in selected_scores) + "\n\n"
            tikz_code += comparator.tprint_interleaved(example_symbols)
        elif all(isinstance(symbol, Sequence) for symbol in example_symbols) \
                and all(isinstance(segment, MessageSegment) for symbol in example_symbols for segment in symbol):
            tikz_code = "FMS values: " + ", ".join(f"{fms:0.2f}" for fms in selected_scores) + "\n\n"
            comparing_printer = ComparingPrinter(comparator, example_symbols)
            tikz_code += comparing_printer.to_tikz()
        if tikz_code:
            tikz_filename = (
                f'example-inference-minmeanmax_{inferenceTitle}.tikz' if withTitle
                else 'example-inference-minmeanmax.tikz'
            )
            with open(join(folder, tikz_filename), 'w') as tikz_file:
                tikz_file.write(tikz_code)
        else:
            print("Inconsistent inference information. Cannot print examples.")
    else:
        print("No symbols in FMS given. Cannot print examples.")

    pcap_filename = None
    if comparator is not None and hasattr(comparator, "specimens") and hasattr(comparator.specimens, "pcap_file_name"):
        pcap_filename = comparator.specimens.pcap_file_name
    write_run_metadata(folder, pcap_filename, None, runtime)


def write_segmented_messages_to_csv(segmentsPerMsg: Sequence[Sequence[MessageSegment]], folder="reports"):
    """
    Write the given segmentation into a CSV file.

    :param segmentsPerMsg: List of messages as a list of segments
    :param folder: Folder to store the report to.
    """
    import csv
    filename = 'SegmentedMessages'
    with open(os.path.join(folder, filename + '.csv'), 'w') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerows(
            [segment.bytes.hex() for segment in message] for message in segmentsPerMsg
        )


def write_field_types_tikz(comparator: MessageComparator, segmentedMessages: List[Tuple[MessageSegment]],
                        fTypeTemplates: List[FieldTypeTemplate], filechecker: StartupFilecheck,
                        output_dir: Optional[str] = None):
    """
    Visualization of segments from clusters in messages as tikz file.
    see also nemere/visualization/simplePrint.py

    :param comparator: Comparator to relate the inference to the ground truth.
    :param segmentedMessages: List of messages as a list of segments.
    :param fTypeTemplates: Field type templates of the inferred fields.
    :param filechecker: Filechecker to determine a suitable folder to write the file to.
    :param output_dir: Optional override directory (defaults to ``filechecker.report_full_path``).
    """
    # select the messages to print by quality: three of around fms_min, fms_mean, fms_max each
    fms_list = [BaseDissectorMatcher(comparator, message).calc_fms() for message in segmentedMessages]
    fms_by_score = {fms.score: fms for fms in fms_list}  # type: Dict[float, FormatMatchScore]
    sorted_scores = sorted(fms_by_score.keys())
    if not sorted_scores:
        return
    fms_min, fms_mean, fms_max, fms_median, fms_std = calc_score_stats(sorted_scores)
    mean_index = min(range(len(sorted_scores)), key=lambda i: abs(sorted_scores[i] - fms_mean))
    selected_scores = (
        sorted_scores[-3:] + sorted_scores[max(0, mean_index - 1):mean_index + 2] + sorted_scores[:3]
    )
    selected_messages = [fms_by_score[score_value].message for score_value in selected_scores]

    # visualization of segments from clusters in messages.
    comparing_printer = FieldtypeComparingPrinter(comparator, fTypeTemplates)
    tikz_code = comparing_printer.fieldtypes(selected_messages)
    # write tikz code to file
    target_dir = output_dir if output_dir is not None else filechecker.report_full_path
    os.makedirs(target_dir, exist_ok=True)
    with open(join(target_dir, 'example-messages-fieldtypes.tikz'), 'w') as tikz_file:
        tikz_file.write(tikz_code)


def write_semantic_type_hypotheses(cauldron: SegmentClusterCauldron, filechecker: StartupFilecheck,
                                output_dir: Optional[str] = None):
    """
    Write report with the semantic type hypothesis as CSV.

    :param cauldron: Clusters of the inferred fields.
    :param filechecker: Filechecker to determine a suitable folder to write the file to.
    :param output_dir: Optional override directory (defaults to ``filechecker.report_full_path``).
    """
    target_dir = output_dir if output_dir is not None else filechecker.report_full_path
    os.makedirs(target_dir, exist_ok=True)
    cauldron.regular_clusters.shape_stats(filechecker, output_dir=target_dir)
    semantic_headers = ["regCluI", "Cluster Label", "semantic type"]
    semantic_hypotheses = cauldron.regular_clusters.semantic_type_hypotheses()
    report_file = join(target_dir, "semanticTypeHypotheses-" + filechecker.pcapstrippedname + ".csv")
    print("Write semantic type hypotheses to", report_file)
    with open(report_file, 'a', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(semantic_headers)
        csv_writer.writerows([
            (cluster_idx, cauldron.regular_clusters.cluster_label(cluster_idx), hypothesis)
            for cluster_idx, hypothesis in semantic_hypotheses.items()
        ])


Element = TypeVar('Element', AbstractMessage, AbstractSegment)
class Report(ABC):
    """
    A base class for writing reports of various inference aspects into files.
    """
    stats_file = "statistics"

    def __init__(self, groundtruth, pcap: Union[str, StartupFilecheck], reportPath: str = None):
        """
        :param groundtruth: Lookup for Segment : true type string
        :param pcap: Reference to the PCAP file to report for.
        :param reportPath: Path to report directory (defaults to reportFolder).
        """
        self.groundtruth = groundtruth
        self.pcap = pcap
        self.report_path = reportPath if reportPath is not None else reportFolder
        self.runtitle = None

    def calculate(self, *args, **kwargs):
        """
        Perform statistical calculations without disk I/O. Subclasses should override.
        """
        pass

    def export_csv(self, path: Optional[str] = None, runtitle: Union[str, Dict] = None) -> str:
        """
        Serialize calculated statistics to a CSV file.

        :param path: Destination file path. If None, default location in self.reportPath is used.
        :param runtitle: Title or dictionary by which this analysis run is identified.
        :return: Path to the generated CSV file.
        """
        return self._write_csv(runtitle=runtitle, path=path)

    def save(self, path: Optional[str] = None, runtitle: Union[str, Dict] = None) -> str:
        """
        Explicit serialization method saving report statistics to file.

        :param path: Destination file path.
        :param runtitle: Title or dictionary identifying the run.
        :return: Path to the saved file.
        """
        return self.export_csv(path=path, runtitle=runtitle)

    @abstractmethod
    def _write_csv(self, runtitle: Union[str, Dict] = None, path: Optional[str] = None) -> str:
        """To be implemented by a subclass."""
        raise NotImplementedError()

    @abstractmethod
    def write(self, inference, runtitle: Union[str, Dict]):
        """To be implemented by a subclass."""
        raise NotImplementedError()


class ClusteringReport(Report, ABC):
    """
    Calculate conciseness, correctness = precision, and recall for the given clusters compared to some groundtruth.
    Applicable to clusters of AbstractMessage or AbstractSegment elements.
    """
    messagetype_stats_file = None
    segmenttype_stats_file = None

    _CLUSTERER_NAMES = (
        r"DBSCAN(?:segment|adjeps)?Clusterer|"
        r"OPTICS(?:segment)?Clusterer|"
        r"HDBSCAN(?:segment)?Clusterer|"
        r"DBSCAN|OPTICS|HDBSCAN"
    )
    _CLUSTERER_TOKEN_RE = re.compile(rf"^(?:{_CLUSTERER_NAMES})$", re.IGNORECASE)
    _SPACE_CLUSTERER_RE = re.compile(
        rf"^(?P<prefix>.+?)\s+(?P<clusterer>{_CLUSTERER_NAMES})(?:\s+(?P<tail>.*))?$",
        re.IGNORECASE,
    )
    _TOKEN_PARAM_RE = re.compile(r"(?:^|-)((?:sigma\s+|sig|s)[0-9]+(?:\.[0-9]+)?)(?=-|$)", re.IGNORECASE)
    _CLUSTER_PARAM_PAIR_RE = re.compile(
        r"\b(?:S|eps|maxeps|ms|mcs|min_samples|min_cluster_size)"
        r"(?:=|\s+)(?:[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?|inf|None)\b",
        re.IGNORECASE,
    )
    _CLUSTER_PARAM_TOKEN_RE = re.compile(
        r"^(?:S|eps|maxeps|ms|mcs|min_samples|min_cluster_size)"
        r"(?:=|\s*)(?:[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?|inf|None)$",
        re.IGNORECASE,
    )
    _POSTPROCESS_TOKEN_RE = re.compile(
        r"^(?:merged|split|minCsize|clustered|largest\d+clusters)$",
        re.IGNORECASE,
    )

    @abstractmethod
    def calculate(self, clusters: Dict[Hashable, List[Element]], **kwargs):
        """Perform statistical calculations without disk I/O."""
        raise NotImplementedError()

    def write(self, clusters: Dict[Hashable, List[Element]], runtitle: Union[str, Dict] = None, **kwargs):
        """
        Calculate statistics and write the report to the file system.

        :param clusters: clusterlabel : List of Segments (not Templates!)
        :param runtitle: Label to identify the inference run with.
        """
        self.calculate(clusters, **kwargs)
        return self.export_csv(path=None, runtitle=runtitle)

    def _print_message(self, outfile: str):
        """Print a user notification about whats happening."""
        print('Write {} cluster statistics to {}...'.format(
            "message" if self.stats_file == type(self).messagetype_stats_file else "segment",
            outfile))

    @staticmethod
    def _parse_token_refine_prefix(prefix: str) -> Tuple[str, Optional[str], Optional[str]]:
        """Split a tokenrefine prefix into ``(tokenizer, tokenParams, refinement)``."""
        prefix = prefix.strip("-")
        match = ClusteringReport._TOKEN_PARAM_RE.search(prefix)
        if match:
            tokenizer = prefix[:match.start()].strip("-")
            token_params = match.group(1).strip()
            rest = prefix[match.end():].strip("-")
            refinement = rest if rest else None
            return tokenizer, token_params, refinement
        if "-" in prefix:
            tokenizer, refinement = prefix.split("-", 1)
            return tokenizer, None, refinement or None
        return prefix, None, None

    @staticmethod
    def _split_cluster_tail(tokens: Sequence[str]) -> Tuple[str, List[str]]:
        """Separate cluster parameter tokens from post-processing tokens."""
        param_parts: List[str] = []
        post_parts: List[str] = []
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            if ClusteringReport._CLUSTER_PARAM_TOKEN_RE.match(token):
                param_parts.append(token)
                continue
            matches = list(ClusteringReport._CLUSTER_PARAM_PAIR_RE.finditer(token))
            if matches:
                param_parts.extend(match.group(0).strip() for match in matches)
                remainder = ClusteringReport._CLUSTER_PARAM_PAIR_RE.sub("", token).strip()
                if remainder:
                    post_parts.extend(part for part in remainder.split() if part)
            else:
                post_parts.append(token)
        return " ".join(param_parts), post_parts

    @classmethod
    def parse_runtitle(cls, runtitle: str) -> Optional[Dict[str, Optional[str]]]:
        """
        Parse a standardized string runtitle into the canonical inference metadata dictionary:
        ``{"tokenizer", "tokenParams", "refinement", "clusterer", "clusterParams", "postProcess"}``.

        Supports both ``TitleBuilder.plotTitle`` space-delimited strings
        (e.g. ``"nemesys-sigma 1.2-emzcPCAmocoSF DBSCANadjepsClusterer S 5.0 eps 0.120 ms 4"``)
        and legacy hyphen-delimited strings
        (e.g. ``"nemesys-original-dbscan-eps=0.12-min_samples=5-split"``,
        ``"merged-nemesys-optics-eps=0.3-min_samples=3-minCsize"``).

        Returns ``None`` if ``runtitle`` is an unstructured/opaque string so callers can preserve
        a single fallback ``run_title`` column.
        """
        if not isinstance(runtitle, str):
            return None
        cleaned = runtitle.strip()
        if not cleaned:
            return None

        # 1. Space-delimited TitleBuilder.plotTitle format
        space_match = cls._SPACE_CLUSTERER_RE.match(cleaned)
        if space_match:
            prefix = space_match.group("prefix").strip()
            clusterer = space_match.group("clusterer").strip()
            tail = (space_match.group("tail") or "").strip()
            tokenizer, token_params, refinement = cls._parse_token_refine_prefix(prefix)
            if not tokenizer:
                return None
            cluster_params, post_parts = cls._split_cluster_tail([tail] if tail else [])
            return {
                "tokenizer": tokenizer,
                "tokenParams": token_params,
                "refinement": refinement,
                "clusterer": clusterer,
                "clusterParams": cluster_params,
                "postProcess": "-".join(post_parts) if post_parts else None,
            }

        # 2. Legacy hyphen-delimited format: [postpro-]tokenizer[-tokenParams][-refinement]-clusterer-params[-postpro]
        if "-" not in cleaned:
            return None
        parts = [part.strip() for part in cleaned.split("-") if part.strip()]
        if len(parts) < 2:
            return None

        clusterer_idx = next(
            (idx for idx, part in enumerate(parts) if cls._CLUSTERER_TOKEN_RE.match(part)),
            None,
        )
        if clusterer_idx is not None:
            left_parts = parts[:clusterer_idx]
            clusterer = parts[clusterer_idx]
            right_parts = parts[clusterer_idx + 1:]
        else:
            # Fallback for hyphen-delimited strings with recognized cluster parameter tokens
            first_param_idx = next(
                (
                    idx for idx, part in enumerate(parts)
                    if cls._CLUSTER_PARAM_TOKEN_RE.match(part) or cls._CLUSTER_PARAM_PAIR_RE.search(part)
                ),
                None,
            )
            if first_param_idx is None or first_param_idx < 2:
                return None
            left_parts = parts[:first_param_idx - 1]
            clusterer = parts[first_param_idx - 1]
            right_parts = parts[first_param_idx:]

        leading_post: List[str] = []
        while left_parts and cls._POSTPROCESS_TOKEN_RE.match(left_parts[0]):
            leading_post.append(left_parts.pop(0))
        if not left_parts:
            return None

        tokenizer, token_params, refinement = cls._parse_token_refine_prefix("-".join(left_parts))
        if not tokenizer:
            return None
        cluster_params, trailing_post = cls._split_cluster_tail(right_parts)
        post_parts = leading_post + trailing_post
        return {
            "tokenizer": tokenizer,
            "tokenParams": token_params,
            "refinement": refinement,
            "clusterer": clusterer,
            "clusterParams": cluster_params,
            "postProcess": "-".join(post_parts) if post_parts else None,
        }

    @staticmethod
    def inference_columns(inferenceParams: Union[Dict[str, Optional[str]], str]) -> OrderedDict:
        """
        Extract structured CSV metadata columns from either a canonical metadata dictionary
        or a standardized runtitle string. Unstructured strings fall back to ``{"run_title": ...}``.

        :param inferenceParams: Metadata dictionary or serialized runtitle string.
        :return: Ordered mapping of column header -> value to prepend to report CSV rows.
        """
        if isinstance(inferenceParams, str):
            parsed = ClusteringReport.parse_runtitle(inferenceParams)
            if parsed is None:
                return OrderedDict([("run_title", inferenceParams)])
            inferenceParams = parsed

        inference_cols = OrderedDict()
        token_refine = inferenceParams.get("tokenizer") or ""
        token_params = inferenceParams.get("tokenParams")
        refinement = inferenceParams.get("refinement")
        if token_params:
            token_refine += "-" + str(token_params)
        if refinement:
            token_refine += "-" + str(refinement)
        inference_cols["tokenrefine"] = token_refine

        clusterer = inferenceParams.get("clusterer") or ""
        cluster_params = inferenceParams.get("clusterParams")
        inference_cols["clustering"] = f"{clusterer}-{cluster_params}" if cluster_params else clusterer

        post_process = inferenceParams.get("postProcess")
        inference_cols["postProcess"] = str(post_process) if post_process is not None else ""
        return inference_cols


class IndividualClusterReport(ClusteringReport):
    """from writeIndividualClusterStatistics"""
    messagetype_stats_file = "messagetype-cluster-statistics"
    segmenttype_stats_file = "segment-cluster-statistics"

    def __init__(self, groundtruth: Dict[Element, str], pcap: Union[str, StartupFilecheck], reportPath: str = None):
        super().__init__(groundtruth, pcap, reportPath)
        # set filename for CSV depending on element type (message or segment)
        self.stats_file = IndividualClusterReport.messagetype_stats_file \
            if isinstance(next(iter(groundtruth.keys())), AbstractMessage) \
            else IndividualClusterReport.segmenttype_stats_file
        self.has_noise = False
        self.noise_types, self.ratio_noise, self.num_noise = [None] * 3
        self.conciseness, self.precision_recall_list = [None] * 2
        self._additional_columns = OrderedDict()  # type: Dict[str, Dict[Hashable, Any]]

    def add_column(self, colData: Dict[Hashable, Any], header: str):
        """add data to a new column. colData contains the cluster label (or "Noise") to determine the row.
        The order of the columns in the table is the same as they were added here."""
        self._additional_columns[header] = colData

    def calculate(self, clusters: Dict[Hashable, List[Element]]) -> List[Tuple]:
        """
        Perform statistical calculations (conciseness, precision, recall per cluster, noise stats)
        without triggering any disk I/O.

        :param clusters: Clusters to generate the report for.
        :return: precision_recall_list
        """
        total_segments = 0
        precision_recall_list = []

        # handle noise
        noise = None
        noise_key = 'Noise' if 'Noise' in clusters else -1 if -1 in clusters else None
        if noise_key:
            self.has_noise = True
            precision_recall_list.append(None)
            noise = clusters[noise_key]
            clusters = {key: value for key, value in clusters.items() if key != noise_key}  # remove the noise
        else:
            self.has_noise = False
            self.noise_types = None
            self.ratio_noise = None
            self.num_noise = None

        # cluster statistics
        num_clusters = len(clusters)
        type_counts_overall = Counter(self.groundtruth.values())
        num_types = len(type_counts_overall)
        self.conciseness = num_clusters / num_types if num_types > 0 else 0.0
        for label, cluster in clusters.items():
            # we assume correct Tuples of MessageSegments with all objects in one Tuple originating from the same message
            type_frequency = Counter([self.groundtruth[element] for element in cluster])
            most_frequent_type, most_frequent_count = type_frequency.most_common(1)[0]
            cluster_size = len(cluster)
            total_segments += cluster_size

            precision = most_frequent_count / cluster_size if cluster_size > 0 else 0.0
            recall = (
                most_frequent_count / type_counts_overall[most_frequent_type]
                if type_counts_overall[most_frequent_type] > 0 else 0.0
            )

            precision_recall_list.append((label, most_frequent_type, precision, recall, cluster_size))
        self.precision_recall_list = precision_recall_list

        # noise statistics
        if noise:
            self.num_noise = len(noise)
            total_segments += self.num_noise
            self.ratio_noise = self.num_noise / total_segments if total_segments > 0 else 0.0
            self.noise_types = {self.groundtruth[element] for element in noise}

        return self.precision_recall_list

    def write(self, clusters: Dict[Hashable, List[Element]], runtitle: Union[str, Dict] = None):
        """
        Write the report with the individual cluster statistics for the given clusters to the file system.

        :param clusters: Clusters to generate the report for.
        :param runtitle: Title by which this analysis can be identified.
        """
        self.calculate(clusters)
        return self.export_csv(path=None, runtitle=runtitle)

    def _write_csv(self, runtitle: Union[str, Dict] = None, path: Optional[str] = None) -> str:
        """Add the report to the appropriate CSV. Appends rows, if the CSV already exists."""
        outfile = path if path is not None else join(self.report_path, self.stats_file + ".csv")
        outdir = os.path.dirname(os.path.abspath(outfile))
        if not os.path.exists(outdir):
            os.makedirs(outdir, exist_ok=True)

        self._print_message(outfile)

        headers = ['trace', 'conciseness', 'cluster_label', 'most_freq_type', 'precision', 'recall', 'cluster_size']
        if runtitle is not None:
            inference_cols = IndividualClusterReport.inference_columns(runtitle)
            headers = list(inference_cols.keys()) + headers
            inference_params = list(inference_cols.values())
        else:
            headers = ['run_title'] + headers
            inference_params = ['']
        headers += list(self._additional_columns.keys())

        write_header = not os.path.exists(outfile)
        with open(outfile, 'a', newline='') as csv_file:
            csv_writer = csv.writer(csv_file)
            if write_header:
                csv_writer.writerow(headers)
            if self.has_noise:
                additional_cells = [col_data.get("Noise", "") for col_data in self._additional_columns.values()]
                csv_writer.writerow([
                    *inference_params,
                    self.pcap.pcapstrippedname if isinstance(self.pcap, StartupFilecheck) else self.pcap,
                    self.conciseness,
                    'NOISE', str(self.noise_types),
                    'ratio:', self.ratio_noise,
                    self.num_noise] + additional_cells)
            csv_writer.writerows([
                [*inference_params,
                 self.pcap.pcapstrippedname if isinstance(self.pcap, StartupFilecheck) else self.pcap,
                 self.conciseness, *precision_recall_entry]
                + [col_data.get(precision_recall_entry[0], "") for col_data in self._additional_columns.values()]
                for precision_recall_entry in self.precision_recall_list if precision_recall_entry is not None
            ])
        return outfile


class CombinatorialClustersReport(ClusteringReport):
    """
    Calculate pairwise combinatorial cluster statistics (TP, FP, FN, TN, precision, recall)
    interpreted as draws from pairs of elements/messages compared to groundtruth annotations
    (based on Manning et al., Introduction to Information Retrieval, Chapter 16).
    """
    messagetype_stats_file = "messagetype-combined-cluster-statistics"
    segmenttype_stats_file = "segment-combined-cluster-statistics"

    def __init__(self, groundtruth: Dict[Element, str], pcap: Union[str, StartupFilecheck], reportPath: str = None):
        super().__init__(groundtruth, pcap, reportPath)
        # set filename for CSV depending on element type (message or segment)
        self.stats_file = CombinatorialClustersReport.messagetype_stats_file \
            if isinstance(next(iter(groundtruth.keys())), AbstractMessage) \
            else CombinatorialClustersReport.segmenttype_stats_file
        self.true_positives = None
        self.true_and_false_positives = None
        self.false_negatives = None
        self.true_and_false_negatives = None
        self.num_noise = None
        self.num_unknown = None
        self.total_segments = None
        self.unique_segments = None

    @property
    def precision(self):
        if self.true_positives == 0:
            return 0.0
        return self.true_positives / self.true_and_false_positives if self.true_and_false_positives else 0.0

    @property
    def recall(self):
        if self.true_positives == 0:
            return 0.0
        total_actual_positives = self.true_positives + self.false_negatives
        return self.true_positives / total_actual_positives if total_actual_positives else 0.0

    def calculate(self, clusters: Dict[Hashable, List[Element]], ignoreUnknown=True) -> Dict[str, Any]:
        """
        Perform combinatorial cluster statistical calculations (TP, FP, FN, TN, precision, recall, noise, unknown)
        without triggering any disk I/O.

        :param clusters: Clusters to generate the report for.
        :param ignoreUnknown: Whether to ignore unknown groundtruth labels.
        :return: Dictionary containing calculated statistics.
        """
        from collections import Counter
        from itertools import combinations, chain
        from scipy.special import binom

        self.total_segments = sum(
            sum(len(element.base_segments) if isinstance(element, Template) else 1 for element in cluster_elements)
            for cluster_elements in clusters.values())
        self.unique_segments = sum(len(cluster_elements) for cluster_elements in clusters.values())

        if ignoreUnknown:
            unknown_keys = [unknown, "[mixed]"]
            self.num_unknown = len([label for label in self.groundtruth.values() if label in unknown_keys])
            filtered_clusters = {
                label: [element for element in cluster_elements if self.groundtruth[element] not in unknown_keys]
                for label, cluster_elements in clusters.items()
            }
            clusters = {
                label: filtered_elements for label, filtered_elements in filtered_clusters.items()
                if len(filtered_elements) > 0
            }
            groundtruth = {
                segment: label for segment, label in self.groundtruth.items() if label not in unknown_keys
            }
        else:
            groundtruth = self.groundtruth
            self.num_unknown = "n/a"

        noise = []
        noise_key = 'Noise' if 'Noise' in clusters else -1 if -1 in clusters else None
        if noise_key is not None:
            noise = clusters[noise_key]
            clusters = {key: value for key, value in clusters.items() if key != noise_key}  # remove the noise
        self.num_noise = len(noise)

        type_counts_overall = Counter(groundtruth.values())
        # number of types per cluster
        cluster_type_frequencies = [
            Counter([groundtruth[element] for element in cluster_elements])
            for cluster_elements in clusters.values()
        ]
        noise_type_counts = Counter([groundtruth[element] for element in noise])

        self.true_and_false_positives = sum(binom(len(cluster_elements), 2) for cluster_elements in clusters.values())
        self.true_positives = sum(
            binom(type_count, 2)
            for cluster_type_counts in cluster_type_frequencies
            for type_count in cluster_type_counts.values()
        )
        self.true_and_false_negatives = (
            sum(
                pair_sizes[0] * pair_sizes[1]
                for pair_sizes in combinations(
                    (len(group) for group in chain.from_iterable([clusters.values(), [noise]])), 2
                )
            )
            + sum(binom(noise_type_counts[type_name], 2) for type_name in noise_type_counts)
        )

        self.false_negatives = (
            sum(
                (type_total - cluster_type_counts[type_name]) * cluster_type_counts[type_name]
                for cluster_type_counts in cluster_type_frequencies
                for type_name, type_total in type_counts_overall.items() if type_name in cluster_type_counts
            ) // 2
            + sum(
                binom(noise_type_counts[type_name], 2)
                + ((type_total - noise_type_counts[type_name]) * noise_type_counts[type_name]) // 2
                for type_name, type_total in type_counts_overall.items() if type_name in noise_type_counts
            )
        )

        return {
            'tp': self.true_positives,
            'tpfp': self.true_and_false_positives,
            'fn': self.false_negatives,
            'tnfn': self.true_and_false_negatives,
            'precision': self.precision,
            'recall': self.recall,
            'numNoise': self.num_noise,
            'numUnknown': self.num_unknown,
            'segTotal': self.total_segments,
            'segUniqu': self.unique_segments,
        }

    def write(self, clusters: Dict[Hashable, List[Element]], runtitle: Union[str, Dict] = None, ignoreUnknown=True):
        """
        Write the report with the combinatorial cluster statistics for the given clusters to the file system.

        :param clusters: Clusters to generate the report for.
        :param runtitle: Title by which this analysis can be identified.
        :param ignoreUnknown: Whether to ignore unknown groundtruth labels.
        """
        self.calculate(clusters, ignoreUnknown=ignoreUnknown)
        return self.export_csv(path=None, runtitle=runtitle)

    def _write_csv(self, runtitle: Union[str, Dict] = None, path: Optional[str] = None) -> str:
        """Add the report to the appropriate CSV. Appends rows, if the CSV already exists."""
        outfile = path if path is not None else join(self.report_path, self.stats_file + ".csv")
        outdir = os.path.dirname(os.path.abspath(outfile))
        if not os.path.exists(outdir):
            os.makedirs(outdir, exist_ok=True)

        self._print_message(outfile)

        headers = ['trace', 'true positives', 'false positives', 'false negatives', 'true negatives',
                   'precision', 'recall', 'noise', 'unknown', 'total segs', 'unique segs']
        if runtitle is not None:
            inference_cols = IndividualClusterReport.inference_columns(runtitle)
            headers = list(inference_cols.keys()) + headers
            inference_params = list(inference_cols.values())
        else:
            headers = ['run_title'] + headers
            inference_params = ['']

        row = [*inference_params,
               self.pcap.pcapstrippedname if isinstance(self.pcap, StartupFilecheck) else self.pcap,
               self.true_positives,
               self.true_and_false_positives - self.true_positives,
               self.false_negatives,
               self.true_and_false_negatives - self.false_negatives,
               self.precision,
               self.recall,
               self.num_noise,
               self.num_unknown,
               self.total_segments,
               self.unique_segments]

        write_header = not os.path.exists(outfile)
        with open(outfile, 'a', newline='') as csv_file:
            csv_writer = csv.writer(csv_file)
            if write_header:
                csv_writer.writerow(headers)
            csv_writer.writerow(row)
        return outfile


def plot_multi_segment_lines(segmentGroups: List[Tuple[str, List[Tuple[str, TypedSegment]]]],
                          specimens: SpecimenLoader, pagetitle=None, colorPerLabel=False,
                          typeDict: Dict[str, List[MessageSegment]] = None,
                          isInteractive=False, report_folder: Optional[str] = None,
                          runtitle: Optional[Union[str, Dict]] = None,
                          report: Optional[IndividualClusterReport] = None):
    """
    This is a not awfully important helper function saving the writing of a few lines of code.

    :param segmentGroups: Groups of clusters of segments that should be plotted.
    :param specimens: Specimen object to link the plot to the source trace.
    :param pagetitle: Title to include in the plot name.
    :param colorPerLabel: Flag to select whether segments should be colored accorrding to their label.
    :param typeDict: dict of types (str-keys: list of segments) present in the segmentGroups
    :param isInteractive: Use a interactive windows or write to file.
    :param report_folder: Optional output directory for plots and cluster statistics CSVs.
    :param runtitle: Optional structured metadata dict (or string) for IndividualClusterReport; defaults to pagetitle.
    :param report: Optional precomputed IndividualClusterReport whose ``precision_recall_list`` is used
        to annotate each subplot without implicitly writing a report CSV.
    """
    from nemere.visualization.multiPlotter import MultiMessagePlotter

    multi_plotter = MultiMessagePlotter(specimens, pagetitle, len(segmentGroups), isInteractive=isInteractive)
    multi_plotter.plot_multi_segment_lines(segmentGroups, colorPerLabel)

    if report is None and typeDict:
        # mapping from each segment in typeDict to the corresponding cluster and true type,
        # considering representative templates
        groundtruth = {
            segment: field_type
            for field_type, type_segments in typeDict.items()
            for segment in type_segments
        }
        clusters = defaultdict(list)
        for label, segment_list in segmentGroups:
            for _type_label, segment in segment_list:
                if isinstance(segment, Template):
                    clusters[label].extend(segment.base_segments)
                else:
                    clusters[label].append(segment)

        # calculate conciseness, correctness = precision, and recall
        report = IndividualClusterReport(
            groundtruth, splitext(basename(specimens.pcap_file_name))[0], reportPath=report_folder
        )
        report.write(clusters, runtitle if runtitle is not None else pagetitle)

    if report is not None and report.precision_recall_list:
        multi_plotter.text_in_each_ax([
            "precision = {:.2f}\nrecall = {:.2f}".format(precision_recall_entry[2], precision_recall_entry[3])
            if precision_recall_entry else None
            for precision_recall_entry in report.precision_recall_list
        ])

    if report_folder is not None:
        os.makedirs(report_folder, exist_ok=True)
    multi_plotter.write_or_show_figure(plotfolder=report_folder)
    del multi_plotter


class SegmentClusterReport(ClusteringReport):
    """Clustered elements report for field type clustering with available ground truth to compare to."""
    stats_file = "segmentclusters"

    def __init__(self, pcap: Union[str, StartupFilecheck], reportPath: str = None):
        super().__init__(None, pcap, reportPath)
        self.clusters = None

    def calculate(self, clusters: Dict[str, Union[MessageSegment, Template]]):
        """Store clusters for reporting without disk I/O."""
        self.clusters = clusters
        return self.clusters

    def export_csv(self, path: Optional[str] = None, runtitle: Union[str, Dict] = None) -> str:
        return self._write_csv(runtitle=runtitle, path=path)

    def write(self, clusters: Dict[str, Union[MessageSegment, Template]], runtitle: Union[str, Dict] = None):
        """
        Write the report with the cluster statistics for the given clusters to the file system.

        :param clusters: Clusters to generate the report for.
        :param runtitle: Title by which this analysis can be identified.
        """
        self.calculate(clusters)
        return self.export_csv(path=None, runtitle=runtitle)

    def _write_csv(self, runtitle: Union[str, Dict] = None, path: Optional[str] = None) -> str:
        outfile = path if path is not None else self._build_out_filename(runtitle)
        outdir = os.path.dirname(os.path.abspath(outfile))
        if not os.path.exists(outdir):
            os.makedirs(outdir, exist_ok=True)

        self._print_message(outfile)

        with open(outfile, "a", newline='') as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["Cluster", "Hex", "Bytes", "occurrence"])
            if self.clusters:
                for cluster_label, segments in self.clusters.items():
                    csv_writer.writerows({
                        (
                            cluster_label, segment.bytes.hex(), segment.bytes,
                            1 if not isinstance(segment, Template) else len(segment.base_segments)
                        )
                        for segment in segments
                    })
        return outfile

    def _print_message(self, outfile: str):
        """Print a user notification about whats happening."""
        write_mode_label = "Append" if os.path.exists(outfile) else "Write"
        print(f'{write_mode_label} field type cluster elements to {outfile}...')

    def _build_out_filename(self, runtitle: Union[str, Dict] = None):
        if isinstance(runtitle, dict):
            title_slug = "-".join(val for val in ClusteringReport.inference_columns(runtitle).values() if val)
        else:
            title_slug = runtitle

        return join(self.report_path, self.stats_file + (
            "-" + title_slug if title_slug else ""
        ) + "-" + (
            self.pcap.pcapstrippedname if isinstance(self.pcap, StartupFilecheck) else self.pcap
        ) + ".csv")


class SegmentClusterGroundtruthReport(SegmentClusterReport):
    """Clustered elements report for field type clustering with available ground truth to compare to."""
    stats_file = "segmentclusters"

    def __init__(self, comparator: MessageComparator, segments: List[AbstractSegment],
                 pcap: Union[str, StartupFilecheck], reportPath: str = None):
        """
        :param comparator: The comparator providing the ground truth
        :param segments: List of segments to write statistics for
        :param pcap: The filename or StartupFilecheck object pointing to the pcap
        :param reportPath: If None, automatically determine a path in the report folder using pcap.report_full_path
            if available else the globally defined reportFolder
        """
        self._comparator = comparator
        self._segments = segments
        self._typed_match_segments, self._typed_match_templates = self._match_segments()
        reportPath = reportPath if reportPath is not None else pcap.report_full_path \
            if isinstance(pcap, StartupFilecheck) else reportFolder
        super().__init__(pcap, reportPath)
        self.groundtruth = {
            raw_segment: typed_match[1].fieldtype if typed_match[0] > 0.5 else unknown
            for raw_segment, typed_match in self.typed_match_templates.items()
        }

    def calculate(self, clusters: Dict[str, Union[MessageSegment, Template]]):
        """Store clusters for reporting without disk I/O."""
        self.clusters = clusters
        return self.clusters

    def export_csv(self, path: Optional[str] = None, runtitle: Union[str, Dict] = None) -> str:
        return self._write_csv(runtitle=runtitle, path=path)

    def write(self, clusters: Dict[str, Union[MessageSegment, Template]], runtitle: Union[str, Dict] = None):
        """
        Write the report with the cluster statistics for the given clusters to the file system.

        :param clusters: Clusters to generate the report for.
        :param runtitle: Title by which this analysis can be identified.
        """
        self.calculate(clusters)
        return self.export_csv(path=None, runtitle=runtitle)

    def _write_csv(self, runtitle: Union[str, Dict] = None, path: Optional[str] = None) -> str:
        """Add the report to the appropriate CSV. Appends rows, if the CSV already exists."""
        outfile = path if path is not None else self._build_out_filename(runtitle)
        outdir = os.path.dirname(os.path.abspath(outfile))
        if not os.path.exists(outdir):
            os.makedirs(outdir, exist_ok=True)

        self._print_message(outfile)

        typed_match_templates = self.typed_match_templates

        with open(outfile, "a", newline='') as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["Cluster", "Hex", "Bytes", "occurrence", "Data Type", "Overlap",
                                 "| Field Name (Example)", "rStart", "rEnd"])
            if self.clusters:
                for cluster_label, segments in self.clusters.items():
                    csv_writer.writerows({
                        (
                            cluster_label, segment.bytes.hex(), segment.bytes,
                            len(segment.base_segments) if isinstance(segment, Template) else 1,
                            typed_match_templates[segment][1].fieldtype
                            if seg_is_typed(typed_match_templates[segment][1]) else unknown,
                            typed_match_templates[segment][0],
                            self._comparator.lookup_field(
                                typed_match_templates[segment][1].base_segments[0]
                                if isinstance(typed_match_templates[segment][1], Template)
                                else typed_match_templates[segment][1]
                            )[1],
                            *self.relative_offsets(segment)
                        ) for segment in segments
                    })
        return outfile

    @staticmethod
    def seg_is_typed(someSegment):
        return seg_is_typed(someSegment)

    def relative_offsets(self, inferred_segment):
        """(Matched templates have offsets and lengths identical to inferred_segment and not the true one.)"""
        inferred_segment = (
            inferred_segment.base_segments[0] if isinstance(inferred_segment, Template) else inferred_segment
        )
        overlap_ratio, overlap_index, overlap_start, overlap_end = self._comparator.field_overlap(inferred_segment)
        return inferred_segment.offset - overlap_start, inferred_segment.next_offset - overlap_end

    def _match_segments(self):
        # mark segment matches with > 50% overlap with the prevalent true data type for the nearest boundaries.
        # list of tuples of overlap ratio ("intensity of match") and segment
        typed_match_segments = dict()
        typed_match_templates = dict()
        for segment in self._segments:
            # create typed segments/templates per cluster to get the inferred assignment
            if isinstance(segment, MessageSegment):
                typed_match_segments[segment] = self._comparator.segment_to_typed(segment)
                typed_match_templates[segment] = self._comparator.segment_to_typed(segment)
            elif isinstance(segment, Template):
                typed_base_segments = [
                    self._comparator.segment_to_typed(base_segment) for base_segment in segment.base_segments
                ]
                typed_match_segments.update({
                    base_segment: typed_segment
                    for base_segment, typed_segment in zip(segment.base_segments, typed_base_segments)
                })
                if any(not isinstance(base_segment, TypedSegment) for _ratio, base_segment in typed_base_segments):
                    typed_match_templates[segment] = (-1.0, segment)
                    # we have no info about this segment's gt
                    continue

                type_ratios = defaultdict(list)
                for ratio, base_segment in typed_base_segments:
                    type_ratios[base_segment.fieldtype].append(ratio)
                # currently we need this only if there is only one matching type, but "for future use" calc all means.
                mean_ratios = {field_type: numpy.mean(ratios) for field_type, ratios in type_ratios.items()}
                sorted_field_types = sorted(type_ratios.keys(), key=lambda field_type: -mean_ratios[field_type])
                matching_type = sorted_field_types[0]

                if len(type_ratios) > 1:
                    typed_match_templates[segment] = (0.0, segment)
                else:
                    typed_match_templates[segment] = (
                        float(mean_ratios[matching_type]),
                        TypedTemplate(
                            segment.values,
                            [typed_segment for _, typed_segment in typed_base_segments],
                            segment._method,
                        ),
                    )
        return typed_match_segments, typed_match_templates

    @property
    def typed_match_segs(self):
        return self._typed_match_segments

    @property
    def typed_match_templates(self):
        return self._typed_match_templates
