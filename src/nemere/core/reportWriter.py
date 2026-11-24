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
    fmsmin, fmsmean, fmsmax, fmsmedian, fmsstd = \
        numpy.min(scores), numpy.mean(scores), numpy.max(scores), numpy.median(scores), numpy.std(scores)
    # get quality key closest to mean
    fmsmeankey = 1
    if len(scores) > 2:
        for b,a in zip(scores[:-1], scores[1:]):
            if a < fmsmean:
                continue
            fmsmeankey = b if fmsmean - b < a - fmsmean else a
            break
    return float(fmsmin), float(fmsmeankey), float(fmsmax), float(fmsmedian), float(fmsstd)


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
    exactcount = 0
    offbyonecount = 0
    offbymorecount = 0
    trueboundcount = 0
    for fms in quality:  # type: FormatMatchScore
        exactcount += fms.exact_count
        offbyonecount += sum(1 for truf, inff in fms.near_matches.items() if abs(truf - inff) == 1)
        offbymorecount += sum(1 for truf, inff in fms.near_matches.items() if abs(truf - inff) > 1)
        if fms.true_count is not None:
            trueboundcount += fms.true_count
    return exactcount, offbyonecount, offbymorecount, trueboundcount


def map_qualities_to_messages(
    m2q: Dict[AbstractMessage, FormatMatchScore],
) -> Dict[float, List[AbstractMessage]]:
    """
    Create a mapping from FMS values (rounded to 3 decimals) to messages with that score.

    :param m2q: A mapping of Messages to their FormatMatchScore objects.
    :return: A mapping of rounded FMS scores to lists of messages.
    """
    q2m: Dict[float, List[AbstractMessage]] = {}
    for q in m2q.values():
        qkey = round(q.score, 3)
        q2m.setdefault(qkey, []).append(q.message)
    return q2m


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

    message2quality = DissectorMatcher.symbol_list_fms(comparator, symbols_from_segments(segmented_messages))
    write_report(message2quality, runtime, comparator, inference_title, folder)
    exactcount, offbyonecount, offbymorecount, trueboundcount = count_matches(message2quality.values())
    minmeanmax = get_min_mean_max_fms([round(q.score, 3) for q in message2quality.values()])
    print(label)
    print("  (min, mean, max): ", *minmeanmax)
    print("near matches")
    print("  off-by-one:", offbyonecount)
    print("  off-by-more:", offbymorecount)
    print("exact matches:", exactcount)
    print("true field bounds:", trueboundcount)
    return message2quality


def write_subcluster_overview(
    collected_subclusters: Sequence[Any],
    dc: Any,
    report_folder: str,
    trace_name: str,
    relevant_subclusters: Optional[Sequence[int]] = None,
    include_non_pca: bool = False,
) -> str:
    """
    Write ``subcluster-overview.csv`` summarizing PCA subclusters (and optionally
    non-PCA FieldTypeContext subclusters).

    :param collected_subclusters: Collected RelocatePCA / FieldTypeContext objects from refinement.
    :param dc: DistanceCalculator used to compute internal cluster dissimilarities.
    :param report_folder: Target directory for the CSV file.
    :param trace_name: Stripped trace name recorded in the first column.
    :param relevant_subclusters: Indices of relevant RelocatePCA subclusters. When omitted,
        ``isinstance(sc, RelocatePCA)`` is used as the ``interesting`` flag.
    :param include_non_pca: If True, also include non-RelocatePCA FieldTypeContext entries.
    :return: Path to the written CSV file.
    """
    from nemere.inference.formatRefinement import RelocatePCA
    from nemere.inference.segmentHandler import is_extended_char_seq

    sco_header = [
        "trace", "cluster label", "cluster size", "max segment length",
        "interesting", "length diff", "# unique", "is char",
        "min dissimilarity", "max dissimilarity", "mean dissimilarity",
    ]
    fn = join(report_folder, "subcluster-overview.csv")

    entries = (
        list(collected_subclusters)
        if include_non_pca
        else [sc for sc in collected_subclusters if isinstance(sc, RelocatePCA)]
    )

    relevant_set = set(relevant_subclusters) if relevant_subclusters is not None else None
    for cid, sc in enumerate(entries):
        segment_context = sc.similar_segments if isinstance(sc, RelocatePCA) else sc
        bslen = {bs.length for bs in segment_context.base_segments}
        lendiff = max(bslen) - min(bslen)
        uniqvals = {bs.bytes for bs in segment_context.base_segments}
        intern_dis = [dis for dis, _idx in segment_context.distances_to_mixed_length(dc)]
        ischar = (
            sum(is_extended_char_seq(seg.bytes) for seg in segment_context.base_segments)
            > 0.5 * len(segment_context.base_segments)
        )
        interesting = (cid in relevant_set) if relevant_set is not None else isinstance(sc, RelocatePCA)

        writeheader = not exists(fn)
        with open(fn, "a", newline="") as segfile:
            segcsv = csv.writer(segfile)
            if writeheader:
                segcsv.writerow(sco_header)
            segcsv.writerow([
                trace_name,
                segment_context.fieldtype,
                len(segment_context.base_segments),
                segment_context.length,
                repr(interesting),
                lendiff,
                len(uniqvals),
                ischar,
                min(intern_dis) if intern_dis else 0,
                max(intern_dis) if intern_dis else 0,
                numpy.mean(intern_dis) if intern_dis else 0,
            ])
    return fn


def write_segment_clusters_csv(
    collected_subclusters: Sequence[Any],
    report_folder: str,
    trace_name: str,
) -> str:
    """
    Write ``segmentclusters-<trace_name>.csv`` listing unique segment hex/bytes per collected subcluster.
    """
    from nemere.inference.formatRefinement import RelocatePCA

    fn = join(report_folder, f"segmentclusters-{trace_name}.csv")
    with open(fn, "a", newline="") as segfile:
        segcsv = csv.writer(segfile)
        for sc in collected_subclusters:
            segment_context = sc.similar_segments if isinstance(sc, RelocatePCA) else sc
            segcsv.writerows([
                [],
                ["# Cluster", segment_context.fieldtype, "Segments", len(segment_context.base_segments)],
                ["-" * 10] * 4,
            ])
            segcsv.writerows(
                {(seg.bytes.hex(), seg.bytes) for seg in segment_context.base_segments}
            )
    return fn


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
    fn = f'FormatMatchMetrics_{inferenceTitle}.csv' if withTitle else 'FormatMatchMetrics.csv'
    with open(os.path.join(folder, fn), 'w') as csvfile:
        fmmcsv = csv.writer(csvfile)
        fmmcsv.writerow(["Message", "Score", 'I', 'M', 'N', 'S', 'MG', 'SP'])
        fmmcsv.writerows( [
            (message.data.hex(), fms.score,
             fms.inferred_count, fms.exact_count, fms.near_count, fms.specificy, fms.match_gain, fms.specificy_penalty)
            for message, fms in formatmatchmetrics.items()] )

    scoreStats = calc_score_stats([q.score for q in formatmatchmetrics.values()])
    matchCounts = count_matches(formatmatchmetrics.values())

    fn = os.path.join(folder, 'ScoreStatistics.csv')
    writeHeader = not exists(fn)
    with open(fn, 'a') as csvfile:
        fmmcsv = csv.writer(csvfile)
        if writeHeader:
            fmmcsv.writerow(["inference", "min", "mean", "max", "median", "std",
                             "exactcount", "offbyonecount", "offbymorecount", "trueboundcount", "runtime"])
        fmmcsv.writerow( [ inferenceTitle,
                           *scoreStats, *matchCounts,
                           runtime] )

    # write Symbols to csvs
    if all(isinstance(quality.symbol, Symbol) or quality.symbol is None for quality in formatmatchmetrics.values()):
        multipleSymbolCSVs = False  # Has no effect if not using Netzob Symbols
        if multipleSymbolCSVs:
            for cnt, symbol in enumerate(  # by the set comprehension,
                    { quality.symbol  # remove identical symbols due to multiple formats
                    for quality
                    in formatmatchmetrics.values() } ):
                fileNameS = 'Symbol_{:s}_{:d}'.format(symbol.name, cnt)
                with open(os.path.join(folder, fileNameS + '.csv'), 'w') as csvfile:
                    symbolcsv = csv.writer(csvfile)
                    symbolcsv.writerow([field.name for field in symbol.fields])
                    symbolcsv.writerows([val.hex() for val in msg] for msg in symbol.get_cells())
        else:
            fileNameS = f'Symbols_{inferenceTitle}' if withTitle else 'Symbols'
            with open(os.path.join(folder, fileNameS + '.csv'), 'w') as csvfile:
                symbolcsv = csv.writer(csvfile)
                msgcells = chain.from_iterable([sym.get_cells() for sym in  # unique symbols by set
                    {fms.symbol for fms in formatmatchmetrics.values()} if sym is not None])
                symbolcsv.writerows(
                    [val.hex() for val in msg] for msg in msgcells
                )
    elif all(isinstance(quality.symbol, Sequence) for quality in formatmatchmetrics.values()):
        if all(isinstance(segment, int) for quality in formatmatchmetrics.values() for segment in quality.symbol):
            # in case we have inferred field bounds (0, ..., n-1) in symbol
            fileNameS = f'Symbols_{inferenceTitle}' if withTitle else 'Symbols'
            with open(os.path.join(folder, fileNameS + '.csv'), 'w') as csvfile:
                symbolcsv = csv.writer(csvfile)
                msgcells = [ [fms.message.data[offstart:offend].hex() for offstart,offend
                              in zip(fms.symbol[:-1], fms.symbol[0])] for fms in formatmatchmetrics.values()]
                symbolcsv.writerows(msgcells)
        elif all(isinstance(segment, MessageSegment) for quality
                 in formatmatchmetrics.values() for segment in quality.symbol):
            # in case we have segment objects in symbol
            fileNameS = f'Symbols_{inferenceTitle}' if withTitle else 'Symbols'
            with open(os.path.join(folder, fileNameS + '.csv'), 'w') as csvfile:
                symbolcsv = csv.writer(csvfile)
                msgcells = [[seg.bytes.hex() for seg in fms.symbol] for fms in formatmatchmetrics.values()]
                symbolcsv.writerows(msgcells)
        else:
            print("Inconsistent inference information for reporting. Omitting symbol writing.")
    else:
        print("No Symbols of inference information found for reporting. Omitting symbol writing.")

    # # write tshark-dissection to csv
    # # currently only unique formats. For a specific trace a baseline could be determined
    # # by a one time run of per ParsedMessage
    # with open(os.path.join(reportFolder, 'tshark-dissections.csv'), 'w') as csvfile:
    #     formatscsv = csv.writer(csvfile)
    #     revmsg = {l2m: l5m for l5m, l2m in specimens.messagePool.items()}  # get L5 messages for the L2 in tformats
    #     formatscsv.writerows([(revmsg[l2m].data.hex(), f) for l2m, f in tformats.items()])

    # FMS : Symbol (we just need one example for each score, so we do not care overwriting multiple identical ones)
    score2symbol = {fms.score: fms.symbol for fms in formatmatchmetrics.values() if fms.symbol is not None}
    if scoreStats[1] in score2symbol.keys():
        # symsMinMeanMax = [score2symbol[mmm] for mmm in scoreStats[:3]]
        # add some context symbols
        scoreSorted = sorted(score2symbol.keys())
        meanI = scoreSorted.index(scoreStats[1])
        scoreSelect = scoreSorted[-3:][::-1] + scoreSorted[meanI:meanI+3][::-1] + scoreSorted[:3][::-1]
        symsMinMeanMax = [score2symbol[mmm] for mmm in scoreSelect]
        tikzcode = None
        if all(isinstance(mmm, Symbol) for mmm in symsMinMeanMax):
            tikzcode = "FMS values: " + ", ".join(f"{fms:0.2f}" for fms in scoreSelect) + "\n\n"
            tikzcode += comparator.tprint_interleaved(symsMinMeanMax)
        elif all(isinstance(mmm, Sequence) for mmm in symsMinMeanMax) \
                and all(isinstance(seg, MessageSegment) for mmm in symsMinMeanMax for seg in mmm):
            tikzcode = "FMS values: " + ", ".join(f"{fms:0.2f}" for fms in scoreSelect) + "\n\n"
            cprinter = ComparingPrinter(comparator, symsMinMeanMax)
            tikzcode += cprinter.to_tikz()
        if tikzcode:
            # write Format Match Score and Metrics to csv
            fn = f'example-inference-minmeanmax_{inferenceTitle}.tikz' if withTitle else 'example-inference-minmeanmax.tikz'
            with open(join(folder, fn), 'w') as tikzfile:
                tikzfile.write(tikzcode)
        else:
            print("Inconsistent inference information. Cannot print examples.")
    else:
        print("No symbols in FMS given. Cannot print examples.")

    pcap_fn = None
    if comparator is not None and hasattr(comparator, "specimens") and hasattr(comparator.specimens, "pcap_file_name"):
        pcap_fn = comparator.specimens.pcap_file_name
    write_run_metadata(folder, pcap_fn, None, runtime)


def write_segmented_messages_to_csv(segmentsPerMsg: Sequence[Sequence[MessageSegment]], folder="reports"):
    """
    Write the given segmentation into a CSV file.

    :param segmentsPerMsg: List of messages as a list of segments
    :param folder: Folder to store the report to.
    """
    import csv
    fileNameS = 'SegmentedMessages'
    with open(os.path.join(folder, fileNameS + '.csv'), 'w') as csvfile:
        symbolcsv = csv.writer(csvfile)
        symbolcsv.writerows(
            [seg.bytes.hex() for seg in msg] for msg in segmentsPerMsg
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
    :param output_dir: Optional override directory (defaults to ``filechecker.reportFullPath``).
    """
    # select the messages to print by quality: three of around fmsmin, fmsmean, fmsmax each
    fmslist = [BaseDissectorMatcher(comparator, msg).calc_fms() for msg in segmentedMessages]
    fmsdict = {fms.score: fms for fms in fmslist}  # type: Dict[float, FormatMatchScore]
    scoreSorted = sorted(fmsdict.keys())
    if not scoreSorted:
        return
    fmsmin, fmsmean, fmsmax, fmsmedian, fmsstd = calc_score_stats(scoreSorted)
    meanI = min(range(len(scoreSorted)), key=lambda i: abs(scoreSorted[i] - fmsmean))
    scoreSelect = (
        scoreSorted[-3:] + scoreSorted[max(0, meanI - 1):meanI + 2] + scoreSorted[:3]
    )
    symsMinMeanMax = [fmsdict[mmm].message for mmm in scoreSelect]

    # visualization of segments from clusters in messages.
    cp = FieldtypeComparingPrinter(comparator, fTypeTemplates)
    tikzcode = cp.fieldtypes(symsMinMeanMax)
    # write tikz code to file
    target_dir = output_dir if output_dir is not None else filechecker.report_full_path
    os.makedirs(target_dir, exist_ok=True)
    with open(join(target_dir, 'example-messages-fieldtypes.tikz'), 'w') as tikzfile:
        tikzfile.write(tikzcode)


def write_semantic_type_hypotheses(cauldron: SegmentClusterCauldron, filechecker: StartupFilecheck,
                                output_dir: Optional[str] = None):
    """
    Write report with the semantic type hypothesis as CSV.

    :param cauldron: Clusters of of the inferred fields.
    :param filechecker: Filechecker to determine a suitable folder to write the file to.
    :param output_dir: Optional override directory (defaults to ``filechecker.reportFullPath``).
    """
    target_dir = output_dir if output_dir is not None else filechecker.report_full_path
    os.makedirs(target_dir, exist_ok=True)
    cauldron.regular_clusters.shape_stats(filechecker, output_dir=target_dir)
    semanticHeaders = ["regCluI", "Cluster Label", "semantic type"]
    semanticHypotheses = cauldron.regular_clusters.semantic_type_hypotheses()
    # print(tabulate([(i, cauldron.regularClusters.clusterLabel(i), h) for i, h in
    #                 semanticHypotheses.items()], headers=semanticHeaders))
    reportFile = join(target_dir, "semanticTypeHypotheses-" + filechecker.pcapstrippedname + ".csv")
    print("Write semantic type hypotheses to", reportFile)
    with open(reportFile, 'a', newline='') as csvfile:
        statisticscsv = csv.writer(csvfile)
        statisticscsv.writerow(semanticHeaders)
        statisticscsv.writerows([( i, cauldron.regular_clusters.cluster_label(i), h )
                                 for i, h in semanticHypotheses.items()])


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
        m = ClusteringReport._TOKEN_PARAM_RE.search(prefix)
        if m:
            tokenizer = prefix[:m.start()].strip("-")
            token_params = m.group(1).strip()
            rest = prefix[m.end():].strip("-")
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
        for tok in tokens:
            tok = tok.strip()
            if not tok:
                continue
            if ClusteringReport._CLUSTER_PARAM_TOKEN_RE.match(tok):
                param_parts.append(tok)
                continue
            matches = list(ClusteringReport._CLUSTER_PARAM_PAIR_RE.finditer(tok))
            if matches:
                param_parts.extend(m.group(0).strip() for m in matches)
                remainder = ClusteringReport._CLUSTER_PARAM_PAIR_RE.sub("", tok).strip()
                if remainder:
                    post_parts.extend(p for p in remainder.split() if p)
            else:
                post_parts.append(tok)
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
        parts = [p.strip() for p in cleaned.split("-") if p.strip()]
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

        infCols = OrderedDict()
        tokenrefine = inferenceParams.get("tokenizer") or ""
        token_params = inferenceParams.get("tokenParams")
        refinement = inferenceParams.get("refinement")
        if token_params:
            tokenrefine += "-" + str(token_params)
        if refinement:
            tokenrefine += "-" + str(refinement)
        infCols["tokenrefine"] = tokenrefine

        clusterer = inferenceParams.get("clusterer") or ""
        cluster_params = inferenceParams.get("clusterParams")
        infCols["clustering"] = f"{clusterer}-{cluster_params}" if cluster_params else clusterer

        post_process = inferenceParams.get("postProcess")
        infCols["postProcess"] = str(post_process) if post_process is not None else ""
        return infCols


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
        self._additionalColumns = OrderedDict()  # type: Dict[str, Dict[Hashable, Any]]

    def add_column(self, colData: Dict[Hashable, Any], header: str):
        """add data to a new column. colData contains the cluster label (or "Noise") to determine the row.
        The order of the columns in the table is the same as they were added here."""
        self._additionalColumns[header] = colData

    def calculate(self, clusters: Dict[Hashable, List[Element]]) -> List[Tuple]:
        """
        Perform statistical calculations (conciseness, precision, recall per cluster, noise stats)
        without triggering any disk I/O.

        :param clusters: Clusters to generate the report for.
        :return: precisionRecallList
        """
        numSegs = 0
        prList = []

        # handle noise
        noise = None
        noisekey = 'Noise' if 'Noise' in clusters else -1 if -1 in clusters else None
        if noisekey:
            self.has_noise = True
            prList.append(None)
            noise = clusters[noisekey]
            clusters = {k: v for k, v in clusters.items() if k != noisekey}  # remove the noise
        else:
            self.has_noise = False
            self.noise_types = None
            self.ratio_noise = None
            self.num_noise = None

        # cluster statistics
        numClusters = len(clusters)
        numTypesOverall = Counter(self.groundtruth.values())
        numTypes = len(numTypesOverall)
        self.conciseness = numClusters / numTypes if numTypes > 0 else 0.0
        for label, cluster in clusters.items():
            # we assume correct Tuples of MessageSegments with all objects in one Tuple originating from the same message
            typeFrequency = Counter([self.groundtruth[element] for element in cluster])
            mostFreqentType, numMFTinCluster = typeFrequency.most_common(1)[0]
            numSegsinCuster = len(cluster)
            numSegs += numSegsinCuster

            precision = numMFTinCluster / numSegsinCuster if numSegsinCuster > 0 else 0.0
            recall = numMFTinCluster / numTypesOverall[mostFreqentType] if numTypesOverall[mostFreqentType] > 0 else 0.0

            prList.append((label, mostFreqentType, precision, recall, numSegsinCuster))
        self.precision_recall_list = prList

        # noise statistics
        if noise:
            self.num_noise = len(noise)
            numSegs += self.num_noise
            self.ratio_noise = self.num_noise / numSegs if numSegs > 0 else 0.0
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

        headers = [ 'trace', 'conciseness', 'cluster_label', 'most_freq_type', 'precision', 'recall', 'cluster_size' ]
        if runtitle is not None:
            infCols = IndividualClusterReport.inference_columns(runtitle)
            headers = list(infCols.keys()) + headers
            infParams = list(infCols.values())
        else:
            headers = ['run_title'] + headers
            infParams = ['']
        headers += list(self._additionalColumns.keys())

        csvWriteHead = False if os.path.exists(outfile) else True
        with open(outfile, 'a', newline='') as csvfile:
            clStatscsv = csv.writer(csvfile)
            if csvWriteHead:
                clStatscsv.writerow(headers)
            if self.has_noise:
                additionalCells = [colData.get("Noise", "") for colData in self._additionalColumns.values()]
                clStatscsv.writerow([
                    *infParams,
                    self.pcap.pcapstrippedname if isinstance(self.pcap, StartupFilecheck) else self.pcap,
                    self.conciseness,
                    'NOISE', str(self.noise_types),
                    'ratio:', self.ratio_noise,
                    self.num_noise] + additionalCells)
            clStatscsv.writerows([
                [*infParams,
                 self.pcap.pcapstrippedname if isinstance(self.pcap, StartupFilecheck) else self.pcap,
                 self.conciseness, *pr]
                 + [colData.get(pr[0], "") for colData in self._additionalColumns.values()]
                 for pr in self.precision_recall_list if pr is not None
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
        self.tp, self.tpfp, self.fn, self.tnfn = [None] * 4
        self.num_noise, self.num_unknown, self.seg_total, self.seg_unique = [None] * 4

    @property
    def precision(self):
        if self.tp == 0:
            return 0.0
        return self.tp / self.tpfp if self.tpfp else 0.0

    @property
    def recall(self):
        if self.tp == 0:
            return 0.0
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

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

        self.seg_total = sum(
            sum(len(el.base_segments) if isinstance(el, Template) else 1 for el in cl)
            for cl in clusters.values())
        self.seg_unique = sum(len(cl) for cl in clusters.values())

        if ignoreUnknown:
            unknownKeys = [unknown, "[mixed]"]
            self.num_unknown = len([gt for gt in self.groundtruth.values() if gt in unknownKeys])
            clustersTemp = {lab: [el for el in clu if self.groundtruth[el] not in unknownKeys] for lab, clu in
                            clusters.items()}
            clusters = {lab: elist for lab, elist in clustersTemp.items() if len(elist) > 0}
            groundtruth = {sg: gt for sg, gt in self.groundtruth.items() if gt not in unknownKeys}
        else:
            groundtruth = self.groundtruth
            self.num_unknown = "n/a"

        noise = []
        noisekey = 'Noise' if 'Noise' in clusters else -1 if -1 in clusters else None
        if noisekey is not None:
            noise = clusters[noisekey]
            clusters = {k: v for k, v in clusters.items() if k != noisekey}  # remove the noise
        self.num_noise = len(noise)

        numTypesOverall = Counter(groundtruth.values())
        # number of types per cluster
        typeFrequencies = [Counter([groundtruth[element] for element in c])
                           for c in clusters.values()]
        noiseTypes = Counter([groundtruth[element] for element in noise])

        self.tpfp = sum(binom(len(c), 2) for c in clusters.values())
        self.tp = sum(binom(t, 2) for c in typeFrequencies for t in c.values())
        self.tnfn = sum(map(lambda n: n[0] * n[1], combinations(
            (len(c) for c in chain.from_iterable([clusters.values(), [noise]])), 2))) + \
               sum(binom(noiseTypes[typeName], 2) for typeName, typeTotal in noiseTypes.items())

        self.fn = sum(((typeTotal - typeCluster[typeName]) * typeCluster[typeName]
                  for typeCluster in typeFrequencies
                  for typeName, typeTotal in numTypesOverall.items() if typeName in typeCluster)) // 2 + \
             sum((binom(noiseTypes[typeName], 2) +
                  (
                          (typeTotal - noiseTypes[typeName]) * noiseTypes[typeName]
                  ) // 2
                  for typeName, typeTotal in numTypesOverall.items() if typeName in noiseTypes))

        return {
            'tp': self.tp,
            'tpfp': self.tpfp,
            'fn': self.fn,
            'tnfn': self.tnfn,
            'precision': self.precision,
            'recall': self.recall,
            'numNoise': self.num_noise,
            'numUnknown': self.num_unknown,
            'segTotal': self.seg_total,
            'segUniqu': self.seg_unique,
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

        headers = [ 'trace', 'true positives', 'false positives', 'false negatives', 'true negatives',
                'precision', 'recall', 'noise', 'unknown', 'total segs', 'unique segs' ]
        if runtitle is not None:
            infCols = IndividualClusterReport.inference_columns(runtitle)
            headers = list(infCols.keys()) + headers
            infParams = list(infCols.values())
        else:
            headers = ['run_title'] + headers
            infParams = ['']

        row = [*infParams,
               self.pcap.pcapstrippedname if isinstance(self.pcap, StartupFilecheck) else self.pcap,
               self.tp,
               self.tpfp - self.tp,
               self.fn,
               self.tnfn - self.fn,
               self.precision,
               self.recall,
               self.num_noise,
               self.num_unknown,
               self.seg_total,
               self.seg_unique]

        csvWriteHead = False if os.path.exists(outfile) else True
        with open(outfile, 'a', newline='') as csvfile:
            clStatscsv = csv.writer(csvfile)
            if csvWriteHead:
                clStatscsv.writerow(headers)
            clStatscsv.writerow(row)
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
    :param report: Optional precomputed IndividualClusterReport whose ``precisionRecallList`` is used
        to annotate each subplot without implicitly writing a report CSV.
    """
    from nemere.visualization.multiPlotter import MultiMessagePlotter

    mmp = MultiMessagePlotter(specimens, pagetitle, len(segmentGroups), isInteractive=isInteractive)
    mmp.plot_multi_segment_lines(segmentGroups, colorPerLabel)

    if report is None and typeDict:
        # mapping from each segment in typeDict to the corresponding cluster and true type,
        # considering representative templates
        groundtruth = {seg: ft for ft, segs in typeDict.items() for seg in segs}
        clusters = defaultdict(list)
        for label, segList in segmentGroups:
            for tl, seg in segList:
                if isinstance(seg, Template):
                    clusters[label].extend(seg.base_segments)
                else:
                    clusters[label].append(seg)

        # calculate conciseness, correctness = precision, and recall
        report = IndividualClusterReport(
            groundtruth, splitext(basename(specimens.pcap_file_name))[0], reportPath=report_folder
        )
        report.write(clusters, runtitle if runtitle is not None else pagetitle)

    if report is not None and report.precision_recall_list:
        mmp.text_in_each_ax(["precision = {:.2f}\n"  # correctness
                          "recall = {:.2f}".format(pr[2], pr[3]) if pr else None for pr in report.precision_recall_list])

    if report_folder is not None:
        os.makedirs(report_folder, exist_ok=True)
    mmp.write_or_show_figure(plotfolder=report_folder)
    del mmp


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

        with open(outfile, "a", newline='') as segfile:
            segcsv = csv.writer(segfile)
            segcsv.writerow(["Cluster", "Hex", "Bytes", "occurrence"])
            if self.clusters:
                for cLabel, segments in self.clusters.items():
                    segcsv.writerows({
                        (cLabel, seg.bytes.hex(), seg.bytes, 1 if not isinstance(seg, Template) else len(seg.base_segments))
                        for seg in segments
                    })
        return outfile

    def _print_message(self, outfile: str):
        """Print a user notification about whats happening."""
        wora = "Append" if os.path.exists(outfile) else "Write"
        print(f'{wora} field type cluster elements to {outfile}...')

    def _build_out_filename(self, runtitle: Union[str, Dict] = None):
        if isinstance(runtitle, dict):
            title_slug = "-".join(v for v in ClusteringReport.inference_columns(runtitle).values() if v)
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
        :param reportPath: If None, automatically determine a path in the report folder using pcap.reportFullPath
            if available else the globally defined reportFolder
        """
        self._comparator = comparator
        self._segments = segments
        self._typedMatchSegs, self._typedMatchTemplates = self._match_segments()
        reportPath = reportPath if reportPath is not None else pcap.report_full_path \
            if isinstance(pcap, StartupFilecheck) else reportFolder
        super().__init__(pcap, reportPath)
        self.groundtruth = {rawSeg: typSeg[1].fieldtype if typSeg[0] > 0.5 else unknown
                            for rawSeg, typSeg in self.typed_match_templates.items()}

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

        typedMatchTemplates = self.typed_match_templates

        with open(outfile, "a", newline='') as segfile:
            segcsv = csv.writer(segfile)
            segcsv.writerow(["Cluster", "Hex", "Bytes", "occurrence", "Data Type", "Overlap",
                             "| Field Name (Example)", "rStart", "rEnd"])
            if self.clusters:
                for cLabel, segments in self.clusters.items():
                    segcsv.writerows({
                        (
                            cLabel, seg.bytes.hex(), seg.bytes,
                            len(seg.base_segments) if isinstance(seg, Template) else 1,
                            typedMatchTemplates[seg][1].fieldtype if seg_is_typed(typedMatchTemplates[seg][1]) else unknown,
                            typedMatchTemplates[seg][0],
                            self._comparator.lookup_field(
                                typedMatchTemplates[seg][1].base_segments[0] if isinstance(typedMatchTemplates[seg][1],
                                                                                          Template)
                                else typedMatchTemplates[seg][1])[1],
                            *self.relative_offsets(seg)
                        ) for seg in segments
                    })
        return outfile

    @staticmethod
    def seg_is_typed(someSegment):
        return seg_is_typed(someSegment)

    def relative_offsets(self, infSegment):
        """(Matched templates have offsets and lengths identical to seg (inferred) and not the true one.)"""
        infSegment = infSegment.base_segments[0] if isinstance(infSegment, Template) else infSegment
        overlapRatio, overlapIndex, overlapStart, overlapEnd = self._comparator.field_overlap(infSegment)
        return infSegment.offset - overlapStart, infSegment.next_offset - overlapEnd

    def _match_segments(self):
        # mark segment matches with > 50% overlap with the prevalent true data type for the nearest boundaries.
        # list of tuples of overlap ratio ("intensity of match") and segment
        typedMatchSegs = dict()
        typedMatchTemplates = dict()
        for seg in self._segments:
            # create typed segments/templates per cluster to get the inferred assignment
            if isinstance(seg, MessageSegment):
                typedMatchSegs[seg] = self._comparator.segment_to_typed(seg)
                typedMatchTemplates[seg] = self._comparator.segment_to_typed(seg)
            elif isinstance(seg, Template):
                typedBaseSegments = [self._comparator.segment_to_typed(bs) for bs in seg.base_segments]
                typedMatchSegs.update({bs: ts for bs, ts in zip(seg.base_segments, typedBaseSegments)})
                if any(not isinstance(baseS, TypedSegment) for ratio, baseS in typedBaseSegments):
                    typedMatchTemplates[seg] = (-1.0, seg)
                    # we have no info about this segment's gt
                    continue

                typeRatios = defaultdict(list)
                for ratio, baseS in typedBaseSegments:
                    typeRatios[baseS.fieldtype].append(ratio)
                # currently we need this only if there is only one matching type, but "for future use" calc all means.
                meanRatios = {ft: numpy.mean(ro) for ft, ro in typeRatios.items()}
                ftkeys = sorted(typeRatios.keys(), key=lambda x: -meanRatios[x])
                machingType = ftkeys[0]

                if len(typeRatios) > 1:
                    typedMatchTemplates[seg] = (0.0, seg)
                else:
                    typedMatchTemplates[seg] = (float(meanRatios[machingType]),
                                                TypedTemplate(seg.values, [ts for _, ts in typedBaseSegments],
                                                              seg._method))
        return typedMatchSegs, typedMatchTemplates

    @property
    def typed_match_segs(self):
        return self._typedMatchSegs

    @property
    def typed_match_templates(self):
        return self._typedMatchTemplates
