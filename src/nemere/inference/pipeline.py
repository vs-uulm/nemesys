"""
Shared segmentation, refinement dispatch, and pipeline orchestration helpers
for NEMESYS / NEMEPCA CLI entry points.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from os.path import basename
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from nemere.core.cli import (
    add_endian_argument,
    add_header_only_argument,
    add_interactive_argument,
    add_layer_argument,
    add_pcap_argument,
    add_sigma_argument,
    resolve_sigma as _resolve_sigma_basename,
)
from nemere.core.evaluationHelpers import (
    CachedDistances,
    StartupFilecheck,
)
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TOP_LAYER
from nemere.inference.analyzers import BitCongruenceDeltaGauss, BitCongruenceDeltaGaussLE, ValueVariance
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.segmentHandler import (
    base_refinements,
    bc_delta_gauss_message_segmentation,
    bc_delta_gauss_message_segmentation_le,
    char_refinements,
    entropymerge_zero_char_pca_moco_sf_refinements,
    nemetyl_refinements,
    original_refinements,
    pca_moco_refinements,
    pca_moco_sf_refinements,
    pca_pca_refinements,
    pca_refinements,
    zero_base_refinements,
    zero_pca_refinements,
    zerochar_pca_moco_refinements,
    zerochar_pca_moco_sf_refinements,
)
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import (
    DBSCANsegmentClusterer,
    DistanceCalculator,
    FieldTypeContext,
)
from nemere.validation.dissectorMatcher import BaseComparator, MessageComparator


@dataclass(frozen=True)
class RefinementSpec:
    """Declarative specification for a named segment refinement method."""

    func: Callable[..., List[List[MessageSegment]]]
    uses_pca: bool = False
    accepts_little_endian: bool = False
    accepts_trace: bool = False
    description: str = ""


REFINEMENT_REGISTRY: Dict[str, RefinementSpec] = {
    "original": RefinementSpec(
        func=original_refinements,
        description="WOOT 2018 paper: merge/resplit consecutive printable chars",
    ),
    "base": RefinementSpec(
        func=base_refinements,
        description="Merge/resplit chars + CropDistinct (moco) + CumulativeCharMerger",
    ),
    "nemetyl": RefinementSpec(
        func=nemetyl_refinements,
        description="INFOCOM 2020 paper: base + SplitFixed(0, 1)",
    ),
    "zero": RefinementSpec(
        func=zero_base_refinements,
        accepts_little_endian=True,
        description="BlendZeroSlices + base",
    ),
    "zeroPCA": RefinementSpec(
        func=zero_pca_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        description="BlendZeroSlices + base + 1-pass PCA",
    ),
    "PCA1": RefinementSpec(
        func=pca_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        description="1-pass PCA refinement",
    ),
    "PCA": RefinementSpec(
        func=pca_pca_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        description="2-pass PCA refinement",
    ),
    "PCAmoco": RefinementSpec(
        func=pca_moco_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        description="2-pass PCA + CropDistinct (moco)",
    ),
    "PCAmocoSF": RefinementSpec(
        func=pca_moco_sf_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        description="1-pass PCA + CropDistinct + SplitFixed v2 (applicable to zeros tokenizer)",
    ),
    "zerocharPCAmoco": RefinementSpec(
        func=zerochar_pca_moco_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        accepts_trace=True,
        description="BlendZeroSlices + CropChars + 2-pass PCA + moco",
    ),
    "zerocharPCAmocoSF": RefinementSpec(
        func=zerochar_pca_moco_sf_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        accepts_trace=True,
        description="BlendZeroSlices + CropChars + PCA + moco + SplitFixed v2",
    ),
    "emzcPCAmocoSF": RefinementSpec(
        func=entropymerge_zero_char_pca_moco_sf_refinements,
        uses_pca=True,
        accepts_little_endian=True,
        accepts_trace=True,
        description="NEMEPCA (CNS 2022): EntropyMerge + zerocharPCAmocoSF",
    ),
}

REFINEMENT_METHODS: Tuple[str, ...] = ("none",) + tuple(REFINEMENT_REGISTRY.keys())
TOKENIZER_METHODS: Tuple[str, ...] = ("nemesys", "zeros", "4bytesfixed", "tshark")
DEFAULT_PRODUCTION_REFINEMENT = "emzcPCAmocoSF"


def is_pca_refinement(refinement: Optional[str]) -> bool:
    """Return True if the named refinement invokes PCA-based subcluster relocation."""
    if not refinement or refinement == "none":
        return False
    spec = REFINEMENT_REGISTRY.get(refinement)
    return bool(spec and spec.uses_pca)


def resolve_sigma(
    pcap_filename: str,
    sigma: Optional[float],
    *,
    default: float = 0.6,
    use_trace_lookup: bool = True,
) -> float:
    """Resolve Gaussian smoothing sigma from CLI override, per-trace lookup table, or default."""
    return _resolve_sigma_basename(
        basename(pcap_filename),
        sigma,
        default=default,
        sigma_dict=None if use_trace_lookup else {},
    )


def resolve_tokenizer(tokenizer: str, little_endian: bool) -> str:
    """Map logical tokenizer name + endianness flag to the CachedDistances tokenizer identifier."""
    if little_endian and tokenizer in ("nemesys", "zeros"):
        return tokenizer + "le"
    return tokenizer


def format_tokenizer_base(resolved_tokenizer: str, sigma: Optional[float]) -> str:
    """Format the base tokenizer title segment, including sigma for NEMESYS tokenizers."""
    if resolved_tokenizer.startswith("nemesys") and sigma is not None:
        return f"{resolved_tokenizer}-s{sigma:.1f}"
    return resolved_tokenizer


def build_titles(
    tokenizer: str,
    sigma: Optional[float],
    refinement: Optional[str],
    little_endian: bool = False,
    header_only: bool = False,
) -> Tuple[str, str]:
    """
    Build standardized ``(inference_title, refinement_title)`` labels for report directories
    and CSV outputs.
    """
    inference_title = format_tokenizer_base(tokenizer, sigma)

    ref_label = "un" if (refinement is None or refinement == "none") else refinement
    if tokenizer.startswith("zeros") and little_endian and is_pca_refinement(refinement):
        suffix = "le-refined"
    else:
        suffix = "-refined"
    refinement_title = f"{inference_title}_{ref_label}{suffix}"
    if header_only:
        refinement_title = f"{refinement_title}-headeronly"
    return inference_title, refinement_title


def configure_refinement(
    from_cache: CachedDistances,
    refinement: Optional[str],
    *,
    little_endian: bool = False,
    forward_comparator: bool = False,
    report_folder: Optional[str] = None,
    collected_subclusters: Optional[List[Union[RelocatePCA, FieldTypeContext]]] = None,
    trace: Optional[str] = None,
    ret_clusterer: Optional[List[DBSCANsegmentClusterer]] = None,
) -> None:
    """
    Configure the named refinement method on a ``CachedDistances`` instance using
    ``REFINEMENT_REGISTRY`` (eliminating per-script dispatch tables).
    """
    if refinement is None or refinement == "none":
        print("No refinement selected. Performing raw segmentation.")
        return

    if refinement not in REFINEMENT_REGISTRY:
        raise ValueError(
            f"Unknown refinement method {refinement!r}. "
            f"Choose from: {', '.join(REFINEMENT_METHODS)}"
        )

    spec = REFINEMENT_REGISTRY[refinement]
    kwargs: Dict[str, Any] = {}
    if spec.accepts_little_endian and (spec.uses_pca or little_endian):
        kwargs["littleEndian"] = little_endian
    if spec.uses_pca:
        if report_folder is not None:
            kwargs["reportFolder"] = report_folder
        if collected_subclusters is not None:
            kwargs["collectedSubclusters"] = collected_subclusters
        if ret_clusterer is not None:
            kwargs["retClusterer"] = ret_clusterer
    if spec.accepts_trace and trace is not None:
        kwargs["trace"] = trace

    effective_forward = forward_comparator and spec.uses_pca
    from_cache.configure_refinement(
        spec.func,
        forwardComparator=effective_forward,
        **kwargs,
    )


@dataclass
class PipelineResult:
    """Structured result of running a cached NEMESYS/NEMEPCA segmentation + refinement pipeline."""

    specimens: SpecimenLoader
    comparator: BaseComparator
    dc: DistanceCalculator
    refined_messages: List[Sequence[MessageSegment]]
    raw_messages: Optional[List[Sequence[MessageSegment]]]
    inference_title: str
    refinement_title: str
    refinement_time: float
    segmentation_time: Optional[float]
    dist_calc_time: Optional[float]
    from_cache: CachedDistances
    collected_subclusters: List[Union[RelocatePCA, FieldTypeContext]] = field(default_factory=list)
    pca_clusterers: List[DBSCANsegmentClusterer] = field(default_factory=list)


def create_cached_distances(
    pcap_filename: str,
    analysis_title: str,
    layer: int,
    *,
    resolved_tokenizer: str,
    sigma: Optional[float],
    dissect_groundtruth: bool = True,
    disable_cache: bool = False,
    debug: bool = False,
    header_only: bool = False,
    analysis_args: Optional[Tuple[Any, ...]] = None,
    filter_segments: Optional[bool] = None,
) -> CachedDistances:
    """Instantiate and configure a ``CachedDistances`` (or ``HeaderOnlyCachedDistances``) loader."""
    if header_only:
        from nemere.core.headerOnlyEvaluation import HeaderOnlyCachedDistances
        from_cache: CachedDistances = HeaderOnlyCachedDistances(pcap_filename, analysis_title, layer)
    else:
        from_cache = CachedDistances(pcap_filename, analysis_title, layer)
    from_cache.dissect_groundtruth = dissect_groundtruth
    from_cache.disable_cache = disable_cache
    from_cache.debug = debug
    if filter_segments is not None:
        from_cache.filter = filter_segments
    if analysis_args is not None:
        from_cache.configure_analysis(*analysis_args)
    from_cache.configure_tokenizer(resolved_tokenizer, sigma)
    return from_cache


def run_cached_pipeline(
    pcap_filename: str,
    filechecker: StartupFilecheck,
    *,
    tokenizer: str = "nemesys",
    sigma: Optional[float] = None,
    layer: int = TOP_LAYER,
    refinement: Optional[str] = None,
    little_endian: bool = False,
    dissect_groundtruth: bool = True,
    analysis_title: str = "value",
    analysis_args: Optional[Tuple[Any, ...]] = None,
    disable_cache: bool = False,
    debug: bool = False,
    collect_clusterers: bool = False,
    header_only: bool = False,
) -> PipelineResult:
    """
    Execute the CachedDistances-backed segmentation and refinement pipeline.
    """
    resolved_tokenizer = resolve_tokenizer(tokenizer, little_endian)
    collected_subclusters: List[Union[RelocatePCA, FieldTypeContext]] = []
    pca_clusterers: List[DBSCANsegmentClusterer] = []

    from_cache = create_cached_distances(
        pcap_filename,
        analysis_title,
        layer,
        resolved_tokenizer=resolved_tokenizer,
        sigma=sigma,
        dissect_groundtruth=dissect_groundtruth,
        disable_cache=disable_cache,
        debug=debug,
        header_only=header_only,
        analysis_args=analysis_args,
    )

    inference_title, refinement_title = build_titles(
        resolved_tokenizer,
        from_cache.sigma,
        refinement,
        little_endian=little_endian,
        header_only=header_only,
    )

    report_dir = (
        filechecker.report_with_timestamp(refinement_title)
        if is_pca_refinement(refinement)
        else None
    )

    configure_refinement(
        from_cache,
        refinement,
        little_endian=little_endian,
        forward_comparator=dissect_groundtruth,
        report_folder=report_dir,
        collected_subclusters=collected_subclusters,
        trace=filechecker.pcapstrippedname,
        ret_clusterer=pca_clusterers if collect_clusterers else None,
    )

    start_time = time.time()
    from_cache.get()
    refinement_time = time.time() - start_time

    assert from_cache.specimens is not None
    assert from_cache.comparator is not None
    assert from_cache.dc is not None
    assert from_cache.segmented_messages is not None

    return PipelineResult(
        specimens=from_cache.specimens,
        comparator=from_cache.comparator,
        dc=from_cache.dc,
        refined_messages=from_cache.segmented_messages,
        raw_messages=from_cache.raw_segmented_messages,
        inference_title=inference_title,
        refinement_title=refinement_title,
        refinement_time=refinement_time,
        segmentation_time=from_cache.segmentation_time,
        dist_calc_time=from_cache.dist_calc_segments_time,
        from_cache=from_cache,
        collected_subclusters=collected_subclusters,
        pca_clusterers=pca_clusterers,
    )


@dataclass
class DirectSegmentationResult:
    """Result of lightweight direct segmentation (without DistanceCalculator / cache overhead)."""

    raw_messages: List[List[MessageSegment]]
    refined_messages: List[Sequence[MessageSegment]]
    inference_title: str
    segmentation_time: float
    refinement_time: float


def run_direct_segmentation(
    specimens: SpecimenLoader,
    *,
    analyzer: str = "bcdg",
    sigma: float = 0.6,
    steepness: int = 200,
    little_endian: bool = False,
    refinement: Optional[str] = "original",
) -> DirectSegmentationResult:
    """
    Run direct single-pass segmentation (BCDG or ValueVariance) and optional non-PCA refinement
    without constructing a pairwise DistanceCalculator.
    """
    start = time.time()
    if analyzer == "bcdg":
        if little_endian:
            raw_messages = bc_delta_gauss_message_segmentation_le(specimens, sigma)
            inference_title = f"bcDeltaGaussLE{sigma:.1f}"
        else:
            raw_messages = bc_delta_gauss_message_segmentation(specimens, sigma)
            inference_title = f"bcDeltaGauss{sigma:.1f}"
    elif analyzer == "value-variance":
        raw_messages = []
        for l4msg in specimens.message_pool.keys():
            ana = ValueVariance(l4msg)
            ana.set_analysis_params(steepness)
            ana.analyze()
            raw_messages.append(ana.message_segmentation())
        inference_title = f"ValueVariance{steepness}"
    else:
        raise ValueError(f"Unknown analyzer {analyzer!r}. Expected 'bcdg' or 'value-variance'.")
    segmentation_time = time.time() - start

    if refinement is None or refinement == "none":
        refined_messages: List[Sequence[MessageSegment]] = raw_messages
    elif refinement == "char":
        refined_messages = char_refinements(raw_messages)
    elif refinement in REFINEMENT_REGISTRY:
        spec = REFINEMENT_REGISTRY[refinement]
        if spec.uses_pca:
            raise ValueError(
                f"Refinement {refinement!r} requires PCA clustering; use run_cached_pipeline() instead."
            )
        kwargs: Dict[str, Any] = {"littleEndian": little_endian} if spec.accepts_little_endian else {}
        refined_messages = spec.func(raw_messages, **kwargs)
    else:
        raise ValueError(f"Unknown refinement {refinement!r}.")

    refinement_time = time.time() - start
    return DirectSegmentationResult(
        raw_messages=raw_messages,
        refined_messages=refined_messages,
        inference_title=inference_title,
        segmentation_time=segmentation_time,
        refinement_time=refinement_time,
    )


def add_common_cli_args(
    parser: argparse.ArgumentParser,
    *,
    default_layer: int = TOP_LAYER,
    include_sigma: bool = True,
    default_sigma: Optional[float] = None,
    sigma_help: Optional[str] = None,
    include_endian: bool = True,
    interactive_help: str = "Open an IPython prompt after finishing the analysis.",
) -> None:
    """Register common CLI arguments shared across NEMESYS entry points."""
    add_pcap_argument(parser, help_text="Filename of the PCAP/PCAPNG trace to analyze.")
    add_interactive_argument(parser, help_text=interactive_help)
    if include_sigma:
        add_sigma_argument(
            parser,
            default=default_sigma,
            help_text=sigma_help or "Sigma for Gaussian smoothing in NEMESYS BCDG segmentation.",
        )
    add_layer_argument(
        parser,
        default=default_layer,
        help_text="Protocol layer to extract (default: top layer -1).",
    )
    add_header_only_argument(parser)
    if include_endian:
        add_endian_argument(parser, help_text="Toggle presumed endianness to little-endian.")


def print_cluster_autoconf_error(exc: Exception) -> None:
    """Report an initial DBSCAN autoconfiguration failure to stderr."""
    print(
        "Initial clustering of the segments in the trace failed. "
        "The protocol in this trace cannot be inferred. "
        "The original exception message was:\n",
        exc,
        file=sys.stderr,
    )


def load_specimens(
    pcap_filename: str,
    layer: int = TOP_LAYER,
    *,
    header_only: bool = False,
) -> SpecimenLoader:
    """Load messages from a PCAP via ``SpecimenLoader`` or ``HeaderOnlySpecimenLoader``."""
    if header_only:
        from nemere.core.headerOnlyLoader import HeaderOnlySpecimenLoader
        return HeaderOnlySpecimenLoader(pcap_filename, layer=layer)
    return SpecimenLoader(pcap_filename, layer=layer)


def load_specimens_and_comparator(
    pcap_filename: str,
    layer: int = TOP_LAYER,
    *,
    header_only: bool = False,
    fail_on_undissectable: Optional[bool] = None,
    debug: bool = False,
) -> Tuple[SpecimenLoader, MessageComparator]:
    """Load specimens and the matching dissector ``MessageComparator`` (standard or header-only)."""
    specimens = load_specimens(pcap_filename, layer=layer, header_only=header_only)
    comp_kwargs: Dict[str, Any] = {"layer": layer, "debug": debug}
    if fail_on_undissectable is not None:
        comp_kwargs["failOnUndissectable"] = fail_on_undissectable
    if header_only:
        from nemere.validation.headerOnlyDissection import HeaderOnlyMessageComparator
        comparator: MessageComparator = HeaderOnlyMessageComparator(specimens, **comp_kwargs)
    else:
        comparator = MessageComparator(specimens, **comp_kwargs)
    return specimens, comparator

