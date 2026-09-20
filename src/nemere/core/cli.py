"""
Unified CLI argument parsing and runner bootstrap helpers for NEMERE scripts.

Centralizes common command-line interface arguments, parser factories,
refinement dispatchers, and runner context bootstrapping.
"""

import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    CachedDistances,
    sigmapertrace,
)
from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.segmentHandler import (
    originalRefinements,
    baseRefinements,
    nemetylRefinements,
    pcaRefinements,
    pcaPcaRefinements,
    zeroBaseRefinements,
    zerocharPCAmocoSFrefinements,
    pcaMocoRefinements,
    pcaMocoSFrefinements,
    zerocharPCAmocoRefinements,
    entropymergeZeroCharPCAmocoSFrefinements,
)


# Standard tokenizers
DEFAULT_TOKENIZERS: Sequence[str] = ("nemesys", "zeros")
ALL_TOKENIZERS: Sequence[str] = ("4bytesfixed", "nemesys", "zeros")

# Standard refinement methods
DEFAULT_REFINEMENT_METHODS: Sequence[str] = [
    "none",
    "original",            # WOOT2018 paper
    "base",                # ConsecutiveChars+moco
    "nemetyl",             # INFOCOM2020 paper: ConsecutiveChars+moco+splitfirstseg
    "PCA1",                # PCA 1-pass | applicable to nemesys and zeros
    "PCAmoco",             # PCA+moco
    "PCAmocoSF",           # PCA+moco+SF (v2) | applicable to zeros
    "zerocharPCAmocoSF",   # with split fixed (v2)
    "emzcPCAmocoSF",       # zerocharPCAmocoSF + entropy based merging
]

PCA_REFINEMENT_METHODS: Sequence[str] = [
    "original",            # WOOT2018 paper, merge/resplit chars
    "base",                # merge/resplit chars + moco + cumuchars
    "nemetyl",             # INFOCOM2020 paper, base + splitfirstseg
    "PCA",                 # 2-pass PCA
    "PCA1",                # 1-pass PCA
    "PCAmoco",             # 2-pass PCA + moco
    "zeroPCA",             # zero+base + 1-pass PCA
    "zero",                # zero+base
    "zerocharPCAmoco",     # PCA1 + moco + crop char
    "zerocharPCAmocoSF",   # zerocharPCAmoco + split fixed (v2)
    "emzcPCAmocoSF",       # zerocharPCAmocoSF + entropy based merging
]


def add_pcap_argument(parser: argparse.ArgumentParser, help_text: str = "Filename of the PCAP to load.") -> None:
    """Add positional PCAP filename argument."""
    parser.add_argument("pcapfilename", help=help_text)


def add_layer_argument(parser: argparse.ArgumentParser, default: int = TOP_LAYER,
                       help_text: str = "Protocol layer to consider. Default is the topmost payload.") -> None:
    """Add protocol layer argument (-l/--layer)."""
    parser.add_argument("-l", "--layer", type=int, default=default, help=help_text)


def add_endian_argument(parser: argparse.ArgumentParser,
                       help_text: str = "Toggle presumed endianness to little.") -> None:
    """Add little-endian argument (-e/--littleendian)."""
    parser.add_argument("-e", "--littleendian", action="store_true", help=help_text)


def add_interactive_argument(parser: argparse.ArgumentParser,
                            help_text: str = "Open IPython prompt after finishing the analysis.") -> None:
    """Add interactive mode argument (-i/--interactive)."""
    parser.add_argument("-i", "--interactive", action="store_true", help=help_text)


def add_sigma_argument(parser: argparse.ArgumentParser, default: Optional[float] = None,
                       help_text: Optional[str] = None) -> None:
    """Add Gaussian smoothing sigma argument (-s/--sigma)."""
    if help_text is None:
        if default is not None:
            help_text = f"Sigma for noise reduction (gauss filter), default: {default}."
        else:
            help_text = "Sigma for noise reduction (gauss filter), default: trace-specific or 0.6."
    if default is not None:
        parser.add_argument("-s", "--sigma", type=float, default=default, help=help_text)
    else:
        parser.add_argument("-s", "--sigma", type=float, help=help_text)


def add_tokenizer_argument(parser: argparse.ArgumentParser, choices: Sequence[str] = DEFAULT_TOKENIZERS,
                           default: Optional[str] = None,
                           help_text: str = "Select the tokenizer for this analysis run.") -> None:
    """Add tokenizer selection argument (-t/--tokenizer)."""
    if default is None and choices:
        default = choices[0]
    parser.add_argument("-t", "--tokenizer", choices=choices, default=default, help=help_text)


def add_refinement_argument(parser: argparse.ArgumentParser, choices: Sequence[str] = DEFAULT_REFINEMENT_METHODS,
                            default: Optional[str] = None,
                            help_text: str = "Select segment refinement method.") -> None:
    """Add refinement method argument (-f/--refinement)."""
    if default is None and choices:
        default = choices[-1]
    parser.add_argument("-f", "--refinement", choices=choices, default=default, help=help_text)


def add_plots_argument(parser: argparse.ArgumentParser,
                       help_text: str = "Generate plots.") -> None:
    """Add plots generation argument (-p/--with-plots)."""
    parser.add_argument("-p", "--with-plots", dest="with_plots", action="store_true", help=help_text)


def add_eps_argument(parser: argparse.ArgumentParser, default: Optional[float] = None,
                     help_text: str = "DBSCAN epsilon parameter for cluster radius.") -> None:
    """Add DBSCAN epsilon argument (-E/--eps)."""
    if default is not None:
        parser.add_argument("-E", "--eps", type=float, default=default, help=help_text)
    else:
        parser.add_argument("-E", "--eps", type=float, help=help_text)


def add_relative_distances_argument(parser: argparse.ArgumentParser,
                                    help_text: str = "Calculate relative distances between segments.") -> None:
    """Add relative distances argument (-r/--relative-distances)."""
    parser.add_argument("-r", "--relative-distances", action="store_true", help=help_text)


def add_write_segments_argument(parser: argparse.ArgumentParser,
                                help_text: str = "Write segmented message representations to disk.") -> None:
    """Add write segments argument (-w/--write-segments)."""
    parser.add_argument("-w", "--write-segments", action="store_true", help=help_text)


def add_disable_cache_argument(parser: argparse.ArgumentParser,
                               help_text: str = "Deactivate caching of distances calculator.") -> None:
    """Add disable cache argument (-c/--disable-cache)."""
    parser.add_argument("-c", "--disable-cache", action="store_true", help=help_text)


def build_argument_parser(
    description: str,
    pcap: bool = True,
    layer: bool = True,
    interactive: bool = False,
    endian: bool = False,
    sigma: bool = False,
    sigma_default: Optional[float] = None,
    tokenizer: Union[bool, Sequence[str]] = False,
    tokenizer_default: Optional[str] = None,
    refinement: Union[bool, Sequence[str]] = False,
    refinement_default: Optional[str] = None,
    plots: bool = False,
    plots_help: Optional[str] = None,
    eps: bool = False,
    eps_default: Optional[float] = None,
    relative_distances: bool = False,
    write_segments: bool = False,
    disable_cache: bool = False,
) -> argparse.ArgumentParser:
    """
    Factory function to construct an ArgumentParser configured with standard NEMERE CLI flags.
    """
    parser = argparse.ArgumentParser(description=description)

    if pcap:
        add_pcap_argument(parser)
    if interactive:
        add_interactive_argument(parser)
    if layer:
        add_layer_argument(parser)
    if endian:
        add_endian_argument(parser)
    if sigma or sigma_default is not None:
        add_sigma_argument(parser, default=sigma_default)
    if tokenizer:
        choices = tokenizer if isinstance(tokenizer, (list, tuple)) else DEFAULT_TOKENIZERS
        add_tokenizer_argument(parser, choices=choices, default=tokenizer_default)
    if refinement:
        choices = refinement if isinstance(refinement, (list, tuple)) else DEFAULT_REFINEMENT_METHODS
        add_refinement_argument(parser, choices=choices, default=refinement_default)
    if plots:
        add_plots_argument(parser, help_text=plots_help or "Generate plots.")
    if eps or eps_default is not None:
        add_eps_argument(parser, default=eps_default)
    if relative_distances:
        add_relative_distances_argument(parser)
    if write_segments:
        add_write_segments_argument(parser)
    if disable_cache:
        add_disable_cache_argument(parser)

    return parser


def normalize_tokenizer_name(tokenizer: str, little_endian: bool) -> str:
    """Append 'le' suffix to tokenizer name if little_endian is True and not already present."""
    if little_endian and not tokenizer.endswith("le"):
        return tokenizer + "le"
    return tokenizer


def resolve_sigma(pcap_basename: str, sigma: Optional[float] = None,
                  default: float = 0.6, sigma_dict: Optional[Dict[str, float]] = None) -> float:
    """Resolve sigma parameter using explicit value or trace lookup with fallback."""
    if sigma is not None:
        return float(sigma)
    lookup = sigma_dict if sigma_dict is not None else sigmapertrace
    return float(lookup.get(pcap_basename, default))


def configure_refinement_by_name(
    from_cache: CachedDistances,
    refinement_name: Optional[str],
    tokenizer: str,
    little_endian: bool,
    trace_name: Optional[str] = None,
    report_folder: Optional[str] = None,
    collected_subclusters: Optional[List[Any]] = None,
) -> None:
    """
    Configure refinement callback on a CachedDistances instance given the refinement method name.
    """
    if not refinement_name or refinement_name == "none":
        return

    is_nemesys_or_bide = tokenizer.startswith("nemesys") or tokenizer.startswith("bide")
    is_zeros = tokenizer.startswith("zeros")

    def _build_kwargs() -> Dict[str, Any]:
        kw: Dict[str, Any] = {"littleEndian": little_endian}
        if trace_name is not None:
            kw["trace"] = trace_name
        if report_folder is not None:
            kw["reportFolder"] = report_folder
        if collected_subclusters is not None:
            kw["collectedSubclusters"] = collected_subclusters
        return kw

    if is_nemesys_or_bide:
        if refinement_name == "original":
            from_cache.configureRefinement(originalRefinements)
        elif refinement_name == "base":
            from_cache.configureRefinement(baseRefinements)
        elif refinement_name == "nemetyl":
            from_cache.configureRefinement(nemetylRefinements)
        elif refinement_name == "zero":
            from_cache.configureRefinement(zeroBaseRefinements)
        elif refinement_name == "zeroPCA":
            kw = _build_kwargs()
            from_cache.configureRefinement(
                lambda i: pcaRefinements(zeroBaseRefinements(i), **kw)
            )
        elif refinement_name == "PCA":
            kw = _build_kwargs()
            kw.pop("trace", None)
            from_cache.configureRefinement(pcaPcaRefinements, **kw)
        elif refinement_name == "PCA1":
            kw = _build_kwargs()
            kw.pop("trace", None)
            from_cache.configureRefinement(pcaRefinements, **kw)
        elif refinement_name == "PCAmoco":
            kw = _build_kwargs()
            kw.pop("trace", None)
            from_cache.configureRefinement(pcaMocoRefinements, **kw)
        elif refinement_name == "PCAmocoSF":
            kw = _build_kwargs()
            kw.pop("trace", None)
            from_cache.configureRefinement(pcaMocoSFrefinements, **kw)
        elif refinement_name == "zerocharPCAmoco":
            from_cache.configureRefinement(zerocharPCAmocoRefinements, **_build_kwargs())
        elif refinement_name == "zerocharPCAmocoSF":
            from_cache.configureRefinement(zerocharPCAmocoSFrefinements, **_build_kwargs())
        elif refinement_name == "emzcPCAmocoSF":
            from_cache.configureRefinement(entropymergeZeroCharPCAmocoSFrefinements, **_build_kwargs())
    elif is_zeros:
        if refinement_name == "zero" or refinement_name == "base":
            from_cache.configureRefinement(zeroBaseRefinements)
        elif refinement_name == "zeroPCA":
            kw = _build_kwargs()
            from_cache.configureRefinement(pcaPcaRefinements, **kw)
        elif refinement_name == "PCA1":
            kw = _build_kwargs()
            kw.pop("trace", None)
            from_cache.configureRefinement(pcaRefinements, **kw)
        elif refinement_name == "PCAmocoSF":
            kw = _build_kwargs()
            kw.pop("trace", None)
            from_cache.configureRefinement(pcaMocoSFrefinements, **kw)
        elif refinement_name == "zerocharPCAmocoSF":
            from_cache.configureRefinement(zerocharPCAmocoSFrefinements, **_build_kwargs())
        elif refinement_name == "emzcPCAmocoSF":
            from_cache.configureRefinement(entropymergeZeroCharPCAmocoSFrefinements, **_build_kwargs())


@dataclass
class RunnerContext:
    """Execution context containing parsed files, specimen loaders, and analysis configuration."""
    args: argparse.Namespace
    filechecker: StartupFilecheck
    specimens: Optional[SpecimenLoader] = None
    from_cache: Optional[CachedDistances] = None
    sigma: Optional[float] = None
    tokenizer: Optional[str] = None
    little_endian: bool = False
    with_plots: bool = False


def bootstrap_runner(
    args: argparse.Namespace,
    analysis_title: Optional[str] = "value",
    sigma_default: float = 0.6,
    dissect_groundtruth: bool = True,
    debug: bool = False,
    load_specimens: bool = False,
    init_cached_distances: bool = False,
    report_folder: Optional[str] = None,
    collected_subclusters: Optional[List[Any]] = None,
) -> RunnerContext:
    """
    Bootstrap a runner script execution context from parsed CLI arguments.
    """
    filechecker = StartupFilecheck(args.pcapfilename)
    little_endian = bool(getattr(args, "littleendian", False))
    with_plots = bool(getattr(args, "with_plots", False))

    sigma = None
    if hasattr(args, "sigma") or hasattr(args, "pcapfilename"):
        raw_sigma = getattr(args, "sigma", None)
        sigma = resolve_sigma(filechecker.pcapbasename, raw_sigma, default=sigma_default)

    tokenizer = getattr(args, "tokenizer", None)
    if tokenizer is not None:
        tokenizer = normalize_tokenizer_name(tokenizer, little_endian)

    specimens = None
    if load_specimens:
        layer = getattr(args, "layer", TOP_LAYER)
        specimens = SpecimenLoader(args.pcapfilename, layer)

    from_cache = None
    if init_cached_distances and analysis_title is not None:
        layer = getattr(args, "layer", TOP_LAYER)
        from_cache = CachedDistances(args.pcapfilename, analysis_title, layer)
        from_cache.debug = debug
        from_cache.dissectGroundtruth = dissect_groundtruth
        if getattr(args, "disable_cache", False):
            from_cache.disableCache = True
        if tokenizer is not None:
            from_cache.configureTokenizer(tokenizer, sigma)
        refinement_name = getattr(args, "refinement", None)
        if refinement_name is not None and tokenizer is not None:
            configure_refinement_by_name(
                from_cache,
                refinement_name,
                tokenizer,
                little_endian,
                trace_name=filechecker.pcapstrippedname,
                report_folder=report_folder,
                collected_subclusters=collected_subclusters,
            )

    return RunnerContext(
        args=args,
        filechecker=filechecker,
        specimens=specimens,
        from_cache=from_cache,
        sigma=sigma,
        tokenizer=tokenizer,
        little_endian=little_endian,
        with_plots=with_plots,
    )
