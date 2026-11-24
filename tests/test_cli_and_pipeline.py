"""
Unit and end-to-end tests for the shared NEMESYS/NEMEPCA pipeline helpers,
restored visualization plotters, and consolidated CLIs (scripts/nemesys.py and
scripts/nemesys_eval.py).
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pytest
import scapy.all as scapy

from nemere.core.evaluationHelpers import CachedDistances
from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import RAW_LAYER
from nemere.inference.pipeline import (
    DEFAULT_PRODUCTION_REFINEMENT,
    REFINEMENT_METHODS,
    REFINEMENT_REGISTRY,
    build_titles,
    configure_refinement,
    is_pca_refinement,
    resolve_tokenizer,
    run_direct_segmentation,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DNS_SAMPLE_PCAP = PROJECT_ROOT / "data" / "maxdiff-fromOrig" / "dns_ictf2010-new_maxdiff-100.pcap"


def _load_script_module(script_name: str):
    script_path = PROJECT_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def synthetic_unknown_pcap(tmp_path_factory):
    """Create a temporary PCAP with an experimental EtherType (no tshark dissector)."""
    tmp_dir = tmp_path_factory.mktemp("unknown_pcap")
    pcap_path = tmp_dir / "synthetic_unknown.pcap"
    packets = [
        scapy.Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb", type=0x88B5)
        / scapy.Raw(load=bytes([(i * 17 + j * 3) % 256 for j in range(24 + (i % 5) * 4)]))
        for i in range(15)
    ]
    scapy.wrpcap(str(pcap_path), packets)
    return pcap_path


@pytest.fixture(scope="module")
def small_dns_pcap(tmp_path_factory):
    """Create a 6-packet DNS PCAP slice for fast ground-truth evaluation tests."""
    if not DNS_SAMPLE_PCAP.is_file():
        pytest.skip(f"Test PCAP not available: {DNS_SAMPLE_PCAP}")
    tmp_dir = tmp_path_factory.mktemp("dns_slice")
    pcap_path = tmp_dir / "dns_slice_6.pcap"
    pkts = scapy.rdpcap(str(DNS_SAMPLE_PCAP), count=6)
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


def test_refinement_registry_and_cached_distances_sync():
    assert DEFAULT_PRODUCTION_REFINEMENT in REFINEMENT_REGISTRY
    assert set(REFINEMENT_METHODS) == set(CachedDistances.refinementMethods)
    assert not is_pca_refinement(None)
    assert not is_pca_refinement("none")
    assert not is_pca_refinement("original")
    assert is_pca_refinement("PCA1")
    assert is_pca_refinement("emzcPCAmocoSF")


def test_resolve_tokenizer_and_titles():
    assert resolve_tokenizer("nemesys", False) == "nemesys"
    assert resolve_tokenizer("nemesys", True) == "nemesysle"
    assert resolve_tokenizer("zeros", False) == "zeros"
    assert resolve_tokenizer("zeros", True) == "zerosle"
    assert resolve_tokenizer("4bytesfixed", True) == "4bytesfixed"

    assert build_titles("nemesys", 1.2, "emzcPCAmocoSF") == (
        "nemesys-s1.2",
        "nemesys-s1.2_emzcPCAmocoSF-refined",
    )
    assert build_titles("nemesys", 0.9, None) == ("nemesys-s0.9", "nemesys-s0.9_un-refined")
    assert build_titles("zerosle", None, "PCAmocoSF", little_endian=True) == (
        "zerosle",
        "zerosle_PCAmocoSFle-refined",
    )


def test_configure_refinement_all_methods(synthetic_unknown_pcap, tmp_path):
    for method in REFINEMENT_METHODS:
        cd = CachedDistances(str(synthetic_unknown_pcap), "value", layer=RAW_LAYER)
        cd.dissectGroundtruth = False
        collected = []
        configure_refinement(
            cd,
            method,
            little_endian=True,
            forward_comparator=False,
            report_folder=str(tmp_path),
            collected_subclusters=collected,
            trace="synthetic_unknown",
        )
        if method == "none":
            assert cd.refinementCallback is None
        else:
            assert cd.refinementCallback is REFINEMENT_REGISTRY[method].func

    with pytest.raises(ValueError, match="Unknown refinement method"):
        cd = CachedDistances(str(synthetic_unknown_pcap), "value", layer=RAW_LAYER)
        configure_refinement(cd, "nonexistent_method")


def test_run_direct_segmentation_bcdg_and_value_variance(synthetic_unknown_pcap):
    specimens = SpecimenLoader(str(synthetic_unknown_pcap), layer=RAW_LAYER)

    bcdg = run_direct_segmentation(specimens, analyzer="bcdg", sigma=0.6, refinement="original")
    assert len(bcdg.raw_messages) == 15
    assert len(bcdg.refined_messages) == 15
    assert bcdg.inference_title == "bcDeltaGauss0.6"

    vv = run_direct_segmentation(specimens, analyzer="value-variance", steepness=180, refinement="char")
    assert len(vv.raw_messages) == 15
    assert len(vv.refined_messages) == 15
    assert vv.inference_title == "ValueVariance180"


def test_production_cli_has_clean_flags():
    nemesys_mod = _load_script_module("nemesys.py")
    help_text = nemesys_mod.build_parser().format_help()
    # Clean production options present
    assert "--refinement" in help_text
    assert "--sigma" in help_text
    assert "--layer" in help_text
    assert "--littleendian" in help_text
    # Evaluation-only flags must NOT clutter the production CLI
    assert "--with-plots" not in help_text
    assert "--no-groundtruth" not in help_text
    assert "--columns" not in help_text
    assert "--analyzer" not in help_text


def test_production_cli_runs_without_groundtruth(synthetic_unknown_pcap, tmp_path):
    nemesys_mod = _load_script_module("nemesys.py")

    out_orig = tmp_path / "out_orig"
    rc = nemesys_mod.main([
        "-f", "original",
        "-s", "0.6",
        "-l", str(RAW_LAYER),
        "-o", str(out_orig),
        str(synthetic_unknown_pcap),
    ])
    assert rc == 0
    assert (out_orig / "inferredMessages.tikz").is_file()


def test_eval_cli_full_no_groundtruth(synthetic_unknown_pcap, tmp_path):
    eval_mod = _load_script_module("nemesys_eval.py")
    out_dir = tmp_path / "eval_full_nogt"
    rc = eval_mod.main([
        "full",
        "-r",
        "--no-cache",
        "-f", "original",
        "-s", "0.6",
        "-l", str(RAW_LAYER),
        "-o", str(out_dir),
        str(synthetic_unknown_pcap),
    ])
    assert rc == 0
    assert (out_dir / "run-metadata.md").is_file()


def test_eval_cli_full_with_groundtruth(small_dns_pcap, tmp_path):
    eval_mod = _load_script_module("nemesys_eval.py")
    out_dir = tmp_path / "eval_full_gt"
    rc = eval_mod.main([
        "full",
        "--no-cache",
        "-f", "original",
        "-s", "0.9",
        "-o", str(out_dir),
        str(small_dns_pcap),
    ])
    assert rc == 0
    assert (out_dir / "run-metadata.md").is_file()
    score_csvs = list(out_dir.rglob("ScoreStatistics.csv"))
    assert len(score_csvs) >= 2  # raw + refined


def test_eval_cli_direct_bcdg_and_value_variance(small_dns_pcap, tmp_path):
    eval_mod = _load_script_module("nemesys_eval.py")

    out_bcdg = tmp_path / "eval_direct_bcdg"
    rc_bcdg = eval_mod.main([
        "direct",
        "-a", "bcdg",
        "-s", "0.9",
        "-o", str(out_bcdg),
        str(small_dns_pcap),
    ])
    assert rc_bcdg == 0
    assert (out_bcdg / "run-metadata.md").is_file()
    assert len(list(out_bcdg.rglob("ScoreStatistics.csv"))) == 2  # refined + withoutRefinement
    assert any(out_bcdg.rglob("*.pdf"))

    out_vv = tmp_path / "eval_direct_vv"
    rc_vv = eval_mod.main([
        "direct",
        "-a", "value-variance",
        "--steepness", "200",
        "-o", str(out_vv),
        str(small_dns_pcap),
    ])
    assert rc_vv == 0
    assert (out_vv / "run-metadata.md").is_file()
    assert len(list(out_vv.rglob("ScoreStatistics.csv"))) == 2  # refined + withoutRefinement
    assert any(out_vv.rglob("*.pdf"))


def test_eval_cli_deviation_plot(small_dns_pcap, tmp_path):
    eval_mod = _load_script_module("nemesys_eval.py")

    out_dev = tmp_path / "eval_dev"
    rc = eval_mod.main([
        "deviation-plot",
        "-s", "0.9",
        "-c", "1",
        "-o", str(out_dev),
        str(small_dns_pcap),
    ])
    assert rc == 0
    pdfs = list(out_dev.glob("distances-distribution_*.pdf"))
    assert len(pdfs) == 1
    assert os.path.getsize(pdfs[0]) > 0


def test_single_message_plotter_legacy_methods(synthetic_unknown_pcap, tmp_path):
    import matplotlib.pyplot as plt
    from nemere.inference.segmentHandler import symbolsFromSegments
    from nemere.visualization.singlePlotter import SingleMessagePlotter

    specimens = SpecimenLoader(str(synthetic_unknown_pcap), layer=RAW_LAYER)
    direct = run_direct_segmentation(specimens, analyzer="bcdg", sigma=0.6, refinement="original")
    symbols = symbolsFromSegments(direct.refined_messages)

    # plotAnalysis (single sequence + compareValue + multi sequence)
    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_analysis", False)
    smp.plotAnalysis([1.0, 2.0, 3.0], compareValue=[0.5, 1.5, 2.5])
    smp.text("note")
    smp._autoLegend = False
    smp.writeOrShowFigure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_analysis_synthetic_unknown.pdf").is_file()

    # plotColormesh
    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_colormesh", False)
    smp.plotColormesh([[1, 2, 3], [4, 5]], fieldEnds=[[1, 3], [2]])
    smp.writeOrShowFigure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_colormesh_synthetic_unknown.pdf").is_file()

    # cumulatedFieldEnds & histogramFieldEnds & histogram
    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_hist", False)
    dedup = smp.cumulatedFieldEnds([[2, 4], [4, 8]])
    assert dedup == {2, 4, 8}
    smp.histogramFieldEnds(symbols)
    smp.writeOrShowFigure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_hist_synthetic_unknown.pdf").is_file()

    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_raw_hist", False)
    smp.histogram([1, 2, 2, 3])
    smp.writeOrShowFigure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_raw_hist_synthetic_unknown.pdf").is_file()
