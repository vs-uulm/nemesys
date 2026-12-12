"""
Unit and end-to-end tests for the shared NEMESYS/NEMEPCA pipeline helpers,
restored visualization plotters, and consolidated CLIs (scripts/nemesys.py and
scripts/nemesys_eval.py).
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pytest
import scapy.all as scapy

from helpers import PROJECT_ROOT, load_script_module as _load_script_module
from nemere.core.evaluationHelpers import CachedDistances
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import RAW_LAYER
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


DNS_SAMPLE_PCAP = PROJECT_ROOT / "data" / "maxdiff-fromOrig" / "dns_ictf2010-new_maxdiff-100.pcap"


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
    assert set(REFINEMENT_METHODS) == set(CachedDistances.refinement_methods)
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
        cd.dissect_groundtruth = False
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
            assert cd.refinement_callback is None
        else:
            assert cd.refinement_callback is REFINEMENT_REGISTRY[method].func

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
    from nemere.inference.segmentHandler import symbols_from_segments
    from nemere.visualization.singlePlotter import SingleMessagePlotter

    specimens = SpecimenLoader(str(synthetic_unknown_pcap), layer=RAW_LAYER)
    direct = run_direct_segmentation(specimens, analyzer="bcdg", sigma=0.6, refinement="original")
    symbols = symbols_from_segments(direct.refined_messages)

    # plotAnalysis (single sequence + compareValue + multi sequence)
    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_analysis", False)
    smp.plot_analysis([1.0, 2.0, 3.0], compareValue=[0.5, 1.5, 2.5])
    smp.text("note")
    smp._autoLegend = False
    smp.write_or_show_figure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_analysis_synthetic_unknown.pdf").is_file()

    # plotColormesh
    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_colormesh", False)
    smp.plot_colormesh([[1, 2, 3], [4, 5]], fieldEnds=[[1, 3], [2]])
    smp.write_or_show_figure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_colormesh_synthetic_unknown.pdf").is_file()

    # cumulatedFieldEnds & histogramFieldEnds & histogram
    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_hist", False)
    dedup = smp.cumulated_field_ends([[2, 4], [4, 8]])
    assert dedup == {2, 4, 8}
    smp.histogram_field_ends(symbols)
    smp.write_or_show_figure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_hist_synthetic_unknown.pdf").is_file()

    plt.figure()
    smp = SingleMessagePlotter(specimens, "test_raw_hist", False)
    smp.histogram([1, 2, 2, 3])
    smp.write_or_show_figure(plotfolder=str(tmp_path))
    assert (tmp_path / "test_raw_hist_synthetic_unknown.pdf").is_file()


def test_nemetyl_pipeline_helpers():
    from nemere.alignment.pipeline import (
        NEMETYL_EVAL_TOKENIZERS,
        NEMETYL_PRODUCTION_TOKENIZERS,
        build_nemetyl_run_title,
        filter_min_cluster_size,
    )

    assert "tshark" not in NEMETYL_PRODUCTION_TOKENIZERS
    assert "tshark" in NEMETYL_EVAL_TOKENIZERS
    assert build_nemetyl_run_title("nemesys", 0.9, "zerocharPCAmocoSF") == "nemesys-s0.9_zerocharPCAmocoSF"
    assert build_nemetyl_run_title("zeros", None, "PCAmocoSF") == "zeros_PCAmocoSF"
    assert build_nemetyl_run_title("tshark", None, None) == "tshark"

    clusters = {0: ["a", "b", "c", "d"], 1: ["e"], "Noise": ["n"]}
    filtered = filter_min_cluster_size(clusters, 2)
    assert filtered == {0: ["a", "b", "c", "d"], "Noise": ["n", "e"]}


def test_nemetyl_production_and_eval_cli_flags():
    prod_mod = _load_script_module("nemetyl.py")
    prod_help = prod_mod.build_parser().format_help()
    assert "--tokenizer" in prod_help
    assert "--output-dir" in prod_help
    assert "--no-groundtruth" not in prod_help
    assert "tshark" not in prod_help

    eval_mod = _load_script_module("nemetyl_eval.py")
    eval_parser = eval_mod.build_parser()
    parsed_full = eval_parser.parse_args(["full", "-t", "tshark", "--no-groundtruth", "dummy.pcap"])
    assert parsed_full.command == "full"
    assert parsed_full.tokenizer == "tshark"
    assert parsed_full.no_groundtruth is True

    parsed_meta = eval_parser.parse_args(["meta-merge", "-t", "nemesys", "-s", "1.2", "dummy.pcap"])
    assert parsed_meta.command == "meta-merge"
    assert parsed_meta.sigma == pytest.approx(1.2)


def test_nemetyl_eval_rejects_tshark_without_groundtruth(small_dns_pcap, tmp_path):
    eval_mod = _load_script_module("nemetyl_eval.py")
    rc = eval_mod.main(["full", "-t", "tshark", "--no-groundtruth", "-o", str(tmp_path), str(small_dns_pcap)])
    assert rc == 1


def test_nemetyl_production_and_eval_isolated_outputs(tmp_path):
    ntp_pcap = PROJECT_ROOT / "data" / "deduped-orig" / "ntp_SMIA-20111010_deduped-100.pcap"
    if not ntp_pcap.is_file():
        pytest.skip(f"Test PCAP not available: {ntp_pcap}")

    prod_mod = _load_script_module("nemetyl.py")
    prod_out = tmp_path / "nemetyl_prod"
    rc_prod = prod_mod.main(["-t", "4bytesfixed", "-o", str(prod_out), str(ntp_pcap)])
    assert rc_prod == 0
    assert (prod_out / "run-metadata.md").is_file()
    assert list(prod_out.rglob("NEMETYL-symbols-*.csv"))
    assert list(prod_out.rglob("NEMETYL-performance-statistics.csv"))

    eval_mod = _load_script_module("nemetyl_eval.py")
    eval_out = tmp_path / "nemetyl_eval_full"
    rc_eval = eval_mod.main(["full", "-t", "4bytesfixed", "-o", str(eval_out), str(ntp_pcap)])
    assert rc_eval == 0
    assert (eval_out / "run-metadata.md").is_file()
    assert list(eval_out.rglob("messagetype-combined-cluster-statistics.csv"))
    assert list(eval_out.rglob("messagetype-cluster-statistics.csv"))
    assert list(eval_out.rglob("NEMETYL-symbols-*.csv"))
    assert list(eval_out.rglob("NEMETYL-performance-statistics.csv"))

    eval_nogt_out = tmp_path / "nemetyl_eval_nogt"
    rc_nogt = eval_mod.main(["full", "-r", "-t", "4bytesfixed", "-o", str(eval_nogt_out), str(ntp_pcap)])
    assert rc_nogt == 0
    assert list(eval_nogt_out.rglob("NEMETYL-symbols-*.csv"))
    assert not list(eval_nogt_out.rglob("messagetype-combined-cluster-statistics.csv"))


def test_nemeftr_pipeline_helpers():
    from nemere.inference.nemeftrPipeline import (
        NEMEFTR_TOKENIZERS,
        build_nemeftr_run_title,
        format_refinement_label,
        generate_eps_grid,
    )

    assert "tshark" not in NEMEFTR_TOKENIZERS
    assert set(NEMEFTR_TOKENIZERS) == {"nemesys", "zeros", "4bytesfixed"}
    assert format_refinement_label("emzcPCAmocoSF", False) == "emzcPCAmocoSF"
    assert format_refinement_label("emzcPCAmocoSF", True) == "emzcPCAmocoSFle"
    assert format_refinement_label("none", True) == "none"
    assert format_refinement_label(None, True) is None
    assert build_nemeftr_run_title("cluster", "nemesys", 1.2, "emzcPCAmocoSF") == "cluster_nemesys-s1.2_emzcPCAmocoSF"
    assert build_nemeftr_run_title("true-fields", "tshark") == "true-fields_tshark"
    grid = generate_eps_grid(0.10, 0.20, 0.05)
    assert grid == [pytest.approx(0.10), pytest.approx(0.15), pytest.approx(0.20)]
    with pytest.raises(ValueError):
        generate_eps_grid(0.20, 0.10, 0.05)
    with pytest.raises(ValueError):
        generate_eps_grid(0.10, 0.20, 0.0)


def test_nemeftr_production_and_eval_cli_flags():
    prod_mod = _load_script_module("nemeftr.py")
    prod_help = prod_mod.build_parser().format_help()
    assert "--tokenizer" in prod_help
    assert "--output-dir" in prod_help
    assert "--no-groundtruth" not in prod_help
    assert "tshark" not in prod_help

    eval_mod = _load_script_module("nemeftr_eval.py")
    eval_parser = eval_mod.build_parser()
    parsed_cluster = eval_parser.parse_args(["cluster", "-t", "nemesys", "-s", "1.2", "-r", "dummy.pcap"])
    assert parsed_cluster.command == "cluster"
    assert parsed_cluster.sigma == pytest.approx(1.2)
    assert parsed_cluster.no_groundtruth is True

    parsed_ceps = eval_parser.parse_args(["cluster-eps", "--eps-min", "0.10", "--eps-max", "0.20", "--eps-step", "0.05", "dummy.pcap"])
    assert parsed_ceps.command == "cluster-eps"
    assert parsed_ceps.eps_min == pytest.approx(0.10)

    parsed_tf = eval_parser.parse_args(["true-fields", "dummy.pcap"])
    assert parsed_tf.command == "true-fields"

    parsed_tfeps = eval_parser.parse_args(["true-fields-eps", "--eps-min", "0.15", "--eps-max", "0.25", "dummy.pcap"])
    assert parsed_tfeps.command == "true-fields-eps"

    parsed_vis = eval_parser.parse_args(["visualize", "dummy.pcap"])
    assert parsed_vis.command == "visualize"


def test_nemeftr_production_and_eval_isolated_outputs(tmp_path):
    ntp_pcap = PROJECT_ROOT / "data" / "deduped-orig" / "ntp_SMIA-20111010_deduped-100.pcap"
    if not ntp_pcap.is_file():
        pytest.skip(f"Test PCAP not available: {ntp_pcap}")

    prod_mod = _load_script_module("nemeftr.py")
    prod_out = tmp_path / "nemeftr_prod"
    rc_prod = prod_mod.main(["-t", "4bytesfixed", "-o", str(prod_out), str(ntp_pcap)])
    assert rc_prod == 0
    assert (prod_out / "run-metadata.md").is_file()
    assert list(prod_out.rglob("segmentclusters-*.csv"))
    assert list(prod_out.rglob("*.tikz"))

    eval_mod = _load_script_module("nemeftr_eval.py")
    eval_out = tmp_path / "nemeftr_eval_cluster"
    rc_eval = eval_mod.main(["cluster", "-t", "4bytesfixed", "-o", str(eval_out), str(ntp_pcap)])
    assert rc_eval == 0
    assert (eval_out / "run-metadata.md").is_file()
    seg_stats = list(eval_out.rglob("segment-cluster-statistics.csv"))
    seg_comb = list(eval_out.rglob("segment-combined-cluster-statistics.csv"))
    assert seg_stats
    assert seg_comb
    assert seg_stats[0].read_text(encoding="utf-8").splitlines()[0].startswith("tokenrefine,clustering,postProcess,trace")
    assert seg_comb[0].read_text(encoding="utf-8").splitlines()[0].startswith("tokenrefine,clustering,postProcess,trace")
    assert list(eval_out.rglob("semanticTypeHypotheses-*.csv"))

    eval_nogt_out = tmp_path / "nemeftr_eval_nogt"
    rc_nogt = eval_mod.main(["cluster", "-r", "-t", "4bytesfixed", "-o", str(eval_nogt_out), str(ntp_pcap)])
    assert rc_nogt == 0
    assert list(eval_nogt_out.rglob("segmentclusters-*.csv"))
    assert list(eval_nogt_out.rglob("semanticTypeHypotheses-*.csv"))
    assert not list(eval_nogt_out.rglob("segment-cluster-statistics.csv"))


def test_exploratory_pca_investigations_cli_and_isolation(synthetic_unknown_pcap, tmp_path):
    exp_mod = _load_script_module("exploratory_pca_investigations.py")
    parser = exp_mod.build_parser()
    parsed = parser.parse_args(["--factor-analysis", "--wobble", "-r", "-o", str(tmp_path), "dummy.pcap"])
    assert parsed.factor_analysis is True
    assert parsed.wobble is True
    assert parsed.no_groundtruth is True
    assert parsed.refinement in exp_mod.PCA_REFINEMENT_CHOICES

    out_dir = tmp_path / "exploratory_out"
    rc = exp_mod.main([
        "--common-bounds", "-r", "--no-cache", "-l", str(RAW_LAYER),
        "-o", str(out_dir), str(synthetic_unknown_pcap),
    ])
    assert rc == 0
    assert (out_dir / "run-metadata.md").is_file()


def test_segment_cluster_container_duplicate_and_mixed_consolidation():
    from nemere.core.baseAlgorithms import generate_test_segments
    from nemere.inference.templates import DelegatingDC
    from nemere.validation.clusterInspector import ClusterLabel, SegmentClusterContainer

    segments = generate_test_segments()
    dc = DelegatingDC(segments)
    container = SegmentClusterContainer(dc)

    # 1. Intra-cluster duplicate segment with different labels -> consolidated to [mixed]
    c_label_0 = ClusterLabel(0)
    container.append((c_label_0, [("int: 2 Seg.s", segments[0]), ("flags: 1 Seg.s", segments[0]), ("int: 1 Seg.s", segments[1])]))
    assert len(container) == 1
    elem_dict_0 = {seg: lab for lab, seg in container[0][1]}
    assert len(container[0][1]) == 2
    assert elem_dict_0[segments[0]] == "[mixed]"
    assert elem_dict_0[segments[1]] == "int: 1 Seg.s"

    # 2. Appending an already existing cluster with a different label on segments[1] -> updates in place to [mixed]
    c_label_dup = ClusterLabel(1)
    container.append((c_label_dup, [("[mixed]", segments[0]), ("addr: 1 Seg.s", segments[1])]))
    assert len(container) == 1
    elem_dict_after_dup = {seg: lab for lab, seg in container[0][1]}
    assert elem_dict_after_dup[segments[0]] == "[mixed]"
    assert elem_dict_after_dup[segments[1]] == "[mixed]"

    # 3. __setitem__ with identical elements but differing labels -> updates in place to [mixed]
    c_label_2 = ClusterLabel(2)
    container.append((c_label_2, [("seq: 1 Seg.s", segments[2]), ("seq: 1 Seg.s", segments[3])]))
    assert len(container) == 2
    container[1] = (c_label_2, [("seq: 1 Seg.s", segments[2]), ("ts: 1 Seg.s", segments[3])])
    elem_dict_1 = {seg: lab for lab, seg in container[1][1]}
    assert elem_dict_1[segments[2]] == "seq: 1 Seg.s"
    assert elem_dict_1[segments[3]] == "[mixed]"


def test_create_cached_distances_preserves_filter_segments(synthetic_unknown_pcap):
    from nemere.inference.pipeline import create_cached_distances

    cd_filtered = create_cached_distances(
        str(synthetic_unknown_pcap),
        "value",
        RAW_LAYER,
        resolved_tokenizer="nemesys",
        sigma=0.9,
        filter_segments=True,
    )
    assert cd_filtered.filter is True

    cd_unfiltered = create_cached_distances(
        str(synthetic_unknown_pcap),
        "value",
        RAW_LAYER,
        resolved_tokenizer="nemesys",
        sigma=0.9,
        filter_segments=False,
    )
    assert cd_unfiltered.filter is False

    cd_default = create_cached_distances(
        str(synthetic_unknown_pcap),
        "value",
        RAW_LAYER,
        resolved_tokenizer="nemesys",
        sigma=0.9,
    )
    assert cd_default.filter is False

    # Calling configure_tokenizer without filtering preserves an existing filter=True
    cd_manual = CachedDistances(str(synthetic_unknown_pcap), "value", layer=RAW_LAYER)
    cd_manual.filter = True
    cd_manual.configure_tokenizer("nemesys", 0.9)
    assert cd_manual.filter is True
    cd_manual.configure_tokenizer("nemesys", 0.9, filtering=False)
    assert cd_manual.filter is False
