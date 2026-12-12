"""
End-to-End Integration Tests for Main Pipeline, Check, Transform, and Research Scripts.

Automates functionality verification for all entry-point scripts:
1. Core inference pipelines (nemesys, nemesys_eval, nemeftr, nemeftr_eval, nemetyl, nemetyl_eval)
2. Check, debug, and exploratory scripts (check_*, debug_*, exploratory_*, legacy_*)
3. Trace prep, transform, and batch report combining scripts (prep_*, transform_*, batch/combine-reports.py)
4. Research scripts (research_*)
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
DATA_DIR = REPO_ROOT / "data"

PCAP_DNS_2 = DATA_DIR / "deduped-orig" / "dns_ictf2010_deduped-2.pcap"
PCAP_NTP_100 = DATA_DIR / "deduped-orig" / "ntp_SMIA-20111010_deduped-100.pcap"
PCAP_NTP_MAXDIFF = DATA_DIR / "maxdiff-fromOrig" / "ntp_SMIA-20111010_maxdiff-100.pcap"


def run_script(script_name: str, args: list, input_text: str = "exit\n", timeout: int = 60) -> subprocess.CompletedProcess:
    """Helper to run a script in subprocess with repo root in PYTHONPATH and captured input."""
    script_path = str(REPO_ROOT / script_name if "/" in script_name else SCRIPTS_DIR / script_name)
    cmd = [sys.executable, script_path] + [str(a) for a in args]

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    src_path = str(REPO_ROOT / "src")
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}"
    else:
        env["PYTHONPATH"] = src_path

    res = subprocess.run(
        cmd,
        input=input_text.encode("utf-8") if input_text else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=timeout,
    )
    return res


class TestCoreScriptsE2E:
    """Test core inference pipelines."""

    def test_nemesys_original(self, tmp_path):
        res = run_script("nemesys.py", ["-f", "original", "--sigma", "0.6", "-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemesys.py (original) failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Segment messages..." in stdout or "Segmented and refined" in stdout

    def test_nemesys_default_nemepca(self, tmp_path):
        res = run_script("nemesys.py", ["-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemesys.py (default NEMEPCA) failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Segmented and refined" in stdout or "inferredMessages.tikz" in stdout

    def test_nemeftr(self, tmp_path):
        res = run_script("nemeftr.py", ["-o", str(tmp_path), str(PCAP_NTP_100)])
        assert res.returncode == 0, f"nemeftr.py failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "clusters generated" in stdout
        assert list(tmp_path.rglob("segmentclusters-*.csv"))
        assert list(tmp_path.rglob("*.tikz"))

    def test_nemetyl(self, tmp_path):
        res = run_script("nemetyl.py", ["-o", str(tmp_path), str(PCAP_NTP_100)])
        assert res.returncode == 0, f"nemetyl.py failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Clusters found" in stdout or "Align each cluster" in stdout
        assert list(tmp_path.rglob("NEMETYL-symbols-*.csv"))
        assert list(tmp_path.rglob("NEMETYL-performance-statistics.csv"))


class TestCheckAndExploratoryScriptsE2E:
    """Test check, debug, exploratory, and legacy parsing scripts."""

    def test_check_parse_compare(self):
        res = run_script("check_parse-compare.py", [str(PCAP_DNS_2)])
        assert res.returncode == 0, f"check_parse-compare.py failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Dissection ran in" in stdout or "Loaded PCAP in:" in stdout

    def test_check_parse_json(self):
        res = run_script("check_parse-json.py", [str(PCAP_DNS_2)])
        assert res.returncode == 0, f"check_parse-json.py failed: {res.stderr.decode()}"

    def test_check_pcap_info(self):
        res = run_script("check_pcap-info.py", [str(PCAP_DNS_2)])
        assert res.returncode == 0, f"check_pcap-info.py failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Number of messages:" in stdout

    def test_debug_parsing(self):
        res = run_script("debug_parsing.py", ["--file", "data/deduped-orig/dns_ictf2010_deduped-2.pcap"])
        assert res.returncode == 0, f"debug_parsing.py failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Parsed messages in: dissectedMessages" in stdout or "Dissection ran in" in stdout

    def test_exploratory_pca_investigations(self, tmp_path):
        res = run_script("exploratory_pca_investigations.py", ["-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"exploratory_pca_investigations.py failed: {res.stderr.decode()}"
        assert (tmp_path / "run-metadata.md").is_file()
        assert list(tmp_path.rglob("distances-exploratory-nemesys-segments*.pdf"))

    def test_legacy_parser_testcase(self):
        res = run_script("legacy_parser_testcase.py", [])
        assert res.returncode == 0, f"legacy_parser_testcase.py failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "ntp.flags" in stdout


class TestPrepAndTransformScriptsE2E:
    """Test prep and transform scripts."""

    def test_prep_deduplicate_trace(self, tmp_path):
        test_pcap = tmp_path / "sample.pcap"
        shutil.copy(PCAP_DNS_2, test_pcap)
        res = run_script("prep_deduplicate-trace.py", ["-p", "1", str(test_pcap)])
        assert res.returncode == 0, f"prep_deduplicate-trace.py failed: {res.stderr.decode()}"

    def test_prep_filter_maxdiff_trace(self, tmp_path):
        test_pcap = tmp_path / "sample.pcap"
        shutil.copy(PCAP_DNS_2, test_pcap)
        res = run_script("prep_filter-maxdiff-trace.py", ["-p", "1", "-r", str(test_pcap)])
        assert res.returncode == 0, f"prep_filter-maxdiff-trace.py failed: {res.stderr.decode()}"

    def test_transform_combine_nemeftr(self, tmp_path):
        run_dir = tmp_path / "ntp_trace" / "cluster_run"
        run_dir.mkdir(parents=True)
        (run_dir / "segment-cluster-statistics.csv").write_text(
            "run_title,trace,conciseness,cluster_label,most_freq_type,precision,recall,cluster_size\n"
            "nemesys-s1.2,ntp,1.0,tf00,timestamp:8,0.92,0.88,25\n"
        )
        res = run_script("batch/combine-reports.py", ["nemeftr", "-q", "-f", str(tmp_path)])
        assert res.returncode == 0, f"combine-reports.py nemeftr failed: {res.stderr.decode()}"
        assert (tmp_path / "scoreTable.csv").is_file()
        assert (tmp_path / "segment-cluster-statistics-combined.csv").is_file()

    def test_transform_combine_nemesys_fms(self, tmp_path):
        run_dir = tmp_path / "dns_trace" / "nemesys-s1.2"
        run_dir.mkdir(parents=True)
        (run_dir / "ScoreStatistics.csv").write_text(
            "inference,min,mean,max,median,std,exactcount,offbyonecount,offbymorecount,trueboundcount,runtime\n"
            "nemesys-s1.2,0.50,0.75,0.90,0.76,0.10,10,2,1,15,1.23\n"
        )
        res = run_script("batch/combine-reports.py", ["nemesys-fms", "-q", "-f", str(tmp_path)])
        assert res.returncode == 0, f"combine-reports.py nemesys-fms failed: {res.stderr.decode()}"
        assert (tmp_path / "ScoreStatistics-combined.xls").is_file()

    def test_transform_combine_nemetyl_results(self, tmp_path):
        sub = tmp_path / "sig1.2-original"
        sub.mkdir(parents=True)
        (sub / "messagetype-combined-cluster-statistics.csv").write_text(
            "run_title,trace,v_measure\n"
            "nemesys-DBSCAN-eps=0.5-min_samples=3-merged,dns,0.85\n"
        )
        res = run_script("batch/combine-reports.py", ["nemetyl", "-q", "-f", str(tmp_path)])
        assert res.returncode == 0, f"combine-reports.py nemetyl failed: {res.stderr.decode()}"
        assert (tmp_path / "messagetype-overall-cluster-statistics.xls").is_file()

    def test_transform_combine_stats(self, tmp_path):
        sub = tmp_path / "dns_trace" / "run1"
        sub.mkdir(parents=True)
        (sub / "subcluster-parameters.csv").write_text(
            "trace,cluster,k,eps\ndns,0,4,0.5\n"
        )
        res = run_script("batch/combine-reports.py", ["pca-stats", "-q", str(tmp_path)])
        assert res.returncode == 0, f"combine-reports.py pca-stats failed: {res.stderr.decode()}"
        assert (tmp_path / "subcluster-parameters-combined.csv").is_file()


class TestResearchScriptsE2E:
    """Test unified evaluation CLI and remaining research scripts."""

    def test_nemeftr_eval_cluster(self, tmp_path):
        res = run_script("nemeftr_eval.py", ["cluster", "-o", str(tmp_path), str(PCAP_NTP_100)])
        assert res.returncode == 0, f"nemeftr_eval.py cluster failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "clusters generated" in stdout
        assert list(tmp_path.rglob("segment-cluster-statistics.csv"))
        assert list(tmp_path.rglob("segment-combined-cluster-statistics.csv"))

    def test_nemeftr_eval_cluster_eps(self, tmp_path):
        res = run_script(
            "nemeftr_eval.py",
            ["cluster-eps", "--eps-min", "0.15", "--eps-max", "0.20", "--eps-step", "0.05", "-o", str(tmp_path), str(PCAP_DNS_2)],
        )
        assert res.returncode == 0, f"nemeftr_eval.py cluster-eps failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Clustering eps=" in stdout
        assert list(tmp_path.rglob("segment-cluster-statistics.csv"))

    def test_nemeftr_eval_true_fields(self, tmp_path):
        res = run_script("nemeftr_eval.py", ["true-fields", "-o", str(tmp_path), str(PCAP_NTP_100)])
        assert res.returncode == 0, f"nemeftr_eval.py true-fields failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "clusters generated" in stdout
        assert list(tmp_path.rglob("segment-cluster-statistics.csv"))
        assert list(tmp_path.rglob("segment-combined-cluster-statistics.csv"))

    def test_nemeftr_eval_true_fields_eps(self, tmp_path):
        res = run_script(
            "nemeftr_eval.py",
            ["true-fields-eps", "--eps-min", "0.15", "--eps-max", "0.20", "--eps-step", "0.05", "-o", str(tmp_path), str(PCAP_DNS_2)],
        )
        assert res.returncode == 0, f"nemeftr_eval.py true-fields-eps failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Clustering segments..." in stdout
        assert list(tmp_path.rglob("segment-cluster-statistics.csv"))

    def test_nemesys_eval_deviation_plot(self, tmp_path):
        res = run_script("nemesys_eval.py", ["deviation-plot", "-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemesys_eval.py deviation-plot failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Segmented and refined" in stdout
        assert list(tmp_path.glob("*.pdf")), "Expected deviation plot PDF in output dir"

    def test_nemesys_eval_direct_bcdg(self, tmp_path):
        res = run_script("nemesys_eval.py", ["direct", "-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemesys_eval.py direct failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Calculate FMS..." in stdout

    def test_nemesys_eval_direct_value_variance(self, tmp_path):
        res = run_script("nemesys_eval.py", ["direct", "--analyzer", "value-variance", "-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemesys_eval.py direct --analyzer value-variance failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Segmented and refined" in stdout
        assert "Calculate FMS..." in stdout

    def test_nemesys_eval_full_nemesys(self, tmp_path):
        res = run_script("nemesys_eval.py", ["full", "-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemesys_eval.py full failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Format Match Scores" in stdout

    def test_nemesys_eval_full_zeros(self, tmp_path):
        res = run_script("nemesys_eval.py", ["full", "--tokenizer", "zeros", "-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemesys_eval.py full --tokenizer zeros failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Format Match Scores" in stdout

    def test_nemetyl_eval_full(self, tmp_path):
        res = run_script("nemetyl_eval.py", ["full", "-o", str(tmp_path), str(PCAP_NTP_100)])
        assert res.returncode == 0, f"nemetyl_eval.py full failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Align each cluster" in stdout
        assert list(tmp_path.rglob("messagetype-combined-cluster-statistics.csv"))
        assert list(tmp_path.rglob("messagetype-cluster-statistics.csv"))
        assert list(tmp_path.rglob("NEMETYL-symbols-*.csv"))

    def test_nemetyl_eval_meta_merge(self, tmp_path):
        res = run_script("nemetyl_eval.py", ["meta-merge", "-o", str(tmp_path), str(PCAP_NTP_100)])
        assert res.returncode == 0, f"nemetyl_eval.py meta-merge failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Clusters found" in stdout
        assert list(tmp_path.rglob("messagetype-cluster-statistics.csv"))

    def test_nemeftr_eval_visualize(self, tmp_path):
        res = run_script("nemeftr_eval.py", ["visualize", "-o", str(tmp_path), str(PCAP_DNS_2)])
        assert res.returncode == 0, f"nemeftr_eval.py visualize failed: {res.stderr.decode()}"
        stdout = res.stdout.decode()
        assert "Plot dissimilarities..." in stdout
        assert list(tmp_path.rglob("*.pdf"))
