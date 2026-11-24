"""
Unit tests for batch/combine-reports.py.
"""
import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "batch" / "combine-reports.py"


def _load_combine_module():
    spec = importlib.util.spec_from_file_location("combine_reports", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


combine_reports = _load_combine_module()


class TestNemesysFms:
    def test_combines_score_statistics_and_sorts_descending(self, tmp_path):
        run_a = tmp_path / "dns_trace" / "nemesys-s1.2_run1"
        run_b = tmp_path / "dhcp_trace" / "nemesys-s0.6_run2"
        run_a.mkdir(parents=True)
        run_b.mkdir(parents=True)

        header = "inference,min,mean,max,median,std,exactcount,offbyonecount,offbymorecount,trueboundcount,runtime\n"
        (run_a / "ScoreStatistics.csv").write_text(
            header + "nemesys-s1.2,0.10,0.45,0.80,0.44,0.05,100,20,5,150,1.2\n"
        )
        (run_b / "ScoreStatistics.csv").write_text(
            header + "nemesys-s0.6,0.50,0.85,1.00,0.86,0.02,200,10,1,220,0.9\n"
        )

        rc = combine_reports.main(["nemesys-fms", str(tmp_path)])
        assert rc == 0

        out_xls = tmp_path / "ScoreStatistics-combined.xls"
        assert out_xls.is_file()
        assert out_xls.stat().st_size > 0

        # Without --force, existing output aborts with exit code 1
        assert combine_reports.main(["nemesys-fms", str(tmp_path)]) == 1
        # With --force, overwrites cleanly
        assert combine_reports.main(["nemesys-fms", "--force", str(tmp_path)]) == 0

    def test_no_score_statistics_returns_2(self, tmp_path):
        assert combine_reports.main(["nemesys-fms", str(tmp_path)]) == 2


class TestPcaStats:
    def test_combines_matching_pca_csvs_and_skips_absent(self, tmp_path):
        sub1 = tmp_path / "trace_a" / "run1"
        sub2 = tmp_path / "trace_b" / "run2"
        sub1.mkdir(parents=True)
        sub2.mkdir(parents=True)

        (sub1 / "pca-conditions-a.csv").write_text(
            "trace,cluster label,cluster size\ntrace_a,tf00,10\n"
        )
        (sub2 / "pca-conditions-a.csv").write_text(
            "trace,cluster label,cluster size\ntrace_b,tf01,20\n"
        )
        (sub1 / "subcluster-overview.csv").write_text(
            "trace,subclusters\ntrace_a,3\n"
        )

        rc = combine_reports.main(["pca-stats", str(tmp_path)])
        assert rc == 0

        combined_a = (tmp_path / "pca-conditions-a-combined.csv").read_text().splitlines()
        assert combined_a == [
            "trace,cluster label,cluster size",
            "trace_a,tf00,10",
            "trace_b,tf01,20",
        ]

        combined_overview = (tmp_path / "subcluster-overview-combined.csv").read_text().splitlines()
        assert combined_overview == [
            "trace,subclusters",
            "trace_a,3",
        ]

        # Absent stat files should not produce empty 0-byte outputs
        assert not (tmp_path / "pca-conditions-e1-combined.csv").exists()
        assert not (tmp_path / "padded-range-cutting-combined.csv").exists()

    def test_nemesys_subcommand_runs_both(self, tmp_path):
        run_dir = tmp_path / "ntp_trace" / "nemesys-s1.2"
        run_dir.mkdir(parents=True)
        (run_dir / "ScoreStatistics.csv").write_text(
            "inference,min,mean,max\nnemesys-s1.2,0.5,0.75,0.9\n"
        )
        (run_dir / "pca-conditions-f.csv").write_text(
            "trace,val\nntp_trace,42\n"
        )

        rc = combine_reports.main(["nemesys", str(tmp_path)])
        assert rc == 0
        assert (tmp_path / "ScoreStatistics-combined.xls").is_file()
        assert (tmp_path / "pca-conditions-f-combined.csv").is_file()


class TestNemetylResults:
    def test_runtitle_split_variants(self):
        assert combine_reports.runtitle_split("nemesys-dbscan-eps=0.12-min_samples=5-split") == [
            "nemesys", "dbscan", "0.12", "5", "split"
        ]
        assert combine_reports.runtitle_split("merged-nemesys-optics-eps=0.3-min_samples=3-minCsize") == [
            "nemesys", "optics", "0.3", "3", "merged-minCsize"
        ]

    def test_combines_nemetyl_subfolders(self, tmp_path):
        sub1 = tmp_path / "sig09-pcaMoco"
        sub2 = tmp_path / "sig12-raw"
        sub1.mkdir()
        sub2.mkdir()

        header = "run_title,trace,v_measure,homogeneity\n"
        (sub1 / "messagetype-combined-cluster-statistics.csv").write_text(
            header + "nemesys-dbscan-eps=0.15-min_samples=4-split,dns,0.82,0.90\n"
        )
        (sub2 / "messagetype-combined-cluster-statistics.csv").write_text(
            header + "merged-nemesys-optics-eps=0.20-min_samples=3,dhcp,0.77,0.85\n"
        )

        rc = combine_reports.main(["nemetyl", str(tmp_path)])
        assert rc == 0
        out_xls = tmp_path / "messagetype-overall-cluster-statistics.xls"
        assert out_xls.is_file()
        assert out_xls.stat().st_size > 0

        assert combine_reports.main(["nemetyl", str(tmp_path)]) == 1
        assert combine_reports.main(["nemetyl", "--force", str(tmp_path)]) == 0

    def test_incompatible_headers_raise_value_error(self, tmp_path):
        sub1 = tmp_path / "sig09-a"
        sub2 = tmp_path / "sig12-b"
        sub1.mkdir()
        sub2.mkdir()
        (sub1 / "messagetype-combined-cluster-statistics.csv").write_text(
            "run_title,trace,v_measure\nnemesys-dbscan-eps=0.1-min_samples=3,dns,0.8\n"
        )
        (sub2 / "messagetype-combined-cluster-statistics.csv").write_text(
            "run_title,trace,different_col\nnemesys-dbscan-eps=0.1-min_samples=3,dhcp,0.7\n"
        )

        with pytest.raises(ValueError, match="Headers not compatible"):
            combine_reports.main(["nemetyl", str(tmp_path)])

    def test_no_nemetyl_csvs_returns_2(self, tmp_path):
        assert combine_reports.main(["nemetyl", str(tmp_path)]) == 2

    def test_nemetyl_modern_and_stats_subcommand(self, tmp_path):
        run_dir = tmp_path / "ntp_trace" / "nemesys-s0.9_zerocharPCAmocoSF_20261124-120000"
        run_dir.mkdir(parents=True)
        (run_dir / "messagetype-combined-cluster-statistics.csv").write_text(
            "tokenrefine,clustering,postProcess,trace,precision,recall\n"
            "nemesys-sigma 0.9-zerocharPCAmocoSF,DBSCAN-eps 0.150 ms 3,split+merged,ntp_trace,0.92,0.88\n"
        )
        (run_dir / "messagetype-cluster-statistics.csv").write_text(
            "tokenrefine,clustering,postProcess,trace,conciseness\n"
            "nemesys-sigma 0.9-zerocharPCAmocoSF,DBSCAN-eps 0.150 ms 3,split+merged,ntp_trace,1.0\n"
        )
        (run_dir / "NEMETYL-performance-statistics.csv").write_text(
            "script,pcap,segmentation\nnemetyl_eval.py,ntp_trace,0.5\n"
        )

        assert combine_reports.main(["nemetyl-stats", "-q", str(tmp_path)]) == 0
        assert (tmp_path / "messagetype-cluster-statistics-combined.csv").is_file()
        assert (tmp_path / "NEMETYL-performance-statistics-combined.csv").is_file()

        assert combine_reports.main(["nemetyl", "-q", str(tmp_path)]) == 0
        assert (tmp_path / "messagetype-overall-cluster-statistics.xls").is_file()

    def test_nonexistent_basefolder_returns_1(self, tmp_path):
        assert combine_reports.main(["nemesys", str(tmp_path / "missing")]) == 1


class TestNemeftrResults:
    def test_combines_nemeftr_csvs_and_writes_scoretable(self, tmp_path):
        run_dir = tmp_path / "ntp_trace" / "cluster_nemesys-s1.2_emzcPCAmocoSF_20261124-120000"
        run_dir.mkdir(parents=True)
        (run_dir / "segment-cluster-statistics.csv").write_text(
            "tokenrefine,clustering,postProcess,trace,conciseness,cluster_label,most_freq_type,precision,recall,cluster_size\n"
            "nemesys-sigma 1.2-emzcPCAmocoSF,DBSCAN-eps 0.150 ms 3,,ntp_trace,1.0,tf00,timestamp:8,0.92,0.85,20\n"
            "nemesys-sigma 1.2-emzcPCAmocoSF,DBSCAN-eps 0.150 ms 3,,ntp_trace,1.0,NOISE,{'flags'},ratio:,0.05,2\n"
        )
        (run_dir / "segment-combined-cluster-statistics.csv").write_text(
            "tokenrefine,clustering,postProcess,trace,true positives,false positives,false negatives,true negatives,precision,recall,noise,unknown,total segs,unique segs\n"
            "nemesys-sigma 1.2-emzcPCAmocoSF,DBSCAN-eps 0.150 ms 3,,ntp_trace,50,2,5,200,0.96,0.91,2,0,40,30\n"
        )

        assert combine_reports.main(["nemeftr", "-q", str(tmp_path)]) == 0
        assert (tmp_path / "scoreTable.csv").is_file()
        assert (tmp_path / "segment-cluster-statistics-combined.csv").is_file()
        assert (tmp_path / "segment-combined-cluster-statistics-combined.csv").is_file()

        # Without --force, existing scoreTable.csv aborts with exit code 1
        assert combine_reports.main(["nemeftr", "-q", str(tmp_path)]) == 1
        # With --force, overwrites cleanly
        assert combine_reports.main(["nemeftr", "-q", "--force", str(tmp_path)]) == 0

    def test_no_nemeftr_csvs_returns_2(self, tmp_path):
        assert combine_reports.main(["nemeftr", "-q", str(tmp_path)]) == 2
