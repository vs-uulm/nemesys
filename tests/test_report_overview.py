"""
Unit and integration tests for batch/report-overview.py.
"""
import importlib.util
import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "batch" / "report-overview.py"


def _load_overview_module():
    spec = importlib.util.spec_from_file_location("report_overview", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


overview = _load_overview_module()


def _extract_embedded_json(html_text: str):
    match = re.search(
        r'<script id="report-data" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Embedded report-data JSON script tag not found"
    return json.loads(match.group(1))


class TestParsers:
    def test_parse_batch_dir_name(self):
        parsed = overview.parse_batch_dir_name("nemesys-512-refinement-e4b5910")
        assert parsed == {
            "prefix": "nemesys",
            "sequenceNumber": 512,
            "batchKind": "refinement",
            "gitCommit": "e4b5910",
        }
        other = overview.parse_batch_dir_name("custom-experiment")
        assert other["sequenceNumber"] is None
        assert other["gitCommit"] is None

    def test_parse_trace_name_smb_aliases(self):
        renamed = overview.parse_trace_name("smb_smbtorture_filtered_maxdiff-valcom-100")
        assert renamed == {"protocol": "smb", "traceSize": 100}
        legacy = overview.parse_trace_name("smbtorture_filtered_maxdiff-valcom-1000")
        assert legacy == {"protocol": "smb", "traceSize": 1000}

    def test_parse_inference_name(self):
        raw = overview.parse_inference_name("nemesys-s0.4")
        assert raw["tokenizer"] == "nemesys"
        assert raw["endianness"] == "big"
        assert raw["sigma"] == pytest.approx(0.4)
        assert raw["stage"] == "raw"
        assert raw["refinement"] == "none"

        refined_le = overview.parse_inference_name("nemesysle-s1.2_emzcPCAmocoSF-refined")
        assert refined_le["tokenizer"] == "nemesysle"
        assert refined_le["endianness"] == "little"
        assert refined_le["sigma"] == pytest.approx(1.2)
        assert refined_le["stage"] == "refined"
        assert refined_le["refinement"] == "emzcPCAmocoSF"

        bcdg_ref = overview.parse_inference_name("bcDeltaGaussLE1.2_original-refined")
        assert bcdg_ref["tokenizer"] == "bcDeltaGaussLE"
        assert bcdg_ref["endianness"] == "little"
        assert bcdg_ref["sigma"] == pytest.approx(1.2)
        assert bcdg_ref["stage"] == "refined"
        assert bcdg_ref["refinement"] == "original"

        bcdg_raw = overview.parse_inference_name("bcDeltaGauss0.9_withoutRefinement")
        assert bcdg_raw["tokenizer"] == "bcDeltaGauss"
        assert bcdg_raw["endianness"] == "big"
        assert bcdg_raw["sigma"] == pytest.approx(0.9)
        assert bcdg_raw["stage"] == "raw"
        assert bcdg_raw["refinement"] == "none"

        vv_ref = overview.parse_inference_name("ValueVariance200_char-refined")
        assert vv_ref["tokenizer"] == "ValueVariance200"
        assert vv_ref["stage"] == "refined"
        assert vv_ref["refinement"] == "char"

        zeros_ref = overview.parse_inference_name("zeros_emzcPCAmocoSF-refined")
        assert zeros_ref["tokenizer"] == "zeros"
        assert zeros_ref["endianness"] == "big"
        assert zeros_ref["stage"] == "refined"
        assert zeros_ref["refinement"] == "emzcPCAmocoSF"

    def test_parse_experiment_env(self, tmp_path):
        env_file = tmp_path / "experiment.env"
        env_file.write_text(
            '# Dissertation S. Kleber 2024\n\n'
            'DESCRIPTION="Message segmentation quality on WOOT 2018 dataset"\n'
            'input=( data/maxdiff-fromOrig/*-100*.pcap )\n'
            'sigmas=( 0.4 0.9 1.2 )\n'
            'refines=( original emzcPCAmocoSF )\n',
            encoding="utf-8",
        )
        parsed = overview.parse_experiment_env(env_file)
        assert parsed["comments"] == ["Dissertation S. Kleber 2024"]
        assert parsed["description"] == "Message segmentation quality on WOOT 2018 dataset"
        assert parsed["input"] == ["data/maxdiff-fromOrig/*-100*.pcap"]
        assert parsed["sigmas"] == ["0.4", "0.9", "1.2"]
        assert parsed["refines"] == ["original", "emzcPCAmocoSF"]

    def test_parse_run_metadata_multiple_entries(self, tmp_path):
        meta = tmp_path / "run-metadata.md"
        meta.write_text(
            "# Report Metadata\n\n"
            "fullCommandLine: scripts/nemesys_pca-refinement.py -s 0.4 -f original data/dns.pcap\n"
            "absolutepcapfilename: /abs/data/dns.pcap\n"
            "dcCacheFile: n/a\n"
            "gitCommit: e4b5910 (main)\n"
            "currentTime: 23.11.2026 00:22:30 CET\n"
            "scriptRuntime: 2.506 s\n"
            "host: TEST-HOST\n\n"
            "# Report Metadata\n\n"
            "fullCommandLine: scripts/nemesys_eval.py full -s 1.2 -f emzcPCAmocoSF data/dns.pcap\n"
            "scriptRuntime: 10.125 s\n"
            "host: TEST-HOST\n",
            encoding="utf-8",
        )
        entries = overview.parse_run_metadata(meta)
        assert len(entries) == 2
        assert entries[0]["parsedSigma"] == pytest.approx(0.4)
        assert entries[0]["parsedRefinement"] == "original"
        assert entries[0]["scriptRuntimeSec"] == pytest.approx(2.506)
        assert entries[0]["host"] == "TEST-HOST"
        assert entries[1]["parsedSigma"] == pytest.approx(1.2)
        assert entries[1]["parsedRefinement"] == "emzcPCAmocoSF"
        assert entries[1]["scriptRuntimeSec"] == pytest.approx(10.125)

    def test_parse_log_file_header_and_error(self, tmp_path):
        ok_log = tmp_path / "dns_trace-100_emzcPCAmocoSF_s1.2.log"
        ok_log.write_text(
            "=== NEMESYS Evaluation Run ===\n"
            "Trace:       data/dns_trace-100.pcap\n"
            "Refinement:  emzcPCAmocoSF\n"
            "Sigma:       1.2\n"
            "Layer:       default\n"
            "Endian:      big (default)\n"
            "Started:     2026-11-22T23:49:18Z\n"
            "Command:     uv run scripts/nemesys_eval.py full -s 1.2 -f emzcPCAmocoSF data/dns_trace-100.pcap\n"
            "==============================\n"
            "Write report to reports/dns_trace-100/nemesys-s1.2_emzcPCAmocoSF-refined_20261122-234942\n",
            encoding="utf-8",
        )
        parsed_ok = overview.parse_log_file(ok_log, "batch/dns_trace-100_emzcPCAmocoSF_s1.2.log")
        assert parsed_ok["status"] == "ok"
        assert parsed_ok["trace"] == "dns_trace-100"
        assert parsed_ok["refinement"] == "emzcPCAmocoSF"
        assert parsed_ok["sigma"] == pytest.approx(1.2)
        assert parsed_ok["writtenFolders"] == ["nemesys-s1.2_emzcPCAmocoSF-refined_20261122-234942"]

        err_log = tmp_path / "smb_trace-100.log"
        err_log.write_text(
            "Trace: smb_trace-100.pcap\n"
            "Traceback (most recent call last):\n"
            "ValueError: boom\n",
            encoding="utf-8",
        )
        parsed_err = overview.parse_log_file(err_log, "batch/smb_trace-100.log")
        assert parsed_err["status"] == "error"
        assert "Traceback" in parsed_err["errorExcerpt"]

        inc_log = tmp_path / "dns_incomplete-1000.log"
        inc_log.write_text(
            "Trace: dns_incomplete-1000.pcap\n"
            "ClusterAutoconfException('No knee could be found'). Falling back to OPTICS.\n",
            encoding="utf-8",
        )
        parsed_inc = overview.parse_log_file(inc_log, "batch/dns_incomplete-1000.log")
        assert parsed_inc["status"] == "incomplete"
        assert "OPTICS" in parsed_inc["errorExcerpt"]


class TestScanAndRender:
    def test_end_to_end_synthetic_reports(self, tmp_path):
        reports_dir = tmp_path / "reports"
        batch_dir = reports_dir / "nemesys-512-refinement-e4b5910"
        trace_dir = batch_dir / "dns_sample_maxdiff-100"
        raw_dir = trace_dir / "nemesys-s1.2_20261122-234942"
        ref_dir = trace_dir / "nemesys-s1.2_emzcPCAmocoSF-refined_20261122-234942"
        raw_dir.mkdir(parents=True)
        ref_dir.mkdir(parents=True)

        # Include </script> inside description to verify safe JSON embedding
        (batch_dir / "experiment.env").write_text(
            'DESCRIPTION="Eval </script> test"\n'
            'input=( data/dns_sample_maxdiff-100.pcap )\n'
            'sigmas=( 1.2 )\n'
            'refines=( emzcPCAmocoSF )\n',
            encoding="utf-8",
        )
        (batch_dir / "ScoreStatistics-combined.xls").write_bytes(b"fake-xls")
        (batch_dir / "dns_sample_maxdiff-100_emzcPCAmocoSF_s1.2.log").write_text(
            "=== NEMESYS Evaluation Run ===\n"
            "Trace:       data/dns_sample_maxdiff-100.pcap\n"
            "Refinement:  emzcPCAmocoSF\n"
            "Sigma:       1.2\n"
            "Started:     2026-11-22T23:49:18Z\n"
            "==============================\n"
            "Write report to reports/dns_sample_maxdiff-100/nemesys-s1.2_20261122-234942\n"
            "Write report to reports/dns_sample_maxdiff-100/nemesys-s1.2_emzcPCAmocoSF-refined_20261122-234942\n",
            encoding="utf-8",
        )

        (trace_dir / "run-metadata.md").write_text(
            "# Report Metadata\n\n"
            "fullCommandLine: scripts/nemesys_eval.py full -s 1.2 -f emzcPCAmocoSF data/dns_sample_maxdiff-100.pcap\n"
            "absolutepcapfilename: /abs/data/dns_sample_maxdiff-100.pcap\n"
            "dcCacheFile: n/a\n"
            "gitCommit: e4b5910abcd (main)\n"
            "currentTime: 23.11.2026 00:49:45 CET\n"
            "scriptRuntime: 4.25 s\n"
            "host: WORKSTATION\n",
            encoding="utf-8",
        )

        score_header = "inference,min,mean,max,median,std,exactcount,offbyonecount,offbymorecount,runtime\n"
        (raw_dir / "ScoreStatistics.csv").write_text(
            score_header + "nemesys-s1.2,0.20,0.40,0.60,0.41,0.10,40,30,10,-1.0\n",
            encoding="utf-8",
        )
        (ref_dir / "ScoreStatistics.csv").write_text(
            score_header + "nemesys-s1.2_emzcPCAmocoSF-refined,0.50,0.80,0.95,0.82,0.08,85,10,5,-1.0\n",
            encoding="utf-8",
        )
        (ref_dir / "FormatMatchMetrics.csv").write_text(
            "Message,Score,I,M,N,S,MG,SP\naabb,0.8,5,4,0,0,0.8,1.0\nccdd,0.9,5,4,0,0,0.9,1.0\n",
            encoding="utf-8",
        )
        (ref_dir / "subcluster-overview.csv").write_text(
            "trace,cluster label,cluster size,max segment length,interesting,length diff,# unique,is char,min dissimilarity,max dissimilarity,mean dissimilarity\n"
            "dns_sample_maxdiff-100,tf00,34,2,True,0,7,False,0.01,0.12,0.02\n",
            encoding="utf-8",
        )
        (ref_dir / "TrueDataTypeOverlays.csv").write_text(
            "Field name  /  inf per true,min len,max len,sum,all nulls,underspecific,exact,2,3\n"
            "id,2,2,100,0,10,85,5,\n",
            encoding="utf-8",
        )

        # Also add a standalone trace directory directly inside reports/
        standalone = reports_dir / "ntp_adhoc-100" / "nemesys-s0.9_20261120-101010"
        standalone.mkdir(parents=True)
        (standalone / "ScoreStatistics.csv").write_text(
            score_header + "nemesys-s0.9,0.30,0.65,0.90,0.66,0.12,70,20,10,0.5\n",
            encoding="utf-8",
        )

        out_html = reports_dir / "index.html"
        out_json = tmp_path / "summary.json"
        rc = overview.main(["--reports-dir", str(reports_dir), "--output", str(out_html), "--json-out", str(out_json)])
        assert rc == 0
        assert out_html.is_file()
        assert out_json.is_file()

        html_text = out_html.read_text(encoding="utf-8")
        # Ensure </script> inside JSON was escaped
        assert '"Eval <\\/script> test"' in html_text
        embedded = _extract_embedded_json(html_text)
        assert embedded["summary"]["batchCount"] == 2
        assert embedded["summary"]["runCount"] == 3
        assert embedded["summary"]["refinedRunCount"] == 1
        assert embedded["summary"]["rawRunCount"] == 2
        assert embedded["summary"]["incompleteLogCount"] == 0

        refined_runs = [r for r in embedded["runs"] if r["stage"] == "refined"]
        assert len(refined_runs) == 1
        ref_run = refined_runs[0]
        assert ref_run["metrics"]["mean"] == pytest.approx(0.80)
        assert ref_run["metrics"]["messageCount"] == 2
        assert ref_run["rawComparison"]["rawMean"] == pytest.approx(0.40)
        assert ref_run["rawComparison"]["deltaMean"] == pytest.approx(0.40)
        assert ref_run["subclusters"]["count"] == 1
        assert ref_run["overlays"]["dataTypes"][0]["name"] == "id"
        assert ref_run["metadata"]["host"] == "WORKSTATION"
        assert ref_run["logName"] == "dns_sample_maxdiff-100_emzcPCAmocoSF_s1.2.log"

    def test_missing_reports_dir_returns_error(self, tmp_path):
        rc = overview.main(["--reports-dir", str(tmp_path / "does-not-exist")])
        assert rc == 1

    def test_real_reports_links_resolve(self, tmp_path):
        real_reports = REPO_ROOT / "reports"
        if not real_reports.is_dir():
            pytest.skip("No reports/ directory in repository")

        out_html = tmp_path / "overview.html"
        data = overview.generate_report_overview(real_reports, out_html)
        html_text = out_html.read_text(encoding="utf-8")
        embedded = _extract_embedded_json(html_text)
        assert embedded["summary"] == data["summary"]

        # Verify every relative href resolves to an existing file or directory
        hrefs = []
        for batch in embedded["batches"]:
            hrefs.append(batch["href"])
            if batch.get("experimentEnv"):
                hrefs.append(batch["experimentEnv"]["href"])
            hrefs.extend(a["href"] for a in batch["artifacts"])
            hrefs.extend(l["href"] for l in batch["logs"])
            for tr in batch["traces"]:
                hrefs.append(tr["href"])
                if tr.get("metadataHref"):
                    hrefs.append(tr["metadataHref"])
        for run in embedded["runs"]:
            hrefs.append(run["href"])
            hrefs.append(run["traceHref"])
            hrefs.append(run["scoreCsvHref"])
            if run.get("logHref"):
                hrefs.append(run["logHref"])
            hrefs.extend(f["href"] for f in run["files"])

        assert len(hrefs) > 0
        for href in hrefs:
            resolved = (out_html.parent / unquote(href)).resolve()
            assert resolved.exists(), f"Broken href '{href}' -> {resolved}"

    def test_batch_dir_with_batch_level_run_metadata_and_trueboundcount(self, tmp_path):
        """Batch dirs containing run-metadata.md (written by batch/common.sh) stay classified as batches."""
        reports_dir = tmp_path / "reports"
        batch_dir = reports_dir / "nemesys-505-refinement-abc1234"
        run_dir = batch_dir / "ntp_trace-100" / "nemesys-s1.2_emzcPCAmocoSF-2026-11-23-120000"
        run_dir.mkdir(parents=True)

        (batch_dir / "run-metadata.md").write_text(
            "# Batch Report Metadata\n\nfullCommandLine: batch/eval-nemesys.sh\n",
            encoding="utf-8",
        )
        (run_dir / "ScoreStatistics.csv").write_text(
            "inference,min,mean,max,median,std,exactcount,offbyonecount,offbymorecount,trueboundcount,runtime\n"
            "nemesys-s1.2_emzcPCAmocoSF,0.40,0.75,0.95,0.76,0.10,80,10,5,100,-1.0\n",
            encoding="utf-8",
        )

        data = overview.scan_reports(reports_dir)
        assert len(data["batches"]) == 1
        batch = data["batches"][0]
        assert batch["kind"] == "batch"
        assert len(batch["traces"]) == 1
        assert batch["traces"][0]["name"] == "ntp_trace-100"
        assert len(data["runs"]) == 1
        assert data["runs"][0]["metrics"]["trueBoundCount"] == 100

    def test_nemetyl_batch_logs_and_clustering_runs(self, tmp_path):
        reports_dir = tmp_path / "reports"
        batch_dir = reports_dir / "nemetyl-414-clustering-abc1234"
        run_dir = batch_dir / "ntp_SMIA-20111010_maxdiff-100" / "nemesys-s0.9_zerocharPCAmocoSF_20261124-120000"
        run_dir.mkdir(parents=True)

        (batch_dir / "experiment.env").write_text(
            'DESCRIPTION="NEMETYL test batch"\n'
            'MODE="full"\n'
            'segmenters=( nemesys tshark )\n'
            'input=( data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap )\n'
            'sigmas=( 0.9 )\n'
            'refines=( zerocharPCAmocoSF )\n',
            encoding="utf-8",
        )
        (batch_dir / "ntp_SMIA-20111010_maxdiff-100_nemesys_zerocharPCAmocoSF_s0.9.log").write_text(
            "=== NEMETYL Message Type Evaluation Run ===\n"
            "Mode:        full\n"
            "Trace:       data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap\n"
            "Segmenter:   nemesys\n"
            "Refinement:  zerocharPCAmocoSF\n"
            "Sigma:       0.9\n"
            "Started:     2026-11-24T12:00:00Z\n"
            "==================================================\n"
            "Write message cluster statistics to reports/nemetyl-414-clustering-abc1234/ntp_SMIA-20111010_maxdiff-100/nemesys-s0.9_zerocharPCAmocoSF_20261124-120000/messagetype-combined-cluster-statistics.csv...\n",
            encoding="utf-8",
        )
        (run_dir / "messagetype-combined-cluster-statistics.csv").write_text(
            "tokenrefine,clustering,postProcess,trace,true positives,false positives,false negatives,true negatives,precision,recall,noise,unknown,total segs,unique segs\n"
            "nemesys-sigma 0.9-zerocharPCAmocoSF,DBSCAN-eps 0.150 ms 3,split+merged,ntp_SMIA-20111010_maxdiff-100,100,5,10,885,0.95,0.91,2,0,100,100\n",
            encoding="utf-8",
        )

        data = overview.scan_reports(reports_dir)
        assert data["summary"]["batchCount"] == 1
        assert data["summary"]["runCount"] == 0
        assert data["summary"]["clusteringRunCount"] == 1
        assert data["summary"]["incompleteLogCount"] == 0
        batch = data["batches"][0]
        assert batch["kind"] == "batch"
        assert batch["experimentEnv"]["segmenters"] == ["nemesys", "tshark"]
        assert batch["logs"][0]["status"] == "ok"
        assert batch["logs"][0]["segmenter"] == "nemesys"
        assert batch["logs"][0]["sigma"] == pytest.approx(0.9)
        trace = batch["traces"][0]
        assert trace["incompleteRunFolders"] == []
        assert trace["clusteringRunCount"] == 1
        assert trace["clusteringRuns"][0]["bestPrecision"] == pytest.approx(0.95)
        assert trace["clusteringRuns"][0]["bestRecall"] == pytest.approx(0.91)

    def test_nemeftr_batch_logs_and_field_type_runs(self, tmp_path):
        reports_dir = tmp_path / "reports"

        # 1. Segment-clustering NEMEFTR batch (cft-*)
        cft_dir = reports_dir / "cft-352-clustering-abc1234"
        cft_run = cft_dir / "ntp_SMIA-20111010_maxdiff-100" / "cluster_nemesys-s1.2_emzcPCAmocoSF_20261124-120000"
        cft_run.mkdir(parents=True)
        (cft_dir / "experiment.env").write_text(
            'DESCRIPTION="NEMEFTR cluster test batch"\n'
            'MODE="cluster"\n'
            'segmenters=( nemesys )\n'
            'input=( data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap )\n'
            'sigmas=( 1.2 )\n'
            'refines=( emzcPCAmocoSF )\n',
            encoding="utf-8",
        )
        (cft_dir / "ntp_SMIA-20111010_maxdiff-100_nemesys_emzcPCAmocoSF_s1.2.log").write_text(
            "=== NEMEFTR Field Type Evaluation Run ===\n"
            "Mode:        cluster\n"
            "Trace:       data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap\n"
            "Segmenter:   nemesys\n"
            "Refinement:  emzcPCAmocoSF\n"
            "Sigma:       1.2\n"
            "Started:     2026-11-24T12:00:00Z\n"
            "==================================================\n"
            "Write segment cluster statistics to reports/cft-352-clustering-abc1234/ntp_SMIA-20111010_maxdiff-100/cluster_nemesys-s1.2_emzcPCAmocoSF_20261124-120000/segment-cluster-statistics.csv...\n",
            encoding="utf-8",
        )
        (cft_run / "segment-combined-cluster-statistics.csv").write_text(
            "tokenrefine,clustering,postProcess,trace,true positives,false positives,false negatives,true negatives,precision,recall,noise,unknown,total segs,unique segs\n"
            "nemesys-sigma 1.2-emzcPCAmocoSF,DBSCAN-eps 0.150 ms 3,,ntp_SMIA-20111010_maxdiff-100,80,4,8,400,0.95,0.91,2,0,60,40\n",
            encoding="utf-8",
        )

        # 2. True-fields NEMEFTR batch (tft-*)
        tft_dir = reports_dir / "tft-350-clustering-abc1234"
        tft_run = tft_dir / "ntp_SMIA-20111010_maxdiff-100" / "true-fields_tshark_20261124-120500"
        tft_run.mkdir(parents=True)
        (tft_dir / "ntp_SMIA-20111010_maxdiff-100_true-fields.log").write_text(
            "=== NEMEFTR Field Type Evaluation Run ===\n"
            "Mode:        true-fields\n"
            "Trace:       data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap\n"
            "Started:     2026-11-24T12:05:00Z\n"
            "==================================================\n"
            "Write field type cluster elements to reports/tft-350-clustering-abc1234/ntp_SMIA-20111010_maxdiff-100/true-fields_tshark_20261124-120500/ClusterElements-ntp.csv...\n",
            encoding="utf-8",
        )
        (tft_run / "segment-cluster-statistics.csv").write_text(
            "run_title,trace,conciseness,cluster_label,most_freq_type,precision,recall,cluster_size\n"
            "canberra,ntp_SMIA-20111010_maxdiff-100,1.0,tf00,timestamp:8,0.98,0.90,20\n",
            encoding="utf-8",
        )

        data = overview.scan_reports(reports_dir)
        assert data["summary"]["batchCount"] == 2
        assert data["summary"]["runCount"] == 0
        assert data["summary"]["fieldTypeRunCount"] == 2
        assert data["summary"]["incompleteLogCount"] == 0
        for batch in data["batches"]:
            assert batch["logs"][0]["status"] == "ok"
            assert batch["traces"][0]["incompleteRunFolders"] == []
            assert batch["traces"][0]["fieldTypeRunCount"] == 1
