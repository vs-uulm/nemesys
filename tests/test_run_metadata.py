import os
import tempfile
from os.path import join, exists, isfile

from nemere.core.evaluationHelpers import StartupFilecheck, write_run_metadata


def test_write_run_metadata_creates_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        write_run_metadata(tmpdir, pcapfilename="/path/to/trace.pcap", dcCacheFile="test.cache", scriptRuntime=12.345)
        metadata_file = join(tmpdir, "run-metadata.md")
        assert exists(metadata_file)
        assert isfile(metadata_file)

        with open(metadata_file, "r") as f:
            content = f.read()

        assert "# Report Metadata" in content
        assert "fullCommandLine:" in content
        assert "absolutepcapfilename: /path/to/trace.pcap" in content
        assert "dcCacheFile: test.cache" in content
        assert "gitCommit:" in content
        assert "currentTime:" in content
        assert "scriptRuntime: 12.345 s" in content
        assert "host:" in content


def test_startup_filecheck_write_report_metadata():
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_pcap = join(tmpdir, "sample.pcap")
        with open(fake_pcap, "wb") as f:
            f.write(b"dummy pcap data")

        report_dir = join(tmpdir, "reports_sample")
        filechecker = StartupFilecheck(fake_pcap, reportFullPath=report_dir)
        ts_folder = filechecker.report_with_timestamp("sub_inference")

        filechecker.write_report_metadata(dcCacheFile="cached.ddc", scriptRuntime=5.0)

        # Root report folder metadata
        root_metadata = join(report_dir, "run-metadata.md")
        assert exists(root_metadata)
        with open(root_metadata, "r") as f:
            content_root = f.read()
        assert "absolutepcapfilename: " + fake_pcap in content_root
        assert "dcCacheFile: cached.ddc" in content_root
        assert "scriptRuntime: 5.000 s" in content_root

        # Subfolder metadata
        sub_metadata = join(ts_folder, "run-metadata.md")
        assert exists(sub_metadata)
        with open(sub_metadata, "r") as f:
            content_sub = f.read()
        assert "absolutepcapfilename: " + fake_pcap in content_sub
