"""Unit tests for the pcapy-ng PCAPImporter drop-in replacement."""

from pathlib import Path
import pytest
from nemere.core.pcap_importer import PCAPImporter, Vector


def test_pcap_importer_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pcap"
    with pytest.raises(FileNotFoundError):
        PCAPImporter.readFile(missing)
