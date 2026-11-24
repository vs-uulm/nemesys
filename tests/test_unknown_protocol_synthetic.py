"""
Test handling of synthetic traces where no ground truth or valid dissector is available.
"""
import os
import tempfile
import pytest
import scapy.all as scapy

from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import RAW_LAYER
from nemere.validation.dissectorMatcher import BaseComparator, MessageComparator
from nemere.core.evaluationHelpers import CachedDistances
from nemere.inference.segments import MessageSegment
from nemere.inference.segmentHandler import pca_moco_refinements


@pytest.fixture(scope="module")
def synthetic_no_dissector_pcap():
    """
    Creates a temporary PCAP containing synthetic packets with an experimental/unknown
    EtherType (0x88b5) and random byte payloads with no Wireshark protocol dissector.
    """
    temp_dir = tempfile.mkdtemp()
    pcap_path = os.path.join(temp_dir, "synthetic_nodissector.pcap")

    # Generate synthetic packets with variable lengths and pseudorandom payloads
    packets = [
        scapy.Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb", type=0x88B5)
        / scapy.Raw(load=os.urandom(20 + (i % 7) * 8))
        for i in range(25)
    ]
    scapy.wrpcap(pcap_path, packets)

    yield pcap_path

    if os.path.exists(pcap_path):
        os.remove(pcap_path)
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_specimen_loader_on_synthetic_trace(synthetic_no_dissector_pcap):
    """Verify SpecimenLoader can ingest a synthetic trace without dissector."""
    loader = SpecimenLoader(synthetic_no_dissector_pcap, layer=RAW_LAYER)
    assert len(loader.message_pool) == 25
    for msg in loader.message_pool.keys():
        assert len(msg.data) > 0


def test_cached_distances_without_groundtruth(synthetic_no_dissector_pcap):
    """
    Verify CachedDistances works properly with dissectGroundtruth=False
    using BaseComparator on a trace without dissector.
    """
    cd = CachedDistances(synthetic_no_dissector_pcap, "value", layer=RAW_LAYER)
    cd.dissect_groundtruth = False
    cd.disable_cache = True
    cd.configure_tokenizer("nemesys", sigma=0.9)
    cd.get()

    assert isinstance(cd.comparator, BaseComparator)
    assert not isinstance(cd.comparator, MessageComparator)
    assert len(cd.segmented_messages) == 25
    assert cd.dc is not None
    assert cd.dc.distance_matrix is not None


def test_inference_and_pca_refinement_without_groundtruth(synthetic_no_dissector_pcap):
    """
    Verify full inference pipeline (NEMESYS segmentation + PCA refinement)
    runs cleanly on synthetic unknown traces without ground truth.
    """
    cd = CachedDistances(synthetic_no_dissector_pcap, "value", layer=RAW_LAYER)
    cd.dissect_groundtruth = False
    cd.disable_cache = True
    cd.configure_tokenizer("nemesys", sigma=0.9)
    cd.configure_refinement(pca_moco_refinements, forwardComparator=False)
    cd.get()

    assert isinstance(cd.comparator, BaseComparator)
    assert len(cd.segmented_messages) == 25
    for seg_tuple in cd.segmented_messages:
        assert len(seg_tuple) > 0
        for seg in seg_tuple:
            assert isinstance(seg, MessageSegment)


def test_dissection_handler_raw_fallback_on_synthetic_trace(synthetic_no_dissector_pcap):
    """
    Verify that DissectionHandler and MessageComparator handle unknown protocol
    payloads on RAW_LAYER by falling back to raw data fields without crashing.
    """
    loader = SpecimenLoader(synthetic_no_dissector_pcap, layer=RAW_LAYER)
    comparator = MessageComparator(loader, layer=RAW_LAYER)
    assert len(comparator.dissections) == 25
    for raw_msg, type_seq in comparator.dissections.items():
        assert len(type_seq) > 0
