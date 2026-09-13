"""
Loader Module for Specimens and PCAP Captures.

Provides BaseLoader for memory-based specimen pools and SpecimenLoader
for ingesting and managing messages from PCAP capture files.
"""

from typing import Iterable, Union, Optional
from os.path import isfile
from collections import OrderedDict
import logging

from scapy.layers.dot11 import Dot11, Dot11FCS

from nemere.core import LINKTYPES
from nemere.core.pcap_importer import PCAPImporter, ImportException, RAW_LAYER, NETWORK_LAYER, TRANSPORT_LAYER
from nemere.core.message import AbstractMessage, RawMessage, L2NetworkMessage


class BaseLoader(object):
    """
    Wrapper for loading messages from memory as specimens.
    Prepares and represents messages to support further analysis.
    Especially useful for on-the-fly creation of test cases.
    """

    def __init__(
        self,
        l5msgs: Iterable[Union[AbstractMessage, RawMessage]],
        l1msgs: Optional[Iterable[RawMessage]] = None,
        baselayer: Optional[int] = None,
    ):
        """
        Load messages from memory. Base class for other loaders, e.g. loading from PCAP file.

        :param l5msgs: Sequence of parsed / layer messages.
        :param l1msgs: Sequence of corresponding raw messages.
        :param baselayer: Optionally, set the base link layer explicitly.
        """
        if not hasattr(self, 'pcapFileName'):
            self.pcapFileName = 'from-memory'
        if not l1msgs:
            l1msgs = l5msgs
        self.messagePool: OrderedDict[AbstractMessage, RawMessage] = OrderedDict(zip(l5msgs, l1msgs))
        """maps the message representations for Netzob and tshark: dict of { application layer L5Messages : RawMessage }"""
        self._baselayer = baselayer

    def getBaseLayerOfPCAP(self) -> int:
        """
        Determine lowest encapsulating layer of PCAP.
        See nemere.core.LINKTYPES.

        :return: Linktype constant integer.
        """
        if self._baselayer is not None:
            return self._baselayer

        try:
            al5msg = next(iter(self.messagePool.keys()))
        except StopIteration:
            raise ValueError('No message could be imported. See previous errors for more details.')

        if isinstance(al5msg, L2NetworkMessage):
            if al5msg.l2Protocol == 'Ethernet':
                return LINKTYPES['ETHERNET']
            elif al5msg.l2Protocol == Dot11().name or al5msg.l2Protocol == Dot11FCS().name:
                return LINKTYPES['IEEE802_11']
            elif al5msg.l2Protocol == 'None':
                if al5msg.l3Protocol == 'IP':
                    return LINKTYPES['RAW_IP']
                else:
                    raise NotImplementedError(f"Linktype on layer 3 unknown. Protocol is {al5msg.l3Protocol}")
            else:
                raise NotImplementedError(f"Linktype on layer 2 unknown. Protocol is {al5msg.l2Protocol}")
        else:
            return LINKTYPES['undecoded']

    def __repr__(self) -> str:
        return f"{type(self).__name__}: {self.pcapFileName} on layer {self.getBaseLayerOfPCAP()}"

    @property
    def maximumMessageLength(self) -> int:
        """
        :return: The maximum message length in bytes of the relevant network layer without its encapsulation for
            the messages in this specimen's pool.
        """
        return max(len(line.data) for line in self.messagePool.keys())

    @property
    def cumulatedMessageLength(self) -> int:
        """
        :return: The sum of all message lengths in bytes of the relevant network layer without its encapsulation for
            the messages in this specimen's pool. I. e., the cumulated size of all payload in the trace.
        """
        return sum(len(line.data) for line in self.messagePool.keys())


class SpecimenLoader(BaseLoader):
    """
    Wrapper for loading messages from a PCAP file as specimens.
    Prepares and represents messages to support further analysis.
    """

    def __init__(self, pcap: str, layer: int = TRANSPORT_LAYER):
        """
        Load the messages from the PCAP file of the given name.

        >>> from nemere.core.loader import SpecimenLoader
        >>> sl = SpecimenLoader('data/raw_pcaps/random-100-continuous.pcap', layer=2)
        >>> firstmessage = list(sl.messagePool.items())[0]
        >>> print(firstmessage[0].data.hex())  # the whole message
        450000780001000040007c837f0000017f000001da362a9b658bcc70d1a8323979e8fc0affda6f9fca9de16a3b051303601280f2c249abdd05f85ce98aebaf67626c07b4698a3c87abb95af87abf108735bac6ffd8823e80ac498622e7347852e0f2e7a8759911782b00a74b5744109b9fe59f5d311252a1
        >>> print(firstmessage[1].data.hex())  # only the payload of the target layer
        ffffffffffff0000000000000800450000780001000040007c837f0000017f000001da362a9b658bcc70d1a8323979e8fc0affda6f9fca9de16a3b051303601280f2c249abdd05f85ce98aebaf67626c07b4698a3c87abb95af87abf108735bac6ffd8823e80ac498622e7347852e0f2e7a8759911782b00a74b5744109b9fe59f5d311252a1

        :param pcap: PCAP input file name.
        :param layer: The protocol layer to extract. If not set or negative, use the top layer.
        """
        if not isfile(pcap):
            raise FileNotFoundError('File not found:', pcap)
        self.pcapFileName = pcap
        self.layer = layer

        logging.getLogger().setLevel(30)

        l5msgs, l1msgs, baselayer = PCAPImporter.readMessagesAndRaw(pcap, importLayer=layer)
        super().__init__(l5msgs, l1msgs, baselayer=baselayer)
