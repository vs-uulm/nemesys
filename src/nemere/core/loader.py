"""
Loader Module for Specimens and PCAP Captures.

Provides BaseLoader for memory-based specimen pools and SpecimenLoader
for ingesting and managing messages from PCAP capture files.
"""
import logging
from os.path import isfile
from typing import List, Tuple, Dict, Sequence, Iterable, Optional, Union

from nemere.core.message import AbstractMessage, RawMessage
from nemere.core.pcapImporter import (
    PCAPImporter,
    TRANSPORT_LAYER,
)


class MessagePool(object):
    """
    Superclass to hold a pool of messages and access it by several features.
    """

    def __init__(self, l5messages: Sequence[AbstractMessage], l1messages: Optional[Sequence[RawMessage]] = None, baselayer=1):
        """
        Creates a new MessagePool instance by matching network payloads to their corresponding raw frames.

        :param l5messages: Parsed message layer payload representations (e.g. transport, network, or data layer)
        :param l1messages: Raw frame representations capturing full packet byte streams from capture file
        :param baselayer: DLT linktype indicator for the underlying packet capture structure
        """
        if l1messages is None:
            l1messages = l5messages
        if not hasattr(self, 'pcap_file_name'):
            self.pcap_file_name = 'from-memory'
        self._messagePool: Dict[AbstractMessage, RawMessage] = {
            l5m: l1m for l5m, l1m in zip(l5messages, l1messages)
        }
        self.base_layer_of_pcap = baselayer

    @property
    def message_pool(self) -> Dict[AbstractMessage, RawMessage]:
        """
        Dict of Netzob messages as keys and their corresponding RawMessages as values.
        """
        return self._messagePool

    @property
    def messages(self) -> List[AbstractMessage]:
        """
        A list of Netzob messages. The order of messages is arbitrary.
        """
        return list(self._messagePool.keys())

    @property
    def is_decapsulated(self) -> bool:
        """Indicates if any messages in the pool were decapsulated or normalized from encapsulation tunnels."""
        return any(getattr(m, 'is_decapsulated', False) for m in self._messagePool.values())

    @property
    def maximum_message_length(self) -> int:
        """
        :return: The maximum message length in bytes of the relevant network layer without its encapsulation for
            the messages in this specimen's pool.
        """
        return max(len(line.data) for line in self.message_pool.keys()) if self.message_pool else 0

    @property
    def cumulated_message_length(self) -> int:
        """
        :return: The sum of all message lengths in bytes of the relevant network layer without its encapsulation for
            the messages in this specimen's pool. I. e., the cumulated size of all payload in the trace.
        """
        return sum(len(line.data) for line in self.message_pool.keys())

    def get_base_layer_of_pcap(self) -> int:
        """
        Returns the baselayer of the PCAP from which the messages were loaded.
        Netzob defines the following baselayers:
        - 1: ETHERNET
        - 2: RAW_IP
        - 3: IEEE802_11
        - 4: IEEE802_11_RADIO
        - 5: PRISM
        """
        return self.base_layer_of_pcap


# BaseLoader alias for backwards compatibility
BaseLoader = MessagePool


class MessageList(MessagePool):
    """
    MessagePool whose messages maintain a fixed order.
    """

    def __init__(self, messages: Sequence[Tuple[AbstractMessage, RawMessage]], baselayer=1):
        """
        Creates an ordered MessagePool instance from an explicit sequence of message-frame pairs.

        :param messages: Sequence of tuples pairing parsed message payloads with their source raw frame objects
        :param baselayer: DLT linktype indicator for the underlying packet capture structure
        """
        super().__init__([msg[0] for msg in messages], [msg[1] for msg in messages], baselayer=baselayer)
        self._messages = [msg[0] for msg in messages]

    @property
    def messages(self) -> List[AbstractMessage]:
        """
        A list of Netzob messages. The order of messages corresponds to the order in the constructor parameter `messages`.
        """
        return self._messages


class SpecimenLoader(MessagePool):
    """
    Wrapper for loading messages from a PCAP file as specimens.
    Prepares and represents messages to support further analysis.
    """

    _importer_cls = PCAPImporter

    def __init__(self, pcap: str, layer: int = TRANSPORT_LAYER):
        """
        Load the messages from the PCAP file of the given name.

        >>> from nemere.core.loader import SpecimenLoader
        >>> sl = SpecimenLoader('data/raw-pcaps/random-100-continuous.pcap', layer=2)
        >>> firstmessage = list(sl.message_pool.items())[0]
        >>> print(firstmessage[0].data.hex())  # the whole message
        450000780001000040007c837f0000017f000001da362a9b658bcc70d1a8323979e8fc0affda6f9fca9de16a3b051303601280f2c249abdd05f85ce98aebaf67626c07b4698a3c87abb95af87abf108735bac6ffd8823e80ac498622e7347852e0f2e7a8759911782b00a74b5744109b9fe59f5d311252a1
        >>> print(firstmessage[1].data.hex())  # only the payload of the target layer
        ffffffffffff0000000000000800450000780001000040007c837f0000017f000001da362a9b658bcc70d1a8323979e8fc0affda6f9fca9de16a3b051303601280f2c249abdd05f85ce98aebaf67626c07b4698a3c87abb95af87abf108735bac6ffd8823e80ac498622e7347852e0f2e7a8759911782b00a74b5744109b9fe59f5d311252a1

        :param pcap: PCAP input file name.
        :param layer: The protocol layer to extract. If not set or negative, use the top layer.
        """
        if not isfile(pcap):
            raise FileNotFoundError('File not found:', pcap)
        self.pcap_file_name = pcap
        self.layer = layer

        logging.getLogger().setLevel(30)

        l5msgs, l1msgs, baselayer = type(self)._importer_cls.read_messages_and_raw(pcap, importLayer=layer)
        super().__init__(l5msgs, l1msgs, baselayer=baselayer)
