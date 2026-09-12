"""
Parsed Message Module {interface|abstractBase} Definition.

This module defines the abstract interface for representing tshark-dissected network protocol messages parsed into Python objects.
It establishes the core contract that all message representations must implement, enabling uniform access to dissected frame data,
field information, and raw values across different protocol validations within the nemere framework.

Abstract Base Class: ParsedMessage
    Serves as the parent class for all validated message types in the validation pipeline.
    Defines abstract methods that must be implemented by concrete implementations (e.g., DissectedMessage).

Key Responsibilities:
    - Provide uniform interface for accessing dissected message fields across different protocols
    - Cache tshark connector instances for efficient multi-packet parsing reuse
    - Store protocol stack information and raw bytes extracted from packet frames
    - Enable field value retrieval and type checking consistent with ParsingConstants

Required Interface Methods (must be implemented by subclasses):
    getFieldNames()      -> List[str]               : Return list of all field names in the message
    getFieldSequence()   -> List[Tuple[str,int]]    : Return [(field_name, length), ...] sequence
    getTypeSequence()    -> Tuple[Tuple[str,int],...] : Return [(type, length), ...] type information
    getValuesByName()    -> List[str]               : Retrieve raw values for a specific field name
    printUnknownTypes()  -> None                    : Utility to identify fields needing schema updates

Class Attributes:
    _tshark       : Cached TsharkConnector instance for reusing dissection processes
    _constants    : Cached ParsingConstants instance matched to current tshark version

Instance Attributes:
    message       : The complete Netzob RawMessage object representing the packet structure
    layernumber   : Layer depth indicator (default=2) for protocol context
    protocols     : List of protocol names in the frame's protocol stack hierarchy
    protocolname  : Name of the dissected protocol layer
    protocolbytes : Raw hex bytes of the dissected protocol layer
    framebytes    : Raw hex bytes of the entire frame

Type Safety Note:
    This module uses a custom classmethod decorator to enforce proper usage patterns and raise TypeError
    when abstract methods are called on instances rather than classes, ensuring correct interface compliance.

See Also:
    nemere.validation.DissectedMessage - Concrete implementation with flattened layer support
    nemere.validation.DissectionHandler - Validation orchestrator using these message objects
"""

from abc import ABC, abstractmethod
from types import MethodType
from typing import Union, List, Tuple, TYPE_CHECKING, Optional, Any

from nemere.validation.tsharkConnector import TsharkConnector, TsharkOneshot
from nemere.validation.parsingConstants import ParsingConstants
from nemere.core.message import RawMessage


class _restricted_classmethod:
    """
    Custom `classmethod` that raises a TypeError when the decorated method
    is called on an instance instead of the class type.
    """

    def __init__(self, method):
        self.method = method

    def __get__(self, instance, cls):
        if instance is not None:
            raise TypeError(
                f"The classmethod `{cls.__name__}.{self.method.__name__}` cannot be called on an instance. "
                f"Please call it on the class type and make sure the return value is used."
            )
        return MethodType(self.method, cls)

# currently all static type checkers (pyright, mypy, ...) hard codes `@classmethod` and `@staticmethod`,
# so even with the above decorator, the first argument to the method would be inferred as `Self@T`
# and not `type[T]`, so this is only to make the static type checker happy.
restricted_classmethod = classmethod if TYPE_CHECKING else _restricted_classmethod


class ParsedMessage(ABC):
    """
    Representation of the tshark dissection of a message parsed to be accessible in python.
    pyshark is not sufficient here, since it does not allow access to the original raw data.
    """

    _tshark: Optional[Union[TsharkConnector, TsharkOneshot]] = None
    """Cache the last used tsharkConnector for reuse."""

    _constants: Optional[ParsingConstants] = None

    def __init__(self, message: Union[RawMessage, None], layernumber: int=2):
        if message is not None and not isinstance(message, RawMessage):
            raise TypeError("The message need to be of type nemere.core.message.RawMessage. "
                            "Type of provided message was {} from {}".format(
                message.__class__.__name__, message.__class__.__module__))

        self.message: Optional[RawMessage] = message  # entire Netzob RawMessage
        self.layernumber: int = layernumber
        self.protocols: Optional[List[str]] = None
        self.protocolname: Optional[str] = None
        self.protocolbytes: Optional[str] = None
        self.framebytes: Optional[str] = None

    @abstractmethod
    def getFieldNames(self) -> List[str]:
        """
        :return: The list of field names of this ParsedMessage.
        """
        raise NotImplementedError

    @abstractmethod
    def getFieldSequence(self) -> List[Tuple[str, int]]:
        """
        :return: The list of field names and their field lengths of this ParsedMessage.
        """
        raise NotImplementedError

    @abstractmethod
    def getTypeSequence(self) -> Tuple[Tuple[str, int], ...]:
        """
        :return: The list of field types and their field lengths of this ParsedMessage.
        """
        raise NotImplementedError

    @abstractmethod
    def getValuesByName(self, fieldname) -> List[str]:
        """
        Retrieve values of a given field name in this message.

        :param fieldname: The field name to look for in the dissection.
        :return: list of values for all fields with the given fieldname, empty list if none found.
        """
        raise NotImplementedError

    @property
    def messagetype(self) -> str:
        """Retrieve the type of this message as defined by MessageTypeIdentifiers."""
        return type(self).getCompatibleConstants().MESSAGE_TYPE_IDS.typeOfMessage(self)

    @abstractmethod
    def printUnknownTypes(self) -> None:
        """
        Utility method to find which new protocols field types need to be added.
        Prints to the console.
        """
        raise NotImplementedError

    @abstractmethod
    def getUnknownTypeFields(self) -> List[Any]:
        """
        Utility method to retrieve fields that have an unknown type in the constants TYPELOOKUP.
        """
        raise NotImplementedError

    @staticmethod
    def printKnownTypes():
        CONSTANTS_CLASS = ParsedMessage.getCompatibleConstants()
        print("Known types: " + repr(set(CONSTANTS_CLASS.TYPELOOKUP.values())))

    @property
    def _absoluteLayerNumber(self) -> int:
        """
        Since all attempts of a dynamic derivation of the desired layer failed, we enumerate known layers
        2, 3, and 4 protocols by name. The desired layer is the upmost one to dissect.

        :raise: if there is no known layer matching the desired number in the protocol stack
        :return: This function returns the layer number in the tshark protocol stack as an integer.
        """
        LAYERn_PROTOCOLS = {
            2: {'eth', 'wlan'},
            3: {'ip', 'ipv6', 'arp'},
            4: {'udp', 'tcp', 'icmp'}
        }

        # Handle raw frame (layer 1)
        if self.layernumber == 1:
            return 0
        elif self.layernumber in LAYERn_PROTOCOLS:
            for lidx, layer in enumerate(self.protocols):
                if layer in LAYERn_PROTOCOLS[self.layernumber]:
                    return lidx
            raise IndexError(f"No Layer {self.layernumber} in protocol stack {self.protocols}")
        elif self.layernumber > 4:
            l4idx = -1
            for lidx, layer in enumerate(self.protocols):
                if layer in LAYERn_PROTOCOLS[4]:
                    l4idx = lidx
            if l4idx > -1 and len(self.protocols) > l4idx + (self.layernumber - 4):
                return l4idx + (self.layernumber - 4)
            raise IndexError(f"No Layer {self.layernumber} in protocol stack {self.protocols}")
        else:
            baselayer = 0 if 'radiotap' not in self.protocols else self.protocols.index('radiotap') + 1
            return (baselayer + self.layernumber) if self.layernumber >= 0 else len(self.protocols) - 1

    ###  #############################################
    ###  Management stuff
    ###  #############################################

    @staticmethod
    def closetshark():
        if isinstance(ParsedMessage._tshark, TsharkConnector):
            ParsedMessage._tshark.terminate(2)

    def __getstate__(self):
        """
        Include required class attribute in pickling.

        :return: The dict of this object for use in pickle.dump()
        """
        statecopy = self.__dict__.copy()
        statecopy["_ParsedMessage_CLASS__tshark"] = ParsedMessage._tshark
        return statecopy

    def __setstate__(self, state):
        """
        Include required class attribute in pickling.

        :param state: The dict of this object got from pickle.load()
        """
        # TODO This could be made more efficient by just referencing the class variable once for all instances
        #  by some external wrapper method/class managed by utils.evaluationHelpers.cacheAndLoadDC for pickling
        ParsedMessage._tshark = state["_ParsedMessage_CLASS__tshark"]
        del state["_ParsedMessage_CLASS__tshark"]
        self.__dict__.update(state)

    # noinspection PyMethodParameters
    @restricted_classmethod
    def getCompatibleConstants(cls) -> ParsingConstants:
        """
        Retrieve the ParsingConstants compatible to specific versions of tshark.

        :return: Appropriate ParsingConstants instance
        :return ParsingConstants: ParsingConstants
        """
        if not isinstance(cls._constants, ParsingConstants):
            tsharkVersion = TsharkConnector.checkTsharkCompatibility()[0] if not cls._tshark else cls._tshark.version
            cls._constants = ParsingConstants.getCompatibleConstants(tsharkVersion)
        # logging.getLogger(__name__).debug(cls.__constants.__class__.__name__)
        # noinspection bad-return
        return cls._constants
