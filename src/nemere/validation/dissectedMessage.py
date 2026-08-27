from typing import Union, List, Tuple

from nemere.validation.parsedMessage import ParsedMessage
from nemere.validation.tsharkParser import Frame, Field
from nemere.core.message import RawMessage


class DissectedMessage(ParsedMessage):

    # Fields of which raw values do not match their subfields
    IGNORERAW = ['nbns']

    def __init__(self, frame: Frame, message: Union[RawMessage, None], layernumber: int=2):
        super().__init__(message, layernumber)
        self.frame = frame
        self.framebytes = self.frame.raw
        self.protocols = self.frame.protocols
        self.protocollayer = self._extractProtocolLayer()
        self.flattendLayers = sorted(
            (
                field for field in self.frame.flattenLayers()
                if field.offset >= self.protocollayer.offset  # omit fields out of scope (lower layers)
                        and isinstance(field.parent, Field)
                        and field.parent.offset >= self.protocollayer.offset  # prevent training field from embedded layers (e.g., eth.fcs)
                   or isinstance(field.parent, Frame)
            ),
            key=lambda f: f.offset
        )
        self.protocolname = self._extractProtocolName()
        self.protocolbytes = self._extractProtocolbytes()

    def _extractProtocolLayer(self) -> Field:
        layer = self.frame.layers[self._absoluteLayerNumber]
        if not isinstance(layer, Field):
            raise ValueError(f"Layer {layer} has no offset and raw value.")
        return layer

    def _extractProtocolName(self) -> str:
        """
        If this should fail, e.g., on wlan.mgt/awdl,
        see nemere.validation.messageParser.DirectParsedMessage._extractProtocolName
        for a possible explanation and fix.
        """
        absLayNum = self._absoluteLayerNumber
        if len(self.protocols) > absLayNum:
            return self.frame.protocols[absLayNum]
        else:
            raise IndexError(f"{absLayNum} missing in {self.protocols}")

    def _extractProtocolbytes(self) -> str:
        protocolHexOffset = self.protocollayer.offset * 2
        protocolHexEnd = None
        for lastLayer in self.frame.layers[-1::-1]:
            if isinstance(lastLayer, Field):
                protocolHexEnd = (lastLayer.offset + lastLayer.length) * 2
                break
            if lastLayer == self.protocollayer:
                break
        if protocolHexEnd is None:
            raise ValueError(f"No layer has an offset and raw value.")
        return self.frame.raw[protocolHexOffset:protocolHexEnd]
        # return self.protocollayer.raw

    def getFieldNames(self) -> List[str]:
        return [field.name for field in self.flattendLayers]

    def getFieldSequence(self) -> List[Tuple[str, int]]:
        return [(field.name, field.length) for field in self.flattendLayers]

    def getValuesByName(self, fieldname) -> List[str]:
        """from flattendLayers"""
        return [flattendLayer.raw for flattendLayer in self.flattendLayers if flattendLayer.name == fieldname]

    def getTypeSequence(self) -> Tuple[Tuple[str, int], ...]:
        CONSTANTS_CLASS = ParsedMessage.getCompatibleConstants()
        retVal = []
        for field in self.flattendLayers:
            if field.name not in CONSTANTS_CLASS.TYPELOOKUP:
                wiresharkFilter = ':'.join([b1 + b2 for b1, b2 in zip(field.raw[::2], field.raw[1::2])])
                raise NotImplementedError(
                    f"Field name {field.name} has unknown type in frame {self.frame.number}. hex value: {field.raw}"
                    f"\nfor Wireshark filter: {field.name}=={wiresharkFilter}")
            retVal.append((CONSTANTS_CLASS.TYPELOOKUP[field.name], field.length))
        return tuple(retVal)

    def printUnknownTypes(self) -> None:
        CONSTANTS_CLASS = ParsedMessage.getCompatibleConstants()
        headerprinted = False
        for field in self.flattendLayers:
            if not field.name in CONSTANTS_CLASS.TYPELOOKUP:
                if not headerprinted:  # print if any output before first line
                    print("Known types: " + repr(set(CONSTANTS_CLASS.TYPELOOKUP.values())))
                    headerprinted = True
                print(f"TYPELOOKUP['{field.name:s}'] = '???'  # has value: {field.raw:s}")
