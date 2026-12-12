"""
Header-Only Dissection and Validation Subclasses.

Provides isolated subclasses of ``DissectedMessage``, ``DissectionHandler``, and
``MessageComparator`` that dissect strictly the target protocol layer header and
completely omit all encapsulated/following protocol layers and payload fields.
"""

from typing import List, Optional

from nemere.core.loader import SpecimenLoader
from nemere.validation.dissectedMessage import DissectedMessage
from nemere.validation.dissection import Field
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.validation.tsharkParser import Frame


class HeaderOnlyDissectedMessage(DissectedMessage):
    """
    DissectedMessage subclass restricted strictly to the target protocol layer header.

    Encapsulated layers after ``self.protocollayer`` as well as trailing fields outside
    ``[protocollayer.offset, protocollayer.offset + protocollayer.length)`` (e.g.,
    ``eth.fcs``, ``udp.payload``, ``tcp.payload``, ``tcp.segment_data``) are omitted.
    """

    @property
    def _absolute_layer_number(self) -> int:
        abs_idx = super()._absolute_layer_number
        if (
            self.layernumber == 1
            and self.protocols
            and abs_idx < len(self.protocols) - 1
            and self.protocols[abs_idx] == "raw"
        ):
            return abs_idx + 1
        return abs_idx

    def _extract_flattened_layers(self) -> List[Field]:
        layer_start = self.protocollayer.offset
        layer_end = layer_start + self.protocollayer.length
        return sorted(
            (
                field
                for field in Frame._flatten_fields(self.protocollayer)
                if isinstance(field, Field)
                and field.offset >= layer_start
                and (field.offset + field.length) <= layer_end
            ),
            key=lambda f: f.offset,
        )

    def _extract_protocol_bytes(self) -> str:
        start_hex = self.protocollayer.offset * 2
        end_hex = (self.protocollayer.offset + self.protocollayer.length) * 2
        return self.framebytes[start_hex:end_hex]


class HeaderOnlyDissectionHandler(DissectionHandler):
    """
    DissectionHandler subclass producing ``HeaderOnlyDissectedMessage`` instances.
    """

    _dissected_message_cls = HeaderOnlyDissectedMessage
    _allow_raw_fallback = False

    def _validate_extracted_payload(self, extracted_message, dissection: DissectedMessage, frame: Frame) -> None:
        expected_len = len(dissection.protocolbytes) // 2
        if len(extracted_message.data) != expected_len:
            raise ValueError(
                f"Header-only length mismatch for protocol '{dissection.protocolname}': "
                f"loaded message has {len(extracted_message.data)} bytes, but dissected header has {expected_len} bytes. "
                f"Ensure HeaderOnlySpecimenLoader is used with HeaderOnlyMessageComparator."
            )
        super()._validate_extracted_payload(extracted_message, dissection, frame)


class HeaderOnlyMessageComparator(MessageComparator):
    """
    MessageComparator subclass comparing header-only inference against header-only dissections.

    Requires ``dissectOneshot=True`` and validates that every loaded message matches the
    byte length of its corresponding header-only dissection.
    """

    def __init__(
        self,
        specimens: SpecimenLoader,
        layer: Optional[int] = None,
        failOnUndissectable: bool = True,
        debug: bool = False,
        dissectOneshot: bool = True,
    ):
        if not dissectOneshot:
            raise NotImplementedError(
                "HeaderOnlyMessageComparator requires dissectOneshot=True "
                "(legacy DirectParsedMessage is not supported in header-only mode)."
            )
        effective_layer = specimens.layer if layer is None else layer
        if effective_layer != specimens.layer:
            raise ValueError(
                f"HeaderOnlyMessageComparator layer ({effective_layer}) must match "
                f"specimens.layer ({specimens.layer})."
            )
        super().__init__(
            specimens,
            layer=effective_layer,
            failOnUndissectable=failOnUndissectable,
            debug=debug,
            dissectOneshot=True,
        )
        self._validate_header_lengths()

    def _create_dissection_handler(self, specimens: SpecimenLoader) -> DissectionHandler:
        return HeaderOnlyDissectionHandler(specimens)

    def _validate_header_lengths(self) -> None:
        for msg, raw_msg in self.messages.items():
            dissection = self._dissections[raw_msg]
            expected_len = len(dissection.protocolbytes) // 2
            if len(msg.data) != expected_len:
                raise ValueError(
                    f"Header-only length mismatch for protocol '{dissection.protocolname}': "
                    f"loaded message has {len(msg.data)} bytes, but dissected header has {expected_len} bytes. "
                    f"Ensure HeaderOnlySpecimenLoader is used with HeaderOnlyMessageComparator."
                )
