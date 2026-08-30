from typing import Optional


class DissectionInvalidError(Exception):
    """
    Base Exception for all errors in dissections from tshark
    """
    def __init__(self, message, offending_frame:Optional[int]=None):
        super().__init__(message)
        self.offending_frame = offending_frame


# tshark JSON keys
SOURCE_KEY = '_source'
LAYERS_KEY = 'layers'
FRAME_KEY = 'frame'
PROTOCOLS_KEY = 'frame.protocols'
RAW_KEY = '_raw'
SUB_KEY = '_tree'
