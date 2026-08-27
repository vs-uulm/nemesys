class DissectionInvalidError(Exception):
    """
    Base Exception for all errors in dissections from tshark
    """
    pass

# tshark JSON keys
SOURCE_KEY = '_source'
LAYERS_KEY = 'layers'
FRAME_KEY = 'frame'
PROTOCOLS_KEY = 'frame.protocols'
RAW_KEY = '_raw'
SUB_KEY = '_tree'
