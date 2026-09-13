# see https://www.tcpdump.org/linktypes.html
LINKTYPES = {
    'undecoded': -1,  # added to represent a non-decoded raw trace without link type information
    'NULL': 0,  # pcapy.DLT_NULL
    'ETHERNET': 1,  # pcapy.DLT_EN10MB
    'IEEE802_5': 6,  # pcapy.DLT_IEEE802
    'PPP': 9,  # pcapy.DLT_PPP
    'RAW_IP': 101,  # pcapy.DLT_RAW = 12 !!!
    'IEEE802_11': 105,  # pcapy.DLT_IEEE802_11
    'RadioTap': 23,
    'IEEE802_11_RADIO': 127,
}

reportFolder = "reports"
cacheFolder = "cache"
