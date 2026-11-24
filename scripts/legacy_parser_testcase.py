import sys
from os.path import dirname, join, abspath
sys.path.append(abspath(join(dirname(__file__), '../tests/resources')))
# noinspection PyUnresolvedReferences
from json_listoftuples_testcases import testjsons

from typing import Optional
from nemere.validation.legacy.messageParser import DirectParsedMessage, DissectionIncomplete, DissectionInvalidError

# tjson = testjsons[8]
# if True:

# for tjson in testjsons[6:11]:
for tjson in testjsons[8:9]:
    pm = DirectParsedMessage(None, layernumber=4)
    invalidpm: Optional[DirectParsedMessage] = None
    try:
        pm._parse_json(tjson)
        fields = pm.get_field_names()
        if fields:
            print(fields)
    except DissectionIncomplete as diserr:
        invalidpm = diserr.invalid_parsed_message
    except DissectionInvalidError as diserr:
        print(diserr)
        continue

    continue
    if invalidpm is not None:
        print("### Dissection was incomplete ###")
        offset = len(pm.framebytes) - len(pm.protocolbytes)
        print(invalidpm.framebytes)
        print(offset*" " + invalidpm.protocolbytes)
        print(invalidpm.get_field_values())
    else:
        print("### Everything is OK ###")
        print(pm.get_field_names())
        print(pm.get_field_values())
        offset = len(pm.framebytes) - len(pm.protocolbytes)
        print(offset*" " + pm.protocolbytes)
        print(pm.framebytes)

