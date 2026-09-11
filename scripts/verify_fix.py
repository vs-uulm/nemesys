
import os
import sys

# Add the project root to PYTHONPATH so we can import 'nemere'
sys.path.append(os.path.join(os.getcwd(), 'src'))

from nemere.core.loader import SpecimenLoader
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.core.pcap_importer import TOP_LAYER

pcapfilename = "data/maxdiff-fromOrig/dhcp_SMIA2011101X-filtered_maxdiff-100.pcap"
targetlayer = TOP_LAYER

print(f"Running verification with {pcapfilename}...")

specimens = SpecimenLoader(pcapfilename, targetlayer)

# This will run _dissectTrace() which triggers the warnings
dissectionHandler = DissectionHandler(specimens)

print(f"Dissection ran in {dissectionHandler.dissectionRuntime:3.2f} seconds.")
dissectedMessages = dissectionHandler.createDissectedMessages()
print("Verification complete.")
