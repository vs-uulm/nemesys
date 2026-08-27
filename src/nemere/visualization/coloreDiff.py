import difflib
from textwrap import wrap
from typing import Tuple
from .bcolors import colorizeStr

def coloreDiff(stringA: str, stringB: str) -> Tuple[str, str]:
    diffgen = difflib.ndiff(wrap(stringA, 2), wrap(stringB, 2))
    fieldvaluesColored = ""
    protobytesColored = ""
    for diffchar in diffgen:
        if diffchar[0] == "+":
            protobytesColored += colorizeStr(diffchar[2:], 10)
        if diffchar[0] == "-":
            fieldvaluesColored += colorizeStr(diffchar[2:], 10)
        if diffchar[0] == " ":
            protobytesColored += diffchar[2:]
            fieldvaluesColored += diffchar[2:]
    return fieldvaluesColored, protobytesColored,
