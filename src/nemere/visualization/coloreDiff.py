import difflib
from textwrap import wrap
from typing import Tuple
from .bcolors import colorize_str

def colore_diff(stringA: str, stringB: str) -> Tuple[str, str]:
    diffgen = difflib.ndiff(wrap(stringA, 2), wrap(stringB, 2))
    fieldvaluesColored = ""
    protobytesColored = ""
    for diffchar in diffgen:
        if diffchar[0] == "+":
            protobytesColored += colorize_str(diffchar[2:], 10)
        if diffchar[0] == "-":
            fieldvaluesColored += colorize_str(diffchar[2:], 10)
        if diffchar[0] == " ":
            protobytesColored += diffchar[2:]
            fieldvaluesColored += diffchar[2:]
    return fieldvaluesColored, protobytesColored,
