"""
DissectorMatcher, FormatMatchScore, and MessageComparator

Methods to comparison of a list of messages' inferences and their dissections
and match a message's inference with its dissector in different ways.
"""
import warnings
from abc import ABC, abstractmethod
from itertools import chain
from typing import List, Tuple, Dict, Iterable, Generator, Optional, Union, Sequence
from collections import OrderedDict
import copy, math, numpy

from nemere.core.message import L2NetworkMessage, AbstractMessage, RawMessage
from nemere.core import LINKTYPES
from nemere.core.pcap_importer import TOP_LAYER
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.validation.legacy.messageParser import DirectParsedMessage
from nemere.validation.parsedMessage import ParsedMessage
from nemere.inference.segments import MessageSegment, TypedSegment
import nemere.visualization.bcolors as bcolors

from nemere.core.symbol import Symbol, Field, Raw, TypeEncodingFunction, HexaString


# TODO find a suitable value
# messageparsetimeout = 600
messageparsetimeout = 60*120

def stop_process_pool(executor):
    # noinspection PyProtectedMember
    for pid, process in executor._processes.items():
        process.terminate()
    executor.shutdown()

class WatchdogTimeout(Exception):
    pass

class FormatMatchScore(object):
    """
    Object to hold all relevant data of an FMS.
    """
    def __init__(self, message = None, symbol = None):
        self.message = message
        self.symbol = symbol
        self.trueFormat = None
        self.score = None
        self.specificyPenalty = None
        self.matchGain = None
        self.specificy = None
        self.nearWeights = None
        self.meanDistance = None  # mean of "near" distances
        self.trueCount = None
        self.inferredCount = None
        self.exactCount = None
        self.nearCount = None
        self.exactMatches = None
        self.nearMatches = None


class BaseComparator(object):
    """Dummy for using nemere.utils.evaluationHelpers.CachedDistances with a unknown protocol."""
    import nemere.core.loader as sl

    def __init__(self, specimens: sl.SpecimenLoader, layer: int = TOP_LAYER, debug=False):
        self.specimens = specimens
        self.messages = specimens.messagePool  # type: OrderedDict[AbstractMessage, RawMessage]
        """:type messages: OrderedDict[AbstractMessage, RawMessage]"""
        self.baselayer = specimens.getBaseLayerOfPCAP()
        self.debug = debug
        self._targetlayer = layer

    def fieldEndsPerMessage(self, message: AbstractMessage):
        raise NotImplementedError()

class MessageComparator(BaseComparator):
    """
    Formal and visual comparison of a list of messages' inferences and their dissections.

    Functions that are closely coupled to the dissection: Interfaces with tshark to configure the call to it by
    the parameters layer, and failOnUndissectable and processes the output to directly know the
    dissection result.
    """
    import nemere.core.loader as sl

    __messageCellCache = dict()  # type: Dict[Tuple[Symbol, AbstractMessage], List]

    def __init__(self, specimens: sl.SpecimenLoader, layer: int = TOP_LAYER, failOnUndissectable=True, debug=False,
                 dissectOneshot=True):
        super().__init__(specimens, layer, debug)

        self._failOnUndissectable = failOnUndissectable

        # Cache messages that already have been parsed and labeled
        self._messageCache = dict()  # type: Dict[RawMessage, ParsedMessage]
        self._dissections: Dict[RawMessage, ParsedMessage]
        if dissectOneshot:
            dissectionHandler = DissectionHandler(specimens)
            self._dissections = {dissection.message: dissection
                                 for dissection in dissectionHandler.createDissectedMessages()}
        else:
            self._dissections = self._dissectAndLabel(self.messages.values())


    def _dissectAndLabel(self, messages: Iterable[RawMessage]) -> Dict[RawMessage, DirectParsedMessage]:
        """
        :param messages: List of messages to be dissected - needs to be hashable
        :return: dict of {message: format}, where format is a list of
            2-tuples describing the fields of this L2-message in their byte order
            each 2-tuple contains (field_type, field_length in byte)
        """
        warnings.warn("This method uses a legacy implementation of ground truth parsing from tshark.\n"
                      "Consider whether this is really what you want.\n"
                      "The new parser is nemere.validation.dissectedMessage.DissectedMessage")

        assert isinstance(messages, Iterable)
        if isinstance(messages, Generator):
            messages = tuple(messages)
        if not self.baselayer in LINKTYPES.values():
            raise NotImplementedError('PCAP Linktype with number {} is unknown'.format(self.baselayer))

        labeledMessages = dict()
        toparse = [msg for msg in messages if msg not in self._messageCache]
        # for msg in toparse: print("MessageCache miss for {}".format(msg.data))
        mparsed = DirectParsedMessage.parseMultiple(toparse, self._targetlayer,
                                              failOnUndissectable=self._failOnUndissectable, linktype=self.baselayer)
        for m, p in mparsed.items():
            try:
                self._messageCache[m] = p
            except NotImplementedError as e:
                if self._failOnUndissectable:
                    raise e

        for m in messages:
            if not isinstance(m, RawMessage):
                raise TypeError("Message needs to be a RawMessage to be parseable by tshark. Message type was ",
                                m.__class__.__name__)

            try:
                labeledMessages[m] = self._messageCache[m]
            except KeyError:  # something went wrong in the last parsing attempt of m
                if self._failOnUndissectable:
                    reparsed = DirectParsedMessage(m, self._targetlayer,
                                             failOnUndissectable=self._failOnUndissectable)
                    self._messageCache[m] = reparsed
                    labeledMessages[m] = self._messageCache[m]

        DirectParsedMessage.closetshark()

        # noinspection PyTypeChecker
        return labeledMessages


    @property
    def dissections(self) -> Dict[RawMessage, Tuple[Tuple[str, int],...]]:
        return {message: dissected.getTypeSequence() for message, dissected in self._dissections.items()}

    @property
    def parsedMessages(self) -> Dict[RawMessage, ParsedMessage]:
        return self._dissections

    @staticmethod
    def fieldEndsPerSymbol(nsymbol: Symbol, message: AbstractMessage):
        """
        we need to use concrete message values for each field to determine length
        otherwise gaps of alignment get wrongly cumulated

        :param nsymbol:
        :param message:
        :return: The field ends for the specific message and the given symbol
        """
        if not message in nsymbol.messages:
            raise ValueError('Message in input symbol unknown by this comparator.')

        if (nsymbol, message) not in MessageComparator.__messageCellCache:
            mcells = nsymbol.getMessageCells(encoded=False)  # dict of cells keyed by message
            for msg, fields in mcells.items():
                MessageComparator.__messageCellCache[(nsymbol, msg)] = fields

        mcontent = MessageComparator.__messageCellCache[(nsymbol, message)]
        nfieldlengths = [len(field) for field in mcontent]
        # nfieldlengths = [nf.domain.dataType.size[1]/8 for nf in nsymbol.fields]

        #####
        # determine the indices of the field ends in the message byte sequence
        nfieldends = MessageComparator.fieldEndsFromLength(nfieldlengths)
        return nfieldends


    def fieldEndsPerMessage(self, message: AbstractMessage):
        if type(message) == RawMessage:
            rawMessage = message
        else:
            rawMessage = self.specimens.messagePool[message]
        return MessageComparator.fieldEndsFromLength(
            [flen for t, flen in self.dissections[rawMessage]] )


    @staticmethod
    def fieldEndsFromLength(fieldlengths: List[int]) -> List[int]:
        """
        Converts a sequence of field lengths into the resulting byte positions.

        :param fieldlengths: list of field lengths
        :return: list of field boundary positions
        """
        fieldends = []
        fe = 0
        for fl in fieldlengths:
            fe += fl
            fieldends.append(fe)
        return fieldends


    @staticmethod
    def uniqueFormats(onlyformats: Iterable) -> List[List[Tuple[str, int]]]:
        """
        Filter input format list for only unique formats.

        :param onlyformats: a list of formats (tuples of (fieldtype, fieldlengthInBytes))
        :type onlyformats: Iterable[tuple[str, int]]
        :return: Unique formats
        """
        distinctFormats = list()
        for tf in onlyformats:
            if tf not in distinctFormats:
                distinctFormats.append(tf)
        return distinctFormats


    def pprint2Interleaved(self, message: AbstractMessage, segmentsPerMsg: Sequence[Sequence[MessageSegment]]=tuple(),
                           mark: Union[Tuple[int,int], MessageSegment]=None,
                           messageSlice: Tuple[Union[int,None],Union[int,None]]=None):
        """
        TODO deprecated: use ComparingPrinter directly!

        :param message: The message from which to print the byte hex values. Also used to look up the
            true field boundaries to mark by spaces between in the printed byte hex values.
        :param segmentsPerMsg: The segments that should be visualized by color changes.
        :param mark: Start and end indices of a range to mark by underlining.
        :param messageSlice: Tuple used as parameters of the slice builtin to select a subset of all messages to print.
            Use None to create an open slice (up to the beginning or end of the message).
        """
        from ..visualization.simplePrint import ComparingPrinter
        rawmsg = self.messages[message] if isinstance(message, L2NetworkMessage) else message
        cprinter = ComparingPrinter(self, segmentsPerMsg)
        cprinter.toConsole([rawmsg], mark, messageSlice)


    def __prepareMessagesForPPrint(self, symbols: Iterable[Symbol]) \
            -> List[List[Tuple[AbstractMessage, List[int], Union[List[int], WatchdogTimeout]]]]:
        """
        Iterate symbols and their messages, determine boundary lists of true and inferred formats.

        :param symbols:
        :return: list (symbols) of list (messages) of tuple with message, true, and inferred field ends
        """
        symfes = list()
        for sym in symbols:
            msgfes = list()
            for msg in sym.messages:  # type: L4NetworkMessage
                if not msg in self.messages:
                    raise ValueError('Message in input symbol unknown by this comparator.')
                l2msg = self.messages[msg]
                tformat = self.dissections[l2msg]
                msglen = len(msg.data)
                tfe = MessageComparator.fieldEndsFromLength([l for t, l in tformat])
                ife = [0] + MessageComparator.fieldEndsPerSymbol(sym, msg)
                ife += [msglen] if ife[-1] < msglen else []
                msgfes.append((msg, tfe, ife))
            symfes.append(msgfes)
        return symfes


    def pprintInterleaved(self, symbols: List[Symbol]):
        """
        Print terminal output visualizing the interleaved true and inferred format upon the byte values
        of each message in the symbols.

        Also see self.lprintInterleaved doing the same for LaTeX code (and returning it instead of printing).

        :param symbols: Inferred symbols
        """
        import nemere.visualization.bcolors as bc

        for symfes in self.__prepareMessagesForPPrint(symbols):
            for msg, tfe, ife in symfes:
                hexdata = list()  # type: List[str]
                for po, by in enumerate(msg.data):
                    # have a space in place of each true field end in the hex data.
                    if po in tfe:
                        hexdata.append(' ')

                    # have a different color per each inferred field
                    if po in ife:
                        if po > 0:
                            hexdata.append(bc.ENDC)
                        if po < len(msg.data):
                            hexdata.append(bc.eightBitColor(po % 231 + 1))

                    # add the actual value
                    hexdata.append('{:02x}'.format(by))
                hexdata.append(bc.ENDC)

                print(''.join(hexdata))
        print('true fields: SPACE | inferred fields: color change')


    def lprintInterleaved(self, symbols: List[Symbol]):
        """
        Generate LaTeX source code visualizing the interleaved true and inferred format upon the byte values
        of each message in the symbols.

        Also see self.pprintInterleaved doing the same for terminal output.

        :param symbols: Inferred symbols
        :return LaTeX code
        """
        tfemarker = '\\enspace '
        ifeendmarker = '}'
        ifestartmarker = '\\fbox{'

        texcode = ""
        for symfes in self.__prepareMessagesForPPrint(symbols):
            for msg, tfe, ife in symfes:
                hexdata = list()  # type: List[str]
                for po, by in enumerate(msg.data):
                    # have a space in place of each true field end in the hex data.
                    if po in tfe:
                        hexdata.append(tfemarker)

                    # have a different color per each inferred field
                    if po in ife:
                        if po > 0:
                            hexdata.append(ifeendmarker)
                        if po < len(msg.data):
                            hexdata.append(ifestartmarker)

                    # add the actual value
                    hexdata.append('{:02x}'.format(by))
                hexdata.append(ifeendmarker)
                note = ""
                texcode += '\\noindent\n' + note + '\\texttt{' + ''.join(hexdata) + '}\n\n'
        texcode += '\\bigskip\ntrue fields: SPACE | inferred fields: framed box'
        return texcode


    def tprintInterleaved(self, symbols: Sequence[Symbol]):
        """
        Generate tikz source code visualizing the interleaved true and inferred format upon the byte values
        of each message in the symbols.

        requires \\usetikzlibrary{positioning, fit}

        Also see self.pprintInterleaved doing the same for terminal output.

        TODO cleanup: adapt and use nemere.visualization.simplePrint.ComparingPrinter (which is functionally equivalent)

        :param symbols: Inferred symbols
        :return LaTeX/tikz code
        """
        tfemarker = '1ex '
        texcode = ""

        ftlabels = set()
        for sym in symbols:
            for msg in sym.messages:
                pm = self.parsedMessages[self.messages[msg]]
                ftlabels.update(t[0] for t in pm.getTypeSequence())
        ftstyles = {lab: "fts" + lab.replace("_", "").replace(" ", "") for lab in ftlabels}  # field-type label to style name
        ftcolornames = {tag: "col" + tag[3:] for lab, tag in ftstyles.items() }  # style name to color name
        ftcolors = list()  # color definition
        for tag in ftcolornames.values():
            lightness = 0  # choose only light colors
            while lightness < .5:
                rgb = numpy.random.rand(3, )
                lightness = 0.5 * min(rgb) + 0.5 * max(rgb)
            # noinspection PyUnboundLocalVariable
            ftcolors.append( f"\\definecolor{{{tag}}}{{rgb}}{{{rgb[0]},{rgb[1]},{rgb[2]}}}" )
        texcode += "\n        ".join(ftcolors) + "\n"

        styles = ["every node/.style={font=\\ttfamily, text height=.7em, outer sep=0, inner sep=0}",
                  "tfe/.style={draw, minimum height=1.2em, thick}", "tfelabel/.style={rotate=-20, anchor=north west}"]
        styles += [f"{sty}/.style={{fill={ftcolornames[sty]}}}" for sty in ftstyles.values() ]

        texcode += "\n\\begin{tikzpicture}[node distance=0pt, yscale=2,\n"
        texcode += ",\n".join(styles) + "]"
        for symid, symfes in enumerate(self.__prepareMessagesForPPrint(symbols)):
            for msgid, (msg, tfe, ife) in enumerate(symfes):
                pm = self.parsedMessages[self.messages[msg]]
                offset2type = list(chain.from_iterable( [lab]*lgt for lab, lgt in pm.getTypeSequence() ))
                offset2name = dict()
                offset = 0
                for name, lgt in pm.getFieldSequence():
                    offset2name[offset] = name.replace("_", "\\_")
                    offset += lgt

                smid = symid + msgid
                hexdata = list()  # type: List[str]
                hexdata.append('\n\n\\coordinate(m{}f0) at (0,{});'.format(smid, -smid))
                for po, by in enumerate(msg.data, start=1):
                    # add the actual value
                    type_style = ftstyles[offset2type[po-1]] if po-1 < len(offset2type) and offset2type[po-1] in ftstyles else ""
                    hexdata.append('\\node[right={}of m{}f{}, {}{}] (m{}f{}) {{{:02x}}};'.format(
                        # have a 1ex space in place of each true field end in the hex data.
                        tfemarker if po-1 in tfe else '', smid, po-1,
                        # style for the field type
                        type_style,
                        f", label={{[tfelabel]below:\\sffamily\\tiny {offset2name[po-1]}}}" if po-1 in offset2name else "",
                        smid, po, by)
                    )
                texcode += '\n'.join(hexdata)

                # have a frame per each inferred field
                fitnodes = list()
                for pol, por in zip(ife[:-1], ife[1:]):
                    fitnodes.append(
                        '\\node[fit=(m{}f{})(m{}f{}), tfe] {{}};'.format(smid, pol+1, smid, por)
                    )
                    # TODO add the inferred field's "most true" type as label
                texcode += '\n' + '\n'.join(fitnodes)

        texcode += """
\\end{tikzpicture}

\\centering
\\bigskip
true fields: SPACE | inferred fields: framed box

True field type colors:\\\\
"""
        for lab, tag in ftstyles.items():
            texlab = lab.replace("_", "\\_")
            texcode += f"\\colorbox{{{ftcolornames[tag]}}}{{{texlab}}}\\\\\n"

        return texcode + "\n"


    def segment2typed(self, segment: MessageSegment) -> Tuple[float, Union[TypedSegment, MessageSegment]]:
        overlapRatio, overlapIndex, overlapStart, overlapEnd = self.fieldOverlap(segment)
        messagetype, fieldname, fieldtype = self.lookupField(segment)

        # return a typed version of the segment and the ratio of overlapping bytes to the segment length
        return overlapRatio, TypedSegment(segment.analyzer, segment.offset, segment.length, fieldtype)


    def fieldOverlap(self, segment: MessageSegment):
        """
        Overlap info between segment and its closest true field.

        :return: 4-tuple of the
            ratio of overlap (with the segment length as base),
            the index of the field in the field sequence (see parsedMessage#getFieldSequence()),
            start and end offsets of the overlap.
        """
        parsedMessage = self.parsedMessages[self.messages[segment.message]]
        fieldSequence = list()
        off = 0
        for _, l in parsedMessage.getFieldSequence():
            off += l
            fieldSequence.append(off)
        # fieldSequence = self.fieldEndsPerMessage(segment.message)
        # print(".", end="")

        # the largest true offset smaller or equal to the given segment start
        beforeOff = max([0] + [trueOff for trueOff in fieldSequence if trueOff <= segment.offset])
        # the smallest true offset larger or equal to the given segment end
        afterOff = min([trueOff for trueOff in fieldSequence if trueOff >= segment.nextOffset] +
                       [len(segment.message.data)])
        # true offsets fully enclosed in the inferred segment
        enclosed = sorted(trueOff for trueOff in fieldSequence if segment.offset < trueOff < segment.nextOffset)

        # longest overlap
        overlapStart, overlapEnd = 0, 0
        for start, end in zip([segment.offset] + enclosed, enclosed + [segment.nextOffset]):
            if overlapEnd - overlapStart < end - start:
                overlapStart, overlapEnd = start, end

        # if more than half of the longest overlap is outside of the inferred segment, there is no type match
        if overlapStart == segment.offset and (overlapEnd - beforeOff)/(overlapEnd - overlapStart) <= .5 \
                or overlapEnd == segment.nextOffset and (afterOff - overlapStart)/(overlapEnd - overlapStart) <= .5:
            # no true field with sufficient overlap exists
            return 0.0, segment

        overlapRatio = (overlapEnd - overlapStart) / segment.length

        assert overlapEnd > 0, "No possible overlap could be found. Investigate!"
        trueEnd = afterOff if overlapEnd == segment.nextOffset else overlapEnd

        if not trueEnd in fieldSequence:
            print("Field sequence is not matching any possible overlap. Investigate!")
            import IPython; IPython.embed()
        assert trueEnd in fieldSequence, "Field sequence is not matching any possible overlap. Investigate!"
        overlapIndex = fieldSequence.index(trueEnd)

        return overlapRatio, overlapIndex, overlapStart, overlapEnd


    def lookupField(self, segment: MessageSegment):
        """
        Look up the field name for a segment.
        For determining this fields overlap (ratio, field index, overlap start and end) use #fieldOverlap().

        Caveat: Returns "close matches" without any notification that it is not an exact match,
        i. e., the first offset of the segment's message fields that is not less than the segment's offset,
        regardless of its length. It still is the field with the largest overlap as determined by #fieldOverlap(),
        But this may be just, e.g., 2 out of 10 bytes if all other fields in scope of this segment are one byte long.

        :param segment: The segment to look up
        :return: Message type (from MessageTypeIdentifiers in module ..messageParser),
            field name (from tshark dissector's nomenclature),
            field type (from ParsingConstants in module ..messageParser)
        """
        parsedMessage = self.parsedMessages[self.messages[segment.message]]
        overlapRatio, overlapIndex, overlapStart, overlapEnd = self.fieldOverlap(segment)

        return parsedMessage.messagetype, \
               parsedMessage.getFieldSequence()[overlapIndex][0], parsedMessage.getTypeSequence()[overlapIndex][0]


    def segmentInfo(self, segment: MessageSegment):
        """
        Print the infos about the given segment

        :param segment: The segment to look up
        """
        pmLookup = self.lookupField(segment)
        print("Message type:", pmLookup[0])
        print("Field name:  ", pmLookup[1])
        print("Field type:  ", pmLookup[2])
        print("Byte values: ", segment.bytes)
        print("Hex values:  ", segment.bytes.hex())


    def lookupValues4FieldName(self, fieldName: str, messages: Optional[Iterable[AbstractMessage]] = None):
        """
        Lookup the values for a given field name in all messages, or in a specific subset of messages.

        >>> from nemere.core.loader import SpecimenLoader
        >>> from nemere.validation.dissectorMatcher import MessageComparator
        >>> from collections import Counter
        >>> specimens = SpecimenLoader("data/deduped-orig/ntp_SMIA-20111010_deduped-100.pcap", 4)
        >>> comparator = MessageComparator(specimens,2,debug=False)
        >>> lv = comparator.lookupValues4FieldName("ntp.ppoll")
        >>> Counter(lv).most_common()
        [('0a', 43), ('06', 41), ('09', 6), ('0e', 4), ('08', 2), ('0f', 2), ('0d', 2)]

        :param fieldName: name of field (according to tshark nomenclature)
        :param messages: optional iterable of messages (e.g. cluster elements) to restrict the lookup to
        :return: List of values of all fields carrying the given field name
        """
        if messages is None:
            parsed_msgs = self.parsedMessages.values()
        else:
            parsed_msgs = []
            for msg in messages:
                raw_msg = self.messages[msg] if msg in self.messages else msg
                if raw_msg in self.parsedMessages:
                    parsed_msgs.append(self.parsedMessages[raw_msg])

        values = list()
        for pm in parsed_msgs:
            values.extend(pm.getValuesByName(fieldName))
        return values


class AbstractDissectorMatcher(ABC):
    """
    Incorporates methods to match a message's inference with its dissector in different ways.

    Dissections been are done by MessageComparator so this class does not need direct interaction
    with tshark nor any knowledge of layer and failOnUndissectable.
    """
    @abstractmethod
    def __init__(self, mc: MessageComparator, message: AbstractMessage=None):
        """
        Prepares matching of one message's (or message type's) inference with its dissector.

        :param mc: the object holding the low level message and dissection information
        :param message: Message in segments to match.
        """
        self.debug = False
        self._message = message
        self._comparator = mc
        """set of specimens message is contained in"""

        tformat = self._comparator.parsedMessages[self._comparator.messages[self._message]].getTypeSequence()
        tfieldlengths = [fieldlength for sfieldtype, fieldlength in tformat]
        self._dissectionFields = MessageComparator.fieldEndsFromLength(tfieldlengths)
        """Lists of field ends including message end"""
        self._inferredFields = None  # must be filled by subclass!

    @property
    def inferredFields(self) -> List[int]:
        """
        :return: List of inferred field ends.
        """
        return self._inferredFields

    @property
    def dissectionFields(self):
        """
        :return: List of true field ends according to the dissection.
        """
        return self._dissectionFields

    def exactMatches(self) -> List[int]:
        """
        :return: exact matches of field ends in dissection and inference (excluding beginning and end of message)
        """
        return [dife for dife in self._dissectionFields[:-1] if dife in self._inferredFields[:-1]]

    def nearMatches(self) -> Dict[int, int]:
        """
        :return: near matches of field ends in dissection and inference (excluding beginning and end of message).
            Depends on the scopes returned by self.dissectorFieldEndScopes()
        """
        difescopes = self.dissectorFieldEndScopes()
        nearmatches = dict()  # dife : nearest infe if in scope
        for dife, piv in difescopes.items():
            ininscope = [infe for infe in self._inferredFields if piv[0] <= infe <= piv[1]]
            if len(ininscope) == 0:
                continue
            closest = numpy.argmin([abs(dife - infe) for infe in ininscope]).astype(int)
            # noinspection PyTypeChecker
            nearmatches[dife] = ininscope[closest]
        return nearmatches

    def dissectorFieldEndScopes(self) -> Dict[int, Tuple[int, int]]:
        """
        :return: Byte position ranges (scopes) of field ends that are no exact matches and are longer than zero.
        Implementation is independent from allDissectorFieldEndScopes!
        """
        exactMatches = self.exactMatches()

        difescopes = dict()
        for idxl in range(len(self._dissectionFields) - 1):
            center = self._dissectionFields[idxl]
            if center in exactMatches:
                continue # if there is an exact match on this field,
                # do not consider any other inferred field ends in its scope.

            left = self._dissectionFields[idxl - 1]
            right = self._dissectionFields[idxl + 1]

            # single byte fields never can have near matches, therefore the if ... else
            pivl = left + (center - left) // 2 if center - left > 1 else center
            pivr = center - 1 + (right - center) // 2 if right - center > 1 else center # shift the right pivot
            # one byte towards the center to have unique assignments of pivots to field ends.

            if pivl == pivr:
                continue # omit the field end in the search for near matches if its surrounded by 1-byte fields.

            difescopes[center] = (pivl, pivr)
        return difescopes

    def allDissectorFieldEndScopes(self) -> Dict[int, Tuple[int, int]]:
        """
        :return: All byte position ranges (scopes) of field ends regardless whether they are exact matches.
        """
        difescopes = dict()
        for idxl in range(len(self._dissectionFields) - 1):
            center = self._dissectionFields[idxl]
            left = self._dissectionFields[idxl - 1]
            right = self._dissectionFields[idxl + 1]

            # single byte fields never can have near matches, therefore the if ... else
            pivl = left + (center - left) // 2 if center - left > 1 else center
            pivr = center - 1 + (right - center) // 2 if right - center > 1 else center # shift the right pivot
            # one byte towards the center to have unique assignments of pivots to field ends.

            difescopes[center] = (pivl, pivr)

        return difescopes

    def inferredInDissectorScopes(self) -> Dict[int, List[int]]:
        """
        :return: any matches of field ends in dissection and inference (excluding beginning and end of message).
            Depends on the scopes returned by self.allDissectorFieldEndScopes()
        """
        difescopes = self.allDissectorFieldEndScopes()
        nearmatches = dict()  # dife : nearest infe if in scope
        for dife, piv in difescopes.items():
            ininscope = [infe for infe in self._inferredFields if piv[0] <= infe <= piv[1]]
            if len(ininscope) == 0:
                continue
            nearmatches[dife] = ininscope
        return nearmatches

    def distancesFromDissectorFieldEnds(self) -> Dict[int, List[int]]:
        """
        get distances for all inferred fields per true field.

        :return: dict(true field ends: List[signed inferred distances])
            negative distances are inferred fields ends left to the true field end
        """
        inferredForTrue = self.inferredInDissectorScopes()
        return {tfe: [ife - tfe for ife in ifes] for tfe, ifes in inferredForTrue.items()}

    def calcFMS(self):
        exactmatches = self.exactMatches()
        nearmatches = self.nearMatches()  # TODO check the associated inferred field index (sometimes wrong?)
        nearestdistances = {tfe: min(dists) for tfe, dists
                            in self.distancesFromDissectorFieldEnds().items()
                            if tfe in nearmatches}
        # fieldendscopes = dm.dissectorFieldEndScopes()

        exactcount = len(exactmatches)
        nearcount = len(nearmatches)

        msglen = len(self._message.data)

        fieldcount = len(self.dissectionFields)
        if 0 in self.dissectionFields:
            fieldcount -= 1
        if msglen in self.dissectionFields:
            fieldcount -= 1

        inferredcount = len(self.inferredFields)
        if 0 in self.inferredFields:
            inferredcount -= 1
        if msglen in self.inferredFields:
            inferredcount -= 1

        # nearmatches weighted by distance, /2 to increase spread -> less intense penalty for deviation from 0
        nearweights = {tfe: math.exp(- ((dist / 2) ** 2))
                       for tfe, dist in nearestdistances.items()}

        # penalty for over-/under-specificity (normalized to true field count)
        try:
            specificyPenalty = math.exp(- ((fieldcount - inferredcount) / fieldcount) ** 2)
        except ZeroDivisionError:
            raise ZeroDivisionError(f"Likely cause: Unknown protocol or missing dissector."
                                    f"fieldcount: {fieldcount} - inferredcount: {inferredcount}"
                                    f"\nOffending message:\n{self._message.data.hex()}")
        matchGain = (exactcount + sum([nearweights[nm] for nm in nearmatches.keys()])) / fieldcount
        score = specificyPenalty * (
            # exact matches + weighted near matches
            matchGain)

        fms = FormatMatchScore(self._message)
        fms.trueFormat = self._comparator.parsedMessages[self._comparator.messages[self._message]].getTypeSequence()
        fms.score = score
        fms.symbol = self.inferredFields   # sets the list of field ends instead of a Netzob Symbol
        fms.specificyPenalty = specificyPenalty
        fms.matchGain = matchGain
        fms.nearWeights = nearweights
        fms.meanDistance = numpy.mean(list(nearestdistances.values())) if len(nearestdistances) > 0 else numpy.nan
        fms.trueCount = fieldcount
        fms.inferredCount = inferredcount
        fms.exactCount = exactcount
        fms.nearCount = nearcount
        fms.specificy = fieldcount - inferredcount
        fms.exactMatches = exactmatches
        fms.nearMatches = nearmatches

        return fms


class BaseDissectorMatcher(AbstractDissectorMatcher):
    """
    Incorporates methods to match a message's inference with its dissector in different ways.

    Dissections have been done by MessageComparator so this class does not need direct interaction
    with tshark nor any knowledge of layer and failOnUndissectable.
    """
    def __init__(self, mc: MessageComparator, messageSegments: Sequence[MessageSegment]):
        """
        Prepares matching of one message's (or message type's) inference with its dissector.

        :param mc: the object holding the low level message and dissection information
        :param messageSegments: Message in segments from inference to match in offset order,
            The corresponding dissection is implicit by the message.
        """
        assert len(messageSegments) > 0, "messageSegments must not be empty"
        # check messageSegments is consistent for exactly one message (and is not empty)
        assert all(messageSegments[0].message == seg.message for seg in messageSegments)
        super().__init__(mc, messageSegments[0].message)

        self.__messageSegments = messageSegments
        """Message in segments from inference"""
        self._inferredFields = [0] + [seg.nextOffset for seg in messageSegments]
        if self._inferredFields[-1] < len(self._message.data):
            self._inferredFields += [len(self._message.data)]

    def calcFMS(self) -> FormatMatchScore:
        fms = super().calcFMS()
        fms.symbol = self.__messageSegments   # sets the list of segments instead of a Netzob Symbol
        return fms


class DissectorMatcher(AbstractDissectorMatcher):
    """
    Incorporates methods to match a message's inference with its dissector in different ways.

    Dissections been are done by MessageComparator so this class does not need direct interaction
    with tshark nor any knowledge of layer and failOnUndissectable.
    """

    def __init__(self, mc: MessageComparator, inferredSymbol: Symbol, message: AbstractMessage=None):
        """
        Prepares matching of one message's (or message type's) inference with its dissector.

        :param mc: the object holding the low level message and dissection information
        :param inferredSymbol: Symbol from inference to match, The corresponding dissection is implicit by the message.
        :param message: If not given, uses the first message in the inferredSymbol, otherwise this message is used
            to determine a dissection and a instantiation of the inference for comparison.

        :raises WatchdogTimeout: If Netzob symbol parsing times out
        """
        """L4 Message"""
        if message:
            assert message in inferredSymbol.messages
        else:
            assert len(inferredSymbol.messages) > 0
            message = inferredSymbol.messages[0]
        super().__init__(mc, message)

        self._inferredSymbol = inferredSymbol
        """Symbol from inference"""
        self._inferredFields, self._dissectionFields = self._inferredandtrueFieldEnds(inferredSymbol)

    def _inferredandtrueFieldEnds(self, nsymbol: Symbol, tformat: List[Tuple]=None) \
            -> Tuple[List[int],List[int]]:
        """
        Determines the field ends of an inferred Symbol
        and the true field ends for the first message in the Symbol
        (probably filtering the messages in the Symbol according to a specific given true format).

        :param nsymbol: a symbol
        :param tformat: the format tuple (see LabelMessages.dissectAndLabel()).
            If not given, determines and uses the true format of the first message in the Symbol.

        :return: inferred field ends; true field ends

        :raises WatchdogTimeout: If Netzob symbol parsing times out
        """
        # Fallback, which uses only the first message in the symbol to determine a dissection
        if tformat is None:
            if self.debug:
                print("Determine true formats for symbol via tshark...")
            # get the raw message for the first layer 5 message in nsymbol and dissect
            tformat = list(self._comparator.dissections[self._comparator.messages[nsymbol.messages[0]]])
            samplemessage = nsymbol.messages[0]
        else:
            l2msgs = {self._comparator.messages[msg]: msg for msg in nsymbol.messages}
            tformats = {k: self._comparator.dissections[k] for k in l2msgs.keys()}
            samplemessage = None  # initialize to later check on it
            # get a sample for the tformat
            for m, tf in tformats.items():
                if tf == tformat:
                    samplemessage = l2msgs[m]  # Take the first message of this tformat.
                    break
            if not samplemessage:
                raise ValueError("No sample message could be determined.")

        #####
        # prepare dissection for message symbol.messages[0]
        # true format, only one message contained here
        #
        # basic idea:
        #   format (list of byte lengths)
        #   ---.
        #       `> Packet
        #             ---. message
        #                 `> (list of field values)
        # print ", ".join([str(fieldlength) for sfieldtype, fieldlength in sformats[0]])
        tfields = []
        offset = 0
        counter = 0
        tfieldlengths = [ fieldlength for sfieldtype, fieldlength in tformat ]
        for fieldlength in tfieldlengths:
            # By reduceBitsToBytes we don't consider fields smaller than one byte
            tfields.append(Field(Raw(nbBytes=fieldlength), name='Field{:02d}'.format(counter)))
            counter += 1
            offset += fieldlength

        if self.debug:
            ssymbol = Symbol(name="Tshark Dissection", fields=tfields, messages=[samplemessage])
            ssymbol.addEncodingFunction(TypeEncodingFunction(HexaString))
            print(bcolors.HEADER + "Tshark Dissection:" + bcolors.ENDC)
            print(ssymbol)

        #####
        # prepare inferred format
        # fist, make a copy of nsymbol to only retain the first message
        if self.debug:
            ncsymbol = Symbol(copy.deepcopy(nsymbol.fields), nsymbol.messages, name=nsymbol.name)
            ncsymbol.clearEncodingFunctions()
            ncsymbol.addEncodingFunction(TypeEncodingFunction(HexaString))
            ncsymbol.clearMessages()
            ncsymbol.messages = [samplemessage]
            print("\n{}Inference:{}".format(bcolors.HEADER, bcolors.ENDC))
            print(ncsymbol)

        #####
        # Lists of inferred and dissector field end indices in byte within message:
        # determine the indices of the field ends in the message byte sequence
        # ... Here the WatchdogTimeout is raised
        nfieldends = MessageComparator.fieldEndsPerSymbol(nsymbol, samplemessage)
        tfieldends = MessageComparator.fieldEndsFromLength(tfieldlengths)

        if self.debug:
            print("\n" + bcolors.HEADER + "Compare inference and dissector..." + bcolors.ENDC)
            print("Tshark   Field Ends " + str(tfieldends))
            print("Inferred Field Ends " + str(nfieldends))

        return nfieldends, tfieldends

    def calcFMS(self):
        fmslist = list()
        for msg in self._inferredSymbol.messages:
            # TODO calculate independent FMSs for each symbol member message, since currently
            #  this does result in an FMS that is identical for all messages within the symbol!
            fms = super().calcFMS()
            fms.symbol = self._inferredSymbol
            fmslist.append(fms)
        return fmslist

    @staticmethod
    def symbolListFMS(mc: MessageComparator, symbols: List[Symbol]) -> Dict[AbstractMessage, FormatMatchScore]:
        """
        Calculate Format Matching Score for a list of symbols and name the symbols by adding a sequence number.

        :param mc: The message comparator by which to obtain dissections for the messages in the symbols.
        :param symbols: list of inferred symbols
        :return: OrderedDict of messages mapping to their FormatMatchScore
        """
        matchprecisions = OrderedDict()
        for counter, symbol in enumerate(symbols):
            symbol.name = "{:s}{:2d}".format(symbol.name, counter)
            dm = DissectorMatcher(mc, symbol)
            fmslist = dm.calcFMS()
            for fms in fmslist:
                matchprecisions[fms.message] = fms

        return matchprecisions

    @staticmethod
    def thresymbolListsFMS(mc: MessageComparator,
                           threshSymbTfmt: Dict[int, Dict[Symbol, List[List[Tuple[str, int]]]]]) \
            ->  Dict[Tuple[int, AbstractMessage], FormatMatchScore]:
        """
        Annotates a hierarchical dict of (parameters : Symbols : Formats) with each entry's Format Match Sore.

        :param mc: The message comparator by which to obtain dissections for the messages in the symbols.
        :param threshSymbTfmt: a two layer hierarchical dict with FMS
        :return: a one layer dict of (threshold and message) mapping to a FMS
        """
        formatmatchmetrics = dict()
        for thresh, symbTfmt in threshSymbTfmt.items():
            msgfms = DissectorMatcher.symbolListFMS(mc, list(symbTfmt.keys()))
            for msg, fms in msgfms.items():
                formatmatchmetrics[(thresh, msg)] = fms
        return formatmatchmetrics


class MatrixList(list):
    """
    Representation of a matrix (list of lists) with pretty printing support.
    """

    def __init__(self):
        super().__init__()
        self._headers = []

    @property
    def headers(self):
        """A list of sorted strings. Each string will be displayed as a column header"""
        return self._headers

    @headers.setter
    def headers(self, headers):
        self._headers = [str(h) for h in headers]

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        r_repr = []

        if len(self) > 0:
            nb_col = len(self[0])
            if self._headers is not None and len(self._headers) == nb_col:
                r_repr.append(self._headers)
            else:
                r_repr.append(["Field"] * nb_col)

        for r in self:
            r1_repr = []
            for r1 in r:
                if isinstance(r1, (bytes, bytearray)):
                    try:
                        r1 = r1.decode("utf-8")
                    except UnicodeDecodeError:
                        r1 = repr(r1)
                elif not isinstance(r1, str):
                    r1 = str(r1)
                r1_repr.append(r1)
            r_repr.append(r1_repr)

        if not r_repr:
            return ""

        cs = list(zip(*r_repr))
        c_ws = [max(len(value) for value in c) for c in cs]
        line = ["-" * w for w in c_ws]
        r_repr.insert(1, line)
        r_repr.append(line)
        format_str = " | ".join(["%-*s" for _ in c_ws])

        result = [
            format_str % tuple(val for pair in zip(c_ws, r) for val in pair)
            for r in r_repr
        ]
        return "\n".join(result)


def printResultMatrix(matchprecision: List[Tuple]):
    """
    Prettyprint the content of a dict of symbols and their quality parameters.

    :param matchprecision: a list of tuples: [ (Symbol.name, formatname, float, int, int, int, int) ]
    """
    qualmatrix = [
        [""],
        ["Quality"],
        ["Under-/Over-Specified"],
        ["Near Field Matches"],
        ["Exact Field Matches"],
        ["Field Count"],
    ]
    for symbol, mformat, quality, fieldcount, exactf, nearf, uospecific in matchprecision:
        qualmatrix[0].append(symbol + "/" + mformat)
        qualmatrix[1].append(round(quality, 3))
        qualmatrix[2].append(uospecific)
        qualmatrix[3].append(nearf)
        qualmatrix[4].append(exactf)
        qualmatrix[5].append(fieldcount)

    ml = MatrixList()
    ml.headers = qualmatrix[0]
    ml.extend(qualmatrix[1:])
    print(ml)


def printFMS(
    formatmatchmetrics: Dict[Tuple[int, Symbol, List[tuple]], Tuple[int, int, int, int, int]],
    withsymbols: bool = True,
):
    """
    Print the quality metric of each symbol/format as a table of symbols and their quality values.

    :param formatmatchmetrics: Expects a structure of::

            dict (
                (similarity, symbol, format) :
                     (quality, fieldcount, exactf, nearf, uospecific)
                )

    :param withsymbols: if true, also print the symbols themselves.
    """
    siSyFoQu = dict()
    for (similarity, symbol, mformat), symbolsquality in formatmatchmetrics.items():
        if similarity not in siSyFoQu:
            siSyFoQu[similarity] = dict()
        if symbol not in siSyFoQu[similarity]:
            siSyFoQu[similarity][symbol] = dict()
        siSyFoQu[similarity][symbol][mformat] = symbolsquality

    for similarity, syFoQu in siSyFoQu.items():
        print("### " + str(similarity) + " " + "#" * 60)
        if withsymbols:
            for symbol, foQu in syFoQu.items():
                print("~~~ " + symbol.name)
                print(symbol)
                print("\n")
        matchprecisionlist = [
            (
                symbol.name,
                "Format {:d}".format(fcnt),
                quality,
                fieldcount,
                exactf,
                nearf,
                uospecific,
            )
            for symbol, foQu in syFoQu.items()
            for fcnt, (mformat, (quality, fieldcount, exactf, nearf, uospecific)) in enumerate(
                foQu.items()
            )
        ]
        # sort input symbols by quality
        matchprecisionlist.sort(key=lambda t: t[2])

        printResultMatrix(matchprecisionlist)
        print("\n")


class MessageScoreStatistics(object):

    def __init__(self, comparator: MessageComparator):
        self.__comparator = comparator
        self.__formats = comparator.dissections
        self.__l4lookup = {
            l4msg: self.__formats[rmsg] for l4msg, rmsg in comparator.messages.items()
        }

    def messageCountPerFormat(self, symbol: Symbol, fmt: Union[Sequence[Tuple], Tuple, List]):
        fmt_tuple = tuple(tuple(item) for item in fmt) if fmt is not None else None
        return len([
            True for m in symbol.messages
            if (tuple(tuple(item) for item in self.__l4lookup[m]) if m in self.__l4lookup and self.__l4lookup[m] is not None else None) == fmt_tuple
        ])

    @staticmethod
    def minMaxMean(
        formatmatchmetrics: Dict[Tuple[int, AbstractMessage], FormatMatchScore]
    ) -> Dict[int, Tuple[float, float, float]]:
        """
        Basic statistics from the given formatmatchmetrics.

        :param formatmatchmetrics:
        :return: dict of min, max, mean per threshold
        """
        countEmpty = 0
        thrScores = dict()
        for (th, msg), fms in formatmatchmetrics.items():
            # ignore parsing errors
            if fms.score is None:
                countEmpty += 1
                continue
            if th not in thrScores:
                thrScores[th] = list()
            thrScores[th].append(fms.score)

        print("Empty inferences ignored:", countEmpty)
        return {
            th: (float(numpy.min(sc)), float(numpy.max(sc)), float(numpy.mean(sc)))
            for th, sc in thrScores.items()
        }

    @classmethod
    def printMinMax(
        cls, formatmatchmetrics: Dict[Tuple[int, AbstractMessage], FormatMatchScore]
    ):
        """
        Print the Format Match Score min/max per threshold.

        :param formatmatchmetrics: Dict[Threshold, Message], FormatMatchScore]
        """
        mmm = cls.minMaxMean(formatmatchmetrics)

        qualmatrix = [["Thresh"], ["min"], ["max"], ["mean"]]
        for th, (minft, maxft, meanft) in mmm.items():
            qualmatrix[0].append(str(th))
            qualmatrix[1].append("{:03.3f}".format(minft))
            qualmatrix[2].append("{:03.3f}".format(maxft))
            qualmatrix[3].append("{:03.3f}".format(meanft))

        ml = MatrixList()
        ml.headers = qualmatrix[0]
        ml.extend(qualmatrix[1:])
        print("Overall format matching score statistics:")
        print(ml)


def getSimilarityquality(
    formatmatchmetrics: Dict[Tuple[int, Symbol], FormatMatchScore]
) -> List[Tuple[int, str, Tuple, float, int, int, int, int]]:
    """
    :param formatmatchmetrics: output of DissectorMatcher.thresymbolListsFMS()
    :return: A flat list of tuples from the input-dict:
        (similaritythreshold, symbol.name, mformat, quality, fieldcount, exactf, nearf, uospecific)
    """
    return [
        (
            similaritythreshold,
            symbol.name,
            fms.trueFormat,
            fms.score,
            fms.inferredCount,
            fms.exactCount,
            fms.nearCount,
            fms.specificy,
        )
        for (similaritythreshold, symbol), fms in formatmatchmetrics.items()
    ]


def getSpecificity(similarityquality):
    return [
        uospecific
        for similaritythreshold, symbol, mformat, quality, fieldcount, exactf, nearf, uospecific in similarityquality
    ]


def getFormatMatchScore(similarityquality):
    return [
        quality
        for similaritythreshold, symbol, mformat, quality, fieldcount, exactf, nearf, uospecific in similarityquality
    ]


def getSimilarity(similarityquality):
    return [
        similaritythreshold
        for similaritythreshold, symbol, mformat, quality, fieldcount, exactf, nearf, uospecific in similarityquality
    ]
