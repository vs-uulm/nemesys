"""
Helper methods and classes to generate human-readable output from the inference results.
"""
from collections import defaultdict
from itertools import chain
from time import strftime
from typing import Tuple, Iterable, Sequence, Dict, List, Union, Optional

from tabulate import tabulate
from colorhash import ColorHash

from nemere.core.message import AbstractMessage

from nemere.inference.segments import MessageSegment
from nemere.inference.templates import DistanceCalculator, Template, FieldTypeTemplate
from nemere.validation.dissectorMatcher import MessageComparator, BaseComparator
from nemere.visualization import bcolors as bcolors


def print_matrix(lines: Iterable[Iterable], headers: Iterable=None):
    """
    Print the two-dimensional Iterable in lines as table, optionally with the given headers.

    :param lines: Content to print
    :param headers: Headers for the matrix
    """
    strlines = [ [ "{:0.3f}".format(cell) if isinstance(cell, float) else str(cell) for cell in row] for row in lines ]
    print(tabulate(strlines, headers=headers if headers is not None else ()))


def align_discrete_values(listA: list, listB: list) -> Tuple[list, list]:
    """
    Insert None-elements in both lists to place each value in the interval of the first list's values
    at index i like (i-1, i].

    In other words: align B to A with b <= a for all b in B, a in A.

    As a consequence exchangin A and B in the parameters will yield a different result.

    :param listA: the dominant list
    :param listB: the recessive list
    :return: two lists aligned by inserted Nones.
        The gapped dominant list is the first in the tuple.
        Each of its values will be larger or equal to all values of the recessive gapped list up to the same index.
    """
    rest = listB.copy()
    newA = list()
    newB = list()
    for valA in listA:
        consume = 0  # stays 0 until something is to consume in rest
        while len(rest) > consume and rest[consume] <= valA:
            consume += 1  # items at beginning of rest <= current valA

        if consume == 0:
            newA.append(valA)
            newB.append(None)
        if consume > 0:
            newA.extend([None]*(consume-1) + [valA])
            newB.extend(rest[:consume])
        rest = rest[consume:]
    if len(rest) > 0:
        newA.extend([None]*len(rest))
        newB.extend(rest)

    return newA, newB


def tabu_seq_of_seg(sequence: Sequence[Sequence[MessageSegment]]):
    """
    Print the two-dimensional Sequences of MessageSegments in a table with a index number as header.

    :param sequence: two-dimensional Sequences of MessageSegments
    """
    print(tabulate(((sg.bytes.hex() if sg is not None else '' for sg in msg) for msg in sequence),
                   headers=range(len(sequence[0])), showindex="always", disable_numparse=True))


def resolve_idx_to_seg(dc: DistanceCalculator, segseq: Sequence[Sequence[int]]):
    """
    Prints tabulated hex representations of (aligned) sequences of indices.

    :param dc: DistanceCalculator to use for resolving indices to MessageSegment objects.
    :param segseq: list of segment indices (from raw segment list) per message.
    """
    print(tabulate([[dc.segments[s].bytes.hex() if s != -1 else None for s in m]
                        for m in segseq], disable_numparse=True, headers=range(len(segseq[0]))))


def print_marked_bytes_in_message(message: AbstractMessage, markStart, markEnd, subStart=0, subEnd=None):
    """
    Print the given message and mark a substring from markStart to markEnd.
    Optionally print only a substring of the message that must be at least as large as the marking.

    :param message: The message whose hex-coded binary values are to be printed.
    :param markStart: The start of the substring to be marked.
    :param markEnd: The end of the substring to be marked.
    :param subStart: The optional start of the substring to be printed.
    :param subEnd: The optional end of the substring to be printed.
    :return:
    """
    if subEnd is None:
        subEnd = len(message.data)
    assert markStart >= subStart
    assert markEnd <= subEnd
    sub = message.data[subStart:subEnd]
    relMarkStart = markStart-subStart
    relMarkEnd = markEnd-subStart
    colored = \
        sub[:relMarkStart].hex() + \
        bcolors.colorize_str(
            sub[relMarkStart:relMarkEnd].hex(),
            10
        ) + \
        sub[relMarkEnd:].hex()
    print(colored)



def mark_segment_in_message(segment: Union[MessageSegment, Template]):
    """
    Print a message with the given segment in the message marked (underlined).
    Supports Templates by resolving them to their base segments.

    :param segment: The segment to be marked. The message is implicitly extracted from the object.
    """
    if isinstance(segment, MessageSegment):
        print_marked_bytes_in_message(segment.message, segment.offset, segment.next_offset)
    else:
        for bs in segment.base_segments:
            mark_segment_in_message(bs)


def mark_seg_near_match(segment: Union[Iterable[MessageSegment], MessageSegment, Template],
                     segmentedMessages: List[Sequence[MessageSegment]],
                     comparator: BaseComparator,
                     withContext: Union[bool,int]=False):
    """
    Print messages with the given segment in each message marked (underlined).
    Supports Templates by resolving them to their base segments.

    :param comparator: Comparator representing the true message dissections.
    :param withContext: if a integer value, print this number of bytes as context before and after the segment.
    :param segmentedMessages: the inferred segments (list of tuples of messages) to overlay as colors.
    :param segment: list of segments that should be printed, i. e.,
        marked within the print of the message it is originated from.
    """
    if isinstance(segment, Template):
        segs = segment.base_segments
    elif isinstance(segment, Iterable):
        segs = segment
    else:
        segs = [segment]

    # print()  # one blank line for visual structure
    for seg in segs:
        inf4seg = inferred_for_segment(seg, segmentedMessages)
        if isinstance(withContext, int):
            context = (seg.offset - withContext, seg.next_offset + withContext)
        else:
            context = None
        cprinter = ComparingPrinter(comparator, [inf4seg])
        cprinter.to_console([seg.message], (seg.offset, seg.next_offset), context)

    # # # # # Alternatives and usage examples:
    #
    # # a simpler approach - without true fields marked as spaces
    # markSegmentInMessage(segment)
    #
    # # get field number of next true field
    # tsm = trueSegmentedMessages[segment.message]  # type: List[MessageSegment]
    # fsnum, offset = 0, 0
    # while offset < segment.offset:
    #     offset += tsm[fsnum].offset
    #     fsnum += 1
    # markSegmentInMessage(trueSegmentedMessages[segment.message][fsnum])
    #
    # # limit to immediate segment context
    # posSegMatch = None  # first segment that starts at or after the recognized field
    # for sid, seg in enumerate(trueSegmentedMessages[segment.message]):
    #     if seg.offset > segment.offset:
    #         posSegMatch = sid
    #         break
    # posSegEnd = None  # last segment that ends after the recognized field
    # for sid, seg in enumerate(trueSegmentedMessages[segment.message]):
    #     if seg.nextOffset > segment.nextOffset:
    #         posSegEnd = sid
    #         break
    # if posSegMatch is not None:
    #     contextStart = max(posSegMatch - 2, 0)
    #     if posSegEnd is None:
    #         posSegEnd = posSegMatch
    #     contextEnd = min(posSegEnd + 1, len(trueSegmentedMessages))


def inferred_for_segment(segment: MessageSegment, segmentedMessages: List[Sequence[MessageSegment]]) \
        -> Sequence[MessageSegment]:
    """
    Determine all the segments from segmentedMessages in the message of the one given segment.

    :param segment: The input segment.
    :param segmentedMessages: List of segmented messages to search in.
    :return: All inferred segments for the message which the input segment is from.
    """
    return next(msegs for msegs in segmentedMessages if msegs[0].message == segment.message)


class SegmentPrinter(object):
    """
    Printing of inferred segments within messages without ground truth,
    """

    def __init__(self, segmentsPerMsg: Iterable[Iterable[MessageSegment]]):
        """
        :param segmentsPerMsg: The segments that should be visualized by color changes or other optical features.
        """
        self._segmentedMessages = {msg[0].message:msg
                                   for msg in segmentsPerMsg}  # type: Dict[AbstractMessage, List[MessageSegment]]

    @staticmethod
    def _slice_message_data(message: AbstractMessage, messageSlice: Tuple[Union[int,None],Union[int,None]]=None):
        """
        Slices a message into a selected substring and returns the absolute offsets of the cuts.

        :param message: Message to slice something out.
        :param messageSlice: Tuple used as parameters of the slice of a message.
            Use None to create an open slice (up to the beginning or end of the message).
        :return:
        """
        msglen = len(message.data)
        absSlice = (
            messageSlice[0] if messageSlice is not None and messageSlice[0] is not None else 0,
            messageSlice[1] if messageSlice is not None and messageSlice[1] is not None else msglen
        )
        dataSnip = message.data if messageSlice is None else message.data[slice(*messageSlice)]
        return dataSnip, absSlice

    @staticmethod
    def _prepare_mark(mark: Union[Tuple[int,int], MessageSegment], absSlice: Tuple[int,int]):
        if mark is not None:
            if isinstance(mark, MessageSegment):
                mark = mark.offset, mark.next_offset
            assert mark[0] >= absSlice[0], repr(mark) + "not valid with message slice" + repr(absSlice)
            assert mark[1] <= absSlice[1], repr(mark) + "not valid with message slice" + repr(absSlice)
        return mark

    # noinspection PyMethodMayBeStatic,PyUnusedLocal
    def _true_field_ends(self, message: AbstractMessage):
        """
        Just a dummy, for subcalsses to overwrite if there is ground truth to be printed there.

        :param message: is ignored
        :return: always a empty tuple
        """
        return ()

    def _inferred_field_starts(self, message: AbstractMessage):
        ifs = [seg.offset for seg in self._segmentedMessages[message]]
        return ifs

    def _inferred_field_ends(self, message: AbstractMessage):
        ife = [seg.next_offset for seg in self._segmentedMessages[message]]
        return ife

    def to_console(self, selectMessages: Iterable[AbstractMessage]=None, mark: Union[Tuple[int,int], MessageSegment]=None,
                  messageSlice: Tuple[Union[int,None],Union[int,None]]=None):
        """
        :param selectMessages: The messages from which to print the byte hex values. Also used to look up the
            true field boundaries, if any, to mark by spaces between in the printed byte hex values.
        :param mark: Start and end indices of a range to mark by underlining.
        :param messageSlice: Tuple used as parameters of the slice builtin to select a subset of all messages to print.
            Use None to create an open slice (up to the beginning or end of the message).
        """
        import nemere.visualization.bcolors as bc

        for msg in selectMessages if selectMessages is not None else self._segmentedMessages.keys():
            dataSnip, absSlice = SegmentPrinter._slice_message_data(msg, messageSlice)
            mark = SegmentPrinter._prepare_mark(mark, absSlice)

            tfe = self._true_field_ends(msg)
            # inferred segments starts and ends (not necessarily covering the whole message!)
            ifs = self._inferred_field_starts(msg)
            ife = self._inferred_field_ends(msg)

            hexdata = list()  # type: List[str]
            lastcolor = None
            for po, by in enumerate(dataSnip, absSlice[0]):
                # end mark
                if mark is not None and po == mark[1]:
                    hexdata.append(bc.ENDC)
                    # restart color after mark end
                    if lastcolor is not None and lastcolor < po and po not in ifs and po not in ife:
                        hexdata.append(bc.eight_bit_color(lastcolor % 231 + 1))

                # have a space in place of each true field end in the hex data.
                if po in tfe:
                    hexdata.append(' ')

                # clear color at segment end
                if po in ife:
                    lastcolor = None
                    hexdata.append(bc.ENDC)
                    # restart mark after color change
                    if mark is not None and mark[0] < po < mark[1]:
                        hexdata.append(bc.UNDERLINE)

                # have a different color per each inferred field
                if po in ifs:
                    assert lastcolor is None, "Some segment overlap prevented unambiguous coloring."
                    if po < absSlice[1]:
                        lastcolor = po
                        hexdata.append(bc.eight_bit_color(po % 231 + 1))

                # start mark
                if mark is not None and po == mark[0]:
                    hexdata.append(bc.UNDERLINE)

                # add the actual value
                hexdata.append('{:02x}'.format(by))
            hexdata.append(bc.ENDC)

            print(''.join(hexdata).strip())

    _basestyles = ["every node/.style={font=\\ttfamily, text height=.7em, outer sep=0, inner sep=0}",
                   "tfe/.style={draw, minimum height=1.2em, thick}",
                   "tfelabel/.style={rotate=-20, anchor=north west}",
                   "nonelabel/.style={}"]
    _texhead = "\n\\begin{tikzpicture}[node distance=0pt, yscale=2,\n"
    _texfoot = """
    \\end{tikzpicture}

    \\centering
    \\bigskip\ninferred fields: framed box

    """
    _tfemarker = '1ex '

    # noinspection PyUnusedLocal,PyMethodMayBeStatic
    def _msg_offs_to_label(self, msg, po):
        return ""

    def to_tikz(self, selectMessages: Iterable[AbstractMessage] = None, styles = None):
        """
        Generate compilable tikz (LaTeX) code to visualize the given messages.

        :param selectMessages: Messages to generate tikz code for.
        :param styles: List of tikz styles to be included in the tikz environment preamble.
        :return: The generated tikz/LaTeX code.
        """
        if styles is None:
            styles = type(self)._basestyles.copy()
        else:
            styles = type(self)._basestyles.copy() + styles

        # start filling the texcode variable
        texcode = type(self)._texhead
        texcode += ",\n".join(styles) + "]"
        for msgid, msg in enumerate(selectMessages if selectMessages is not None else self._segmentedMessages.keys()):
            # true fields infos
            tfe = self._true_field_ends(msg)
            # inferred segments list (not necessarily covering the whole message!)
            isegs = self._segmentedMessages[msg] if msg in self._segmentedMessages else []

            hexdata = list()  # type: List[str]
            hexdata.append('\n\n\\coordinate(m{}f0) at (0,{});'.format(msgid, -msgid))
            for po, by in enumerate(msg.data, start=1):
                # add the actual value
                hexdata.append('\\node[right={}of m{}f{}, {}] (m{}f{}) {{{:02x}}};'.format(
                    # have a 1ex space in place of each true field end in the hex data.
                    type(self)._tfemarker if po - 1 in tfe else '', msgid, po - 1,
                    # style for some label at this offset
                    self._msg_offs_to_label(msg, po),
                    msgid, po, by)
                )
            texcode += '\n'.join(hexdata)

            # have a frame around each inferred field
            fitnodes = list()
            for seg in isegs:
                nextoffsetnode = seg.next_offset if seg.next_offset <= len(seg.message.data) else len(seg.message.data)
                fitnodes.append(
                    f'\\node[fit=(m{msgid}f{seg.offset + 1})(m{msgid}f{nextoffsetnode}), tfe] {{}};'
                )
            texcode += '\n' + '\n'.join(fitnodes)

        texcode += type(self)._texfoot
        return texcode + "\n"

    def to_tikz_file(self, selectMessages: Iterable[AbstractMessage] = None, styles = None, folder = None):
        """
        Generate compilable tikz (LaTeX) code to visualize the given messages and write into a file in the given folder.

        :param selectMessages: Messages to generate tikz code for.
        :param styles: List of tikz styles to be included in the tikz environment preamble.
        :param folder: The folder to write the file to that contains the generated tikz/LaTeX code.
        """

        from os.path import join, isdir, exists
        if folder is None:
            from nemere.core import reportFolder
            folder = reportFolder
        if not isdir(folder):
            raise NotADirectoryError(
                "The reports folder {} is not a directory. Reports cannot be written there.".format(
                    folder))
        print('Write tikz to ' + folder)
        filename = join(folder, 'inferredMessages.tikz')
        if exists(filename):
            print("File {} already exists, adding date and proceed...".format(filename))
            filename = filename + strftime("_%Y-%m-%d_%H%M%S")
            # file could still exist
            if exists(filename):
                raise FileExistsError("File already exists. Abort write of tikz file.")
        with open(filename, 'w') as tikzfile:
            tikzfile.write(self.to_tikz(selectMessages, styles))


class ComparingPrinter(SegmentPrinter):
    """
    Routines to generate beautiful human-readable representations of true and inferred message syntax for comparison.
    """
    def __init__(self, comparator: BaseComparator, segmentsPerMsg: Sequence[Sequence[MessageSegment]]):
        super().__init__(segmentsPerMsg)
        self._comparator = comparator
        """map of messages to their inferred segments, filled by _mapMessages2Segments."""
        self._offset2color = dict()
        self._offset2text = dict()
        self.__ftstyles = dict()

    def __colorlabels(self, selectMessages: List[AbstractMessage]):
        """Needs to return a set of all possible color labels to be returned by _offset2colorlabel."""
        if not isinstance(self._comparator, MessageComparator):
            return set()
        return {t[0] for msg in selectMessages for t in
                self._comparator.parsed_messages[self._comparator.messages[msg]].get_type_sequence()}

    def _color_hash_styles(self, selectMessages: List[AbstractMessage]):
        ftstyles = {lab: "fts" + lab.replace("_", "").replace(" ", "")
                    for lab in self.__colorlabels(selectMessages)}  # field-type label to style name
        ftcolornames = {tag: "col" + tag[3:] for lab, tag in ftstyles.items()}  # style name to color name
        ftcolors = list()  # color definition
        for tag in ftcolornames.values():
            red, green, blue = [tint / 256 for tint in ColorHash(tag[3:], lightness=(0.5, 0.6, 0.7, 0.8)).rgb]
            ftcolors.append(f"\\definecolor{{{tag}}}{{rgb}}{{{red},{green},{blue}}}")
        styles = [f"{sty}/.style={{fill={ftcolornames[sty]}}}" for sty in ftstyles.values()]
        return styles, ftstyles, ftcolornames, ftcolors

    def _offset_to_color_label(self, message):
        """offset2type: style label for the field type"""
        if not isinstance(self._comparator, MessageComparator):
            return []
        pm = self._comparator.parsed_messages[self._comparator.messages[message]]
        typeSequence = pm.get_type_sequence()
        return list(chain.from_iterable([lab] * lgt for lab, lgt in typeSequence))

    def _offset_to_text_label(self, message):
        """offset2name: true field name as labels"""
        if not isinstance(self._comparator, MessageComparator):
            return {}
        pm = self._comparator.parsed_messages[self._comparator.messages[message]]
        trueFieldNameMap = dict()
        offset = 0
        for name, lgt in pm.get_field_sequence():
            trueFieldNameMap[offset] = name.replace("_", "\\_")
            offset += lgt
        return trueFieldNameMap

    def _msg_offs_to_label(self, msg, po):
        if msg not in self._offset2color:
            self._offset2color[msg] = self._offset_to_color_label(msg)
        if msg not in self._offset2text:
            self._offset2text[msg] = self._offset_to_text_label(msg)

        labels = list()
        color_labels = self._offset2color[msg]
        color_lab = color_labels[po - 1] if po - 1 < len(color_labels) else None
        labels.append(self.__ftstyles[color_lab] if color_lab in self.__ftstyles else "nonelabel")
        if po - 1 in self._offset2text[msg]:
            labels.append(f"label={{[tfelabel]below:\\sffamily\\tiny {self._offset2text[msg][po - 1]}}}")

        return ", ".join(labels)

    def _true_field_ends(self, message: AbstractMessage):
        if not isinstance(self._comparator, MessageComparator):
            return ()
        pm = self._comparator.parsed_messages[self._comparator.messages[message]]
        typeSequence = pm.get_type_sequence()
        # typeSequence = self.dissections[self._comparator.messages[message]]  # dissections uses RawMessage as keys
        return MessageComparator.field_ends_from_length([l for t, l in typeSequence])

    def to_tikz(self, selectMessages: Iterable[AbstractMessage] = None, styles = None):
        selectMessagesList = list(selectMessages) if selectMessages is not None else list(self._segmentedMessages.keys())
        autostyles, self.__ftstyles, ftcolornames, ftcolors = self._color_hash_styles(selectMessagesList)
        if styles is not None:
            autostyles += styles

        texcode = ("\n        ".join(ftcolors) + "\n") if ftcolors else ""
        texcode += super().to_tikz(selectMessagesList, autostyles)

        if self.__ftstyles:
            texcode += "True field type colors:\\\\\n"
            for lab, tag in self.__ftstyles.items():
                texlab = lab.replace("_", "\\_")
                texcode += f"\\colorbox{{{ftcolornames[tag]}}}{{{texlab}}}\\\\\n"
            return texcode + "\n"
        return texcode

    _texfoot = """
    \\end{tikzpicture}

    \\centering
    \\bigskip\ntrue fields: SPACE | inferred fields: framed box

    """


class FieldtypeHelper(object):
    """Common functions to handle field types."""
    def __init__(self, ftclusters: List[FieldTypeTemplate]):
        self.ftclusters = ftclusters  # type: List[FieldTypeTemplate]
        self.segmented_messages = defaultdict(list)  # type: Dict[AbstractMessage, List[MessageSegment]]
        self._map_messages_to_segments(ftclusters)
        # this is FieldtypeComparingPrinter specific:
        self._segments2labels = type(self).segments_to_labels(ftclusters)  # type: Dict[MessageSegment, str]

    @classmethod
    def segments_to_labels(cls, templates: List[FieldTypeTemplate]):
        """Used by classes like FieldtypeComparingPrinter"""
        return {bs: templ.fieldtype for templ in templates for bs in cls._recurse_segments_to_labels(templ)}

    @classmethod
    def _recurse_segments_to_labels(cls, template: Template):
        """Used by classes like FieldtypeComparingPrinter"""
        for bs in template.base_segments:
            if isinstance(bs, MessageSegment):
                yield bs
            else:
                yield from cls._recurse_segments_to_labels(bs)

    def _map_messages_to_segments(self, ftclusters: List[Template]):
        """Recover list of segments per message"""
        for ftc in ftclusters:
            self._recurse_templates(ftc)
        sortedSegments = dict()
        for msg, segs in self.segmented_messages.items():
            sortedSegments[msg] = sorted(set(segs), key=lambda s: s.offset)
        self.segmented_messages = sortedSegments

    def _recurse_templates(self, template: Template):
        for bs in template.base_segments:
            if isinstance(bs, MessageSegment):
                self.segmented_messages[bs.message].append(bs)
            else:
                # recursively add base segments of Templates among segments in the cluster
                self._recurse_templates(bs)

    def offset_to_color_label(self, message):
        """
        style label for the inferred segment cluster as color
        """
        segs = self.segmented_messages[message] if message in self.segmented_messages else []
        offlab = list()
        for seg in segs:
            offdiff = seg.offset - len(offlab)
            if offdiff > 0:
                offlab += [None] * offdiff
            offlab += [self._segments2labels[seg]] * len(seg)
        offdiff = len(message.data) - len(offlab)
        if offdiff > 0:
            offlab += [None] * offdiff
        return offlab

    def color_hash_styles(self, selectMessages: Optional[Iterable[AbstractMessage]] = None):
        """
        Returns two lists and two dicts:
        :return: List of tikz style definitions; map of label to style name; map of color name to style name; list of color definitions
        """
        # define labels, colors, styles
        ftstyles = {lab: "fts" + lab.replace("_", "").replace(" ", "")
                          for lab in self._colorlabels(selectMessages)}  # field-type label to style name
        ftcolornames = {tag: "col" + tag[3:] for lab, tag in ftstyles.items() }  # style name to color name
        ftcolors = list()  # color definition
        for tag in ftcolornames.values():
            red, green, blue = [tint/256 for tint in ColorHash(tag[3:], lightness=(0.5, 0.6, 0.7, 0.8)).rgb]
            ftcolors.append( f"\\definecolor{{{tag}}}{{rgb}}{{{red},{green},{blue}}}" )
        styles = [f"{sty}/.style={{fill={ftcolornames[sty]}}}" for sty in ftstyles.values() ]
        return styles, ftstyles, ftcolornames, ftcolors

    def _colorlabels(self, selectMessages: Optional[Iterable[AbstractMessage]] = None):
        """
        Return a set of all possible color labels to be returned by _offset2colorlabel.
        If selectMessages is given, return only the field types present in those messages' segments;
        if selectMessages is None, return all field types across all clusters.
        """
        if selectMessages is None:
            return {ftc.fieldtype for ftc in self.ftclusters}
        return {
            self._segments2labels[seg]
            for msg in selectMessages
            for seg in self.segmented_messages.get(msg, ())
            if seg in self._segments2labels
        }



class FieldtypeComparingPrinter(ComparingPrinter):
    """
    Comprehensive class to encapsulate visualizations of segments from clusters in messages.
    """

    def __init__(self, comparator: MessageComparator, ftclusters: List[FieldTypeTemplate]):
        # We populate the inferred segments from ftclusters ourselves right afterwards by _mapMessages2Segments().
        super().__init__(comparator, ())
        self._ftHelper = FieldtypeHelper(ftclusters)
        self._segmentedMessages = self._ftHelper.segmented_messages
        self._ftclusters = ftclusters  # type: List[FieldTypeTemplate]
        # transiently used during fieldtypes()
        self._offset2color = dict()
        self._offset2text = dict()
        self.__ftstyles = dict()

    def _offset_to_color_label(self, message):
        return self._ftHelper.offset_to_color_label(message)

    def _offset_to_text_label(self, message):
        """
        true data types as labels
        """
        pm = self._comparator.parsed_messages[self._comparator.messages[message]]
        trueDatatypeMap = dict()
        offset = 0
        for name, lgt in pm.get_type_sequence():
            trueDatatypeMap[offset] = name.replace("_", "\\_")
            offset += lgt
        return trueDatatypeMap

    def _msg_offs_to_label(self, msg, po):
        # place offset labels in caches
        if msg not in self._offset2color:
            self._offset2color[msg] = self._offset_to_color_label(msg)
        if msg not in self._offset2text:
            self._offset2text[msg] = self._offset_to_text_label(msg)

        labels = list()
        # style for the color label
        labels.append(self.__ftstyles[self._offset2color[msg][po - 1]]
                      if self._offset2color[msg][po - 1] is not None else "nonelabel"),
        # text label below the offset
        if po - 1 in self._offset2text[msg]:
            labels.append(f"label={{[tfelabel]below:\\sffamily\\tiny {self._offset2text[msg][po - 1]}}}")

        return ", ".join(labels)

    def to_console(self, selectMessages: Iterable[AbstractMessage] = None,
                  mark: Union[Tuple[int, int], MessageSegment] = None,
                  messageSlice: Tuple[Union[int, None], Union[int, None]] = None):
        """
        Print the byte hex values of selected messages to the console, coloring each inferred segment by its
        field type and toggling bold text (`bc.BOLD`) on adjacent inferred segments that share the same field type.

        :param selectMessages: The messages from which to print the byte hex values. Also used to look up the
            true field boundaries, if any, to mark by spaces between in the printed byte hex values.
        :param mark: Start and end indices of a range to mark by underlining.
        :param messageSlice: Tuple used as parameters of the slice builtin to select a subset of all messages to print.
            Use None to create an open slice (up to the beginning or end of the message).
        """
        import hashlib
        import nemere.visualization.bcolors as bc

        def _color_for_type(label: Optional[str], fallback_offset: int) -> int:
            if label is None:
                return fallback_offset % 231 + 1
            digest = int.from_bytes(hashlib.md5(label.encode('utf-8')).digest()[:4], 'big')
            return digest % 231 + 1

        for msg in selectMessages if selectMessages is not None else self._segmentedMessages.keys():
            dataSnip, absSlice = SegmentPrinter._slice_message_data(msg, messageSlice)
            mark = SegmentPrinter._prepare_mark(mark, absSlice)

            tfe = self._true_field_ends(msg)
            ifs = self._inferred_field_starts(msg)
            ife = self._inferred_field_ends(msg)
            offset_labels = self._offset_to_color_label(msg)

            hexdata = list()  # type: List[str]
            lastcolor = None
            last_label = None
            last_seg_end = None
            use_bold = False

            for po, by in enumerate(dataSnip, absSlice[0]):
                # end mark
                if mark is not None and po == mark[1]:
                    hexdata.append(bc.ENDC)
                    # restart color (and bold if active) after mark end
                    if lastcolor is not None and po not in ifs and po not in ife:
                        if use_bold:
                            hexdata.append(bc.BOLD)
                        hexdata.append(bc.eight_bit_color(lastcolor))

                # have a space in place of each true field end in the hex data.
                if po in tfe:
                    hexdata.append(' ')

                # clear color at segment end
                if po in ife:
                    lastcolor = None
                    last_seg_end = po
                    hexdata.append(bc.ENDC)
                    # restart mark after color change
                    if mark is not None and mark[0] < po < mark[1]:
                        hexdata.append(bc.UNDERLINE)

                # color each inferred field by its field type, toggling BOLD on adjacent same-type segments
                if po in ifs:
                    assert lastcolor is None, "Some segment overlap prevented unambiguous coloring."
                    if po < absSlice[1]:
                        curr_label = offset_labels[po] if po < len(offset_labels) else None
                        curr_color = _color_for_type(curr_label, po)
                        if last_seg_end == po and curr_label is not None and curr_label == last_label:
                            use_bold = not use_bold
                        else:
                            use_bold = False
                        lastcolor = curr_color
                        last_label = curr_label
                        if use_bold:
                            hexdata.append(bc.BOLD)
                        hexdata.append(bc.eight_bit_color(curr_color))

                # start mark
                if mark is not None and po == mark[0]:
                    hexdata.append(bc.UNDERLINE)

                # add the actual value
                hexdata.append('{:02x}'.format(by))
            hexdata.append(bc.ENDC)

            print(''.join(hexdata).strip())

    def fieldtypes(self, selectMessages: List[AbstractMessage]):
        """
        Generate tikz source code visualizing the the byte values of selected messages overlaid with interleaved
        representation of true and inferred field types.

        requires \\usetikzlibrary{positioning, fit} in the including latex document header.

        Adapted from nemere.validation.dissectorMatcher.MessageComparator.tprintInterleaved.

        :return LaTeX/tikz code
        """
        assert all(msg in self._comparator.messages for msg in selectMessages), \
            "At least one of the selected messages is not present in the comparator."

        # define labels, colors, styles
        styles, self.__ftstyles, ftcolornames, ftcolors = self._ftHelper.color_hash_styles(selectMessages)

         # start filling the texcode variable
        texcode = "\n        ".join(ftcolors) + "\n"
        texcode += self.to_tikz(selectMessages, styles)

        # color legend
        texcode += "Field type colors:\\\\\n"
        for lab, tag in self.__ftstyles.items():
            texlab = lab.replace("_", "\\_")
            texcode += f"\\colorbox{{{ftcolornames[tag]}}}{{{texlab}}}\\\\\n"

        return texcode + "\n"

    def to_tikz(self, selectMessages: Iterable[AbstractMessage] = None, styles = None):
        selectMessages = list(selectMessages) if selectMessages is not None else None
        # define labels, colors, styles
        autostyles, self.__ftstyles, ftcolornames, ftcolors = self._ftHelper.color_hash_styles(selectMessages)
        if styles is not None:
            autostyles += styles
        return SegmentPrinter.to_tikz(self, selectMessages, autostyles)


class FieldClassesPrinter(SegmentPrinter):
    """
    Comprehensive class to encapsulate visualizations of segments from clusters in messages.
    """
    def __init__(self, ftclusters: List[FieldTypeTemplate]):
        super().__init__(())
        self._ftHelper = FieldtypeHelper(ftclusters)
        self._segmentedMessages = self._ftHelper.segmented_messages
        self._ftclusters = ftclusters  # type: List[FieldTypeTemplate]
        self._offset2color = dict()
        # set at the beginning of toTikz() and used in _msgoffs2label() during callback of super().toTikz()
        self.__ftstyles = dict()

    def _msg_offs_to_label(self, msg, po):
        # place offset labels in caches
        if msg not in self._offset2color:
            self._offset2color[msg] = self._offset_to_color_label(msg)
        # style for the color label
        return self.__ftstyles[self._offset2color[msg][po - 1]] \
            if self._offset2color[msg][po - 1] is not None else "nonelabel"

    def _offset_to_color_label(self, message):
        return self._ftHelper.offset_to_color_label(message)

    def to_tikz(self, selectMessages: Iterable[AbstractMessage] = None, styles = None):
        """
        Generate tikz source code visualizing the the byte values of selected messages and inferred field types.

        requires \\usetikzlibrary{positioning, fit} in the including latex document header.

        :return LaTeX/tikz code
        """
        selectMessagesList = list(selectMessages) if selectMessages is not None else None
        assert selectMessages is None or all(msg in self._segmentedMessages for msg in selectMessagesList), \
            "At least one of the selected messages has no representative in any of the segments in the ftclusters."

        # define labels, colors, styles
        styles, self.__ftstyles, ftcolornames, ftcolors = self._ftHelper.color_hash_styles(selectMessagesList)

         # start filling the texcode variable
        texcode = "\n        ".join(ftcolors) + "\n"
        texcode += super().to_tikz(selectMessagesList, styles)

        # color legend
        texcode += "Field type (from classification) colors:\\\\\n"
        for lab, tag in self.__ftstyles.items():
            texlab = lab.replace("_", "\\_")
            texcode += f"\\colorbox{{{ftcolornames[tag]}}}{{{texlab}}}\\\\\n"

        return texcode + "\n"
