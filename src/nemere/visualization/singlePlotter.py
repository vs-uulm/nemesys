from collections import Counter, OrderedDict
from typing import Dict, List, Sequence, Tuple, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy

from nemere.core.evaluationHelpers import uulmColors
from nemere.core.loader import BaseLoader
from nemere.core.message import AbstractMessage
from nemere.core.symbol import Symbol
from nemere.validation.dissectorMatcher import DissectorMatcher, MessageComparator
from nemere.visualization.plotter import MessagePlotter


# noinspection PyMethodMayBeStatic
class SingleMessagePlotter(MessagePlotter):
    """
    Different methods to plot data of one or more messages in one figure.

    For using subplots for individual messages see MultiMessagePlotter.
    """

    def __init__(self, specimens: BaseLoader, analysisTitle: str, isInteractive: bool = False):
        super().__init__(specimens, analysisTitle, isInteractive)
        plt.rc('xtick', labelsize=8)  # fontsize of the tick labels
        plt.rc('ytick', labelsize=8)  # fontsize of the tick labels
        self._ax = plt.gca()
        self._fig = plt.gcf()

    def plot_analysis(self, analysisResults, compareValue=None, fieldEnds=None, labels=None):
        """
        Plot analysis results (single sequence or list of sequences) into the figure.

        :param analysisResults: the main analysis results to be plotted.
        :param compareValue: another sequence of values to be plotted in comparison of the analysis.
        :param fieldEnds: real field ends of the message to be marked in the plot.
        :param labels: labels per subplot.
        """
        if isinstance(analysisResults[0], Sequence):
            for singleanalysis in analysisResults:
                plt.plot(singleanalysis)
        else:
            plt.plot(analysisResults)

        if compareValue is not None:
            plt.plot(compareValue, **MessagePlotter.STYLE_COMPARELINE)

        if fieldEnds or labels:
            raise NotImplementedError("Plotting fieldEnds and labels is not implemented.")

    def plot_colormesh(
        self,
        analysisResults: Union[List[List[float]], numpy.ndarray],
        fieldEnds: List[List[int]] = None,
        valueDomain=(0, 255),
        ylabel="byte value",
    ):
        """
        Plot a 2D colormesh/raster of message byte or feature values, optionally marking field ends.

        :param analysisResults: 2D array or list of message value lists.
        :param fieldEnds: Optional list of true field ends per message.
        :param valueDomain: Use a tuple of two float values to change the normed color scale
            to be continuous instead of discrete classes.
        :param ylabel: Label for the colorbar legend.
        """
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        self._autoLegend = False
        if isinstance(analysisResults, numpy.ndarray):
            paddedar = analysisResults
        else:
            # fill up all messages to a common length
            mslen = max(len(line) for line in analysisResults)  # get maximum message length
            paddedar = numpy.array(
                [list(line) + [numpy.nan] * (mslen - len(line)) for line in analysisResults]
            )
        paperheight = 8
        paperwidth = max(16, paddedar.shape[1] * (paperheight * 0.90 / paddedar.shape[0]))
        self.fig.set_size_inches(paperwidth, paperheight)

        # optimize boundaries, colors and ticks for byte value range
        cmap = plt.get_cmap("plasma")  # cubehelix, jet
        if isinstance(valueDomain[0], float) or isinstance(valueDomain[1], float):
            intervalNum = cmap.N
        else:
            intervalNum = int(valueDomain[1] - valueDomain[0] + 1)
        boundaries = numpy.linspace(*valueDomain, intervalNum)
        if intervalNum <= cmap.N:
            norm = mpl.colors.BoundaryNorm(boundaries, cmap.N)
        else:
            norm = mpl.colors.Normalize(*valueDomain)
        # ensure square mesh elements/2D regular raster by using imshow
        pcm = plt.imshow(paddedar, norm=norm, cmap=cmap)

        if fieldEnds:
            for msgnr, fe in enumerate(fieldEnds):
                # for pcolormesh, the coordinate needs to be (fe, [msgnr + 0.5])
                plt.scatter(numpy.array(fe) - 0.5, [msgnr] * len(fe), color='white', marker='.', s=10)

        tickSep = max(1, intervalNum // 8)
        ticks = numpy.append(boundaries[::tickSep], boundaries[-1])
        divider = make_axes_locatable(self.ax)
        cax1 = divider.append_axes("right", size=0.15, pad=0.05)
        self.fig.colorbar(pcm, ticks=ticks, boundaries=boundaries, cax=cax1)
        cax1.set_ylabel(ylabel)

        self.ax.tick_params(axis='both', which='major', labelsize=8)
        plt.autoscale(tight=True)

    def plot_with_ax_overlays(self, ax, mainData, labels=None, *overlayData):
        pass

    def cumulated_field_ends(self, fieldEnds: List[List[int]]):
        """
        Plot all distinct field ends of all messages combined to the figure.

        :param fieldEnds: True field ends to plot for reference to each message.
        :return: deduplicated set of field ends.
        """
        dedupFends = set()
        # remove duplicates
        for fe in fieldEnds:
            dedupFends.update(fe)
        for fe in dedupFends:
            plt.axvline(x=fe, linewidth=.5, linestyle='--', alpha=.4)
        plt.xticks(sorted(dedupFends))
        return dedupFends

    def heat_map_field_comparison(self, comparator: MessageComparator, symbols: List[Symbol]):
        """
        Plot a histogram of signed inferred boundary deviations aligned to abstracted
        sequential true field ends across all messages.

        :param comparator: MessageComparator providing ground-truth dissections.
        :param symbols: List of inferred symbols to compare against ground truth.
        """
        self._autoLegend = False
        matchers: OrderedDict[Tuple[Symbol, AbstractMessage], Tuple[List[int], List[int], DissectorMatcher]] = OrderedDict()
        ctr = 0
        for symbol in symbols:
            for msg in symbol.messages:
                if ctr % 100 == 0:
                    print(". ", end="", flush=True)
                ctr += 1
                dm = DissectorMatcher(comparator, symbol, msg)
                matchers[(symbol, msg)] = (
                    dm.inferred_fields,
                    dm.dissection_fields,
                    dm,
                )

        #########################################

        # a list of lists of distances of true to inferred FEs, one per abstracted (true) field end of all messages.
        # an abstracted field end is one that is at the same sequential position of all messages regardless of the
        # particular byte position.
        distancesPerGeneralTrueFE: List[List[Union[int, float]]] = list()
        for (_symbol, _msg), (_inferredFEs, trueFEs, dm) in matchers.items():
            # dict(true field ends: List[signed inferred distances])
            distancesToTrueFEs: Dict[int, List[int]] = dm.distances_from_dissector_field_ends()

            # iterate trueFEs, which are sorted
            for idx, tfe in enumerate(trueFEs[:-1]):  # without final message byte
                if idx >= len(distancesPerGeneralTrueFE):
                    # we enumerate indices, so a missing index is always solved by adding one item
                    distancesPerGeneralTrueFE.append(list())
                if tfe not in distancesToTrueFEs:  # there is no inferred field for this true field
                    distancesPerGeneralTrueFE[idx].append(numpy.nan)
                else:
                    # get distances for all inferred fields
                    distancesPerGeneralTrueFE[idx].extend(distancesToTrueFEs[tfe])

        #########################################

        # basis for the histogram is list of arrays:
        # each entry is per abstracted true field end,
        # each item in them is a distance from the minimum to the maximum for this field end for all messages.
        # the value of the item is the count of inferred field ends having this distance to its true field end.
        distanceArrays: List[numpy.ndarray] = [numpy.zeros((2, 1), int)] * len(distancesPerGeneralTrueFE)
        for idx, distancesToFE in enumerate(distancesPerGeneralTrueFE):
            dCounter = Counter(distancesToFE)
            if numpy.isnan(list(dCounter.keys())).all():
                distanceArrays[idx] = numpy.zeros((2, 1), int)
            else:
                dstmin = numpy.nanmin(list(dCounter.keys()))
                dstmax = numpy.nanmax(list(dCounter.keys()))
                dx = list(range(int(dstmin), int(dstmax) + 1))
                dc = [dCounter[distance] if distance in dCounter else 0 for distance in dx]
                distanceArrays[idx] = numpy.array([dx, dc])

        #########################################

        # add intermediate "empty" bytes (to set the results into the right context)
        # get the maximum distance per true field of all messages
        trueFEs = [tfes for _ifes, tfes, _mch in matchers.values()]
        trueLengths = [[tfer - tfel for tfel, tfer in zip([0] + tfes[:-1], tfes)] for tfes in trueFEs]
        maxTrueLens: List[int] = list()
        for tfls in trueLengths:
            for feidx, tfl in enumerate(tfls):
                if len(maxTrueLens) <= feidx:
                    maxTrueLens.append(0)
                maxTrueLens[feidx] = max(tfl, maxTrueLens[feidx])

        # align inferred distances on field ends in one array
        assert len(maxTrueLens) - 1 == len(distanceArrays)
        combinedDistances = numpy.ndarray((2, 0), int)
        if not maxTrueLens:
            return
        offset = maxTrueLens[0]
        for distances, skip in zip(distanceArrays, maxTrueLens[1:]):
            offset += skip
            combinedDistances = numpy.append(
                combinedDistances,
                numpy.array([distances[0] + offset, distances[1]]),
                axis=1,
            )

        #########################################

        if combinedDistances.shape[1] == 0:
            return

        plt.bar(combinedDistances[0], combinedDistances[1], width=1.0, color=uulmColors['uulm-mawi'])
        maxtrueticks: List[int] = list()
        mintickdist = combinedDistances[0, -1] * 0.04  # the x coordinate of the last of the plot columns
        offset = maxTrueLens[0]
        for skip in maxTrueLens[1:]:
            offset += skip
            if not maxtrueticks or maxtrueticks[-1] + mintickdist < offset:
                maxtrueticks.append(offset)
            plt.axvline(x=offset, **MessagePlotter.STYLE_FIELDENDLINE)
        plt.xticks(sorted(maxtrueticks))
        plt.autoscale(tight=True)

    def histogram_field_ends(self, symbols: List[Symbol]):
        """
        Histogram of the absolute byte positions in all messages of all input symbols.

        :param symbols: List of inferred symbols.
        """
        self._autoLegend = False
        maxLen = 0
        cumulatedFieldEnds: Counter[int] = Counter()
        for symbol in symbols:
            for message in symbol.messages:  # type: AbstractMessage
                maxLen = max(maxLen, len(message.data))
                cumulatedFieldEnds.update(
                    MessageComparator.field_ends_per_symbol(symbol, message)[:-1]  # omit message end
                )

        countAt = [cumulatedFieldEnds.get(bytepos, 0) for bytepos in range(maxLen)]

        plt.bar(list(range(maxLen)), countAt, width=1.0, color="green")
        plt.autoscale(tight=True)

    def histogram(self, x, **kwargs):
        self._autoLegend = False
        plt.hist(x, **kwargs)
        plt.autoscale(tight=True)

    def text(self, text: str):
        left, right = plt.xlim()
        marginH = (right - left) * 0.05
        top, bottom = plt.ylim()
        marginV = (bottom - top) * 0.05
        plt.text(left + marginH, top + marginV, text)

    @property
    def ax(self) -> plt.Axes:
        """Convenience property for future change of the class to use something else then pyplot."""
        return self._ax

    @property
    def fig(self) -> plt.Figure:
        """Convenience property for future change of the class to use something else then pyplot."""
        return self._fig
