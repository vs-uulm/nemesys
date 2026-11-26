from typing import Dict, Tuple, List, Any, Union

import numpy
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from nemere.core.message import AbstractMessage

from nemere.visualization.plotter import MessagePlotter
from nemere.inference.segments import MessageSegment, TypedSegment, MessageAnalyzer
from nemere.core.evaluationHelpers import uulmColors


class MultiMessagePlotter(MessagePlotter):
    """
    Different methods to plot data of many messages individually in one big figure.
    """
    from nemere.core.loader import SpecimenLoader

    def __init__(self, specimens: SpecimenLoader, analysisTitle: str,
                 nrows: int, ncols: int=None,
                 isInteractive: bool=False, sameYscale=True):
        """
        :param nrows: The number of rows the sheet should have. If ncols is not set, this is interpreted
            as the expected count of plots and the number of rows and cols are determined automatically.
        :param ncols: The number of columns the sheet should have, or None if nrows contains
            the expected count of plots.
        """
        super().__init__(specimens, analysisTitle, isInteractive)
        if ncols is None:
            nrows, ncols = MultiMessagePlotter._autoconf_rows_cols(nrows)
        self._fig, self._axes = plt.subplots(nrows=nrows, ncols=ncols)  # type: plt.Figure, numpy.ndarray
        if not isinstance(self._axes, numpy.ndarray):
            self._axes = numpy.array(self._axes)
        self._fig.set_size_inches(16, 9)
        self._sameYscale = sameYscale

    @property
    def axes(self) -> List[plt.Axes]:
        return self._axes.flat

    @property
    def fig(self) -> plt.Figure:
        """Convenience property for future change of the class to use something else then pyplot."""
        return self._fig

    @staticmethod
    def _autoconf_rows_cols(plotCount):
        """
        Automatically determines sensible values for rows and cols based on
        """
        from math import ceil
        ncols = 5 if plotCount > 4 else ceil(plotCount / 2)
        nrows = (plotCount // ncols)
        if not plotCount % ncols == 0:
            nrows += 1
        if nrows < 3:
            nrows = 3
        return nrows, ncols


    def set_figure_size(self, w, h):
        self._fig.set_size_inches(w, h)


    def plot_in_each_ax(self, valuesList: List[List], linestyle:Dict[str, Any]=MessagePlotter.STYLE_MAINLINE,
                     xshift: int=None):
        """
        Plot each value sequence in the list to a separate subplot.

        :param valuesList: List of value-sequences to plot.
        :param linestyle: The line style as dict of keyword values for pyplot's plot function.
        :param xshift: If set, shift the plot in horizontal direction by this value
        """
        for ax, values in zip(self._axes.flat, valuesList):
            if xshift:
                xvalues = range(xshift, xshift + len(values))
                ax.plot(xvalues, values, **linestyle)
            else:
                ax.plot(values, **linestyle)
            ax.autoscale(tight=True)


    def text_in_each_ax(self, textList: List[str]):
        for ax, text in zip(self._axes.flat, textList):
            if text is None:
                continue
            left, right = ax.get_xlim()
            marginH = (right-left) * 0.05
            top, bottom = ax.get_ylim()
            marginV = (bottom - top) * 0.05
            ax.text(left + marginH, top + marginV, text)


    def scatter_in_each_ax(self, valuesList: List[Tuple[List, List]], marker='_', color=uulmColors["uulm"]):
        """
        Scatter plot of the given values. Each value-sequence pair is plotted into a separate subplot.

        :param valuesList: List of value-sequence pairs. First sequence are x-values, second y-values.
        :param marker: The marker to use in the plot.
        :param color: color of the scatter points.
        """
        for ax, values in zip(self._axes.flat, valuesList):
            ax.scatter(values[0], values[1], marker=marker, s=5, c=color)


    def fieldmarkers_in_each_ax(self, fieldEnds: List[List[int]]):
        """
        Plot vertical lines into each subplot at the given x-value.

        :param fieldEnds: Values to mark in each subplot.
        """
        for ax, fends in zip(self._axes.flat, fieldEnds):  # type: plt.Axes, List[int]
            for fe in fends:
                ax.axvline(x=fe, **MessagePlotter.STYLE_FIELDENDLINE)
            ax.set_xticks(sorted(fends))
            ax.tick_params(axis='x', labelrotation=90)


    def name_each_ax(self, labels: List[str]):
        """
        Title for each subplot.

        :param labels: List of strings to place beside each subplot.
        """
        for ax, title in zip(self._axes.flat, labels):
            ax.set_title(title, fontdict={'fontsize': 'x-small'})


    def plot_segments_in_each_ax(self, messagesInSegments: List[List[MessageSegment]]):
        """
        Plot each message to a separate subplot, while adding their constituting segments.

        :param messagesInSegments: Lists of segments for messages to plot in a subplot for each message.
        """
        linestyle = { 'linewidth': .2, 'alpha': .4 }
        for ax, segmentList in zip(self._axes.flat, messagesInSegments):
            analysisValues = segmentList[0].analyzer.values
            ax.plot(analysisValues, **MessagePlotter.STYLE_COMPARELINE)
            ax.set_xticks([segment.offset for segment in segmentList])
            for segment in segmentList:
                xshift = segment.offset
                try:
                    vallen = len(segment.values)
                    values = segment.values if segment.length == vallen \
                        else segment.values + [numpy.nan] * (segment.length - vallen)
                except TypeError:
                    lenextend = segment.length + 1 if xshift+segment.length < len(analysisValues) else segment.length
                    values = [segment.values] * lenextend
                    vallen = lenextend
                xvalues = range(xshift, xshift + vallen)
                ax.fill_between(xvalues, analysisValues[xshift : xshift+vallen],
                                values, alpha=.3)
                ax.plot(xvalues, values, **linestyle)
            ax.autoscale(tight=True)


    def plot_subfigs(self, analysisResults: List[List[float]], subfigName: List[str]=None,
                    compareValue: List[List[float]]=None, fieldEnds: List[List[int]]=None,
                    markextrema: bool=False,
                    resultsLabel: str=None, compareLabel: str=None, fieldEndMarks: bool=True):
        """
        Plot different aspects about analysis results.

        :param analysisResults: The results of a message analyzer for each message.
        :param subfigName: Titles for each subplot.
        :param compareValue: Values to plot for comparison for each message.
        :param fieldEnds: True field ends to plot for reference to each message.
        :param markextrema: If set, plot the local extrema of the analysis results.
        :param resultsLabel: Label for the results.
        :param compareLabel: Label for the compare values.
        :param fieldEndMarks: Mark the field ends with dots on the graph
        """

        # xshift=1  # shift to the right by one, since we want to see the value for x at position x+1
        self.plot_in_each_ax(analysisResults,
                          linestyle=MessagePlotter.STYLE_ALTMAINLINE \
                              if not resultsLabel else dict(MessagePlotter.STYLE_ALTMAINLINE,
                                                            label=resultsLabel)
                          )
        if markextrema:
            self.scatter_in_each_ax([MessageAnalyzer.local_minima(values) for values in analysisResults])
            self.scatter_in_each_ax([MessageAnalyzer.local_maxima(values) for values in analysisResults])

        if compareValue:
            self.plot_in_each_ax(compareValue,
                              linestyle=MessagePlotter.STYLE_COMPARELINE \
                                  if not compareLabel else dict(MessagePlotter.STYLE_COMPARELINE,
                                                                label=compareLabel)
                              )

        if fieldEnds:
            self.fieldmarkers_in_each_ax(fieldEnds)
            if fieldEndMarks:
                try:
                    self.scatter_in_each_ax(
                        [ (fe[:-1], [ar[endbyte] for endbyte in fe[:-1] ])
                          for fe, ar in zip(fieldEnds, analysisResults) ],
                        marker='.'
                    )
                except IndexError:
                    print('Error: Dissector field index and message are contradicting. Field ends could not be marked.\n'
                          'Check dissector and message.')

        if subfigName:
            self.name_each_ax(subfigName)

        if resultsLabel or compareLabel:
            self._fig.legend()

    # noinspection PyDefaultArgument
    def print_message_bytes(self, messages: List[AbstractMessage], fontdict={'size': 2, 'family': 'monospace'}):
        minY, maxY = None, None
        if self._sameYscale:
            minY, maxY = self._common_y
        for ax, message in zip(self._axes.flat, messages):  # type: plt.Axes, AbstractMessage
            if self._sameYscale:
                ymin, ymax = minY, maxY
            else:
                ymin, ymax = ax.get_ylim()
            ypos = ymin + (ymax-ymin) * .05
            for idx, byt in enumerate(message.data):  # type: bytes
                ax.text(float(idx)+.2, ypos, "{:02x}".format(byt), fontdict=fontdict)

            xmin, xmax = ax.get_xlim()
            yposAbove = ymin + (ymax - ymin) * .1
            ax.text(xmin + .2, yposAbove, "Message:", fontdict=fontdict)


    def print_values(self, analysisResults: List[Tuple[List[float], List[float]]]):
        for ax, coord in zip(self._axes.flat, analysisResults):
            for x, y in zip(coord[0], coord[1]):
                ax.text(x, y, "{:0.3f}".format(y), fontdict={'size': 2})


    def plot_compare_fill(self, analysisResults: List[List[float]], compareValues: List[List[float]]):
        """
        Fill the difference between analysisResults and compareValue in each plot.

        Call only after first plot into the figure has been done.

        :param analysisResults: The first list of analysis results
        :param compareValues: The second list of another analysis result
        """
        for ax, analysisResult, compareValue in zip(self._axes.flat, analysisResults, compareValues):
            if analysisResult is not None and compareValue is not None:
                MessagePlotter.fill_diff_to_compare(ax, analysisResult, compareValue)


    from nemere.inference.segments import CorrelatedSegment

    def plot_correlations(self,
            correlations: List[CorrelatedSegment]):
        """
        Plot the given correlations and their messages.

        :param correlations: List of segment correlations.
        """
        def _humanize_id(sid: str) -> str:
            try:
                import humanhash
                return humanhash.humanize(sid)
            except (ImportError, TypeError, ValueError):
                return str(sid)

        self.plot_in_each_ax([series.values for series in correlations],
                          {**MessagePlotter.STYLE_CORRELATION, 'label': 'Correlation'})

        # (segment, haystraw), conv = next(iter(convolutions.items()))
        #   type: Tuple[MessageSegment, Union[MessageSegment, AbstractMessage]]
        # plt.gca().twinx()
        for ax, series in zip(self._axes.flat, correlations):  # type: plt.Axes, CorrelatedSegment
            humanid = _humanize_id(series.id)
            shifts = series.best_matches() if hasattr(series, 'best_matches') else [series.best_match()]

            MessagePlotter.color_y_axis(ax, 'green')
            ax.set_title("{} {:.3E}".format(humanid, series.values[shifts[0]]), fontdict={'fontsize': 'x-small'})

            bvax = ax.twinx()
            for idx, shift in enumerate(shifts):
                # original position: range(segment.offset, segment.offset + len(segment.values))
                segX = range(shift, shift + len(series.feature.values))
                bvax.fill_between(segX, series.haystack.values[shift : shift + len(series.feature.values)],
                                  series.feature.values, facecolor='red', alpha=.3)
                bvax.plot(segX, series.feature.values,
                          linewidth=.6, alpha=1, c='red',
                          label='Segment' if idx == 0 else '_nolegend_')

            MessagePlotter.color_y_axis(bvax, 'blue')
            if isinstance(series.haystack, MessageSegment):
                bvax.plot(series.haystack.values, linewidth=.6, alpha=.6, c='blue', label='Bitvariances')
            else:
                raise NotImplementedError('Should not be necessary.')
            #     analyzer = MessageAnalyzer.findExistingAnalysis(type(series.haystack.analyzer), MessageAnalyzer.U_BYTE,
            #                                                     series.haystack, series.haystack.analyzer.analysisParams)
            #     bvax.plot(analyzer.values,
            #               linewidth=.6, alpha=.6, c='blue', label='Bitvariances')

        self._fig.legend()


    def plot_multi_segment_lines(self, segmentGroups: List[Tuple[str, List[Tuple[str, TypedSegment]]]],
                              colorPerLabel=False):
        """

        :param segmentGroups: Groups of clusters of segments that should be plotted.
        :param colorPerLabel: Flag to select whether segments should be colored accorrding to their label.
        """
        import matplotlib.cm

        # make the leftover axes invisible
        for ax in self._axes.flat:  # type: plt.Axes
            ax.axis('off')

        # SEgment GRoup for PLot
        for conlor, (ax, (title, segrpl)) in \
                enumerate(zip(self._axes.flat, segmentGroups)):  # type: (plt.Axes, List[Tuple[str, TypedSegment]])
            ax.set_title(title, fontdict={'fontsize': 'x-small'})
            ax.axis('on')
            vdomain = segmentGroups[0][1][0][1].analyzer.domain
            ax.set_ylim(*vdomain)
            locator = ticker.MultipleLocator(1)
            locator.MAXTICKS = 10000
            ax.xaxis.set_major_locator(locator)

            if numpy.all([numpy.all(numpy.isnan(cseg.values)) for label, cseg in segrpl]):
                ax.text(0.5, 0.5, 'nan', fontdict={'size': 'xx-large'})
            else:
                unilabels = list({label for label, segment in segrpl})
                for label, segment in segrpl:
                    # noinspection PyUnresolvedReferences
                    ax.plot(segment.values, '.-', c=matplotlib.cm.tab20(
                            conlor if not colorPerLabel else unilabels.index(label)),
                        alpha=0.4, label=label)


    def plot_to_subfig(self, subfigid: Union[int, plt.Axes], values: Union[List, numpy.ndarray], **plotkwArgs):
        """
        Plot values to selected subfigure.

        >>> import nemere.visualization.multiPlotter
        >>> import nemere.core.loader
        >>> import numpy
        >>> loader = nemere.core.loader.SpecimenLoader("data/maxdiff-fromOrig/dns_ictf2010-new_maxdiff-100.pcap")  # doctest: +SKIP
        >>> mmp = nemere.visualization.multiPlotter.MultiMessagePlotter(loader, "test", 4)  # doctest: +SKIP
        >>> mmp.plot_to_subfig(2, numpy.random.poisson(5,100))  # doctest: +SKIP

        :param subfigid: Subfigure id to plot to.
        :param values: Values to plot.
        :param plotkwArgs: kwargs directly passed through to the pyplot plot function.
        """
        ax2plot2 = subfigid if isinstance(subfigid, plt.Axes) else self._axes.flat[subfigid]
        ax2plot2.plot(values, **plotkwArgs)


    def histo_to_subfig(self, subfigid: int, data, **kwargs):
        ret = self._axes.flat[subfigid].hist(data, **kwargs)
        self._axes.flat[subfigid].legend()
        return ret


    @property
    def _common_y(self):
        ylims = [sf.get_ylim() for sf in self.axes]
        minY, maxY = zip(*ylims)
        return min(minY), max(maxY)


    def write_or_show_figure(self, plotfolder: str = None):
        for sf in self.axes:
            # deduplicate labels
            handles, labels = sf.get_legend_handles_labels()
            newLabels, newHandles = [], []
            for handle, label in zip(handles, labels):
                if label not in newLabels:
                    newLabels.append(label)
                    newHandles.append(handle)
            sf.legend(newHandles, newLabels)
        if self._sameYscale:
            minY, maxY = self._common_y
            for sf in self.axes:
                sf.set_ylim(minY, maxY)
        super().write_or_show_figure(plotfolder)



class PlotGroups:
    """
    Helper object to generate input for visualization.multiPlotter.MultiMessagePlotter#plotMultiSegmentLines

    Use PlotGroups#plotsList output for MultiMessagePlotter#plotMultiSegmentLines
        or iterate PlotGroups#canvasList to print multiple pages.
    """

    def __init__(self, canvasTitle=None):
        """

        :param canvasTitle: create a first canvas.
        """
        self.plot_groups = list()  # type: List[Tuple[str, List[Tuple[str, List[Tuple[str, TypedSegment]]]]]]
        """:var             
        List [ of
            Tuples (
                 "canvas label",
                 List [ of cluster
                    Tuples (
                        "plot label",
                        List [ of segment
                            Tuples (
                                "colored label (e. g. field type)",
                                MessageSegment object
                            )
                        ]
                    )
                ]
            )
        ]"""
        if canvasTitle is not None:
            self.plot_groups.append((canvasTitle, list()))

    @property
    def canvas_list(self) -> List[Tuple[str, List[Tuple[str, List[Tuple[str, TypedSegment]]]]]]:
        return self.plot_groups

    def plots_list(self, cid = 0) -> List[Tuple[str, List[Tuple[str, TypedSegment]]]]:
        """
        for one page only

        :param cid: Canvas ID
        :return:
        """
        return self.plot_groups[cid][1]

    def segment_list(self, cid, pid) -> List[Tuple[str, TypedSegment]]:
        """
        :param cid: Canvas ID
        :param pid: Plot ID
        :return:
        """
        # noinspection PyTypeChecker
        return self.plot_groups[cid][1][pid][1]

    def append_canvas(self, title: str,
                     plots: List[Tuple[str, List[Tuple[str, TypedSegment]]]] = None):
        aPlots = plots if plots is not None else list()
        self.plot_groups.append((title, aPlots))
        return len(self.plot_groups) - 1

    def append_plot(self, cid: int, title: str,
                   segments: List[Tuple[str, TypedSegment]] = None):
        aSegments = segments if segments is not None else list()
        self.plot_groups[cid][1].append((title, aSegments))
        return len(self.plot_groups[cid][1]) - 1

    def append_segment(self, cid: int, pid: int, title: str, segment: TypedSegment):
        self.plot_groups[cid][1][pid][1].append((title, segment))
        return len(self.plot_groups[cid][1][pid][1]) - 1
