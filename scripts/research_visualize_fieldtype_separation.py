"""
Write a topology plot to visualize where centers of true field types are and a type-separation histogram per true field type.
Helps in determining which field types may be distinct enough to be later recognized from a template generated from this ground truth.
Use groundtruth about field segmentation by dissectors and determine the medoid of all segments of one data type.

Takes a PCAP trace of a known protocol, dissects each message into their fields, and yields segments from each of them.
These segments get analyzed by the "value" analysis method, which is used as a feature to determine their similarity.
Real field types are separated using ground truth, and the quality of this separation is visualized.
"""

from itertools import chain
import numpy
import IPython

from nemere.core.cli import build_argument_parser, bootstrap_runner
from nemere.inference.analyzers import Value
from nemere.inference.segmentHandler import segments2types
from nemere.inference.templates import Template, TemplateGenerator, MemmapDC
from nemere.core.evaluationHelpers import annotateFieldTypes, StartupFilecheck
from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import TOP_LAYER
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.visualization.distancesPlotter import DistancesPlotter
from nemere.visualization.multiPlotter import MultiMessagePlotter

debug = False

# fix the analysis method to VALUE
analysisTitle = 'value'
analyzerType = Value
analysisArgs = None
# fix the distance method to canberra
distance_method = 'canberra'


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Analyze fields as segments of messages and plot field type identification quality.',
        pcap=True,
        interactive=True,
        layer=True,
    )
    args = parser.parse_args()

    ctx = bootstrap_runner(args, load_specimens=True)
    filechecker = ctx.filechecker
    specimens = ctx.specimens

    # dissect and label messages
    print("Load messages...")
    comparator = MessageComparator(specimens, layer=args.layer, debug=debug)

    # segment messages according to true fields from the labels
    print("Segmenting messages...")
    segmentedMessages = annotateFieldTypes(analyzerType, analysisArgs, comparator)
    # all segments
    filteredSegments = list(chain.from_iterable(segmentedMessages))

    print("Calculating dissimilarities...")
    dc = MemmapDC(filteredSegments)

    print("Generate type groups and templates...")
    typegroups = segments2types(filteredSegments)
    typelabels = list(typegroups.keys())
    templates = TemplateGenerator.generateTemplatesForClusters(dc, [typegroups[ft] for ft in typelabels])

    # labels of templates
    labels = ['Noise'] * len(dc.segments)
    for l, t in zip(typelabels, templates):
        labels[dc.segments2index([t.medoid])[0]] = l

    print("Plot dissimilarities...")
    sdp = DistancesPlotter(specimens, 'distances-templatecenters', args.interactive)
    sdp.plotSegmentDistances(dc, numpy.array(labels))
    sdp.writeOrShowFigure(filechecker.reportFullPath)

    print("Plot histograms...")
    mmp = MultiMessagePlotter(specimens, 'histo-templatecenters', len(templates))
    for figIdx, (typlabl, typlate) in enumerate(zip(typelabels, templates)):
        match = [di for di, of in typlate.distancesToMixedLength(dc)]
        filtermismatch = [typegroups[tl] for tl in typelabels if tl != typlabl]
        mismatchtemplate = Template(typlate.medoid, list(chain.from_iterable(filtermismatch)))
        mismatch = [di for di, of in mismatchtemplate.distancesToMixedLength(dc)]
        mmp.histoToSubfig(figIdx, [match, mismatch], bins=numpy.linspace(0, 1, 20), label=[typlabl, 'not ' + typlabl])
    mmp.writeOrShowFigure(filechecker.reportFullPath)

    filechecker.writeReportMetadata()

    if args.interactive:
        IPython.embed()
