"""
Shared evaluation and paper-figure plotting routines extracted from the legacy
NEMESYS / NEMEPCA evaluation scripts.
"""
from __future__ import annotations

from collections import Counter
from os.path import join
from typing import List, Optional, Sequence, Tuple

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy

from nemere.core.loader import BaseLoader
from nemere.inference.analyzers import BitCongruenceDeltaGauss, MessageAnalyzer
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.segments import MessageSegment
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.visualization.multiPlotter import MultiMessagePlotter
from nemere.visualization.singlePlotter import SingleMessagePlotter


def plot_component_analysis(
    pca_relocator: RelocatePCA,
    eig_val_n_vec: Tuple[numpy.ndarray, numpy.ndarray],
    relocate_from_end: Sequence[int],
    comparator: MessageComparator,
    report_folder: str,
) -> Tuple[str, str]:
    """
    Plot PCA principal eigenvectors and covariance matrix heatmap for a single
    ``RelocatePCA`` subcluster, overlaying true dissector field boundaries.

    :param pca_relocator: RelocatePCA instance for the subcluster.
    :param eig_val_n_vec: Tuple ``(eigenvalues, eigenvectors)`` from ``numpy.linalg.eigh``.
    :param relocate_from_end: Relative offsets where PCA proposes boundary relocations.
    :param comparator: MessageComparator providing ground-truth field ends.
    :param report_folder: Output directory for the generated PDF figures.
    :return: Tuple ``(component_pdf_path, heatmap_pdf_path)``.
    """
    true_offsets: List[int] = []
    for bs in pca_relocator.similar_segments.base_segments:
        fe = comparator.field_ends_per_message(bs.analyzer.message)
        offs, nxt_offs = pca_relocator.similar_segments.padded_position(bs)
        true_offsets.extend(o - offs for o in fe if offs <= o <= nxt_offs)
    tru_off_cnt = Counter(true_offsets)

    fieldtype = pca_relocator.similar_segments.fieldtype

    # 1. Principal eigenvectors plot
    comp_fig = plt.figure()
    comp_ax = comp_fig.add_subplot(1, 1, 1)
    comp_path = join(report_folder, f"component-analysis_{fieldtype}.pdf")
    try:
        comp_ax.axhline(0, color="black", linewidth=1, alpha=0.4)
        if not any(pca_relocator.principal_components):
            eig_v_sorted = sorted(
                zip(eig_val_n_vec[0], eig_val_n_vec[1].T),
                key=lambda x: x[0],
                reverse=True,
            )
            no_prin_comps = True
        else:
            eig_v_sorted = sorted(
                zip(
                    eig_val_n_vec[0][pca_relocator.principal_components],
                    pca_relocator.contribution.T,
                ),
                key=lambda x: x[0],
                reverse=True,
            )
            no_prin_comps = False

        eig_vec_s = numpy.array([col_vec[1] for col_vec in eig_v_sorted]).T
        lines = comp_ax.plot(eig_vec_s)
        for i, (line, ev) in enumerate(zip(lines, [ev_pair[0] for ev_pair in eig_v_sorted])):
            line.set_label(f"{i + 1}, $\\lambda=${ev:.1f}")

        if tru_off_cnt:
            max_cnt = max(tru_off_cnt.values())
            for offs, cnt in tru_off_cnt.most_common():
                comp_ax.axvline(offs - 0.5, color="black", linewidth=0.5, alpha=cnt / max_cnt)
        for rfe in relocate_from_end:
            comp_ax.scatter(rfe - 0.5, 0, c="red")

        comp_ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        comp_ax.legend()
        if no_prin_comps:
            comp_fig.suptitle(
                f"All Eigenvectors (NO Eigenvalue is > {pca_relocator.scree_thresh:.0f}) - Cluster {fieldtype}"
            )
        else:
            comp_fig.suptitle(
                f"Principal Eigenvectors (with Eigenvalue > {pca_relocator.scree_thresh:.0f}) - Cluster {fieldtype}"
            )
        comp_fig.savefig(comp_path)
    finally:
        plt.close(comp_fig)

    # 2. Covariance matrix heatmap
    heat_fig = plt.figure()
    heat_ax = heat_fig.add_subplot(1, 1, 1)
    heat_path = join(report_folder, f"cov-test-heatmap_cluster{fieldtype}.pdf")
    try:
        cov = pca_relocator.similar_segments.cov
        vmax = max(abs(cov.min()), abs(cov.max()))
        norm = colors.Normalize(-vmax, vmax) if vmax > 0 else colors.Normalize(-1, 1)
        heat_map = heat_ax.imshow(cov, cmap="PuOr", norm=norm)

        if tru_off_cnt:
            max_cnt = max(tru_off_cnt.values())
            for offs, cnt in tru_off_cnt.most_common():
                heat_ax.axvline(offs - 0.5, color="white", linewidth=1.5, alpha=cnt / max_cnt)
                heat_ax.axhline(offs - 0.5, color="white", linewidth=1.5, alpha=cnt / max_cnt)

        heat_ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        heat_ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
        heat_fig.colorbar(heat_map)
        heat_fig.savefig(heat_path)
    finally:
        plt.close(heat_fig)

    return comp_path, heat_path


def plot_min_mean_max_signals(
    specimens: BaseLoader,
    comparator: MessageComparator,
    analyzers_mmm: Sequence[MessageAnalyzer],
    title: str,
    *,
    interactive: bool = False,
    mark_inflections: bool = False,
    plot_folder: Optional[str] = None,
    byte_font_size: float = 4.0,
) -> None:
    """
    Plot analyzer signals for the messages with worst (min), mean, and best (max) FMS
    in a 3x1 USENIX single-column layout.

    When ``mark_inflections=True`` and analyzers are ``BitCongruenceDeltaGauss`` instances,
    also plots raw bit-congruence deltas and inflection markers.
    """
    field_ends = [comparator.field_ends_per_message(ana.message) for ana in analyzers_mmm]

    mmp = MultiMessagePlotter(specimens, title, len(analyzers_mmm), 1, interactive)
    mmp._autoLegend = False
    for ax in mmp.axes:
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Byte Position", fontdict={"fontsize": 7})

    # Aspect ratio 2:3 per subplot (USENIX single column: 3.136 in wide, 10 pt = 0.139 in)
    mmp.set_figure_size(3.136, len(analyzers_mmm) * (0.667 * 3.136 + 0.14))

    is_bcdg = mark_inflections and all(
        isinstance(a, BitCongruenceDeltaGauss) for a in analyzers_mmm
    )
    compare_values = [a.bcdeltas for a in analyzers_mmm] if is_bcdg else None

    mmp.plot_subfigs(
        [a.values for a in analyzers_mmm],
        compareValue=compare_values,
        fieldEnds=field_ends,
        fieldEndMarks=False,
    )

    if is_bcdg:
        inflection_xs = [
            [offset + int(numpy.nanargmax(wd)) - 1 for offset, wd in a.rising_deltas()]
            for a in analyzers_mmm
        ]
        inflections = [
            (pwp, [bcdg.values[p] for p in pwp])
            for pwp, bcdg in zip(inflection_xs, analyzers_mmm)
        ]
        pinpointed = [a.inflection_points() for a in analyzers_mmm]
        pre_inflection_xs = [[i - 1 for i in xs] for xs, _ys in pinpointed]
        pre_inflection_points = [
            (pwp, [bcdg.bcdeltas[p] for p in pwp])
            for pwp, bcdg in zip(pre_inflection_xs, analyzers_mmm)
        ]
        mmp.scatter_in_each_ax(pre_inflection_points, "v")
        mmp.scatter_in_each_ax(inflections, "o")

    mmp.print_message_bytes([a.message for a in analyzers_mmm], {"size": byte_font_size})
    mmp.write_or_show_figure(plotfolder=plot_folder)


def plot_field_deviation_heatmap(
    specimens: BaseLoader,
    comparator: MessageComparator,
    segmented_messages: Sequence[Sequence[MessageSegment]],
    inference_title: str,
    *,
    columns: int = 2,
    interactive: bool = False,
    plot_folder: Optional[str] = None,
) -> None:
    """
    Plot the WOOT 2018 field-boundary deviation histogram (aligned to abstracted true
    field ends via ``SingleMessagePlotter.heat_map_field_comparison``) formatted for either
    a 1-column USENIX figure (``columns=1``) or a sideways 2-column figure (``columns=2``).
    """
    if columns == 1:
        plt.figure(figsize=(3.136, 3.136 * 0.667 + 0.14))
    else:
        plt.figure(figsize=(7, 3.136 + 0.29))

    smp = SingleMessagePlotter(specimens, "distances-distribution_" + inference_title, interactive)
    plt.tick_params(labelsize=7)
    plt.xlabel("Aligned Byte Position", fontdict={"fontsize": 7})
    smp.heat_map_field_comparison(comparator, segmented_messages)
    smp.write_or_show_figure(plotfolder=plot_folder)
