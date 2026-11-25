---
apply: always
---

# Architecture & Pipeline Invariants

Respect package layering, CLI boundaries, and pipeline contracts when adding or modifying code:

## 1. Package Boundaries (`src/nemere/`)

* **`nemere.core`**: Trace I/O (`SpecimenLoader`, `PCAPImporter`), message/symbol primitives, base numerical algorithms, shared CLI bootstrap (`cli.py`), pickle distance caching (`CachedDistances`), and CSV report writers (`reportWriter.py`, `reportCombiner.py`).
* **`nemere.inference`**: Byte-value analyzers (`analyzers.py`), segment models (`segments.py`), segmentation & refinement passes (`formatRefinement.py`, `segmentHandler.py`, `pipeline.py`, `nemeftrPipeline.py`), distance matrices, templates, and clustering (`templates.py`, `fieldTypes.py`).
* **`nemere.alignment`**: Message-level alignment and cluster splitting/merging (`alignMessages.py`, `hirschbergAlignSegments.py`, `clusterSplitting.py`, `clusterMerging.py`, `pipeline.py`).
* **`nemere.validation`**: Wireshark/`tshark` dissection (`tsharkConnector.py`, `tsharkParser.py`, `dissectionHandler.py`, `dissectedMessage.py`), protocol-specific parsing constants & hooks (`parsingConstants.py`, `protocols/*.py`), and ground-truth FMS matching (`dissectorMatcher.py`, `clusterInspector.py`).
  * Treat `src/nemere/validation/legacy/messageParser.py` as legacy-only: fix breaking regressions if needed, but do not add new features there.
* **`nemere.visualization`**: Matplotlib plotters (`plotter.py`, `singlePlotter.py`, `multiPlotter.py`, `distancesPlotter.py`, `evalPlotter.py`) and console/TikZ printers (`simplePrint.py`).

## 2. Production vs. Evaluation CLI Separation

* Production CLIs (`scripts/nemesys.py`, `scripts/nemetyl.py`, `scripts/nemeftr.py`) must remain clean, minimal, and runnable **without ground truth or `tshark` dissectors** (unknown protocols via `BaseComparator` and `RAW_LAYER`).
* Evaluation/research features (FMS scoring, ground-truth reports, comparative plots, ablation subcommands) belong exclusively in `scripts/*_eval.py`.

## 3. Refinement, Metadata & I/O Contracts

* **Refinement registry synchronization**: Any added or modified refinement method must stay synchronized across `REFINEMENT_REGISTRY` (`nemere.inference.pipeline`), `CachedDistances.refinement_methods` (`nemere.core.evaluationHelpers`), and `configure_refinement_by_name` (`nemere.core.cli`).
* **Non-empty partition invariants**: Refinement passes must never silently emit an empty segment partition for a non-empty message; validate boundary/sequence invariants and raise domain exceptions (`InvalidSegmentSequenceError`, `BoundaryConflictError`, `DegeneratePartitionError`).
* **Structured run metadata**: Always pass structured metadata dictionaries (not legacy hyphen-delimited strings) to `ClusteringReport` subclasses (`IndividualClusterReport`, `CombinatorialClustersReport`, `SegmentClusterReport`).
* **Decouple computation from disk I/O**: Keep `calculate()` methods free of filesystem side effects; accept explicit output directories (`report_folder` / `output_dir`) so callers and tests never implicitly write into `reports/`.
