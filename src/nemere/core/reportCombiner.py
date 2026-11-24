"""
Combine and consolidate evaluation report files across batch execution runs.

Provides utilities to:
- Combine multiple ScoreStatistics.csv files into a consolidated Excel sheet.
- Combine messagetype-combined-cluster-statistics.csv files across runs and parameter sets.
- Combine NEMEFTR segment-cluster statistics and transform them into a scoreTable.csv summary.
- Aggregate PCA condition statistics and subcluster parameter files into consolidated CSVs.
"""

import csv
import os
import re
import warnings
from os.path import isdir, isfile, join, exists, relpath, split
from typing import List, Tuple, Sequence, Any, Optional, Dict, Union

import xlwt
from tabulate import tabulate

DEFAULT_FMS_CSV_INPUT = "ScoreStatistics.csv"
DEFAULT_FMS_XLS_OUTPUT = "ScoreStatistics-combined.xls"

DEFAULT_NEMETYL_CSV_INPUT = "messagetype-combined-cluster-statistics.csv"
DEFAULT_NEMETYL_XLS_OUTPUT = "messagetype-overall-cluster-statistics.xls"

DEFAULT_CONDITION_STATS_FILES = [
    "pca-conditions-a",
    "pca-conditions-e1",
    "pca-conditions-e2",
    "pca-conditions-f",
    "pca-conditions-g",
    "subcluster-parameters",
    "subcluster-overview",
    "padded-range-cutting",
]

DEFAULT_NEMETYL_STATS_FILES = [
    "messagetype-cluster-statistics",
    "exotic-values-statistics",
    "NEMETYL-performance-statistics",
]

DEFAULT_NEMEFTR_CLUSTER_CSV = "segment-cluster-statistics.csv"
DEFAULT_NEMEFTR_COMBINED_CSV = "segment-combined-cluster-statistics.csv"
DEFAULT_NEMEFTR_SCORETABLE_OUTPUT = "scoreTable.csv"
DEFAULT_NEMEFTR_STATS_FILES = [
    "segment-cluster-statistics",
    "segment-combined-cluster-statistics",
]
_NEMEFTR_REQUIRED_BASE_COLS = {
    "trace", "conciseness", "cluster_label", "most_freq_type", "precision", "recall", "cluster_size"
}


def write_spreadsheet_sheet(
    workbook: xlwt.Workbook,
    sheet_name: str,
    rows: Sequence[Sequence[Any]],
    float_format: str = "#0.00",
) -> None:
    """
    Write a 2D grid of values into a new Excel worksheet with automatic cell typing
    and column width adjustment.

    :param workbook: Target xlwt Workbook instance.
    :param sheet_name: Name of the sheet to add.
    :param rows: 2D sequence of table cells.
    :param float_format: Excel number formatting string for floating-point values.
    """
    if not rows:
        return

    sheet = workbook.add_sheet(sheet_name)
    empty_style = xlwt.XFStyle()
    float_style = xlwt.XFStyle()
    float_style.num_format_str = float_format

    for row_idx, row in enumerate(rows):
        for col_idx, cell_value in enumerate(row):
            str_val = str(cell_value).strip() if cell_value is not None else ""
            cell_format = empty_style

            if isinstance(cell_value, int):
                parsed_val: Union[int, float, str] = cell_value
            elif isinstance(cell_value, float):
                parsed_val = cell_value
                cell_format = float_style
            elif str_val.isdigit() or (str_val.startswith("-") and str_val[1:].isdigit()):
                parsed_val = int(str_val)
            else:
                try:
                    parsed_val = float(str_val)
                    cell_format = float_style
                except ValueError:
                    parsed_val = str_val

            sheet.write(row_idx, col_idx, parsed_val, cell_format)

    # Set column widths with safety bounds
    num_cols = max(len(row) for row in rows)
    for col_idx in range(num_cols):
        max_len = 0
        for row in rows:
            if col_idx < len(row) and row[col_idx] is not None:
                max_len = max(max_len, len(str(row[col_idx])))
        col_width = min(65535, max(256 * 10, 256 * (max_len + 2)))
        sheet.col(col_idx).width = col_width


def runtitle_split(runtitle: str) -> List[str]:
    """
    Safely parse a NEMETYL run title into its constituent metadata components:
    [segmenter, clusterer, eps, min_samples, postpro].

    :param runtitle: Serialized run title string.
    :return: List of [segmenter, clusterer, eps, min_samples, postpro].
    """
    splits = [p for p in runtitle.split("-") if p]
    postpro_flags = []
    if any("merged" in p for p in splits):
        postpro_flags.append("merged")
    if any("split" in p for p in splits):
        postpro_flags.append("split")
    if any("minCsize" in p for p in splits):
        postpro_flags.append("minCsize")
    postpro = "-".join(postpro_flags)

    # Extract eps
    eps_match = re.search(r"(?:eps[ =]|eps=)([0-9.]+)", runtitle)
    eps = eps_match.group(1) if eps_match else ""

    # Extract min_samples / ms
    ms_match = re.search(r"(?:min_samples[ =]|min_samples=|ms[ =])([0-9]+)", runtitle)
    min_samples = ms_match.group(1) if ms_match else ""

    # Determine segmenter and clusterer
    non_postpro = [
        s for s in splits
        if not any(k in s for k in ("merged", "split", "minCsize", "eps=", "min_samples=", "ms="))
    ]

    segmenter = non_postpro[0] if len(non_postpro) > 0 else "unknown"
    clusterer = non_postpro[1] if len(non_postpro) > 1 else ""

    return [segmenter, clusterer, eps, min_samples, postpro]


def _parse_tokenrefine_clustering(tokenrefine: str, clustering: str) -> Tuple[str, str, str, str, str, str]:
    """
    Parse modern ``CombinatorialClustersReport`` ``tokenrefine`` and ``clustering`` columns
    into ``(segmenter, clusterer, eps, min_samples, sigma, refinement)``.

    Examples of ``tokenrefine``:
      - ``nemesys-sigma 0.9-zerocharPCAmocoSF`` -> (``nemesys``, ``0.9``, ``zerocharPCAmocoSF``)
      - ``nemesysle-sigma 1.2-emzcPCAmocoSF``   -> (``nemesysle``, ``1.2``, ``emzcPCAmocoSF``)
      - ``nemesys-sigma 0.9``                   -> (``nemesys``, ``0.9``, ``""``)
      - ``zeros-PCAmocoSF``                     -> (``zeros``, ``""``, ``PCAmocoSF``)
      - ``tshark`` / ``4bytesfixed``            -> (``tshark``, ``""``, ``""``)

    Examples of ``clustering``:
      - ``DBSCAN-eps 0.150 ms 3``               -> (``DBSCAN``, ``0.150``, ``3``)
      - ``HDBSCAN-mcs 2 ms 2``                  -> (``HDBSCAN``, ``""``, ``2``)
      - ``OPTICS-ms 3 maxeps 0.5``              -> (``OPTICS``, ``0.5``, ``3``)
    """
    sigma_match = re.search(r"-(?:sigma\s+|sig|s)([0-9.]+)(?=-|$)", tokenrefine)
    if sigma_match:
        segmenter = tokenrefine[:sigma_match.start()]
        sigma = sigma_match.group(1)
        rest = tokenrefine[sigma_match.end():]
        refinement = rest[1:] if rest.startswith("-") else rest
    elif "-" in tokenrefine:
        segmenter, refinement = tokenrefine.split("-", 1)
        sigma = ""
    else:
        segmenter = tokenrefine
        sigma = ""
        refinement = ""

    clusterer = clustering.split("-", 1)[0] if clustering else ""
    eps_match = re.search(r"(?:eps[ =]|maxeps[ =])([0-9.]+)", clustering)
    eps = eps_match.group(1) if eps_match else ""
    ms_match = re.search(r"(?:min_samples[ =]|ms[ =])([0-9]+)", clustering)
    min_samples = ms_match.group(1) if ms_match else ""

    return segmenter, clusterer, eps, min_samples, sigma, refinement


def extract_sigma_refinement(folder_name: Optional[str]) -> Tuple[str, str]:
    """
    Extract sigma and refinement metadata from a folder name (e.g. 'sig1.2-original' or 'sig123-PCAmocoSF').

    :param folder_name: Subfolder name, if available.
    :return: Tuple of (sigma, refinement).
    """
    if not folder_name:
        return "", ""

    # Format: sig<sigma>-<refinement>
    if "-" in folder_name:
        parts = folder_name.split("-", 1)
        sigma_part = parts[0]
        refinement_part = parts[1]
        if sigma_part.startswith("sig"):
            sigma = sigma_part[3:]
        elif sigma_part.startswith("s"):
            sigma = sigma_part[1:]
        else:
            sigma = sigma_part
        return sigma, refinement_part

    return "", folder_name


def combine_fms_reports(
    base_folder: str,
    output_path: Optional[str] = None,
    csv_filename: str = DEFAULT_FMS_CSV_INPUT,
    overwrite: bool = True,
) -> Tuple[List[str], List[List[Any]], Optional[str]]:
    """
    Recursively find all ScoreStatistics.csv files under base_folder, combine their contents,
    and save them into a consolidated Excel file.

    :param base_folder: Base report folder to traverse.
    :param output_path: Destination .xls file path. If None, defaults to base_folder/ScoreStatistics-combined.xls.
    :param csv_filename: Target CSV filename to look for.
    :param overwrite: If False and output file exists, raise FileExistsError.
    :return: (header, combined_rows, output_file_path)
    """
    if not isdir(base_folder):
        raise NotADirectoryError(f"Base folder '{base_folder}' is not a directory.")

    out_file = output_path if output_path else join(base_folder, DEFAULT_FMS_XLS_OUTPUT)
    if not overwrite and exists(out_file):
        raise FileExistsError(f"Output file '{out_file}' already exists.")

    csv_rows: List[List[Any]] = []
    header: Optional[List[str]] = None

    for dirpath, _, filenames in sorted(os.walk(base_folder)):
        if csv_filename in filenames:
            csv_path = join(dirpath, csv_filename)
            if isfile(csv_path):
                rel_dir = relpath(dirpath, base_folder)
                trace_name = split(rel_dir)[0] if split(rel_dir)[0] else rel_dir
                if trace_name == ".":
                    trace_name = os.path.basename(os.path.abspath(base_folder))

                with open(csv_path, "r", newline="", encoding="utf-8", errors="replace") as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if not row:
                            continue
                        if row[0] in ("inference", "Threshold", "trace"):
                            if header is None:
                                header = ["trace"] + row
                        else:
                            csv_rows.append([trace_name] + row)

    if not csv_rows:
        return (header or ["trace", "inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "trueboundcount", "runtime"]), [], None

    if header is None:
        header = ["trace", "inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "trueboundcount", "runtime"]

    # Locate the score sorting index (default: mean column, which is usually index 3)
    mean_idx = 3
    if "mean" in header:
        mean_idx = header.index("mean")

    def sort_score_key(row_data: List[Any]) -> float:
        if len(row_data) > mean_idx:
            try:
                return float(row_data[mean_idx])
            except (ValueError, TypeError):
                return -1.0
        return -1.0

    sorted_rows = sorted(csv_rows, key=sort_score_key, reverse=True)

    workbook = xlwt.Workbook()
    write_spreadsheet_sheet(workbook, "FMS", [header] + sorted_rows)
    workbook.save(out_file)

    return header, sorted_rows, out_file


def combine_nemetyl_results(
    base_folder: str,
    output_path: Optional[str] = None,
    csv_filename: str = DEFAULT_NEMETYL_CSV_INPUT,
    overwrite: bool = True,
    strict_headers: bool = False,
) -> Tuple[List[str], List[List[Any]], Optional[str]]:
    """
    Collect messagetype-combined-cluster-statistics.csv files from multiple independent NEMETYL runs
    into a consolidated Excel file.

    :param base_folder: Base report directory containing NEMETYL runs.
    :param output_path: Destination .xls file path. If None, defaults to base_folder/messagetype-overall-cluster-statistics.xls.
    :param csv_filename: Target CSV filename to look for.
    :param overwrite: If False and output file exists, raise FileExistsError.
    :param strict_headers: If True, raise ValueError when CSV headers differ across input files.
    :return: (header, combined_rows, output_file_path)
    """
    if not isdir(base_folder):
        raise NotADirectoryError(f"Base folder '{base_folder}' is not a directory.")

    out_file = output_path if output_path else join(base_folder, DEFAULT_NEMETYL_XLS_OUTPUT)
    if not overwrite and exists(out_file):
        raise FileExistsError(f"Output file '{out_file}' already exists.")

    header: Optional[List[str]] = None
    combined_data: List[List[Any]] = []

    for dirpath, _, filenames in sorted(os.walk(base_folder)):
        if csv_filename in filenames:
            csv_path = join(dirpath, csv_filename)
            rel_dir = relpath(dirpath, base_folder)
            subfolder_name = rel_dir if rel_dir != "." else None
            sigma, refinement = extract_sigma_refinement(subfolder_name)

            with open(csv_path, "r", newline="", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                rows = [r for r in reader if r]
                if not rows:
                    continue

                start_idx = 0
                is_modern = False
                if len(rows[0]) >= 3 and rows[0][:3] == ["tokenrefine", "clustering", "postProcess"]:
                    file_header = [
                        "segmenter", "clusterer", "eps", "min_samples", "postpro", "sigma", "refinement"
                    ] + rows[0][3:]
                    start_idx = 1
                    is_modern = True
                elif rows[0][0] in ("run_title", "segmenter"):
                    file_header = [
                        "segmenter", "clusterer", "eps", "min_samples", "postpro", "sigma", "refinement"
                    ] + rows[0][1:]
                    start_idx = 1
                else:
                    file_header = [
                        "segmenter", "clusterer", "eps", "min_samples", "postpro", "sigma", "refinement"
                    ]

                if header is None:
                    header = file_header
                elif header != file_header:
                    if strict_headers:
                        raise ValueError(
                            f"Headers not compatible:\n{header!r}\n{file_header!r}"
                        )
                    warnings.warn(f"CSV header in '{csv_path}' differs from previously seen header.", UserWarning)

                data_rows = rows[start_idx:]
                for row in data_rows:
                    if not row:
                        continue
                    if is_modern:
                        if len(row) >= 3 and row[:3] == ["tokenrefine", "clustering", "postProcess"]:
                            continue
                        segmenter, clusterer, eps, min_samples, row_sigma, row_refinement = (
                            _parse_tokenrefine_clustering(row[0], row[1] if len(row) > 1 else "")
                        )
                        postpro = row[2] if len(row) > 2 else ""
                        combined_data.append(
                            [segmenter, clusterer, eps, min_samples, postpro, row_sigma, row_refinement]
                            + row[3:]
                        )
                    else:
                        if row[0] in ("run_title", "segmenter"):
                            continue
                        runtitle_parts = runtitle_split(row[0])
                        combined_data.append(runtitle_parts + [sigma, refinement] + row[1:])

    if not combined_data:
        return (header or ["segmenter", "clusterer", "eps", "min_samples", "postpro", "sigma", "refinement"]), [], None

    if header is None:
        header = ["segmenter", "clusterer", "eps", "min_samples", "postpro", "sigma", "refinement"]

    # Sort primarily by trace name (usually index 7) or first available column
    trace_idx = 7 if len(header) > 7 else 0
    sorted_data = sorted(combined_data, key=lambda r: str(r[trace_idx]) if len(r) > trace_idx else "")

    workbook = xlwt.Workbook()
    write_spreadsheet_sheet(workbook, "clustering", [header] + sorted_data)
    workbook.save(out_file)

    return header, sorted_data, out_file


def combine_condition_statistics(
    base_folder: str,
    csv_file_stems: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """
    Recursively find condition and subcluster CSV files and combine each type into a single consolidated CSV.

    :param base_folder: Target report directory to search and write combined files.
    :param csv_file_stems: Stems of CSV files to combine (without .csv extension).
    :return: Mapping of file stem to output combined CSV path for files that were generated.
    """
    if not isdir(base_folder):
        raise NotADirectoryError(f"Base folder '{base_folder}' is not a directory.")

    stems = list(csv_file_stems or DEFAULT_CONDITION_STATS_FILES)
    target_map = {f"{stem}.csv": stem for stem in stems}
    matching_files: Dict[str, List[str]] = {stem: [] for stem in stems}

    for dirpath, dirnames, filenames in os.walk(base_folder):
        dirnames.sort()
        for fname in filenames:
            stem = target_map.get(fname)
            if stem is not None:
                matching_files[stem].append(join(dirpath, fname))

    results: Dict[str, str] = {}

    for stem in stems:
        out_filename = f"{stem}-combined.csv"
        out_path = join(base_folder, out_filename)

        header: Optional[List[str]] = None
        data_rows: List[List[str]] = []

        for file_path in sorted(matching_files[stem]):
            with open(file_path, "r", newline="", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row:
                        continue
                    if row[0] == "trace":
                        if header is None:
                            header = row
                    else:
                        data_rows.append(row)

        if data_rows:
            # Sort data rows deterministically
            data_rows = sorted(data_rows, key=lambda r: [str(c) for c in r])
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if header:
                    writer.writerow(header)
                writer.writerows(data_rows)
            results[stem] = out_path

    return results


def _combine_csv_stems(
    base_folder: str,
    stems: Sequence[str],
    header_markers: Sequence[str],
) -> Dict[str, str]:
    """
    Recursively combine ``<stem>.csv`` files under ``base_folder`` into ``<stem>-combined.csv``.
    """
    if not isdir(base_folder):
        raise NotADirectoryError(f"Base folder '{base_folder}' is not a directory.")

    target_map = {f"{stem}.csv": stem for stem in stems}
    matching_files: Dict[str, List[str]] = {stem: [] for stem in stems}

    for dirpath, dirnames, filenames in os.walk(base_folder):
        dirnames.sort()
        for fname in filenames:
            stem = target_map.get(fname)
            if stem is not None:
                matching_files[stem].append(join(dirpath, fname))

    markers = set(header_markers)
    results: Dict[str, str] = {}

    for stem in stems:
        out_filename = f"{stem}-combined.csv"
        out_path = join(base_folder, out_filename)

        header: Optional[List[str]] = None
        data_rows: List[List[str]] = []

        for file_path in sorted(matching_files[stem]):
            with open(file_path, "r", newline="", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row:
                        continue
                    if row[0] in markers:
                        if header is None:
                            header = row
                    else:
                        data_rows.append(row)

        if data_rows:
            data_rows = sorted(data_rows, key=lambda r: [str(c) for c in r])
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if header:
                    writer.writerow(header)
                writer.writerows(data_rows)
            results[stem] = out_path

    return results


def combine_nemetyl_statistics(
    base_folder: str,
    csv_file_stems: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """
    Recursively find auxiliary NEMETYL CSV statistics files (per-cluster statistics,
    exotic value splitting statistics, and runtime performance statistics) and combine
    each type into a single consolidated ``<stem>-combined.csv`` in ``base_folder``.

    :param base_folder: Target report directory to search and write combined files.
    :param csv_file_stems: Stems of CSV files to combine (without .csv extension).
    :return: Mapping of file stem to output combined CSV path for files that were generated.
    """
    stems = list(csv_file_stems or DEFAULT_NEMETYL_STATS_FILES)
    return _combine_csv_stems(base_folder, stems, ("tokenrefine", "run_title", "script", "trace"))


def combine_nemeftr_statistics(
    base_folder: str,
    csv_file_stems: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """
    Recursively find NEMEFTR CSV statistics files (``segment-cluster-statistics.csv`` and
    ``segment-combined-cluster-statistics.csv``) and combine each into a consolidated
    ``<stem>-combined.csv`` in ``base_folder``.

    :param base_folder: Target report directory to search and write combined files.
    :param csv_file_stems: Stems of CSV files to combine (without .csv extension).
    :return: Mapping of file stem to output combined CSV path for files that were generated.
    """
    stems = list(csv_file_stems or DEFAULT_NEMEFTR_STATS_FILES)
    return _combine_csv_stems(base_folder, stems, ("tokenrefine", "run_title", "trace"))


def typed_recall_sums(cluster_rows: Sequence[Dict[str, str]]) -> Dict[str, float]:
    """
    Sum recall values per base field type (splitting ``most_freq_type`` on ``':'``)
    for a single ``(analysis, trace)`` cluster-statistics group.

    Rows with ``cluster_label == 'NOISE'`` are accumulated under ``'NOISE'``.
    """
    sums: Dict[str, float] = {}
    for row in cluster_rows:
        cluster_label = (row.get("cluster_label") or "").strip()
        most_freq = (row.get("most_freq_type") or "").strip()
        ftype = "NOISE" if cluster_label == "NOISE" else most_freq.split(":")[0]
        try:
            recall = float(row.get("recall", ""))
        except (ValueError, TypeError):
            continue
        sums[ftype] = sums.get(ftype, 0.0) + recall
    return sums


def _extract_nemeftr_analysis_name(row: Dict[str, str], has_run_title: bool) -> str:
    """Return the analysis identifier from either legacy ``run_title`` or modern 3-column headers."""
    if has_run_title:
        return (row.get("run_title") or "").strip()
    parts = [
        (row.get("tokenrefine") or "").strip(),
        (row.get("clustering") or "").strip(),
        (row.get("postProcess") or "").strip(),
    ]
    return "-".join(p for p in parts if p)


def transform_nemeftr_cluster_statistics(
    base_folder: str,
    output_path: Optional[str] = None,
    csv_filename: str = DEFAULT_NEMEFTR_CLUSTER_CSV,
    overwrite: bool = True,
) -> Tuple[List[str], List[List[Any]], List[Tuple[Tuple[str, str], float]], Optional[str]]:
    """
    Recursively collect ``segment-cluster-statistics.csv`` files under ``base_folder``,
    compute minimum precision per run (``mppr``) and summed per-field-type recall scores,
    and write the consolidated ``scoreTable.csv`` summary.

    Supports both legacy ``run_title`` headers and modern ``tokenrefine,clustering,postProcess``
    headers emitted by ``IndividualClusterReport``.

    :param base_folder: Base report folder to traverse.
    :param output_path: Destination CSV path. Defaults to ``<base_folder>/scoreTable.csv``.
    :param csv_filename: Target cluster-statistics filename (default: ``segment-cluster-statistics.csv``).
    :param overwrite: If False and ``output_path`` already exists, raise ``FileExistsError``.
    :return: ``(score_headers, score_rows, sorted_mppr, output_file_path)``
    """
    if not isdir(base_folder):
        raise NotADirectoryError(f"Base folder '{base_folder}' is not a directory.")

    out_file = output_path if output_path else join(base_folder, DEFAULT_NEMEFTR_SCORETABLE_OUTPUT)
    if not overwrite and exists(out_file):
        raise FileExistsError(f"Output file '{out_file}' already exists.")

    cstat: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for dirpath, dirnames, filenames in os.walk(base_folder):
        dirnames.sort()
        if csv_filename not in filenames:
            continue
        csv_path = join(dirpath, csv_filename)
        if not isfile(csv_path):
            continue
        with open(csv_path, "r", newline="", encoding="utf-8", errors="replace") as csvfile:
            reader = csv.DictReader(csvfile)
            fieldnames = set(reader.fieldnames or ())
            if not fieldnames:
                continue
            has_run_title = "run_title" in fieldnames
            has_modern = "tokenrefine" in fieldnames
            missing = sorted(_NEMEFTR_REQUIRED_BASE_COLS - fieldnames)
            if missing or (not has_run_title and not has_modern):
                if not has_run_title and not has_modern:
                    missing = ["run_title (or tokenrefine)"] + missing
                raise ValueError(
                    f"Incompatible CSV format in '{csv_path}': missing {', '.join(missing)}."
                )
            for row in reader:
                if not row:
                    continue
                trace = (row.get("trace") or "").strip()
                cluster_label = (row.get("cluster_label") or "").strip()
                if not trace or trace == "trace" or cluster_label == "cluster_label":
                    continue
                analysis = _extract_nemeftr_analysis_name(row, has_run_title)
                key = (analysis, trace)
                cstat.setdefault(key, []).append(row)

    mppr: Dict[Tuple[str, str], float] = {}
    for key, rows in cstat.items():
        non_noise_precisions: List[float] = []
        for row in rows:
            if (row.get("cluster_label") or "").strip() == "NOISE":
                continue
            try:
                non_noise_precisions.append(float(row["precision"]))
            except (ValueError, TypeError, KeyError):
                continue
        if non_noise_precisions:
            mppr[key] = min(non_noise_precisions)

    sorted_mppr = sorted(mppr.items(), key=lambda item: item[1])
    if not sorted_mppr:
        return ["analysis", "atrace", "mppr"], [], [], None

    mcstat: List[Dict[str, Any]] = []
    ftypes = set()
    for key, min_prec in sorted_mppr:
        trs = typed_recall_sums(cstat[key])
        mcstat.append({"analysis": key[0], "atrace": key[1], "mppr": min_prec, **trs})
        ftypes.update(trs.keys())

    score_headers = ["analysis", "atrace", "mppr"] + sorted(
        ftypes, key=lambda x: "a_" + x if x in ("NOISE", "[unknown]") else x
    )
    score_rows = [[entry.get(h) for h in score_headers] for entry in mcstat]

    with open(out_file, "w", newline="", encoding="utf-8") as scorefile:
        writer = csv.writer(scorefile)
        writer.writerow(score_headers)
        writer.writerows(score_rows)

    return score_headers, score_rows, sorted_mppr, out_file
