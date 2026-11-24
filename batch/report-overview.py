#!/usr/bin/env python3
"""
Generate a self-contained interactive HTML/JavaScript overview dashboard for all
evaluation reports currently present in the ``reports/`` directory.

The generated HTML page works directly offline via ``file://`` (no external CDN
dependencies) and provides:
  - Batch-level metadata (``experiment.env``, git commits, host, timestamps,
    combined artifacts, log health, aggregate FMS KPIs).
  - Per-trace and per-run metadata (``run-metadata.md``, command lines, cache
    files, runtimes, log files).
  - Principal evaluation results (``ScoreStatistics.csv`` FMS metrics, raw vs.
    refined deltas, exact/near match breakdowns, ``subcluster-overview.csv``,
    and ``TrueDataTypeOverlays.csv`` summaries).
  - Interactive filtering, sorting, SVG charts, batch-by-trace heatmap matrix,
    CSV export, and clickable relative links to all raw data folders and files.
"""
from __future__ import annotations

import argparse
import csv
import functools
import http.server
import json
import os
import re
import shlex
import statistics
import sys
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

SCORE_STATS_FILENAME = "ScoreStatistics.csv"
RUN_METADATA_FILENAME = "run-metadata.md"
EXPERIMENT_ENV_FILENAME = "experiment.env"
SUBCLUSTER_OVERVIEW_FILENAME = "subcluster-overview.csv"
DATA_TYPE_OVERLAYS_FILENAME = "TrueDataTypeOverlays.csv"
FIELD_NAME_OVERLAYS_FILENAME = "TrueFieldNameOverlays.csv"
FORMAT_MATCH_METRICS_FILENAME = "FormatMatchMetrics.csv"
NEMETYL_COMBINED_STATS_FILENAME = "messagetype-combined-cluster-statistics.csv"
NEMETYL_CLUSTER_STATS_FILENAME = "messagetype-cluster-statistics.csv"
NEMETYL_PERF_STATS_FILENAME = "NEMETYL-performance-statistics.csv"
NEMEFTR_COMBINED_STATS_FILENAME = "segment-combined-cluster-statistics.csv"
NEMEFTR_CLUSTER_STATS_FILENAME = "segment-cluster-statistics.csv"

_BATCH_NAME_RE = re.compile(
    r"^(?P<prefix>[A-Za-z0-9_]+)-(?P<seq>\d+)-(?P<kind>[A-Za-z0-9_-]+?)-(?P<commit>[0-9a-f]{6,40}|unknown)$"
)
_RUN_DIR_TS_RE = re.compile(r"^(?P<base>.+)_(?P<ts>\d{8}-\d{6})$")
_INFERENCE_RE = re.compile(
    r"^(?P<tokenizer>[A-Za-z0-9]+)-s(?P<sigma>[0-9]+(?:\.[0-9]+)?)(?:_(?P<refinement>.+)-refined)?$"
)
_DIRECT_BCDG_RE = re.compile(
    r"^(?P<tokenizer>bcDeltaGauss(?:LE)?)(?P<sigma>[0-9]+(?:\.[0-9]+)?)"
    r"(?:_(?P<refinement>.+)-refined|(?P<raw>_withoutRefinement))?$"
)
_DIRECT_VV_RE = re.compile(
    r"^(?P<tokenizer>ValueVariance[0-9]+)"
    r"(?:_(?P<refinement>.+)-refined|(?P<raw>_withoutRefinement))?$"
)
_ZEROS_RE = re.compile(
    r"^(?P<tokenizer>zeros(?:le)?)(?:_(?P<refinement>.+?)(?P<le>le)?-refined)?$"
)
_LOG_NEMETYL_RE = re.compile(
    r"^(?P<trace>.+)_(?P<segmenter>nemesys|zeros|tshark|4bytesfixed)_(?P<refinement>[A-Za-z0-9-]+)_s(?P<sigma>[0-9]+(?:\.[0-9]+)?|na)\.log$"
)
_LOG_NEMEFTR_MODE_RE = re.compile(
    r"^(?P<trace>.+)_(?P<mode>true-fields-eps|true-fields|truefield_iterateeps|truefield|visualize)\.log$"
)
_LOG_NEW_RE = re.compile(r"^(?P<trace>.+)_(?P<refinement>[A-Za-z0-9-]+)_s(?P<sigma>[0-9]+(?:\.[0-9]+)?|na)\.log$")
_TRACE_SIZE_RE = re.compile(r"-(?P<size>\d+)$")
_RUNTIME_SEC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*s\b")
_ERROR_LINE_RE = re.compile(
    r"(Traceback \(most recent call last\):|\b(?:RuntimeError|ValueError|TypeError|KeyError|IndexError|FileNotFoundError|OSError|AssertionError|ZeroDivisionError|Exception):)"
)


def _to_href(target: Path, base_dir: Path, is_dir: bool = False) -> str:
    """Return a URL-encoded relative POSIX href from ``base_dir`` to ``target``."""
    rel = os.path.relpath(target, base_dir)
    posix = Path(rel).as_posix()
    if posix == ".":
        return "./"
    encoded = quote(posix, safe="/-_.~")
    if is_dir and not encoded.endswith("/"):
        encoded += "/"
    return encoded


def _safe_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _safe_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return None


def _file_category(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith((".xls", ".xlsx")):
        return "spreadsheet"
    if lower.endswith(".pdf"):
        return "pdf"
    if lower.endswith(".tikz"):
        return "tikz"
    if lower.endswith(".log"):
        return "log"
    if lower.endswith(".md"):
        return "markdown"
    if lower.endswith((".env", ".sh")):
        return "config"
    if lower.endswith((".png", ".svg", ".jpg", ".jpeg")):
        return "image"
    return "other"


def _parse_timestamp_compact(ts: Optional[str]) -> Optional[str]:
    """Convert ``YYYYMMDD-HHMMSS`` (UTC) into an ISO-8601 UTC timestamp."""
    if not ts:
        return None
    try:
        dt = datetime.strptime(ts, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def parse_batch_dir_name(name: str) -> Dict[str, Any]:
    """Extract prefix, sequence number, kind, and git commit from a batch directory name."""
    match = _BATCH_NAME_RE.match(name)
    if not match:
        return {
            "prefix": None,
            "sequenceNumber": None,
            "batchKind": None,
            "gitCommit": None,
        }
    return {
        "prefix": match.group("prefix"),
        "sequenceNumber": int(match.group("seq")),
        "batchKind": match.group("kind"),
        "gitCommit": match.group("commit"),
    }


def parse_trace_name(trace: str) -> Dict[str, Any]:
    """Infer protocol family and sample-size hint from a trace folder name."""
    protocol = trace.split("_", 1)[0].lower() if "_" in trace else trace.split("-", 1)[0].lower()
    if protocol == "smbtorture":
        protocol = "smb"
    size_match = _TRACE_SIZE_RE.search(trace)
    size_hint = int(size_match.group("size")) if size_match else None
    return {
        "protocol": protocol,
        "traceSize": size_hint,
    }


def parse_inference_name(inference: str) -> Dict[str, Any]:
    """Parse an inference identifier like ``nemesysle-s1.2_emzcPCAmocoSF-refined``."""
    text = inference.strip()
    match = _INFERENCE_RE.match(text)
    if match:
        tokenizer = match.group("tokenizer")
        sigma = _safe_float(match.group("sigma"))
        refinement = match.group("refinement")
        return {
            "tokenizer": tokenizer,
            "endianness": "little" if tokenizer.lower().endswith("le") else "big",
            "sigma": sigma,
            "stage": "refined" if refinement else "raw",
            "refinement": refinement if refinement else "none",
        }

    bcdg_match = _DIRECT_BCDG_RE.match(text)
    if bcdg_match:
        tokenizer = bcdg_match.group("tokenizer")
        sigma = _safe_float(bcdg_match.group("sigma"))
        refinement = bcdg_match.group("refinement")
        return {
            "tokenizer": tokenizer,
            "endianness": "little" if tokenizer.lower().endswith("le") else "big",
            "sigma": sigma,
            "stage": "refined" if refinement else "raw",
            "refinement": refinement if refinement else "none",
        }

    vv_match = _DIRECT_VV_RE.match(text)
    if vv_match:
        tokenizer = vv_match.group("tokenizer")
        refinement = vv_match.group("refinement")
        return {
            "tokenizer": tokenizer,
            "endianness": "big",
            "sigma": None,
            "stage": "refined" if refinement else "raw",
            "refinement": refinement if refinement else "none",
        }

    zeros_match = _ZEROS_RE.match(text)
    if zeros_match:
        tokenizer = zeros_match.group("tokenizer")
        refinement = zeros_match.group("refinement")
        is_le = tokenizer.lower().endswith("le") or bool(zeros_match.group("le"))
        return {
            "tokenizer": tokenizer,
            "endianness": "little" if is_le else "big",
            "sigma": None,
            "stage": "refined" if refinement else "raw",
            "refinement": refinement if refinement else "none",
        }

    is_refined = text.endswith("-refined")
    return {
        "tokenizer": text,
        "endianness": "little" if "le-" in text else "big",
        "sigma": None,
        "stage": "refined" if is_refined else "raw",
        "refinement": "unknown" if is_refined else "none",
    }


def parse_experiment_env(path: Path) -> Dict[str, Any]:
    """Parse a bash-style ``experiment.env`` file into structured metadata."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    comments: List[str] = []
    description: Optional[str] = None
    arrays: Dict[str, List[str]] = {}
    scalars: Dict[str, str] = {}

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            text = line.lstrip("#").strip()
            if text:
                comments.append(text)
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if val.startswith("(") and val.endswith(")"):
            inner = val[1:-1].strip()
            try:
                items = shlex.split(inner)
            except ValueError:
                items = inner.split()
            arrays[key] = items
        else:
            if (len(val) >= 2) and (val[0] == val[-1]) and val[0] in ("'", '"'):
                val = val[1:-1]
            scalars[key] = val
            if key == "DESCRIPTION":
                description = val

    return {
        "comments": comments,
        "description": description,
        "input": arrays.get("input", []),
        "segmenters": arrays.get("segmenters", []),
        "sigmas": arrays.get("sigmas", []),
        "refines": arrays.get("refines", []),
        "scalars": scalars,
        "raw": raw,
    }


def _parse_command_flags(cmd: str) -> Tuple[Optional[float], Optional[str]]:
    """Extract ``-s/--sigma`` and ``-f/--refinement`` from a command-line string."""
    sigma: Optional[float] = None
    refinement: Optional[str] = None
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-s", "--sigma") and i + 1 < len(tokens):
            sigma = _safe_float(tokens[i + 1])
            i += 2
            continue
        if tok.startswith("--sigma="):
            sigma = _safe_float(tok.split("=", 1)[1])
        elif tok in ("-f", "--refinement", "--refine") and i + 1 < len(tokens):
            refinement = tokens[i + 1]
            i += 2
            continue
        elif tok.startswith("--refinement="):
            refinement = tok.split("=", 1)[1]
        i += 1
    return sigma, refinement


def parse_run_metadata(path: Path) -> List[Dict[str, Any]]:
    """Parse one or more ``# Report Metadata`` sections from ``run-metadata.md``."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    entries: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if current:
                entries.append(current)
            current = {}
            continue
        if ":" in line:
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if current is None:
                current = {}
            current[key] = val

    if current:
        entries.append(current)

    enriched: List[Dict[str, Any]] = []
    for entry in entries:
        cmd = entry.get("fullCommandLine", "")
        sigma, refinement = _parse_command_flags(cmd)
        runtime_str = entry.get("scriptRuntime", "")
        rt_match = _RUNTIME_SEC_RE.search(runtime_str)
        runtime_sec = float(rt_match.group(1)) if rt_match else None
        enriched.append(
            {
                "fullCommandLine": cmd or None,
                "absolutepcapfilename": entry.get("absolutepcapfilename"),
                "dcCacheFile": entry.get("dcCacheFile"),
                "gitCommit": entry.get("gitCommit"),
                "currentTime": entry.get("currentTime"),
                "scriptRuntime": runtime_str or None,
                "scriptRuntimeSec": runtime_sec,
                "host": entry.get("host"),
                "parsedSigma": sigma,
                "parsedRefinement": refinement,
            }
        )
    return enriched


def parse_score_statistics(path: Path) -> List[Dict[str, Any]]:
    """Parse all data rows from a ``ScoreStatistics.csv`` file."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return rows
        for raw_row in reader:
            inference = (raw_row.get("inference") or raw_row.get("Threshold") or "").strip()
            if not inference or inference in ("inference", "Threshold"):
                continue
            exact = _safe_int(raw_row.get("exactcount")) or 0
            off1 = _safe_int(raw_row.get("offbyonecount")) or 0
            offmore = _safe_int(raw_row.get("offbymorecount")) or 0
            true_bounds = _safe_int(raw_row.get("trueboundcount"))
            total_matches = exact + off1 + offmore
            exact_rate = (exact / total_matches) if total_matches > 0 else None
            rows.append(
                {
                    "inference": inference,
                    "min": _safe_float(raw_row.get("min")),
                    "mean": _safe_float(raw_row.get("mean")),
                    "max": _safe_float(raw_row.get("max")),
                    "median": _safe_float(raw_row.get("median")),
                    "std": _safe_float(raw_row.get("std")),
                    "exactCount": exact,
                    "offByOneCount": off1,
                    "offByMoreCount": offmore,
                    "trueBoundCount": true_bounds,
                    "totalMatches": total_matches,
                    "exactRate": exact_rate,
                    "scoreRuntime": _safe_float(raw_row.get("runtime")),
                }
            )
    return rows


def parse_subcluster_overview(path: Path) -> Optional[Dict[str, Any]]:
    """Summarize ``subcluster-overview.csv`` for a refined run."""
    if not path.is_file():
        return None
    cluster_count = 0
    interesting_count = 0
    total_segments = 0
    dissimilarities: List[float] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if not row or not (row.get("cluster label") or row.get("trace")):
                continue
            cluster_count += 1
            if (row.get("interesting") or "").strip().lower() == "true":
                interesting_count += 1
            csize = _safe_int(row.get("cluster size"))
            if csize is not None:
                total_segments += csize
            md = _safe_float(row.get("mean dissimilarity"))
            if md is not None:
                dissimilarities.append(md)
    if cluster_count == 0:
        return None
    return {
        "count": cluster_count,
        "interestingCount": interesting_count,
        "totalSegments": total_segments,
        "meanDissimilarity": statistics.mean(dissimilarities) if dissimilarities else None,
    }


def parse_data_type_overlays(path: Path) -> Optional[List[Dict[str, Any]]]:
    """Parse ``TrueDataTypeOverlays.csv`` into compact per-type accuracy summaries."""
    if not path.is_file():
        return None
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return None
        col_map = {name.strip().lower(): idx for idx, name in enumerate(header)}
        for row in reader:
            if not row or not row[0].strip():
                continue
            name = row[0].strip()

            def _col_int(col_name: str) -> int:
                idx = col_map.get(col_name)
                if idx is None or idx >= len(row):
                    return 0
                return _safe_int(row[idx]) or 0

            total = _col_int("sum")
            exact = _col_int("exact")
            underspecific = _col_int("underspecific")
            all_nulls = _col_int("all nulls")
            oversegmented = max(0, total - exact - underspecific)
            items.append(
                {
                    "name": name,
                    "minLen": _col_int("min len"),
                    "maxLen": _col_int("max len"),
                    "sum": total,
                    "allNulls": all_nulls,
                    "underspecific": underspecific,
                    "exact": exact,
                    "oversegmented": oversegmented,
                    "exactRate": (exact / total) if total > 0 else None,
                }
            )
    return items or None


def parse_nemetyl_combined_statistics(path: Path) -> List[Dict[str, Any]]:
    """Parse rows from a NEMETYL ``messagetype-combined-cluster-statistics.csv`` file."""
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return rows
        for raw_row in reader:
            if not raw_row:
                continue
            tokenrefine = (raw_row.get("tokenrefine") or raw_row.get("run_title") or "").strip()
            if not tokenrefine or tokenrefine in ("tokenrefine", "run_title"):
                continue
            rows.append(
                {
                    "tokenrefine": tokenrefine,
                    "clustering": (raw_row.get("clustering") or "").strip(),
                    "postProcess": (raw_row.get("postProcess") or "").strip(),
                    "trace": (raw_row.get("trace") or "").strip(),
                    "truePositives": _safe_float(raw_row.get("true positives")),
                    "falsePositives": _safe_float(raw_row.get("false positives")),
                    "falseNegatives": _safe_float(raw_row.get("false negatives")),
                    "trueNegatives": _safe_float(raw_row.get("true negatives")),
                    "precision": _safe_float(raw_row.get("precision")),
                    "recall": _safe_float(raw_row.get("recall")),
                    "noise": _safe_int(raw_row.get("noise")),
                    "unknown": _safe_int(raw_row.get("unknown")),
                    "totalSegs": _safe_int(raw_row.get("total segs")),
                    "uniqueSegs": _safe_int(raw_row.get("unique segs")),
                }
            )
    return rows


def _is_nemetyl_run_dir(run_dir: Path) -> bool:
    """Return True if ``run_dir`` contains NEMETYL clustering or symbol outputs."""
    return (
        (run_dir / NEMETYL_COMBINED_STATS_FILENAME).is_file()
        or (run_dir / NEMETYL_CLUSTER_STATS_FILENAME).is_file()
        or (run_dir / NEMETYL_PERF_STATS_FILENAME).is_file()
        or any(run_dir.glob("NEMETYL-symbols-*.csv"))
    )


def _is_nemeftr_run_dir(run_dir: Path) -> bool:
    """Return True if ``run_dir`` contains NEMEFTR field-type clustering or visualization outputs."""
    return (
        (run_dir / NEMEFTR_COMBINED_STATS_FILENAME).is_file()
        or (run_dir / NEMEFTR_CLUSTER_STATS_FILENAME).is_file()
        or any(run_dir.glob("segmentclusters-*.csv"))
        or any(run_dir.glob("semanticTypeHypotheses-*.csv"))
        or any(run_dir.glob("histo-templatecenters*.pdf"))
        or any(run_dir.glob("distances-templatecenters*.pdf"))
    )


def _count_csv_data_rows(path: Path) -> Optional[int]:
    if not path.is_file():
        return None
    count = -1
    with path.open("rb") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return max(0, count)


def parse_log_file(path: Path, rel_href: str) -> Dict[str, Any]:
    """Parse header metadata, referenced report folders, and error status from a ``.log`` file."""
    size_bytes = path.stat().st_size
    name = path.name
    trace_from_name: Optional[str] = None
    segmenter: Optional[str] = None
    refinement: Optional[str] = None
    sigma: Optional[float] = None

    m_nemetyl = _LOG_NEMETYL_RE.match(name)
    if m_nemetyl:
        trace_from_name = m_nemetyl.group("trace")
        segmenter = m_nemetyl.group("segmenter")
        refinement = m_nemetyl.group("refinement")
        sig_raw = m_nemetyl.group("sigma")
        sigma = None if sig_raw == "na" else _safe_float(sig_raw)
    elif name.endswith(".log"):
        m_nemeftr_mode = _LOG_NEMEFTR_MODE_RE.match(name)
        if m_nemeftr_mode:
            trace_from_name = m_nemeftr_mode.group("trace")
        else:
            m = _LOG_NEW_RE.match(name)
            if m:
                trace_from_name = m.group("trace")
                refinement = m.group("refinement")
                sig_raw = m.group("sigma")
                sigma = None if sig_raw == "na" else _safe_float(sig_raw)
            else:
                trace_from_name = name[:-4]

    header_fields: Dict[str, str] = {}
    written_folders: List[str] = []
    status = "ok"
    error_excerpt: Optional[str] = None
    has_completion_marker = False
    last_nonempty_line: Optional[str] = None

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        in_header = False
        for idx, raw_line in enumerate(fh):
            line = raw_line.rstrip("\r\n")
            if line.strip():
                last_nonempty_line = line.strip()
            if idx == 0 and line.startswith("=== ") and line.endswith(" ==="):
                in_header = True
                continue
            if in_header:
                if line.startswith("==="):
                    in_header = False
                elif ":" in line:
                    k, v = line.split(":", 1)
                    header_fields[k.strip().lower()] = v.strip()
                continue
            if "Write report to " in line:
                has_completion_marker = True
                target = line.split("Write report to ", 1)[1].strip()
                if target:
                    written_folders.append(Path(target).name)
            if "Format Match Scores" in line:
                has_completion_marker = True
            for marker in (
                "Write message cluster statistics to ",
                "Write alignments to ",
                "Write performance statistics to ",
                "Write segment cluster statistics to ",
                "Write field type cluster elements to ",
                "Write semantic type hypotheses to ",
            ):
                if marker in line:
                    has_completion_marker = True
                    target = line.split(marker, 1)[1].strip().rstrip(".")
                    if target:
                        parent_name = Path(target).parent.name
                        if parent_name and parent_name not in written_folders:
                            written_folders.append(parent_name)
            if "Clustered cluster evaluation report written." in line or "Plot histograms..." in line:
                has_completion_marker = True
            if status == "ok" and _ERROR_LINE_RE.search(line):
                status = "error"
                error_excerpt = line[:240]

    if status == "ok" and not has_completion_marker:
        status = "incomplete"
        error_excerpt = (last_nonempty_line or "Log ended before writing report")[:240]

    header_trace = header_fields.get("trace")
    if header_trace:
        trace_stem = Path(header_trace).stem
    else:
        trace_stem = trace_from_name

    return {
        "name": name,
        "href": rel_href,
        "trace": trace_stem,
        "tracePath": header_trace,
        "segmenter": header_fields.get("segmenter") or segmenter,
        "refinement": header_fields.get("refinement") or refinement,
        "sigma": _safe_float(header_fields.get("sigma")) if "sigma" in header_fields else sigma,
        "layer": header_fields.get("layer"),
        "endian": header_fields.get("endian"),
        "started": header_fields.get("started"),
        "command": header_fields.get("command"),
        "writtenFolders": written_folders,
        "sizeBytes": size_bytes,
        "status": status,
        "errorExcerpt": error_excerpt,
    }


def _list_files_in_dir(directory: Path, output_dir: Path, exclude_names: Iterable[str] = ()) -> List[Dict[str, Any]]:
    excluded = set(exclude_names)
    files: List[Dict[str, Any]] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.name not in excluded:
            files.append(
                {
                    "name": entry.name,
                    "href": _to_href(entry, output_dir, is_dir=False),
                    "category": _file_category(entry.name),
                    "sizeBytes": entry.stat().st_size,
                }
            )
    return files


def _match_metadata_entry(
    entries: Sequence[Dict[str, Any]],
    sigma: Optional[float],
    refinement: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Find the best matching ``run-metadata.md`` entry for a given ``(sigma, refinement)``."""
    if not entries:
        return None

    # Exact match on both sigma and refinement
    exact_matches = [
        e
        for e in entries
        if (sigma is not None and e.get("parsedSigma") == sigma)
        and (refinement and refinement != "none" and e.get("parsedRefinement") == refinement)
    ]
    if exact_matches:
        return exact_matches[-1]

    # Fallback: match sigma only (common for raw runs or when -f wasn't explicitly passed)
    if sigma is not None:
        sigma_matches = [e for e in entries if e.get("parsedSigma") == sigma]
        if sigma_matches:
            return sigma_matches[-1]

    # Single metadata entry in trace folder
    if len(entries) == 1:
        return entries[0]

    return None


def _match_log_for_run(
    logs: Sequence[Dict[str, Any]],
    trace_name: str,
    run_folder_name: str,
    sigma: Optional[float],
    refinement: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Associate a run folder with its originating batch ``.log`` file."""
    # 1. Exact match via "Write report to .../<run_folder_name>"
    for log in logs:
        if run_folder_name in log.get("writtenFolders", ()):
            return log

    # 2. Match by (trace, refinement, sigma)
    for log in logs:
        if log.get("trace") != trace_name:
            continue
        if refinement and refinement != "none" and log.get("refinement") == refinement:
            if sigma is None or log.get("sigma") == sigma:
                return log

    # 3. Legacy single <trace>.log
    for log in logs:
        if log.get("name") == f"{trace_name}.log":
            return log

    return None


def _collect_runs_in_trace(
    batch_id: str,
    trace_dir: Path,
    output_dir: Path,
    batch_logs: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    trace_name = trace_dir.name
    trace_info = parse_trace_name(trace_name)
    meta_path = trace_dir / RUN_METADATA_FILENAME
    metadata_entries = parse_run_metadata(meta_path) if meta_path.is_file() else []
    meta_href = _to_href(meta_path, output_dir) if meta_path.is_file() else None

    run_records: List[Dict[str, Any]] = []
    clustering_runs: List[Dict[str, Any]] = []
    field_type_runs: List[Dict[str, Any]] = []
    incomplete_run_folders: List[Dict[str, Any]] = []
    for run_dir in sorted((p for p in trace_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
        score_path = run_dir / SCORE_STATS_FILENAME
        if not score_path.is_file():
            if _is_nemetyl_run_dir(run_dir):
                ts_match = _RUN_DIR_TS_RE.match(run_dir.name)
                ts_raw = ts_match.group("ts") if ts_match else None
                ts_iso = _parse_timestamp_compact(ts_raw)
                combined_path = run_dir / NEMETYL_COMBINED_STATS_FILENAME
                cluster_path = run_dir / NEMETYL_CLUSTER_STATS_FILENAME
                combined_rows = parse_nemetyl_combined_statistics(combined_path)
                precisions = [r["precision"] for r in combined_rows if r["precision"] is not None]
                recalls = [r["recall"] for r in combined_rows if r["recall"] is not None]
                clustering_runs.append(
                    {
                        "id": f"{batch_id}/{trace_name}/{run_dir.name}",
                        "batchId": batch_id,
                        "trace": trace_name,
                        "protocol": trace_info["protocol"],
                        "traceSize": trace_info["traceSize"],
                        "folderName": run_dir.name,
                        "href": _to_href(run_dir, output_dir, is_dir=True),
                        "timestamp": ts_iso,
                        "timestampRaw": ts_raw,
                        "combinedStatsHref": _to_href(combined_path, output_dir) if combined_path.is_file() else None,
                        "clusterStatsHref": _to_href(cluster_path, output_dir) if cluster_path.is_file() else None,
                        "stageCount": len(combined_rows),
                        "bestPrecision": max(precisions) if precisions else None,
                        "bestRecall": max(recalls) if recalls else None,
                        "rows": combined_rows,
                        "files": _list_files_in_dir(run_dir, output_dir),
                    }
                )
                continue
            if _is_nemeftr_run_dir(run_dir):
                ts_match = _RUN_DIR_TS_RE.match(run_dir.name)
                ts_raw = ts_match.group("ts") if ts_match else None
                ts_iso = _parse_timestamp_compact(ts_raw)
                combined_path = run_dir / NEMEFTR_COMBINED_STATS_FILENAME
                cluster_path = run_dir / NEMEFTR_CLUSTER_STATS_FILENAME
                combined_rows = parse_nemetyl_combined_statistics(combined_path)
                precisions = [r["precision"] for r in combined_rows if r["precision"] is not None]
                recalls = [r["recall"] for r in combined_rows if r["recall"] is not None]
                field_type_runs.append(
                    {
                        "id": f"{batch_id}/{trace_name}/{run_dir.name}",
                        "batchId": batch_id,
                        "trace": trace_name,
                        "protocol": trace_info["protocol"],
                        "traceSize": trace_info["traceSize"],
                        "folderName": run_dir.name,
                        "href": _to_href(run_dir, output_dir, is_dir=True),
                        "timestamp": ts_iso,
                        "timestampRaw": ts_raw,
                        "combinedStatsHref": _to_href(combined_path, output_dir) if combined_path.is_file() else None,
                        "clusterStatsHref": _to_href(cluster_path, output_dir) if cluster_path.is_file() else None,
                        "stageCount": len(combined_rows),
                        "bestPrecision": max(precisions) if precisions else None,
                        "bestRecall": max(recalls) if recalls else None,
                        "rows": combined_rows,
                        "files": _list_files_in_dir(run_dir, output_dir),
                    }
                )
                continue
            incomplete_run_folders.append(
                {
                    "name": run_dir.name,
                    "href": _to_href(run_dir, output_dir, is_dir=True),
                    "fileCount": sum(1 for c in run_dir.iterdir() if c.is_file()),
                }
            )
            continue
        score_rows = parse_score_statistics(score_path)
        if not score_rows:
            incomplete_run_folders.append(
                {
                    "name": run_dir.name,
                    "href": _to_href(run_dir, output_dir, is_dir=True),
                    "fileCount": sum(1 for c in run_dir.iterdir() if c.is_file()),
                }
            )
            continue

        ts_match = _RUN_DIR_TS_RE.match(run_dir.name)
        ts_raw = ts_match.group("ts") if ts_match else None
        ts_iso = _parse_timestamp_compact(ts_raw)

        subcluster_path = run_dir / SUBCLUSTER_OVERVIEW_FILENAME
        subclusters = parse_subcluster_overview(subcluster_path)
        if subclusters is not None:
            subclusters["href"] = _to_href(subcluster_path, output_dir)

        dt_overlay_path = run_dir / DATA_TYPE_OVERLAYS_FILENAME
        fn_overlay_path = run_dir / FIELD_NAME_OVERLAYS_FILENAME
        data_type_overlays = parse_data_type_overlays(dt_overlay_path)
        field_name_count = _count_csv_data_rows(fn_overlay_path)
        overlays: Optional[Dict[str, Any]] = None
        if data_type_overlays or fn_overlay_path.is_file():
            overlays = {
                "dataTypes": data_type_overlays or [],
                "fieldNamesCount": field_name_count,
                "dataTypesHref": _to_href(dt_overlay_path, output_dir) if dt_overlay_path.is_file() else None,
                "fieldNamesHref": _to_href(fn_overlay_path, output_dir) if fn_overlay_path.is_file() else None,
            }

        msg_count = _count_csv_data_rows(run_dir / FORMAT_MATCH_METRICS_FILENAME)
        run_files = _list_files_in_dir(run_dir, output_dir)

        for row_idx, srow in enumerate(score_rows):
            inf_info = parse_inference_name(srow["inference"])
            matched_log = _match_log_for_run(
                batch_logs,
                trace_name,
                run_dir.name,
                inf_info["sigma"],
                inf_info["refinement"],
            )
            matched_meta = _match_metadata_entry(
                metadata_entries,
                inf_info["sigma"],
                inf_info["refinement"]
                if inf_info["refinement"] != "none"
                else (matched_log.get("refinement") if matched_log else None),
            )
            run_id = f"{batch_id}/{trace_name}/{run_dir.name}"
            if len(score_rows) > 1:
                run_id += f"#{row_idx}"

            metrics = {
                "min": srow["min"],
                "mean": srow["mean"],
                "max": srow["max"],
                "median": srow["median"],
                "std": srow["std"],
                "exactCount": srow["exactCount"],
                "offByOneCount": srow["offByOneCount"],
                "offByMoreCount": srow["offByMoreCount"],
                "trueBoundCount": srow["trueBoundCount"],
                "totalMatches": srow["totalMatches"],
                "exactRate": srow["exactRate"],
                "scoreRuntime": srow["scoreRuntime"],
                "messageCount": msg_count,
            }

            run_records.append(
                {
                    "id": run_id,
                    "batchId": batch_id,
                    "trace": trace_name,
                    "protocol": trace_info["protocol"],
                    "traceSize": trace_info["traceSize"],
                    "folderName": run_dir.name,
                    "href": _to_href(run_dir, output_dir, is_dir=True),
                    "traceHref": _to_href(trace_dir, output_dir, is_dir=True),
                    "scoreCsvHref": _to_href(score_path, output_dir),
                    "inference": srow["inference"],
                    "tokenizer": inf_info["tokenizer"],
                    "endianness": inf_info["endianness"],
                    "sigma": inf_info["sigma"],
                    "stage": inf_info["stage"],
                    "refinement": inf_info["refinement"],
                    "timestamp": ts_iso,
                    "timestampRaw": ts_raw,
                    "metrics": metrics,
                    "rawComparison": None,
                    "subclusters": subclusters,
                    "overlays": overlays,
                    "metadata": {**(matched_meta or {}), "metadataHref": meta_href} if (matched_meta or meta_href) else None,
                    "logHref": matched_log["href"] if matched_log else None,
                    "logName": matched_log["name"] if matched_log else None,
                    "logStatus": matched_log["status"] if matched_log else None,
                    "files": run_files,
                }
            )

    # Link refined runs with their paired raw runs (same timestamp first, else same tokenizer+sigma)
    raw_by_ts: Dict[Tuple[Optional[str], Optional[float], str], Dict[str, Any]] = {}
    raw_by_sig: Dict[Tuple[Optional[float], str], Dict[str, Any]] = {}
    for rec in run_records:
        if rec["stage"] == "raw":
            raw_by_ts[(rec["timestampRaw"], rec["sigma"], rec["tokenizer"])] = rec
            raw_by_sig[(rec["sigma"], rec["tokenizer"])] = rec

    for rec in run_records:
        if rec["stage"] == "refined":
            paired_raw = raw_by_ts.get((rec["timestampRaw"], rec["sigma"], rec["tokenizer"]))
            if paired_raw is None:
                paired_raw = raw_by_sig.get((rec["sigma"], rec["tokenizer"]))
            if paired_raw is not None:
                ref_mean = rec["metrics"].get("mean")
                raw_mean = paired_raw["metrics"].get("mean")
                delta = (ref_mean - raw_mean) if (ref_mean is not None and raw_mean is not None) else None
                rec["rawComparison"] = {
                    "rawRunId": paired_raw["id"],
                    "rawFolderHref": paired_raw["href"],
                    "rawMean": raw_mean,
                    "deltaMean": delta,
                }

    refined_means = [
        r["metrics"]["mean"]
        for r in run_records
        if r["stage"] == "refined" and r["metrics"]["mean"] is not None
    ]
    raw_means = [
        r["metrics"]["mean"]
        for r in run_records
        if r["stage"] == "raw" and r["metrics"]["mean"] is not None
    ]
    all_means = [r["metrics"]["mean"] for r in run_records if r["metrics"]["mean"] is not None]

    best_refined_run = max(
        (r for r in run_records if r["stage"] == "refined" and r["metrics"]["mean"] is not None),
        key=lambda r: r["metrics"]["mean"],
        default=None,
    )

    trace_summary = {
        "name": trace_name,
        "protocol": trace_info["protocol"],
        "traceSize": trace_info["traceSize"],
        "href": _to_href(trace_dir, output_dir, is_dir=True),
        "metadataHref": meta_href,
        "metadataEntries": metadata_entries,
        "runCount": len(run_records),
        "refinedRunCount": sum(1 for r in run_records if r["stage"] == "refined"),
        "rawRunCount": sum(1 for r in run_records if r["stage"] == "raw"),
        "clusteringRunCount": len(clustering_runs),
        "clusteringRuns": clustering_runs,
        "fieldTypeRunCount": len(field_type_runs),
        "fieldTypeRuns": field_type_runs,
        "incompleteRunFolders": incomplete_run_folders,
        "bestRefinedMeanFms": max(refined_means) if refined_means else None,
        "bestRefinedInference": best_refined_run["inference"] if best_refined_run else None,
        "bestRefinedSigma": best_refined_run["sigma"] if best_refined_run else None,
        "bestRefinedRefinement": best_refined_run["refinement"] if best_refined_run else None,
        "avgRawMeanFms": statistics.mean(raw_means) if raw_means else None,
        "bestOverallMeanFms": max(all_means) if all_means else None,
    }
    return trace_summary, run_records


def _is_direct_trace_dir(directory: Path) -> bool:
    """Return True if ``directory`` directly contains run subdirectories with ``ScoreStatistics.csv``
    or NEMETYL clustering outputs rather than being a batch directory containing per-trace subdirectories."""
    if (directory / EXPERIMENT_ENV_FILENAME).is_file():
        return False
    for child in directory.iterdir():
        if child.is_dir() and (
            (child / SCORE_STATS_FILENAME).is_file()
            or _is_nemetyl_run_dir(child)
            or _is_nemeftr_run_dir(child)
        ):
            return True
    if (directory / RUN_METADATA_FILENAME).is_file():
        has_nested_trace = any(
            child.is_dir()
            and (
                (child / RUN_METADATA_FILENAME).is_file()
                or any(
                    grandchild.is_dir()
                    and (
                        (grandchild / SCORE_STATS_FILENAME).is_file()
                        or _is_nemetyl_run_dir(grandchild)
                        or _is_nemeftr_run_dir(grandchild)
                    )
                    for grandchild in child.iterdir()
                )
            )
            for child in directory.iterdir()
        )
        if not has_nested_trace:
            return True
    return False


def scan_reports(reports_dir: Path, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Scan ``reports_dir`` and collect structured batch, trace, run, and log data.

    Relative ``href`` paths are computed against ``output_dir`` (which defaults
    to ``reports_dir``, i.e. assuming the HTML file is written to
    ``<reports_dir>/index.html``).
    """
    reports_dir = reports_dir.resolve()
    base_dir = (output_dir or reports_dir).resolve()

    batches: List[Dict[str, Any]] = []
    all_runs: List[Dict[str, Any]] = []

    top_dirs = sorted(
        (p for p in reports_dir.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name,
    )

    for top_dir in top_dirs:
        if _is_direct_trace_dir(top_dir):
            # Ad-hoc trace folder directly inside reports/
            batch_logs: List[Dict[str, Any]] = []
            trace_summary, trace_runs = _collect_runs_in_trace(top_dir.name, top_dir, base_dir, batch_logs)
            if (
                not trace_runs
                and not trace_summary["clusteringRuns"]
                and not trace_summary["fieldTypeRuns"]
                and not trace_summary["metadataEntries"]
            ):
                continue
            traces = [trace_summary]
            batch_runs = trace_runs
            exp_env = None
            artifacts = _list_files_in_dir(top_dir, base_dir, exclude_names={RUN_METADATA_FILENAME})
            kind = "standalone-trace"
        else:
            # Standard batch directory: reports/<batch>/<trace>/<run>/
            batch_logs = [
                parse_log_file(lp, _to_href(lp, base_dir))
                for lp in sorted(top_dir.glob("*.log"), key=lambda p: p.name.lower())
            ]
            env_path = top_dir / EXPERIMENT_ENV_FILENAME
            exp_env = None
            if env_path.is_file():
                exp_env = parse_experiment_env(env_path)
                exp_env["href"] = _to_href(env_path, base_dir)

            artifacts = [
                f
                for f in _list_files_in_dir(top_dir, base_dir)
                if f["category"] != "log" and f["name"] != EXPERIMENT_ENV_FILENAME
            ]

            traces = []
            batch_runs = []
            for child in sorted((p for p in top_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
                trace_summary, trace_runs = _collect_runs_in_trace(top_dir.name, child, base_dir, batch_logs)
                if (
                    trace_runs
                    or trace_summary["clusteringRuns"]
                    or trace_summary["fieldTypeRuns"]
                    or trace_summary["metadataEntries"]
                    or trace_summary["incompleteRunFolders"]
                ):
                    traces.append(trace_summary)
                    batch_runs.extend(trace_runs)

            if not traces and not batch_logs and not artifacts and exp_env is None:
                continue
            kind = "batch"

        name_info = parse_batch_dir_name(top_dir.name)
        all_runs.extend(batch_runs)

        # Aggregate batch-level metadata and KPIs
        batch_clustering_runs = [cr for t in traces for cr in t["clusteringRuns"]]
        batch_field_type_runs = [fr for t in traces for fr in t["fieldTypeRuns"]]
        timestamps = sorted(
            [r["timestamp"] for r in batch_runs if r["timestamp"]]
            + [cr["timestamp"] for cr in batch_clustering_runs if cr["timestamp"]]
            + [fr["timestamp"] for fr in batch_field_type_runs if fr["timestamp"]]
        )
        log_starts = sorted(l["started"] for l in batch_logs if l.get("started"))
        all_ts = sorted(set(timestamps + log_starts))

        git_commits_full = sorted(
            {
                entry["gitCommit"]
                for t in traces
                for entry in t["metadataEntries"]
                if entry.get("gitCommit")
            }
        )
        hosts = sorted(
            {
                entry["host"]
                for t in traces
                for entry in t["metadataEntries"]
                if entry.get("host")
            }
        )
        total_script_runtime = sum(
            entry["scriptRuntimeSec"]
            for t in traces
            for entry in t["metadataEntries"]
            if entry.get("scriptRuntimeSec") is not None
        )

        refined_runs = [r for r in batch_runs if r["stage"] == "refined"]
        raw_runs = [r for r in batch_runs if r["stage"] == "raw"]
        refined_means = [r["metrics"]["mean"] for r in refined_runs if r["metrics"]["mean"] is not None]
        raw_means = [r["metrics"]["mean"] for r in raw_runs if r["metrics"]["mean"] is not None]
        deltas = [
            r["rawComparison"]["deltaMean"]
            for r in refined_runs
            if r.get("rawComparison") and r["rawComparison"].get("deltaMean") is not None
        ]

        eval_pool = refined_runs if refined_runs else batch_runs
        best_run = max(
            (r for r in eval_pool if r["metrics"]["mean"] is not None),
            key=lambda r: r["metrics"]["mean"],
            default=None,
        )
        worst_run = min(
            (r for r in eval_pool if r["metrics"]["mean"] is not None),
            key=lambda r: r["metrics"]["mean"],
            default=None,
        )

        batch_sigmas = sorted({r["sigma"] for r in batch_runs if r["sigma"] is not None})
        batch_refinements = sorted(
            {r["refinement"] for r in batch_runs if r["refinement"] and r["refinement"] != "none"}
        )
        batch_protocols = sorted({t["protocol"] for t in traces})

        batches.append(
            {
                "id": top_dir.name,
                "name": top_dir.name,
                "href": _to_href(top_dir, base_dir, is_dir=True),
                "kind": kind,
                "prefix": name_info["prefix"],
                "sequenceNumber": name_info["sequenceNumber"],
                "batchKind": name_info["batchKind"],
                "gitCommit": name_info["gitCommit"],
                "gitCommitsFull": git_commits_full,
                "hosts": hosts,
                "timeRange": {
                    "start": all_ts[0] if all_ts else None,
                    "end": all_ts[-1] if all_ts else None,
                },
                "experimentEnv": exp_env,
                "artifacts": artifacts,
                "logs": batch_logs,
                "protocols": batch_protocols,
                "sigmas": batch_sigmas,
                "refinements": batch_refinements,
                "stats": {
                    "traceCount": len(traces),
                    "runCount": len(batch_runs),
                    "clusteringRunCount": len(batch_clustering_runs),
                    "fieldTypeRunCount": len(batch_field_type_runs),
                    "refinedRunCount": len(refined_runs),
                    "rawRunCount": len(raw_runs),
                    "logCount": len(batch_logs),
                    "errorLogCount": sum(1 for l in batch_logs if l["status"] == "error"),
                    "incompleteLogCount": sum(1 for l in batch_logs if l["status"] == "incomplete"),
                    "avgRefinedMeanFms": statistics.mean(refined_means) if refined_means else None,
                    "medianRefinedMeanFms": statistics.median(refined_means) if refined_means else None,
                    "avgRawMeanFms": statistics.mean(raw_means) if raw_means else None,
                    "avgDeltaMeanFms": statistics.mean(deltas) if deltas else None,
                    "bestRun": (
                        {
                            "trace": best_run["trace"],
                            "inference": best_run["inference"],
                            "mean": best_run["metrics"]["mean"],
                            "href": best_run["href"],
                        }
                        if best_run
                        else None
                    ),
                    "worstRun": (
                        {
                            "trace": worst_run["trace"],
                            "inference": worst_run["inference"],
                            "mean": worst_run["metrics"]["mean"],
                            "href": worst_run["href"],
                        }
                        if worst_run
                        else None
                    ),
                    "totalExact": sum(r["metrics"]["exactCount"] for r in eval_pool),
                    "totalOffByOne": sum(r["metrics"]["offByOneCount"] for r in eval_pool),
                    "totalOffByMore": sum(r["metrics"]["offByMoreCount"] for r in eval_pool),
                    "totalScriptRuntimeSec": round(total_script_runtime, 3) if total_script_runtime > 0 else None,
                },
                "traces": traces,
            }
        )

    # Order batches newest / highest sequence number first
    batches.sort(
        key=lambda b: (
            b["sequenceNumber"] is not None,
            b["sequenceNumber"] if b["sequenceNumber"] is not None else -1,
            b["name"],
        ),
        reverse=True,
    )

    all_refined = [r for r in all_runs if r["stage"] == "refined"]
    all_refined_means = [r["metrics"]["mean"] for r in all_refined if r["metrics"]["mean"] is not None]
    all_means = [r["metrics"]["mean"] for r in all_runs if r["metrics"]["mean"] is not None]

    summary = {
        "batchCount": len(batches),
        "traceCount": sum(b["stats"]["traceCount"] for b in batches),
        "uniqueTraces": len({r["trace"] for r in all_runs}),
        "runCount": len(all_runs),
        "clusteringRunCount": sum(b["stats"]["clusteringRunCount"] for b in batches),
        "fieldTypeRunCount": sum(b["stats"]["fieldTypeRunCount"] for b in batches),
        "refinedRunCount": len(all_refined),
        "rawRunCount": sum(1 for r in all_runs if r["stage"] == "raw"),
        "logCount": sum(b["stats"]["logCount"] for b in batches),
        "errorLogCount": sum(b["stats"]["errorLogCount"] for b in batches),
        "incompleteLogCount": sum(b["stats"]["incompleteLogCount"] for b in batches),
        "bestMeanFms": max(all_means) if all_means else None,
        "avgRefinedMeanFms": statistics.mean(all_refined_means) if all_refined_means else None,
        "protocols": sorted({r["protocol"] for r in all_runs}),
        "refinements": sorted({r["refinement"] for r in all_runs if r["refinement"] and r["refinement"] != "none"}),
        "sigmas": sorted({r["sigma"] for r in all_runs if r["sigma"] is not None}),
        "traceSizes": sorted({r["traceSize"] for r in all_runs if r["traceSize"] is not None}),
    }

    return {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reportsDir": reports_dir.name,
        "summary": summary,
        "batches": batches,
        "runs": all_runs,
    }


def _json_for_script_tag(data: Any) -> str:
    """Serialize ``data`` to JSON safely embeddable inside an HTML ``<script>`` tag."""
    dumped = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (
        dumped.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEMESYS Evaluation Reports Overview</title>
<style>
:root {
  --bg: #f6f8fb;
  --surface: #ffffff;
  --surface-alt: #f0f4f9;
  --border: #dce3ec;
  --text: #16202a;
  --text-muted: #5a6a7d;
  --accent: #1d5fd1;
  --accent-soft: #e8f0fe;
  --accent-hover: #1749a6;
  --good: #16803c;
  --good-bg: #e7f6ec;
  --mid: #b45309;
  --mid-bg: #fef3c7;
  --bad: #b91c1c;
  --bad-bg: #fee2e2;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
}
[data-theme="dark"] {
  --bg: #0e141b;
  --surface: #151d27;
  --surface-alt: #1b2532;
  --border: #273446;
  --text: #e6edf5;
  --text-muted: #93a4b8;
  --accent: #5b9bff;
  --accent-soft: #1a2d4a;
  --accent-hover: #82b4ff;
  --good: #4ade80;
  --good-bg: #133122;
  --mid: #fbbf24;
  --mid-bg: #362912;
  --bad: #f87171;
  --bad-bg: #3c181a;
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.5;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; color: var(--accent-hover); }
code, .mono { font-family: var(--mono); font-size: 12px; }

.topbar {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 30;
  box-shadow: var(--shadow);
}
.topbar-inner {
  max-width: 1480px;
  margin: 0 auto;
  padding: 12px 20px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 12px;
}
.brand-badge {
  width: 34px;
  height: 34px;
  border-radius: 8px;
  background: var(--accent);
  color: #fff;
  font-weight: 700;
  display: grid;
  place-items: center;
  font-size: 15px;
  letter-spacing: -0.5px;
}
.brand h1 { margin: 0; font-size: 17px; font-weight: 700; }
.brand .subtitle { font-size: 12px; color: var(--text-muted); }
.topbar-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }

.nav-tabs {
  display: flex;
  gap: 4px;
  background: var(--surface-alt);
  padding: 4px;
  border-radius: 8px;
  border: 1px solid var(--border);
}
.nav-tab {
  border: none;
  background: transparent;
  color: var(--text-muted);
  font-size: 13px;
  font-weight: 600;
  padding: 6px 13px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
}
.nav-tab:hover { color: var(--text); }
.nav-tab.active {
  background: var(--surface);
  color: var(--accent);
  box-shadow: var(--shadow);
}
.btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  padding: 6px 11px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.btn:hover { background: var(--surface-alt); }
.btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
}
.btn-primary:hover { background: var(--accent-hover); color: #fff; }

.container {
  max-width: 1480px;
  margin: 0 auto;
  padding: 20px;
}

/* KPI Strip */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  box-shadow: var(--shadow);
}
.kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); font-weight: 600; }
.kpi-value { font-size: 24px; font-weight: 700; margin-top: 4px; letter-spacing: -0.5px; }
.kpi-sub { font-size: 12px; color: var(--text-muted); margin-top: 2px; }

/* Cards & Panels */
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
  overflow: hidden;
}
.panel-header {
  padding: 14px 18px;
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  background: var(--surface);
}
.panel-title { font-size: 15px; font-weight: 700; margin: 0; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.panel-body { padding: 16px 18px; }

/* Badges & Chips */
.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid transparent;
  white-space: nowrap;
}
.badge-accent { background: var(--accent-soft); color: var(--accent); }
.badge-neutral { background: var(--surface-alt); color: var(--text-muted); border-color: var(--border); }
.badge-good { background: var(--good-bg); color: var(--good); }
.badge-mid { background: var(--mid-bg); color: var(--mid); }
.badge-bad { background: var(--bad-bg); color: var(--bad); }

.chip-list { display: flex; flex-wrap: wrap; gap: 6px; }
.file-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 9px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  font-size: 12px;
  font-family: var(--mono);
  transition: border-color 0.15s, background 0.15s;
}
.file-chip:hover { border-color: var(--accent); background: var(--accent-soft); text-decoration: none; }
.file-chip .size { color: var(--text-muted); font-size: 11px; }

/* Batch Cards */
.batch-meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 18px;
  margin-bottom: 14px;
  padding: 12px 14px;
  background: var(--surface-alt);
  border-radius: 8px;
  border: 1px solid var(--border);
}
.meta-item .meta-k { font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.4px; }
.meta-item .meta-v { font-size: 13px; font-weight: 500; word-break: break-word; }

.batch-stats-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.mini-stat {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  background: var(--surface);
}
.mini-stat .k { font-size: 11px; color: var(--text-muted); }
.mini-stat .v { font-size: 17px; font-weight: 700; margin-top: 2px; }
.mini-stat .s { font-size: 11px; color: var(--text-muted); }

/* Filters */
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: end;
  padding: 14px 16px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  margin-bottom: 14px;
  box-shadow: var(--shadow);
}
.filter-group { display: flex; flex-direction: column; gap: 4px; min-width: 130px; }
.filter-group.grow { flex: 1 1 220px; }
.filter-group label { font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; }
.filter-group input, .filter-group select {
  padding: 6px 9px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  font-size: 13px;
}
.filter-group input:focus, .filter-group select:focus {
  outline: 2px solid var(--accent);
  border-color: var(--accent);
}

/* Tables */
.table-wrap { overflow-x: auto; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
th, td {
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: middle;
}
th {
  background: var(--surface-alt);
  color: var(--text-muted);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.4px;
  font-weight: 700;
  white-space: nowrap;
  user-select: none;
}
th.sortable { cursor: pointer; }
th.sortable:hover { color: var(--accent); }
th.sort-asc::after { content: " ▲"; color: var(--accent); }
th.sort-desc::after { content: " ▼"; color: var(--accent); }
tr.clickable-row { cursor: pointer; }
tr.clickable-row:hover td { background: var(--surface-alt); }
tr.detail-row td {
  background: var(--surface-alt);
  padding: 14px 18px;
}
.num { text-align: right; font-variant-numeric: tabular-nums; }

/* Visual FMS Bar & Match Breakdown */
.score-cell { display: flex; align-items: center; gap: 8px; justify-content: flex-end; min-width: 130px; }
.bar-track {
  width: 64px;
  height: 7px;
  border-radius: 99px;
  background: var(--border);
  overflow: hidden;
  flex-shrink: 0;
}
.bar-fill { height: 100%; border-radius: 99px; }
.match-bar {
  display: flex;
  width: 80px;
  height: 7px;
  border-radius: 99px;
  overflow: hidden;
  background: var(--border);
}
.match-exact { background: #16a34a; }
.match-off1 { background: #f59e0b; }
.match-offm { background: #dc2626; }

/* Details Drawer Inside Table */
.detail-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 14px;
}
.detail-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}
.detail-box h4 {
  margin: 0 0 8px 0;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.4px;
  color: var(--text-muted);
}
.kv-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.kv-table td { border-bottom: 1px dashed var(--border); padding: 4px 6px; vertical-align: top; }
.kv-table td:first-child { color: var(--text-muted); width: 135px; white-space: nowrap; }
.kv-table tr:last-child td { border-bottom: none; }

/* Charts & Heatmap */
.chart-controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.svg-wrap { overflow-x: auto; padding: 8px 0; }
.heatmap-table th, .heatmap-table td { text-align: center; padding: 6px 8px; }
.heatmap-table td:first-child, .heatmap-table th:first-child { text-align: left; position: sticky; left: 0; background: var(--surface); z-index: 2; }
.heat-cell {
  border-radius: 5px;
  padding: 4px 7px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  display: inline-block;
  min-width: 58px;
  cursor: pointer;
}
.heat-cell:hover { outline: 2px solid var(--accent); }

details summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--accent);
  user-select: none;
  padding: 4px 0;
}
pre.env-block {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 10px 12px;
  overflow-x: auto;
  margin: 6px 0 0 0;
  font-family: var(--mono);
  font-size: 12px;
}

.empty-state {
  text-align: center;
  padding: 42px 20px;
  color: var(--text-muted);
}
.section-hidden { display: none; }
.delta-pos { color: var(--good); font-weight: 600; font-size: 11px; }
.delta-neg { color: var(--bad); font-weight: 600; font-size: 11px; }
.footer {
  max-width: 1480px;
  margin: 12px auto 32px;
  padding: 0 20px;
  color: var(--text-muted);
  font-size: 12px;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-badge">NM</div>
      <div>
        <h1>NEMESYS Reports Overview</h1>
        <div class="subtitle" id="header-subtitle">Loading reports…</div>
      </div>
    </div>
    <nav class="nav-tabs" role="tablist">
      <button class="nav-tab active" data-tab="batches">Batches</button>
      <button class="nav-tab" data-tab="runs">Runs &amp; Metrics</button>
      <button class="nav-tab" data-tab="charts">Charts &amp; Matrix</button>
      <button class="nav-tab" data-tab="logs">Logs &amp; Provenance</button>
    </nav>
    <div class="topbar-actions">
      <button class="btn" id="btn-theme" title="Toggle light/dark theme">Theme</button>
    </div>
  </div>
</header>

<main class="container">
  <section class="kpi-grid" id="kpi-strip"></section>

  <!-- TAB 1: BATCHES -->
  <section id="tab-batches">
    <div id="batches-container"></div>
  </section>

  <!-- TAB 2: RUNS & METRICS -->
  <section id="tab-runs" class="section-hidden">
    <div class="filter-bar">
      <div class="filter-group grow">
        <label for="f-search">Search</label>
        <input id="f-search" type="search" placeholder="Trace, batch, inference, commit, host, command…">
      </div>
      <div class="filter-group">
        <label for="f-batch">Batch</label>
        <select id="f-batch"><option value="">All batches</option></select>
      </div>
      <div class="filter-group">
        <label for="f-protocol">Protocol</label>
        <select id="f-protocol"><option value="">All protocols</option></select>
      </div>
      <div class="filter-group">
        <label for="f-stage">Stage</label>
        <select id="f-stage">
          <option value="refined">Refined only</option>
          <option value="">All (Raw + Refined)</option>
          <option value="raw">Raw only</option>
        </select>
      </div>
      <div class="filter-group">
        <label for="f-refinement">Refinement</label>
        <select id="f-refinement"><option value="">All methods</option></select>
      </div>
      <div class="filter-group">
        <label for="f-sigma">Sigma (σ)</label>
        <select id="f-sigma"><option value="">All sigmas</option></select>
      </div>
      <div class="filter-group">
        <label for="f-size">Trace Size</label>
        <select id="f-size"><option value="">All sizes</option></select>
      </div>
      <div class="filter-group" style="min-width:auto;">
        <label>&nbsp;</label>
        <div style="display:flex;gap:6px;">
          <button class="btn" id="btn-reset-filters">Reset</button>
          <button class="btn btn-primary" id="btn-export-csv">Export CSV</button>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">
          Evaluation Runs
          <span class="badge badge-neutral" id="runs-count-badge">0</span>
        </div>
        <div style="font-size:12px;color:var(--text-muted);" id="runs-summary-inline"></div>
      </div>
      <div class="table-wrap">
        <table id="runs-table">
          <thead>
            <tr>
              <th class="sortable" data-sort="batchId">Batch</th>
              <th class="sortable" data-sort="trace">Trace</th>
              <th class="sortable" data-sort="stage">Stage / Method</th>
              <th class="sortable num" data-sort="sigma">σ</th>
              <th class="sortable num" data-sort="mean">Mean FMS</th>
              <th class="sortable num" data-sort="deltaMean">Δ vs Raw</th>
              <th class="sortable num" data-sort="median">Median</th>
              <th class="sortable num" data-sort="min">Min – Max</th>
              <th class="sortable num" data-sort="std">Std</th>
              <th class="sortable num" data-sort="exactRate">Matches (Exact / ±1 / &gt;1)</th>
              <th class="sortable num" data-sort="runtime">Runtime</th>
              <th>Raw Links</th>
            </tr>
          </thead>
          <tbody id="runs-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: CHARTS & MATRIX -->
  <section id="tab-charts" class="section-hidden">
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">Visual FMS Comparison</div>
        <div class="chart-controls">
          <select id="chart-mode" class="btn">
            <option value="by-trace">Best Refined FMS by Trace &amp; Batch</option>
            <option value="sigma-sweep">Sigma (σ) Sweep by Protocol</option>
            <option value="refinement-compare">Raw vs. Refinement Methods</option>
          </select>
          <select id="chart-batch" class="btn"><option value="">All batches</option></select>
          <select id="chart-metric" class="btn">
            <option value="mean">Mean FMS</option>
            <option value="median">Median FMS</option>
            <option value="exactRate">Exact Match Rate</option>
            <option value="max">Max FMS</option>
            <option value="min">Min FMS</option>
          </select>
        </div>
      </div>
      <div class="panel-body">
        <div class="svg-wrap" id="chart-container"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">Batch × Trace Heatmap (Best Refined Mean FMS)</div>
        <span style="font-size:12px;color:var(--text-muted);">Click any cell to inspect those runs</span>
      </div>
      <div class="table-wrap" id="heatmap-container"></div>
    </div>
  </section>

  <!-- TAB 4: LOGS & PROVENANCE -->
  <section id="tab-logs" class="section-hidden">
    <div class="filter-bar">
      <div class="filter-group grow">
        <label for="log-search">Search Logs</label>
        <input id="log-search" type="search" placeholder="Filter by trace, batch, refinement, command, error…">
      </div>
      <div class="filter-group">
        <label for="log-batch">Batch</label>
        <select id="log-batch"><option value="">All batches</option></select>
      </div>
      <div class="filter-group">
        <label for="log-status">Status</label>
        <select id="log-status">
          <option value="">All statuses</option>
          <option value="ok">OK only</option>
          <option value="incomplete">Incomplete only</option>
          <option value="error">Errors only</option>
        </select>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">Execution Logs <span class="badge badge-neutral" id="logs-count-badge">0</span></div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Batch</th>
              <th>Log File</th>
              <th>Trace</th>
              <th>Method</th>
              <th class="num">σ</th>
              <th>Endian / Layer</th>
              <th>Started (UTC)</th>
              <th class="num">Size</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody id="logs-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<footer class="footer">
  <div>Generated by <code>batch/report-overview.py</code> — links point directly to local raw report folders and files.</div>
  <div id="footer-meta"></div>
</footer>

<script id="report-data" type="application/json">__REPORT_DATA_JSON__</script>
<script>
(() => {
  "use strict";
  const DATA = JSON.parse(document.getElementById("report-data").textContent);

  const state = {
    activeTab: "batches",
    sortKey: "mean",
    sortDir: "desc",
    expandedRunIds: new Set(),
    filters: {
      search: "",
      batch: "",
      protocol: "",
      stage: "refined",
      refinement: "",
      sigma: "",
      size: "",
    },
    logFilters: {
      search: "",
      batch: "",
      status: "",
    },
  };

  // --- Utilities ---
  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(digits);
  }

  function numOr(v, fallback) {
    return v === null || v === undefined ? fallback : v;
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return (Number(v) * 100).toFixed(1) + "%";
  }

  function fmtBytes(b) {
    if (b === null || b === undefined) return "";
    if (b < 1024) return b + " B";
    if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
    return (b / 1048576).toFixed(1) + " MB";
  }

  function fmtSec(sec) {
    if (sec === null || sec === undefined || Number.isNaN(sec) || sec < 0) return "—";
    if (sec < 60) return sec.toFixed(1) + " s";
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return m + "m " + s + "s";
  }

  function fmtTs(iso) {
    if (!iso) return "—";
    return iso.replace("T", " ").replace("Z", " UTC");
  }

  function scoreColor(val) {
    if (val === null || val === undefined) return "#94a3b8";
    if (val >= 0.75) return "#16a34a";
    if (val >= 0.55) return "#ca8a04";
    return "#dc2626";
  }

  function scoreBadgeClass(val) {
    if (val === null || val === undefined) return "badge-neutral";
    if (val >= 0.75) return "badge-good";
    if (val >= 0.55) return "badge-mid";
    return "badge-bad";
  }

  function heatBg(val) {
    if (val === null || val === undefined) return "transparent";
    const clamped = Math.max(0, Math.min(1, val));
    const hue = Math.round(clamped * 130); // 0=red -> 130=green
    return `hsla(${hue}, 70%, 46%, 0.22)`;
  }

  function renderMatchBar(exact, off1, offm) {
    const total = (exact || 0) + (off1 || 0) + (offm || 0);
    if (!total) return '<span style="color:var(--text-muted)">—</span>';
    const pE = (exact / total) * 100;
    const p1 = (off1 / total) * 100;
    const pM = (offm / total) * 100;
    return `
      <div style="display:flex;align-items:center;gap:8px;justify-content:flex-end;">
        <div class="match-bar" title="Exact: ${exact}, Off-by-1: ${off1}, Off-by-more: ${offm}">
          <div class="match-exact" style="width:${pE.toFixed(1)}%"></div>
          <div class="match-off1" style="width:${p1.toFixed(1)}%"></div>
          <div class="match-offm" style="width:${pM.toFixed(1)}%"></div>
        </div>
        <span class="mono" title="Exact / Off-by-1 / Off-by-more">${fmtPct(exact / total)}</span>
      </div>`;
  }

  // --- Theme ---
  const savedTheme = localStorage.getItem("nemesys-overview-theme");
  if (savedTheme === "dark") document.documentElement.setAttribute("data-theme", "dark");
  document.getElementById("btn-theme").addEventListener("click", () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const next = isDark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("nemesys-overview-theme", next);
    if (state.activeTab === "charts") renderCharts();
  });

  // --- Tabs ---
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    ["batches", "runs", "charts", "logs"].forEach((t) => {
      document.getElementById("tab-" + t).classList.toggle("section-hidden", t !== tabName);
    });
    if (tabName === "charts") {
      renderCharts();
      renderHeatmap();
    } else if (tabName === "runs") {
      renderRunsTable();
    } else if (tabName === "logs") {
      renderLogsTable();
    }
  }
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // --- Header & KPIs ---
  function renderHeaderAndKpis() {
    const s = DATA.summary;
    document.getElementById("header-subtitle").textContent =
      `Source: ${DATA.reportsDir}/ · ${s.batchCount} batch(es) · ${s.runCount} evaluation run(s) · Generated ${fmtTs(DATA.generatedAt)}`;
    document.getElementById("footer-meta").textContent = `Generated ${fmtTs(DATA.generatedAt)}`;

    const logClass = s.errorLogCount > 0 ? "badge-bad" : (s.incompleteLogCount > 0 ? "badge-mid" : "badge-good");
    const logLabel = s.errorLogCount > 0
      ? `${s.errorLogCount} error(s)`
      : (s.incompleteLogCount > 0 ? `${s.incompleteLogCount} incomplete` : "All OK");

    document.getElementById("kpi-strip").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Report Batches</div>
        <div class="kpi-value">${s.batchCount}</div>
        <div class="kpi-sub">${s.protocols.length} protocol(s): ${esc(s.protocols.join(", ")) || "—"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Evaluated Traces</div>
        <div class="kpi-value">${s.traceCount}</div>
        <div class="kpi-sub">${s.uniqueTraces} unique trace(s)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Evaluation Runs</div>
        <div class="kpi-value">${s.runCount}</div>
        <div class="kpi-sub">${s.refinedRunCount} refined · ${s.rawRunCount} raw</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Avg Refined Mean FMS</div>
        <div class="kpi-value" style="color:${scoreColor(s.avgRefinedMeanFms)}">${fmtNum(s.avgRefinedMeanFms)}</div>
        <div class="kpi-sub">Best single run: <strong>${fmtNum(s.bestMeanFms)}</strong></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Refinement / Sigma Space</div>
        <div class="kpi-value">${s.refinements.length} × ${s.sigmas.length}</div>
        <div class="kpi-sub">σ: ${esc(s.sigmas.join(", ")) || "—"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Execution Logs</div>
        <div class="kpi-value">${s.logCount}</div>
        <div class="kpi-sub"><span class="badge ${logClass}">${logLabel}</span></div>
      </div>
    `;
  }

  // --- Populate Filter Dropdowns ---
  function populateSelect(id, options, formatter = (x) => x) {
    const sel = document.getElementById(id);
    const first = sel.options[0];
    sel.innerHTML = "";
    sel.appendChild(first);
    options.forEach((opt) => {
      const o = document.createElement("option");
      o.value = String(opt);
      o.textContent = formatter(opt);
      sel.appendChild(o);
    });
  }

  function initFilterOptions() {
    const batchIds = DATA.batches.map((b) => b.id);
    populateSelect("f-batch", batchIds);
    populateSelect("chart-batch", batchIds);
    populateSelect("log-batch", batchIds);
    populateSelect("f-protocol", DATA.summary.protocols, (p) => p.toUpperCase());
    populateSelect("f-refinement", DATA.summary.refinements);
    populateSelect("f-sigma", DATA.summary.sigmas, (s) => "σ = " + s);
    populateSelect("f-size", DATA.summary.traceSizes, (n) => n + " msgs");
  }

  // --- Tab 1: Batches ---
  function renderBatches() {
    const container = document.getElementById("batches-container");
    if (!DATA.batches.length) {
      container.innerHTML = `<div class="panel"><div class="empty-state">No evaluation reports found in <code>${esc(DATA.reportsDir)}</code>.</div></div>`;
      return;
    }

    container.innerHTML = DATA.batches.map((b) => {
      const env = b.experimentEnv;
      const st = b.stats;
      const deltaStr = st.avgDeltaMeanFms !== null && st.avgDeltaMeanFms !== undefined
        ? `<span class="${st.avgDeltaMeanFms >= 0 ? "delta-pos" : "delta-neg"}">${st.avgDeltaMeanFms >= 0 ? "+" : ""}${fmtNum(st.avgDeltaMeanFms)} vs raw</span>`
        : `<span class="s">raw baseline: ${fmtNum(st.avgRawMeanFms)}</span>`;

      const timeRangeText = b.timeRange.start
        ? (b.timeRange.start === b.timeRange.end
            ? fmtTs(b.timeRange.start)
            : `${fmtTs(b.timeRange.start)} → ${fmtTs(b.timeRange.end)}`)
        : "—";

      const logBadge = st.errorLogCount > 0
        ? `<span class="badge badge-bad">${st.errorLogCount} error log(s)</span>`
        : (st.incompleteLogCount > 0
            ? `<span class="badge badge-mid">${st.logCount - st.incompleteLogCount}/${st.logCount} OK · ${st.incompleteLogCount} incomplete</span>`
            : `<span class="badge badge-good">${st.logCount} log(s) OK</span>`);

      const commitChips = b.gitCommitsFull.length
        ? b.gitCommitsFull.map((c) => `<code>${esc(c)}</code>`).join("<br>")
        : (b.gitCommit ? `<code>${esc(b.gitCommit)}</code>` : "—");

      const artifactChips = [
        ...(env ? [`<a class="file-chip" href="${esc(env.href)}" target="_blank">⚙ experiment.env</a>`] : []),
        ...b.artifacts.map((a) => `<a class="file-chip" href="${esc(a.href)}" target="_blank">${esc(a.name)} <span class="size">${fmtBytes(a.sizeBytes)}</span></a>`),
      ].join("");

      const traceRows = b.traces.map((t) => {
        const incCount = (t.incompleteRunFolders || []).length;
        const bestLabel = t.bestRefinedMeanFms !== null
          ? `<span class="badge ${scoreBadgeClass(t.bestRefinedMeanFms)}">${fmtNum(t.bestRefinedMeanFms)}</span>`
          : (t.bestOverallMeanFms !== null
              ? `<span class="badge ${scoreBadgeClass(t.bestOverallMeanFms)}">${fmtNum(t.bestOverallMeanFms)}</span>`
              : `<span class="badge badge-mid">incomplete (${incCount})</span>`);
        const bestCfg = t.bestRefinedRefinement
          ? `<code>${esc(t.bestRefinedRefinement)}</code> · σ=${esc(t.bestRefinedSigma)}`
          : "—";
        const metaLink = t.metadataHref
          ? `<a href="${esc(t.metadataHref)}" target="_blank">run-metadata.md</a> (${t.metadataEntries.length})`
          : `<span style="color:var(--text-muted)">none</span>`;
        const actionBtn = t.runCount > 0
          ? `<button class="btn js-filter-trace" data-batch="${esc(b.id)}" data-trace="${esc(t.name)}">Inspect runs</button>`
          : `<a class="btn" href="${esc(t.href)}" target="_blank">Open folder</a>`;
        return `
          <tr>
            <td>
              <span class="badge badge-neutral">${esc(t.protocol.toUpperCase())}</span>
              <a href="${esc(t.href)}" target="_blank" class="mono" style="margin-left:6px;">${esc(t.name)}</a>
            </td>
            <td class="num">${t.runCount} <span style="color:var(--text-muted);font-size:11px;">(${t.refinedRunCount}R/${t.rawRunCount}B${incCount ? `/${incCount} inc` : ""})</span></td>
            <td class="num">${bestLabel}</td>
            <td>${bestCfg}</td>
            <td class="num">${fmtNum(t.avgRawMeanFms)}</td>
            <td>${metaLink}</td>
            <td>${actionBtn}</td>
          </tr>`;
      }).join("");

      return `
      <article class="panel">
        <div class="panel-header">
          <div class="panel-title">
            <a href="${esc(b.href)}" target="_blank" class="mono" style="font-size:15px;">📁 ${esc(b.name)}</a>
            ${b.gitCommit ? `<span class="badge badge-accent">git:${esc(b.gitCommit)}</span>` : ""}
            ${b.kind !== "batch" ? `<span class="badge badge-neutral">${esc(b.kind)}</span>` : ""}
            ${logBadge}
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn" href="${esc(b.href)}" target="_blank">Open Folder</a>
            <button class="btn btn-primary js-filter-batch" data-batch="${esc(b.id)}">View ${st.runCount} Runs →</button>
          </div>
        </div>
        <div class="panel-body">
          ${env && env.description ? `<p style="margin:0 0 12px 0;font-size:14px;"><strong>${esc(env.description)}</strong>${env.comments.length ? ` <span style="color:var(--text-muted);">(${esc(env.comments.join(" · "))})</span>` : ""}</p>` : ""}

          <div class="batch-meta-grid">
            <div class="meta-item">
              <div class="meta-k">Time Window (UTC)</div>
              <div class="meta-v">${esc(timeRangeText)}</div>
            </div>
            <div class="meta-item">
              <div class="meta-k">Git Commit(s) &amp; Branch</div>
              <div class="meta-v">${commitChips}</div>
            </div>
            <div class="meta-item">
              <div class="meta-k">Host(s) &amp; Recorded Script Time</div>
              <div class="meta-v">${esc(b.hosts.join(", ") || "—")} · ${fmtSec(st.totalScriptRuntimeSec)}</div>
            </div>
            <div class="meta-item">
              <div class="meta-k">Parameters (Sigmas / Refinements)</div>
              <div class="meta-v">
                σ: <code>${esc((env && env.sigmas.length ? env.sigmas : b.sigmas).join(", ") || "—")}</code><br>
                ref: <code>${esc((env && env.refines.length ? env.refines : b.refinements).join(", ") || "—")}</code>
              </div>
            </div>
            ${env && env.input.length ? `
            <div class="meta-item">
              <div class="meta-k">Configured Input Pattern(s)</div>
              <div class="meta-v"><code>${esc(env.input.join(" "))}</code></div>
            </div>` : ""}
          </div>

          <div class="batch-stats-strip">
            <div class="mini-stat">
              <div class="k">Avg Refined Mean FMS</div>
              <div class="v" style="color:${scoreColor(st.avgRefinedMeanFms)}">${fmtNum(st.avgRefinedMeanFms)}</div>
              <div>${deltaStr}</div>
            </div>
            <div class="mini-stat">
              <div class="k">Median Refined Mean FMS</div>
              <div class="v">${fmtNum(st.medianRefinedMeanFms)}</div>
              <div class="s">${st.refinedRunCount} refined / ${st.rawRunCount} raw</div>
            </div>
            <div class="mini-stat">
              <div class="k">Best Result</div>
              <div class="v" style="color:${scoreColor(st.bestRun && st.bestRun.mean)}">${st.bestRun ? fmtNum(st.bestRun.mean) : "—"}</div>
              <div class="s">${st.bestRun ? `<a href="${esc(st.bestRun.href)}" target="_blank">${esc(st.bestRun.trace)}</a>` : "—"}</div>
            </div>
            <div class="mini-stat">
              <div class="k">Lowest Result</div>
              <div class="v" style="color:${scoreColor(st.worstRun && st.worstRun.mean)}">${st.worstRun ? fmtNum(st.worstRun.mean) : "—"}</div>
              <div class="s">${st.worstRun ? `<a href="${esc(st.worstRun.href)}" target="_blank">${esc(st.worstRun.trace)}</a>` : "—"}</div>
            </div>
            <div class="mini-stat">
              <div class="k">Field Match Accuracy</div>
              <div class="v" style="font-size:14px;margin-top:6px;">${renderMatchBar(st.totalExact, st.totalOffByOne, st.totalOffByMore)}</div>
              <div class="s">${st.totalExact.toLocaleString()} exact · ${st.totalOffByOne.toLocaleString()} ±1 · ${st.totalOffByMore.toLocaleString()} &gt;1</div>
            </div>
          </div>

          ${artifactChips ? `
          <div style="margin-bottom:14px;">
            <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:var(--text-muted);margin-bottom:6px;">Batch Artifacts &amp; Combined Reports</div>
            <div class="chip-list">${artifactChips}</div>
          </div>` : ""}

          ${b.traces.length ? `
          <details open>
            <summary>Traces &amp; Principal Results (${b.traces.length})</summary>
            <div class="table-wrap" style="margin-top:8px;">
              <table>
                <thead>
                  <tr>
                    <th>Trace Folder</th>
                    <th class="num">Runs</th>
                    <th class="num">Best Refined FMS</th>
                    <th>Best Configuration</th>
                    <th class="num">Avg Raw FMS</th>
                    <th>Metadata</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>${traceRows}</tbody>
              </table>
            </div>
          </details>` : ""}

          ${env ? `
          <details style="margin-top:8px;">
            <summary>Raw experiment.env</summary>
            <pre class="env-block">${esc(env.raw.trim())}</pre>
          </details>` : ""}
        </div>
      </article>`;
    }).join("");

    container.querySelectorAll(".js-filter-batch").forEach((btn) => {
      btn.addEventListener("click", () => {
        resetFilters(false);
        state.filters.batch = btn.dataset.batch;
        syncFilterInputs();
        switchTab("runs");
      });
    });
    container.querySelectorAll(".js-filter-trace").forEach((btn) => {
      btn.addEventListener("click", () => {
        resetFilters(false);
        state.filters.batch = btn.dataset.batch;
        state.filters.search = btn.dataset.trace;
        state.filters.stage = "";
        syncFilterInputs();
        switchTab("runs");
      });
    });
  }

  // --- Tab 2: Runs & Metrics ---
  function getFilteredRuns() {
    const f = state.filters;
    const q = f.search.trim().toLowerCase();
    return DATA.runs.filter((r) => {
      if (f.batch && r.batchId !== f.batch) return false;
      if (f.protocol && r.protocol !== f.protocol) return false;
      if (f.stage && r.stage !== f.stage) return false;
      if (f.refinement && r.refinement !== f.refinement) return false;
      if (f.sigma && String(r.sigma) !== f.sigma) return false;
      if (f.size && String(r.traceSize) !== f.size) return false;
      if (q) {
        const hay = [
          r.batchId, r.trace, r.inference, r.refinement, r.tokenizer,
          r.metadata && r.metadata.gitCommit,
          r.metadata && r.metadata.host,
          r.metadata && r.metadata.fullCommandLine,
        ].filter(Boolean).join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function sortValue(run, key) {
    switch (key) {
      case "batchId": return run.batchId;
      case "trace": return run.trace;
      case "stage": return run.stage + ":" + run.refinement;
      case "sigma": return numOr(run.sigma, -1);
      case "mean": return numOr(run.metrics.mean, -1);
      case "deltaMean": return numOr(run.rawComparison && run.rawComparison.deltaMean, -99);
      case "median": return numOr(run.metrics.median, -1);
      case "min": return numOr(run.metrics.min, -1);
      case "std": return numOr(run.metrics.std, -1);
      case "exactRate": return numOr(run.metrics.exactRate, -1);
      case "runtime": return numOr(run.metadata && run.metadata.scriptRuntimeSec, -1);
      default: return numOr(run.metrics.mean, -1);
    }
  }

  function renderRunDetail(r) {
    const m = r.metadata || {};
    const sub = r.subclusters;
    const ov = r.overlays;

    const metaRows = [
      ["Command", m.fullCommandLine ? `<code>${esc(m.fullCommandLine)}</code>` : "—"],
      ["PCAP Path", m.absolutepcapfilename ? `<code>${esc(m.absolutepcapfilename)}</code>` : "—"],
      ["Distance Cache", m.dcCacheFile ? `<code>${esc(m.dcCacheFile)}</code>` : "—"],
      ["Git Commit", m.gitCommit ? `<code>${esc(m.gitCommit)}</code>` : "—"],
      ["Run Timestamp", `${fmtTs(r.timestamp)}${m.currentTime ? ` (local: ${esc(m.currentTime)})` : ""}`],
      ["Host / Runtime", `${esc(m.host || "—")} · ${esc(m.scriptRuntime || "—")}`],
      ["Messages Evaluated", r.metrics.messageCount !== null ? String(r.metrics.messageCount) : "—"],
      ["Endianness / Tokenizer", `${esc(r.endianness)} / <code>${esc(r.tokenizer)}</code>`],
      ["Links", [
        `<a href="${esc(r.href)}" target="_blank">Run folder</a>`,
        `<a href="${esc(r.traceHref)}" target="_blank">Trace folder</a>`,
        m.metadataHref ? `<a href="${esc(m.metadataHref)}" target="_blank">run-metadata.md</a>` : null,
        r.logHref ? `<a href="${esc(r.logHref)}" target="_blank">${esc(r.logName || "log")}</a>` : null,
        r.rawComparison ? `<a href="${esc(r.rawComparison.rawFolderHref)}" target="_blank">Paired raw run (${fmtNum(r.rawComparison.rawMean)})</a>` : null,
      ].filter(Boolean).join(" · ")],
    ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");

    const subHtml = sub ? `
      <div class="detail-box">
        <h4>PCA / Subclusters (<a href="${esc(sub.href)}" target="_blank">CSV</a>)</h4>
        <table class="kv-table">
          <tr><td>Clusters</td><td>${sub.count} (${sub.interestingCount} interesting)</td></tr>
          <tr><td>Segments Clustered</td><td>${sub.totalSegments}</td></tr>
          <tr><td>Mean Dissimilarity</td><td>${fmtNum(sub.meanDissimilarity, 4)}</td></tr>
        </table>
      </div>` : "";

    const ovHtml = ov && ov.dataTypes && ov.dataTypes.length ? `
      <div class="detail-box">
        <h4>True Data Type Overlays (${ov.dataTypesHref ? `<a href="${esc(ov.dataTypesHref)}" target="_blank">types</a>` : ""}${ov.fieldNamesHref ? ` · <a href="${esc(ov.fieldNamesHref)}" target="_blank">fields (${numOr(ov.fieldNamesCount, "")})</a>` : ""})</h4>
        <table class="kv-table">
          <tr><td><strong>Type</strong></td><td><strong>Exact / Sum</strong></td><td><strong>Underspec / Over</strong></td></tr>
          ${ov.dataTypes.map((d) => `
            <tr>
              <td><code>${esc(d.name)}</code></td>
              <td>${d.exact} / ${d.sum} (${fmtPct(d.exactRate)})</td>
              <td>${d.underspecific} / ${d.oversegmented}</td>
            </tr>`).join("")}
        </table>
      </div>` : "";

    const filesHtml = `
      <div class="detail-box">
        <h4>Raw Files in Run Folder (${r.files.length})</h4>
        <div class="chip-list">
          ${r.files.map((f) => `<a class="file-chip" href="${esc(f.href)}" target="_blank">${esc(f.name)} <span class="size">${fmtBytes(f.sizeBytes)}</span></a>`).join("")}
        </div>
      </div>`;

    return `
      <div class="detail-grid">
        <div class="detail-box">
          <h4>Run Provenance &amp; Metadata</h4>
          <table class="kv-table">${metaRows}</table>
        </div>
        ${subHtml}
        ${ovHtml}
        ${filesHtml}
      </div>`;
  }

  function renderRunsTable() {
    const filtered = getFilteredRuns();
    filtered.sort((a, b) => {
      const va = sortValue(a, state.sortKey);
      const vb = sortValue(b, state.sortKey);
      let cmp = 0;
      if (typeof va === "number" && typeof vb === "number") cmp = va - vb;
      else cmp = String(va).localeCompare(String(vb));
      return state.sortDir === "asc" ? cmp : -cmp;
    });

    document.getElementById("runs-count-badge").textContent = `${filtered.length} / ${DATA.runs.length}`;
    const means = filtered.map((r) => r.metrics.mean).filter((v) => v !== null && v !== undefined);
    const avgMean = means.length ? means.reduce((a, b) => a + b, 0) / means.length : null;
    document.getElementById("runs-summary-inline").textContent =
      means.length ? `Filtered mean FMS avg: ${fmtNum(avgMean)} · Click any row to expand metadata & raw files` : "No matching runs";

    // Update sort header indicators
    document.querySelectorAll("#runs-table th.sortable").forEach((th) => {
      th.classList.remove("sort-asc", "sort-desc");
      if (th.dataset.sort === state.sortKey) {
        th.classList.add(state.sortDir === "asc" ? "sort-asc" : "sort-desc");
      }
    });

    const tbody = document.getElementById("runs-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="12" class="empty-state">No runs match the active filters.</td></tr>`;
      return;
    }

    const html = [];
    for (const r of filtered) {
      const expanded = state.expandedRunIds.has(r.id);
      const mean = r.metrics.mean;
      const pct = mean !== null ? Math.max(0, Math.min(100, mean * 100)) : 0;
      const delta = r.rawComparison ? r.rawComparison.deltaMean : null;
      const deltaHtml = delta !== null && delta !== undefined
        ? `<span class="${delta >= 0 ? "delta-pos" : "delta-neg"}">${delta >= 0 ? "+" : ""}${fmtNum(delta)}</span>`
        : `<span style="color:var(--text-muted)">—</span>`;

      const stageBadge = r.stage === "refined"
        ? `<span class="badge badge-accent">${esc(r.refinement)}</span>`
        : `<span class="badge badge-neutral">raw (${esc(r.tokenizer)})</span>`;

      const links = [
        `<a href="${esc(r.href)}" target="_blank" title="Open run folder" onclick="event.stopPropagation()">dir</a>`,
        `<a href="${esc(r.scoreCsvHref)}" target="_blank" title="Open ScoreStatistics.csv" onclick="event.stopPropagation()">csv</a>`,
        r.logHref ? `<a href="${esc(r.logHref)}" target="_blank" title="Open execution log" onclick="event.stopPropagation()">log</a>` : null,
        r.metadata && r.metadata.metadataHref ? `<a href="${esc(r.metadata.metadataHref)}" target="_blank" title="Open run-metadata.md" onclick="event.stopPropagation()">meta</a>` : null,
      ].filter(Boolean).join(" · ");

      html.push(`
        <tr class="clickable-row" data-run-id="${esc(r.id)}">
          <td class="mono">${esc(r.batchId.replace(/^nemesys-/, "#"))}</td>
          <td>
            <span class="badge badge-neutral">${esc(r.protocol.toUpperCase())}</span>
            <a href="${esc(r.traceHref)}" target="_blank" class="mono" style="margin-left:4px;" onclick="event.stopPropagation()">${esc(r.trace)}</a>
          </td>
          <td>${stageBadge}${r.endianness === "little" ? ` <span class="badge badge-neutral" title="Little-endian">LE</span>` : ""}</td>
          <td class="num mono">${r.sigma !== null ? r.sigma : "—"}</td>
          <td class="num">
            <div class="score-cell">
              <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${scoreColor(mean)}"></div></div>
              <strong class="mono">${fmtNum(mean)}</strong>
            </div>
          </td>
          <td class="num">${deltaHtml}</td>
          <td class="num mono">${fmtNum(r.metrics.median)}</td>
          <td class="num mono" style="white-space:nowrap;">${fmtNum(r.metrics.min, 2)} – ${fmtNum(r.metrics.max, 2)}</td>
          <td class="num mono">${fmtNum(r.metrics.std)}</td>
          <td class="num">${renderMatchBar(r.metrics.exactCount, r.metrics.offByOneCount, r.metrics.offByMoreCount)}</td>
          <td class="num mono">${fmtSec(r.metadata && r.metadata.scriptRuntimeSec)}</td>
          <td style="white-space:nowrap;">${links}</td>
        </tr>`);
      if (expanded) {
        html.push(`<tr class="detail-row"><td colspan="12">${renderRunDetail(r)}</td></tr>`);
      }
    }
    tbody.innerHTML = html.join("");

    tbody.querySelectorAll("tr.clickable-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        const id = tr.dataset.runId;
        if (state.expandedRunIds.has(id)) state.expandedRunIds.delete(id);
        else state.expandedRunIds.add(id);
        renderRunsTable();
      });
    });
  }

  function syncFilterInputs() {
    document.getElementById("f-search").value = state.filters.search;
    document.getElementById("f-batch").value = state.filters.batch;
    document.getElementById("f-protocol").value = state.filters.protocol;
    document.getElementById("f-stage").value = state.filters.stage;
    document.getElementById("f-refinement").value = state.filters.refinement;
    document.getElementById("f-sigma").value = state.filters.sigma;
    document.getElementById("f-size").value = state.filters.size;
  }

  function resetFilters(rerender = true) {
    state.filters = { search: "", batch: "", protocol: "", stage: "refined", refinement: "", sigma: "", size: "" };
    syncFilterInputs();
    if (rerender) renderRunsTable();
  }

  ["f-search", "f-batch", "f-protocol", "f-stage", "f-refinement", "f-sigma", "f-size"].forEach((id) => {
    const keyMap = {
      "f-search": "search", "f-batch": "batch", "f-protocol": "protocol",
      "f-stage": "stage", "f-refinement": "refinement", "f-sigma": "sigma", "f-size": "size",
    };
    const el = document.getElementById(id);
    el.addEventListener(id === "f-search" ? "input" : "change", () => {
      state.filters[keyMap[id]] = el.value;
      renderRunsTable();
    });
  });

  document.getElementById("btn-reset-filters").addEventListener("click", () => resetFilters(true));

  document.querySelectorAll("#runs-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.sortKey === k) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
      else {
        state.sortKey = k;
        state.sortDir = ["batchId", "trace", "stage"].includes(k) ? "asc" : "desc";
      }
      renderRunsTable();
    });
  });

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    const rows = getFilteredRuns();
    const header = [
      "batch", "trace", "protocol", "stage", "refinement", "tokenizer", "sigma",
      "min", "mean", "max", "median", "std", "delta_vs_raw",
      "exactcount", "offbyonecount", "offbymorecount", "exact_rate",
      "script_runtime_s", "timestamp_utc", "git_commit", "run_folder"
    ];
    const csvEscape = (v) => {
      if (v === null || v === undefined) return "";
      const s = String(v);
      return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    const lines = [header.join(",")];
    rows.forEach((r) => {
      lines.push([
        r.batchId, r.trace, r.protocol, r.stage, r.refinement, r.tokenizer, r.sigma,
        r.metrics.min, r.metrics.mean, r.metrics.max, r.metrics.median, r.metrics.std,
        r.rawComparison ? r.rawComparison.deltaMean : "",
        r.metrics.exactCount, r.metrics.offByOneCount, r.metrics.offByMoreCount, r.metrics.exactRate,
        r.metadata ? r.metadata.scriptRuntimeSec : "",
        r.timestamp || "", r.metadata ? r.metadata.gitCommit : "", r.href
      ].map(csvEscape).join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "nemesys-reports-filtered.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  // --- Tab 3: Charts & Matrix ---
  const PALETTE = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2", "#e11d48", "#ca8a04", "#4f46e5"];

  function metricVal(run, metric) {
    return run.metrics[metric];
  }

  function renderCharts() {
    const mode = document.getElementById("chart-mode").value;
    const batchFilter = document.getElementById("chart-batch").value;
    const metric = document.getElementById("chart-metric").value;
    const container = document.getElementById("chart-container");

    const pool = DATA.runs.filter((r) => (!batchFilter || r.batchId === batchFilter) && metricVal(r, metric) !== null);
    if (!pool.length) {
      container.innerHTML = `<div class="empty-state">No data available for this chart selection.</div>`;
      return;
    }

    const styles = getComputedStyle(document.documentElement);
    const textCol = styles.getPropertyValue("--text").trim() || "#16202a";
    const mutedCol = styles.getPropertyValue("--text-muted").trim() || "#5a6a7d";
    const borderCol = styles.getPropertyValue("--border").trim() || "#dce3ec";

    if (mode === "sigma-sweep") {
      // Line chart: x = sigma, series = protocol (or refinement if single protocol), y = avg refined metric
      const refined = pool.filter((r) => r.stage === "refined" && r.sigma !== null);
      const sigmas = [...new Set(refined.map((r) => r.sigma))].sort((a, b) => a - b);
      if (sigmas.length < 2) {
        container.innerHTML = `<div class="empty-state">Sigma sweep requires at least 2 distinct σ values in the selected scope. Try selecting "All batches" or a multi-sigma batch.</div>`;
        return;
      }
      const seriesKeys = [...new Set(refined.map((r) => `${r.protocol.toUpperCase()} · ${r.refinement}`))].sort();
      const W = 940, H = 380, padL = 56, padR = 220, padT = 24, padB = 46;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const xPos = (s) => padL + ((s - sigmas[0]) / (sigmas[sigmas.length - 1] - sigmas[0])) * plotW;
      const yPos = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:var(--sans);">`;
      for (let g = 0; g <= 5; g++) {
        const yv = g * 0.2;
        const y = yPos(yv);
        svg += `<line x1="${padL}" y1="${y}" x2="${padL + plotW}" y2="${y}" stroke="${borderCol}" stroke-dasharray="3,3"/>`;
        svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${mutedCol}">${yv.toFixed(1)}</text>`;
      }
      sigmas.forEach((s) => {
        const x = xPos(s);
        svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${borderCol}" opacity="0.5"/>`;
        svg += `<text x="${x}" y="${padT + plotH + 18}" text-anchor="middle" font-size="11" fill="${textCol}">σ=${s}</text>`;
      });

      seriesKeys.forEach((sk, idx) => {
        const col = PALETTE[idx % PALETTE.length];
        const pts = [];
        sigmas.forEach((s) => {
          const vals = refined
            .filter((r) => `${r.protocol.toUpperCase()} · ${r.refinement}` === sk && r.sigma === s)
            .map((r) => metricVal(r, metric));
          if (vals.length) {
            const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
            pts.push({ s, v: avg, n: vals.length });
          }
        });
        if (pts.length) {
          const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xPos(p.s).toFixed(1)},${yPos(p.v).toFixed(1)}`).join(" ");
          svg += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.4"/>`;
          pts.forEach((p) => {
            svg += `<circle cx="${xPos(p.s).toFixed(1)}" cy="${yPos(p.v).toFixed(1)}" r="4.2" fill="${col}">
              <title>${esc(sk)} @ σ=${p.s}: ${fmtNum(p.v)} (n=${p.n})</title>
            </circle>`;
          });
        }
        const ly = padT + 14 + idx * 19;
        svg += `<rect x="${padL + plotW + 16}" y="${ly - 9}" width="11" height="11" rx="2" fill="${col}"/>`;
        svg += `<text x="${padL + plotW + 33}" y="${ly}" font-size="11.5" fill="${textCol}">${esc(sk)}</text>`;
      });
      svg += `</svg>`;
      container.innerHTML = svg;
      return;
    }

    if (mode === "refinement-compare") {
      // Grouped horizontal bar chart per protocol comparing raw vs each refinement method
      const methods = ["raw", ...new Set(pool.filter((r) => r.stage === "refined").map((r) => r.refinement))].sort((a, b) => (a === "raw" ? -1 : b === "raw" ? 1 : a.localeCompare(b)));
      const protos = [...new Set(pool.map((r) => r.protocol))].sort();
      const barH = 18, gap = 5, groupGap = 16;
      const groupH = methods.length * (barH + gap) + groupGap;
      const W = 940, padL = 130, padR = 60, padT = 36, padB = 26;
      const H = padT + protos.length * groupH + padB;
      const plotW = W - padL - padR;

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:var(--sans);">`;
      methods.forEach((m, i) => {
        const lx = padL + i * 165;
        svg += `<rect x="${lx}" y="8" width="12" height="12" rx="2" fill="${PALETTE[i % PALETTE.length]}"/>`;
        svg += `<text x="${lx + 17}" y="18" font-size="12" fill="${textCol}">${esc(m)}</text>`;
      });
      for (let g = 0; g <= 5; g++) {
        const xv = g * 0.2;
        const x = padL + xv * plotW;
        svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${borderCol}" stroke-dasharray="3,3"/>`;
        svg += `<text x="${x}" y="${H - 8}" text-anchor="middle" font-size="11" fill="${mutedCol}">${xv.toFixed(1)}</text>`;
      }
      protos.forEach((proto, pi) => {
        const gy = padT + pi * groupH;
        svg += `<text x="${padL - 10}" y="${gy + (methods.length * (barH + gap)) / 2 + 4}" text-anchor="end" font-size="12.5" font-weight="700" fill="${textCol}">${esc(proto.toUpperCase())}</text>`;
        methods.forEach((m, mi) => {
          const vals = pool
            .filter((r) => r.protocol === proto && (m === "raw" ? r.stage === "raw" : r.stage === "refined" && r.refinement === m))
            .map((r) => metricVal(r, metric));
          const y = gy + mi * (barH + gap);
          if (vals.length) {
            const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
            const bw = Math.max(2, Math.min(1, avg) * plotW);
            svg += `<rect x="${padL}" y="${y}" width="${bw.toFixed(1)}" height="${barH}" rx="3" fill="${PALETTE[mi % PALETTE.length]}">
              <title>${esc(proto.toUpperCase())} / ${esc(m)}: avg ${fmtNum(avg)} (n=${vals.length})</title>
            </rect>`;
            svg += `<text x="${padL + bw + 6}" y="${y + 13}" font-size="11" fill="${textCol}">${fmtNum(avg)}</text>`;
          }
        });
      });
      svg += `</svg>`;
      container.innerHTML = svg;
      return;
    }

    // Default: "by-trace" horizontal bar chart of best refined run per trace
    const refinedPool = pool.filter((r) => r.stage === "refined");
    const usePool = refinedPool.length ? refinedPool : pool;
    const traces = [...new Set(usePool.map((r) => r.trace))].sort();
    const rows = traces.map((tr) => {
      const best = usePool.filter((r) => r.trace === tr).reduce((a, b) => (metricVal(b, metric) > metricVal(a, metric) ? b : a));
      return { trace: tr, val: metricVal(best, metric), run: best };
    }).sort((a, b) => b.val - a.val);

    const rowH = 26, W = 980, padL = 330, padR = 130, padT = 18, padB = 28;
    const H = padT + rows.length * rowH + padB;
    const plotW = W - padL - padR;

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:var(--sans);">`;
    for (let g = 0; g <= 5; g++) {
      const xv = g * 0.2;
      const x = padL + xv * plotW;
      svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${borderCol}" stroke-dasharray="3,3"/>`;
      svg += `<text x="${x}" y="${H - 8}" text-anchor="middle" font-size="11" fill="${mutedCol}">${xv.toFixed(1)}</text>`;
    }
    rows.forEach((row, idx) => {
      const y = padT + idx * rowH;
      const bw = Math.max(2, Math.min(1, row.val) * plotW);
      const col = scoreColor(row.val);
      const label = row.trace.length > 42 ? row.trace.slice(0, 40) + "…" : row.trace;
      svg += `<text x="${padL - 8}" y="${y + 15}" text-anchor="end" font-size="11.5" font-family="var(--mono)" fill="${textCol}">${esc(label)}</text>`;
      svg += `<rect x="${padL}" y="${y + 4}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${col}">
        <title>${esc(row.trace)} · ${esc(row.run.batchId)} · ${esc(row.run.inference)}: ${fmtNum(row.val)}</title>
      </rect>`;
      svg += `<text x="${padL + bw + 6}" y="${y + 16}" font-size="11.5" font-weight="600" fill="${textCol}">${fmtNum(row.val)} <tspan fill="${mutedCol}" font-weight="400">(${esc(row.run.refinement)}, σ=${row.run.sigma})</tspan></text>`;
    });
    svg += `</svg>`;
    container.innerHTML = svg;
  }

  function renderHeatmap() {
    const container = document.getElementById("heatmap-container");
    const batches = DATA.batches;
    const traces = [...new Set(DATA.runs.map((r) => r.trace))].sort();
    if (!batches.length || !traces.length) {
      container.innerHTML = `<div class="empty-state">No batch × trace matrix available.</div>`;
      return;
    }

    const headCells = batches.map((b) => `<th class="mono" title="${esc(b.name)}">${esc(b.name.replace(/^nemesys-/, "#"))}</th>`).join("");
    const bodyRows = traces.map((tr) => {
      const cells = batches.map((b) => {
        const matches = DATA.runs.filter((r) => r.batchId === b.id && r.trace === tr && r.metrics.mean !== null);
        if (!matches.length) return `<td style="color:var(--text-muted)">—</td>`;
        const refMatches = matches.filter((r) => r.stage === "refined");
        const pool = refMatches.length ? refMatches : matches;
        const best = Math.max(...pool.map((r) => r.metrics.mean));
        return `<td><span class="heat-cell js-heat-cell" style="background:${heatBg(best)}" data-batch="${esc(b.id)}" data-trace="${esc(tr)}" title="${esc(tr)} in ${esc(b.id)}: best ${fmtNum(best)} (${pool.length} run(s))">${fmtNum(best)}</span></td>`;
      }).join("");
      return `<tr><td class="mono" style="white-space:nowrap;">${esc(tr)}</td>${cells}</tr>`;
    }).join("");

    container.innerHTML = `<table class="heatmap-table"><thead><tr><th>Trace</th>${headCells}</tr></thead><tbody>${bodyRows}</tbody></table>`;
    container.querySelectorAll(".js-heat-cell").forEach((el) => {
      el.addEventListener("click", () => {
        resetFilters(false);
        state.filters.batch = el.dataset.batch;
        state.filters.search = el.dataset.trace;
        state.filters.stage = "";
        syncFilterInputs();
        switchTab("runs");
      });
    });
  }

  ["chart-mode", "chart-batch", "chart-metric"].forEach((id) => {
    document.getElementById(id).addEventListener("change", renderCharts);
  });

  // --- Tab 4: Logs ---
  const ALL_LOGS = DATA.batches.flatMap((b) => b.logs.map((l) => ({ ...l, batchId: b.id })));

  function renderLogsTable() {
    const f = state.logFilters;
    const q = f.search.trim().toLowerCase();
    const filtered = ALL_LOGS.filter((l) => {
      if (f.batch && l.batchId !== f.batch) return false;
      if (f.status && l.status !== f.status) return false;
      if (q) {
        const hay = [l.batchId, l.name, l.trace, l.refinement, l.command, l.errorExcerpt].filter(Boolean).join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    document.getElementById("logs-count-badge").textContent = `${filtered.length} / ${ALL_LOGS.length}`;
    const tbody = document.getElementById("logs-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="empty-state">No log files match the filter.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered.map((l) => {
      const stBadge = l.status === "ok"
        ? `<span class="badge badge-good">OK</span>`
        : (l.status === "incomplete"
            ? `<span class="badge badge-mid" title="${esc(l.errorExcerpt || "")}">INCOMPLETE</span>`
            : `<span class="badge badge-bad" title="${esc(l.errorExcerpt || "")}">ERROR</span>`);
      const envBits = [l.endian, l.layer].filter(Boolean).join(" / ") || "—";
      return `
        <tr>
          <td class="mono">${esc(l.batchId.replace(/^nemesys-/, "#"))}</td>
          <td class="mono"><a href="${esc(l.href)}" target="_blank">${esc(l.name)}</a>${l.errorExcerpt ? `<div style="font-size:11px;color:${l.status === "incomplete" ? "var(--mid)" : "var(--bad)"};margin-top:2px;">${esc(l.errorExcerpt)}</div>` : ""}</td>
          <td class="mono">${esc(l.trace || "—")}</td>
          <td>${l.refinement ? `<span class="badge badge-accent">${esc(l.refinement)}</span>` : "—"}</td>
          <td class="num mono">${l.sigma !== null && l.sigma !== undefined ? l.sigma : "—"}</td>
          <td style="font-size:12px;">${esc(envBits)}</td>
          <td class="mono" style="white-space:nowrap;">${fmtTs(l.started)}</td>
          <td class="num mono">${fmtBytes(l.sizeBytes)}</td>
          <td>${stBadge}</td>
        </tr>`;
    }).join("");
  }

  document.getElementById("log-search").addEventListener("input", (e) => {
    state.logFilters.search = e.target.value;
    renderLogsTable();
  });
  document.getElementById("log-batch").addEventListener("change", (e) => {
    state.logFilters.batch = e.target.value;
    renderLogsTable();
  });
  document.getElementById("log-status").addEventListener("change", (e) => {
    state.logFilters.status = e.target.value;
    renderLogsTable();
  });

  // --- Boot ---
  renderHeaderAndKpis();
  initFilterOptions();
  renderBatches();
})();
</script>
</body>
</html>
"""


def render_html(data: Dict[str, Any]) -> str:
    """Render the self-contained HTML/JS overview dashboard from scanned report data."""
    payload = _json_for_script_tag(data)
    return HTML_TEMPLATE.replace("__REPORT_DATA_JSON__", payload)


def generate_report_overview(
    reports_dir: Path,
    output_path: Path,
    json_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan ``reports_dir`` and write the HTML overview (and optional JSON export)."""
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = scan_reports(reports_dir, output_dir=output_path.parent)
    html = render_html(data)
    output_path.write_text(html, encoding="utf-8")

    if json_out is not None:
        json_out = json_out.resolve()
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return data


def _serve_directory(directory: Path, entry_rel: str, port: int, open_browser: bool) -> int:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/{quote(entry_rel, safe='/')}"
    print(f"Serving {directory} at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate an interactive HTML/JS overview of all evaluation reports in the reports folder."
    )
    parser.add_argument(
        "-r",
        "--reports-dir",
        default="reports",
        help="Path to the reports root folder to scan (default: reports).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output HTML file path (default: <reports-dir>/index.html).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to also write the extracted structured report data as JSON.",
    )
    parser.add_argument(
        "--serve",
        nargs="?",
        const=8080,
        type=int,
        default=None,
        help="Start a local HTTP server after generation (default port: 8080).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the generated dashboard in the default web browser.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_dir():
        print(f"Error: reports directory '{reports_dir}' does not exist or is not a directory.", file=sys.stderr)
        return 1

    output_path = Path(args.output) if args.output else reports_dir / "index.html"
    json_out = Path(args.json_out) if args.json_out else None

    data = generate_report_overview(reports_dir, output_path, json_out=json_out)
    s = data["summary"]
    print(
        f"Wrote {output_path} "
        f"({s['batchCount']} batches, {s['traceCount']} traces, {s['runCount']} runs, {s['logCount']} logs)"
    )
    if json_out is not None:
        print(f"Wrote {json_out}")

    if args.serve is not None:
        serve_root = reports_dir.resolve()
        try:
            entry_rel = output_path.resolve().relative_to(serve_root).as_posix()
        except ValueError:
            serve_root = output_path.resolve().parent
            entry_rel = output_path.name
        return _serve_directory(serve_root, entry_rel, args.serve, open_browser=args.open)

    if args.open:
        webbrowser.open(output_path.resolve().as_uri())

    return 0


if __name__ == "__main__":
    sys.exit(main())
