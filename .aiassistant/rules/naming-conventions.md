---
apply: always
---

# Project Naming Conventions

Follow these naming conventions for all new and modified code in this repository:

## 1. Directories & Filenames

* **Packages (`src/nemere/*`)**: Short lowercase names (`core`, `inference`, `alignment`, `validation`, `visualization`, `legacy`, `protocols`).
* **Library modules (`src/nemere/**/*.py`)**: Use **`lowerCamelCase`** for multi-word module filenames (intentional project convention, despite PEP 8), e.g., `pcapImporter.py`, `nemeftrPipeline.py`, `baseAlgorithms.py`, `reportWriter.py`, `formatRefinement.py`, `tsharkParser.py`. Use lowercase for single-word modules (`cli.py`, `loader.py`, `pipeline.py`, `templates.py`).
* **Protocol modules (`src/nemere/validation/protocols/*.py`)**: Lowercase Wireshark/tshark protocol names (`dns.py`, `dhcp.py`, `ipv6.py`, `smb.py`, `wlan.py`, etc.), as they are dynamically discovered by `ParsingConstants.protocols()`.
* **Scripts (`scripts/*.py`)**: Lowercase `snake_case` (production/evaluation pairs `<tool>.py` and `<tool>_eval.py`; utility prefixes `check_*`, `prep_*`, `debug_*`).
* **Tests (`tests/test_*.py`)**: Lowercase `snake_case` prefixed with `test_`.

## 2. Python Identifiers (PEP 8)

* **Classes & Exceptions**: `PascalCase` (`CapWords`), e.g., `PCAPImporter`, `DistanceCalculator`, `MessageComparator`, `BoundaryConflictError`.
* **Functions, Methods, Properties, and Public Attributes**: Strict PEP 8 `snake_case` across `src/nemere/`, `scripts/`, and `tests/` (e.g., `calc_distances`, `embed_segment`, `segments_to_index`, `lookup_values_for_field_name`, `pcap_file_name`, `seg_unique`).
* **Private / Internal Helpers & Attributes**: Leading underscore(s) + `snake_case` (e.g., `_write_csv`, `_match_segments`, `_hook_ext_tag`, `__prepare_values_matrix`).
* **No numeric shorthands**: Spell out words such as `to` and `for` instead of `2` or `4` (e.g., `segments_to_index`, `inferred_for_segment`).
* **Constants**: `UPPER_SNAKE_CASE` (e.g., `TOP_LAYER`, `RAW_LAYER`, `CACHE_FORMAT_VERSION`, `TYPELOOKUP`).
* **Parameters & Dataclass Fields**: Use `snake_case` for all new parameters and `@dataclass` fields. Do not rename existing keyword parameter names unless updating all callers; remember that renaming a `@dataclass` field changes its generated `__init__` keyword argument name.
* **Tests**: Name new test functions and methods `test_<behavior>()` in `snake_case`.

## 3. Refactoring & Schema Rules

* **No legacy aliases or deprecation wrappers**: When renaming symbols or modules, update all call sites (including doctests in `src/nemere/`, f-strings, `patch`/`getattr` targets, protocol hook tables, scripts, and tests) directly instead of keeping compatibility aliases.
* **Preserve external data contracts**: Keep established CSV column headers, CLI flags, and structured report return-dict keys unchanged unless a schema change is explicitly requested.
* **Pickle cache compatibility**: Whenever attributes on pickled classes (`SpecimenLoader`, `MessageSegment`, `DistanceCalculator`, `BaseComparator`, `MessageComparator`, `DissectedMessage`, `Frame`) are renamed or removed, increment `CachedDistances.CACHE_FORMAT_VERSION` in `src/nemere/core/evaluationHelpers.py`.
