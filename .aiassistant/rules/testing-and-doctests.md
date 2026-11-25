---
apply: always
---

# Testing, Doctests & Verification

Follow these verification practices to catch regressions quickly without polluting repository artifacts:

## 1. Live Doctests in `src/nemere/`

* `setup.cfg` configures `pytest` with `addopts = -vv --doctest-modules` and `testpaths = src, tests`.
* All `>>>` / `...` docstring examples in `src/nemere/` execute as live tests. Whenever you change an import path, signature, return type, or attribute name, update affected doctests in the same change.

## 2. Tiered `pytest` Workflow

* **During iteration**: Run the targeted test module(s) plus any modified `src/nemere/.../*.py` file (to run its doctests immediately).
* **Before intermediate commits**: Run `pytest -q --ignore=tests/test_scripts_e2e.py` to verify all unit, integration, and doctest cases quickly.
* **Before finishing multi-file refactors or CLI changes**: Run the full `pytest -q` suite including `tests/test_scripts_e2e.py`.
* **Protocol dissector edits** (`protocols/*.py`, `tsharkParser.py`, `dissectionHandler.py`, `dissectedMessage.py`): Always run `tests/test_frame.py`, `tests/test_frameinspector.py`, `tests/test_tsharkparser.py`, `tests/test_dissectorparsing.py`, `tests/test_parsing_constants.py`, and `tests/test_integration_pcap_dissection.py`.

## 3. Test Isolation & Fixtures

* **Synthetic test data**: Write new unit tests against synthetic traces generated in pytest's `tmp_path` (see `tests/test_unknown_protocol_synthetic.py`) rather than depending on large external PCAPs not committed to `data/`.
* **Expected environment skips**: `tests/test_fms_validation.py` skips `TestFMSValidation` when `data/dns.pcap` is absent; preserve that skip guard and do not mistake it for a failure.
* **No side effects in `reports/` or `cache/`**: Route all test outputs to `tmp_path` (`-o <tmp_path>`, `report_folder=...`, `disable_cache=True`). Remember `tests/test_report_overview.py` scans real files under `reports/`.
* **Plotting tests**: Use non-interactive mode (`isInteractive=False`) and close figures (`plt.close('all')`) to prevent headless backend hangs or figure leaks.
