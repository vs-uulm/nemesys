---
apply: always
---

# Git Hygiene & Windows/WSL Environment

Follow these environment and workflow practices when editing files and running commands in this repository:

## 1. Windows + WSL Hybrid Setup

* **Runtime environment**: Python 3.10+ (`requires-python = ">=3.10"` in `pyproject.toml`), `pytest`, and `tshark` are provisioned in the WSL environment (`Ubuntu-22.04`). Do not assume bare Windows `python` has project dependencies or `tshark`. Always check the configured interpreter (`get_python_environment`) or run inside the WSL virtualenv.
* **Line endings (`core.autocrlf=true`)**: Working-tree files on Windows use CRLF. When running scripted edits from WSL/Linux, detect and preserve each file's existing line endings (`\r\n` vs `\n`) to avoid spurious EOL warnings or noisy diffs.
* **Case-insensitive NTFS**: Case-only file renames require a two-step `git mv` via a temporary filename.
* **Windows PowerShell quoting**: Avoid POSIX heredocs (`<<'EOF'`) and complex nested quotes in inline `python -c` commands; use PowerShell single-quoted here-strings (`@' ... '@`) or temporary scratch script files outside the repository.

## 2. Git Workflow

* **Atomic, verified commits**: Commit one logical fix or refactor layer per commit, ensuring `pytest` passes before each commit.
* **Clean working tree**: Never commit generated artifacts from `cache/`, `reports/`, `.pytest_cache/`, or ad-hoc scratch scripts. Verify `git status -s` is clean after committing.
* **History safety**: Do not push, force-push, rebase, or amend published commits unless the user explicitly asks.
