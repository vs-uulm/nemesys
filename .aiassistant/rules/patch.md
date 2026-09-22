---
apply: always
---

* Prioritize Patch-Based Tools over Whole-File Rewrites: Use `apply_patch` (PyCharm MCP) 
* Perform Mandatory Post-Edit Integrity Checks
  * Run `git diff --stat` & `git diff` immediately after every modification to verify that only the intended lines changed and no existing code was dropped. 
  * Run the test suite (`pytest`) after making edits to catch any missing definitions or syntax errors before proceeding.
  * 