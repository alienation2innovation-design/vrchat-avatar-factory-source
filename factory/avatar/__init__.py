"""The Unity/VRChat half of the factory.

`factory.vrchat` gets the machine ready. This drives it: it launches the
pinned editor, runs the repo-owned Editor bridge inside the canonical
project, and reads back a machine-readable report.

The division that matters:

* **Avatar-specific values live in a build manifest**, never in an
  Editor script. Lord Zyvrax is the first production implementation of
  a reusable factory, not a special case with its own code path.
* **The bridge answers in JSON.** Unity's log is evidence; the report
  is the answer. Nothing here scrapes console text for meaning.
"""
