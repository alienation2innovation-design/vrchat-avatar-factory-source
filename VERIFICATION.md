# Publication verification — 2026-12-04

The export retains all 3,962 first-party implementation and test code files from the bound source commit, plus the separately attributed vendor code and reviewed support files. A path and SHA-256 manifest records the public bytes.

Static parsing examined 3,840 Python files, 100 JSON files, one TOML file and two Unity assembly definitions without importing or executing project code. No new parse failures were introduced by publication changes.

One existing archived diagnostic script has an unterminated string at line 132: `docs/r14/evidence/f4/placement/scripts/placement_numbers.py`. It remains visibly retained as historical source; it is not certified runnable.

Credential-pattern, personal-path, embedded-image and account-identifier scans were reviewed. Known synthetic secret canaries remain in their redaction tests. This is a bounded static review, not a guarantee that every possible secret format was detected.

No Blender, Unity, VRChat, model generation or complete test suite ran for publication. Private assets, live configuration and some test fixtures are deliberately omitted. Source syntax and preservation checks do not prove runtime tracking, appearance or production readiness.
