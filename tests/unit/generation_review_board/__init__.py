"""Package marker for the AFGEN lane-B review-board suite.

WHY THIS FILE EXISTS AT ALL. Without a package marker pytest derives a
test module's name from its BASENAME alone. In wave N1 two lanes each
committed a `test_reference_gate.py`; the second refused to collect
with an import-file-mismatch and the whole run aborted. Three lanes
land in this wave, so the marker is here before the collision is.
"""
