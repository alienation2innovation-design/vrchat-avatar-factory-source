"""Retarget recorded rotations after a rest-joint relocation, for diagnosis.

This preserves each parent's recorded world rotation change and propagates
the changed rest offsets. It predicts a comparison pose, not Unity output.
"""
import numpy as np


def relocated_heads(order, parents, reference, candidate, recorded, deltas):
    shifts, result = {}, {}
    for name in order:
        parent = parents[name]
        if parent is None:
            shift = np.asarray(candidate[name]) - reference[name]
        else:
            if parent not in shifts:
                raise ValueError(f"parent {parent} must precede {name}")
            offset_change = ((np.asarray(candidate[name]) - candidate[parent])
                             - (np.asarray(reference[name]) - reference[parent]))
            shift = shifts[parent] + deltas[parent] @ offset_change
        shifts[name] = shift
        result[name] = np.asarray(recorded[name]) + shift
    return result
