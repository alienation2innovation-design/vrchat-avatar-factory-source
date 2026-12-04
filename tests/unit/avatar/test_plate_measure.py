import numpy as np

from factory.avatar import plate_measure as PM


def test_a_100mm_rod_at_45_degrees_to_the_front_plate_reads_100_mm_not_71():
    p0 = np.array([0.0, 0.0, 1.0])
    p1 = p0 + np.array([0.07071, 0.07071, 0.0])                 # 100 mm long, 45 deg to the front plate's view axis (y)
    r = PM.plate_length_mm(p0, p1, side_view="right")
    assert abs(r["per_plate_mm"]["front"] - 70.7) < 1.0         # the old rule: one plate
    assert abs(r["reconstructed_3d_mm"] - 100.0) < 1.0 and abs(r["chosen_mm"] - 100.0) < 1.0


def test_a_segment_across_the_front_plate_reads_the_same_by_both_rules():
    r = PM.plate_length_mm(np.array([0.0, 0.0, 1.0]), np.array([0.1, 0.0, 1.0]))
    assert abs(r["chosen_mm"] - 100.0) < 1.0 and abs(r["per_plate_mm"]["front"] - 100.0) < 1.0
