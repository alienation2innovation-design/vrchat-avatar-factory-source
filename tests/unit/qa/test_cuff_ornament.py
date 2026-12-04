"""The separate cuff's authored ornament (Gary 2026-09-25: a featureless
black cylinder is not a visual prototype)."""
from blender_scripts.authoring.lord_z import cuff_ornament as O


def test_the_cuff_texture_carries_trims_motifs_and_leaves():
    rgb, metal, rep = O.make_cuff_texture(width=1024, height=218)
    assert rgb.shape == (218, 1024, 3) and metal.shape == (218, 1024)
    assert rep["gold_fraction"] > 0.15          # trims + rosettes + cartouches
    assert rep["leaf_fraction"] > 0.01          # green cannabis leaves present
    # both edges are gold trim, the middle row is not all gold
    assert metal[0].mean() > 0.9 and metal[-1].mean() > 0.9
    assert metal[109].mean() < 0.9


def test_motifs_alternate_rosette_and_leaf_around_the_band():
    rgb, metal, rep = O.make_cuff_texture(width=1024, height=218, motifs=4)
    cy = 109
    greens = [float(rgb[cy - 10:cy + 10, int((k + 0.5) * 256) - 10:int((k + 0.5) * 256) + 10, 1].mean())
              for k in range(4)]
    reds = [float(rgb[cy - 10:cy + 10, int((k + 0.5) * 256) - 10:int((k + 0.5) * 256) + 10, 0].mean())
            for k in range(4)]
    # cells 1 and 3 are leaves: greener than red; 0 and 2 rosettes: gold (red high)
    assert greens[1] > reds[1] and greens[3] > reds[3]
    assert reds[0] > 0.6 and reds[2] > 0.6
