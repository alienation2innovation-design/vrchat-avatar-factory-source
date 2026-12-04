# tests/unit/preserve/test_template.py
import json
from pathlib import Path

import numpy as np
import pytest

from factory.fidelity import sealed


def _cylinder(n_rings=6, n_around=24, r=0.1, z0=0.0, z1=0.5):
    V, F = [], []
    for i in range(n_rings):
        z = z0 + (z1 - z0) * i / (n_rings - 1)
        for j in range(n_around):
            a = 2 * np.pi * j / n_around
            V.append([r * np.cos(a), r * np.sin(a), z])
    for i in range(n_rings - 1):
        for j in range(n_around):
            a, b = i * n_around + j, i * n_around + (j + 1) % n_around
            c, d = a + n_around, b + n_around
            F += [[a, b, c], [b, d, c]]
    return np.array(V), np.array(F, dtype=np.int64), n_around


PIECES = {"torso": dict(r=0.10, z0=0.0, z1=0.5, dx=0.0, rings=("crotch", "hip", "waist", "chest", "neck_base")),
          "arm_left": dict(r=0.04, z0=0.2, z1=0.5, dx=0.3, rings=("wrist_left", "elbow_left", "shoulder_left")),
          "arm_right": dict(r=0.04, z0=0.2, z1=0.5, dx=-0.3, rings=("wrist_right", "elbow_right", "shoulder_right")),
          "leg_left": dict(r=0.05, z0=-0.5, z1=0.0, dx=0.08, rings=("ankle_left", "knee_left", "thigh_root_left")),
          "leg_right": dict(r=0.05, z0=-0.5, z1=0.0, dx=-0.08, rings=("ankle_right", "knee_right", "thigh_root_right"))}


def _full_body(n_around: int = 24):
    """The synthetic FULL-BODY template: five open cylinders in one package with
    every one of the seventeen required loops and the five subdomain face arrays.
    A real template is one closed body; the fixture only needs the contract."""
    V, F, loops, faces = [], [], {}, {}
    nv = nf = 0
    for name, piece in PIECES.items():
        Vp, Fp, n = _cylinder(n_rings=len(piece["rings"]), n_around=n_around, r=piece["r"], z0=piece["z0"], z1=piece["z1"])
        Vp[:, 0] += piece["dx"]
        for i, ring in enumerate(piece["rings"]):
            loops[f"loop_{ring}"] = np.arange(i * n, (i + 1) * n) + nv
        faces[f"faces_{name}"] = np.arange(len(Fp)) + nf
        V.append(Vp); F.append(Fp + nv); nv += len(Vp); nf += len(Fp)
    return np.vstack(V), np.vstack(F), loops, faces


def make_template(root: Path, derived: bool = False, name: str = "neutral-test", n_around: int = 24) -> Path:
    """A synthetic full-body template manifest + package under root/contracts/templates/anatomy."""
    from factory.preserve import formats
    V, F, loops, faces = _full_body(n_around)
    pkg = root / "builds/_preserve/template" / f"{name}-0.0.1" / "package"
    digest = formats.write_package(pkg, {"V": V, "F": F, **loops, **faces}, {"kind": "anatomy-template"})
    manifest = sealed.seal({"schema": "af-preserve-anatomy-template/1", "name": name, "version": "0.0.1",
                            "candidate_id": f"lord-z-template-anatomy-i001-{digest[:8]}",
                            "provenance": {"authored_by": "test", "process": "synthetic cylinder", "licence": "test",
                                           "derived_from_generated_source": derived},
                            "package": {"path": pkg.relative_to(root).as_posix(), "digest": digest},
                            "claims": {"reproduces_absent_anatomy": False}})
    mdir = root / "contracts/templates/anatomy"
    mdir.mkdir(parents=True, exist_ok=True)
    mp = mdir / f"{name}-0.0.1.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    return mp


def test_source_derived_template_is_refused_at_load(tmp_path: Path):
    from factory.preserve import template, refusals
    with pytest.raises(refusals.Refused) as info:
        template.load_template(make_template(tmp_path, derived=True), tmp_path)
    assert info.value.code == "TEMPLATE_NOT_APPROVED"


def test_a_template_with_no_ceremony_is_not_approved(tmp_path: Path):
    """No chronicle, no event, no receipts: the resolver says PENDING and the
    template refuses. There is no file a session can write to change that."""
    from factory.preserve import template, refusals
    t = template.load_template(make_template(tmp_path), tmp_path)
    with pytest.raises(refusals.Refused) as info:
        template.require_approved(t, tmp_path)
    assert info.value.code == "TEMPLATE_NOT_APPROVED"
    assert info.value.evidence["resolution"] == "PENDING"
    assert info.value.evidence["gate"] == "GATE-LZ-TEMPLATE-ANATOMY-VISUAL"


def test_the_template_is_one_body_with_every_loop_and_subdomain(tmp_path: Path):
    from factory.preserve import template, refusals
    t = template.load_template(make_template(tmp_path), tmp_path)
    assert set(t.loops) == {f"loop_{n}" for n in template.REQUIRED_LOOPS} and len(template.REQUIRED_LOOPS) == 17
    assert set(t.faces) == set(template.SUBDOMAINS)
    # a template missing one required loop is refused at load, never inferred
    from factory.preserve import formats
    V, F, loops, faces = _full_body()
    loops.pop("loop_knee_left")
    pkg = tmp_path / "builds/_preserve/template/short-0.0.1/package"
    digest = formats.write_package(pkg, {"V": V, "F": F, **loops, **faces}, {"kind": "anatomy-template"})
    manifest = sealed.seal({"schema": "af-preserve-anatomy-template/1", "name": "short", "version": "0.0.1",
                            "candidate_id": f"lord-z-template-anatomy-i001-{digest[:8]}",
                            "provenance": {"authored_by": "test", "process": "synthetic", "licence": "test",
                                           "derived_from_generated_source": False},
                            "package": {"path": pkg.relative_to(tmp_path).as_posix(), "digest": digest},
                            "claims": {"reproduces_absent_anatomy": False}})
    mp = tmp_path / "contracts/templates/anatomy/short-0.0.1.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info:
        template.load_template(mp, tmp_path)
    assert info.value.code == "TEMPLATE_NOT_APPROVED" and "loop_knee_left" in info.value.why


def test_fit_is_exact_on_exposed_loops_and_contained(tmp_path: Path):
    from factory.preserve import template, instruments, refusals
    t = template.load_template(make_template(tmp_path), tmp_path)
    exposed = {name: t.V[t.loops[f"loop_{name}"]] * [1.2, 1.2, 1.0] + [0.05, 0, 0] for name in ("chest", "waist")}
    Ve, Fe, _ = _cylinder(r=0.16, z0=-0.1, z1=0.6)          # a roomy envelope around the torso piece
    Ve[:, 0] += 0.05
    fit = template.fit_hidden_anatomy(t, exposed, instruments.Surface(Ve, Fe, None), (), subdomain="torso", ease_m=0.005)
    assert fit.contained and fit.subdomain == "torso"
    local = {int(g): i for i, g in enumerate(fit.vertex_ids)}
    for name, pts in exposed.items():
        assert np.allclose(fit.V_fit[[local[int(v)] for v in t.loops[f"loop_{name}"]]], pts, atol=1e-9)
    assert len(fit.F) == len(t.faces["torso"])              # only the torso subdomain was fitted
    tight_V, tight_F, _ = _cylinder(r=0.11, z0=-0.1, z1=0.6)
    with pytest.raises(refusals.Refused) as info:
        template.fit_hidden_anatomy(t, exposed, instruments.Surface(tight_V, tight_F, None), (), subdomain="torso", ease_m=0.005)
    assert info.value.code == "TEMPLATE_EXCEEDS_ENVELOPE"


def test_an_arm_subdomain_fits_on_its_own_loops(tmp_path: Path):
    """The same asset serves the arm: shoulder and wrist anchored, elbow interpolated."""
    from factory.preserve import template, instruments
    t = template.load_template(make_template(tmp_path), tmp_path)
    exposed = {name: t.V[t.loops[f"loop_{name}"]] * [1.1, 1.1, 1.0] for name in ("shoulder_left", "wrist_left")}
    Ve, Fe, _ = _cylinder(r=0.09, z0=0.1, z1=0.6)
    Ve[:, 0] += 0.3
    fit = template.fit_hidden_anatomy(t, exposed, instruments.Surface(Ve, Fe, None), (), subdomain="arm_left", ease_m=0.005)
    assert fit.subdomain == "arm_left" and len(fit.F) == len(t.faces["arm_left"])
    assert set(fit.loop_transforms) == {"shoulder_left", "wrist_left"}


def test_one_anchored_loop_or_a_foreign_loop_is_unanchored(tmp_path: Path):
    from factory.preserve import template, instruments, refusals
    t = template.load_template(make_template(tmp_path), tmp_path)
    Ve, Fe, _ = _cylinder(r=0.3, z0=-0.1, z1=0.6)
    with pytest.raises(refusals.Refused) as info:
        template.fit_hidden_anatomy(t, {"chest": t.V[t.loops["loop_chest"]]}, instruments.Surface(Ve, Fe, None), (), subdomain="torso", ease_m=0.005)
    assert info.value.code == "TEMPLATE_LOOP_UNANCHORED"
    with pytest.raises(refusals.Refused) as info2:                       # an arm loop is not a torso anchor
        template.fit_hidden_anatomy(t, {"chest": t.V[t.loops["loop_chest"]], "elbow_left": t.V[t.loops["loop_elbow_left"]]},
                                    instruments.Surface(Ve, Fe, None), (), subdomain="torso", ease_m=0.005)
    assert info2.value.code == "TEMPLATE_LOOP_UNANCHORED" and "elbow_left" in info2.value.why
    with pytest.raises(refusals.Refused) as info3:
        template.fit_hidden_anatomy(t, {}, instruments.Surface(Ve, Fe, None), (), subdomain="tail", ease_m=0.005)
    assert info3.value.code == "TEMPLATE_LOOP_UNANCHORED"
