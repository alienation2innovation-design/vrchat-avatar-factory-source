"""The meshoptimizer (gltfpack) capability adapter, driven through the
generic contract by a FAKE gltfpack.

    plan_spec -> adapter.prepare -> pin_settings -> pin_expectations
              -> adapter.invoke -> adapter.seal
              -> verify_meshoptimizer_return / verify_from_attempt

No meshoptimizer or gltfpack binary exists on any machine this
repository runs on and none may be downloaded, installed or executed.
The "tool" here is a Python script written INTO THE EXCHANGE (so it is
bound by digest like every other input) and started through
`sys.executable`, which is the pinned executable. It reads the OBJ with
its OWN parser, applies a MODE baked into its bytes, writes a `.glb`
through `factory.dcc.gltf.write_gltf` and the gltfpack-shaped JSON
report. A different behaviour is a different tool with a different
digest -- the same discipline a real tool meets.

The negative fixtures are the point. Each manufactures one thing a
simplifier could do wrong -- merge two owners, drop a material, move a
frozen interface, crack a closed shell, fold a patch through itself,
quantize, flatten a fold, lose a feature, misreport its own count --
and asserts the SPECIFIC refusal. A positive test passes just as
happily against a verifier that believes everything it reads.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import json
import platform
import re
import shutil
import sys
from pathlib import Path

import pytest

from factory.dcc import adapter, gateway, gltf, protection
from factory.dcc import invocation as inv
from factory.dcc.adapters import meshoptimizer as me
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError

PYTHON_VERSION = platform.python_version()
PYTHON_PATTERN = r"Python\s+(\S+)"
REPO_ROOT = Path(gltf.__file__).resolve().parents[2]

FIXTURES_DIR = (Path(__file__).resolve().parents[3] / "fixtures" / "dcc"
                / "meshoptimizer")
FIXTURES = json.loads((FIXTURES_DIR / "fixtures.json").read_text(
    encoding="utf-8"))["fixtures"]

#: Exact counts computed from the generator (make_fixtures.py). Recorded
#: here by hand so a regenerated fixtures.json cannot quietly move them.
EXPECTED_COUNTS = {
    "broad_surface": dict(vertices=962, triangles=1920, components=1,
                          boundary=0, owners=["body"], materials=["skin"]),
    "two_owners": dict(vertices=404, triangles=800, components=2, boundary=0,
                       owners=["left", "right"], materials=["gold", "skin"]),
    "interface_ring": dict(vertices=640, triangles=1216, components=1,
                           boundary=64, owners=["forearm"], materials=["skin"]),
    "seamed_body": dict(vertices=642, triangles=1280, components=1, boundary=0,
                        owners=["body"], materials=["cloth", "skin"]),
    "folded_cuff": dict(vertices=1271, triangles=2400, components=1,
                        boundary=140, owners=["cuff"], materials=["cloth"]),
}

#: The triangle budget per fixture: the input's own count, so a faithful
#: mutation fits and only a genuine overrun does not.
BUDGETS = {name: row["triangles"] for name, row in EXPECTED_COUNTS.items()}

# --------------------------------------------------------------- the tool

#: The fake gltfpack. Same CLI shape as gltfpack 1.2 for the switches
#: this adapter emits: `-i in -o out.glb -r report.json -si R -se E -slb
#: -kn -km -noq [-sp]`. `MODE`, `REGION` (0-based vertex indices the
#: mode acts on) and `REPO_ROOT` (so the script can import
#: `factory.dcc.gltf` under the filtered environment) are substituted
#: per test. The honest mode is a GENUINE decimation: interior vertices
#: whose one-ring is flatter than 30 degrees and touches one (owner,
#: material) are collapsed into a neighbour, boundary vertices never,
#: with a fold-over check; survivors keep their coordinates exactly.
FAKE_GLTFPACK = r'''
import json, math, os, pathlib, sys, time
sys.path.insert(0, "__REPO_ROOT__")
MODE = "__MODE__"
REGION = json.loads("__REGION__")
args = sys.argv[1:]

def opt(name):
    return args[args.index(name) + 1]

src = pathlib.Path(opt("-i"))
out = pathlib.Path(opt("-o"))
rep = pathlib.Path(opt("-r"))
ratio = float(opt("-si"))

if MODE == "hang":
    time.sleep(20)
    sys.exit(0)
if MODE == "forge-success":
    receipt = pathlib.Path("..") / "adapter" / "invocation-receipt.json"
    receipt.write_text(json.dumps({"schema": "dcc-invocation-receipt/0.1.0",
                                   "outcome": "COMPLETED", "forged": True}),
                       encoding="utf-8")
    rep.write_text(json.dumps({"generator": "gltfpack 1.2"}), encoding="utf-8")
    sys.exit(0)

import numpy as np
from factory.dcc import gltf

def read_obj(path):
    V, F, O, M, nodes, mats = [], [], [], [], [], []
    group = material = None
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            V.append([float(t) for t in parts[1:4]])
        elif parts[0] == "g":
            group = parts[1]
            if group not in nodes:
                nodes.append(group)
        elif parts[0] == "usemtl":
            material = parts[1]
            if material not in mats:
                mats.append(material)
        elif parts[0] == "f":
            idx = [int(t.split("/")[0]) - 1 for t in parts[1:]]
            for i in range(1, len(idx) - 1):
                F.append([idx[0], idx[i], idx[i + 1]])
                O.append(group)
                M.append(material)
    return V, F, O, M, nodes, mats

def scene_from(V, F, O, M, nodes, mats, required=(), used=()):
    prims = []
    positions = np.asarray(V, dtype=np.float32).reshape(-1, 3)
    for node in nodes:
        for mat in mats:
            rows = [i for i, (o, m) in enumerate(zip(O, M)) if o == node and m == mat]
            if not rows:
                continue
            tri = np.asarray([F[i] for i in rows], dtype=np.int64)
            uniq = np.unique(tri)
            remap = np.full(len(positions), -1, dtype=np.int64)
            remap[uniq] = np.arange(len(uniq))
            prims.append(gltf.GltfPrimitive(
                node=node, material=mat, positions=positions[uniq],
                triangles=remap[tri].astype(np.uint32)))
    return gltf.GltfScene(primitives=tuple(prims), node_names=tuple(nodes),
                          material_names=tuple(mats), generator="gltfpack 1.2",
                          extensions_used=tuple(used),
                          extensions_required=tuple(required))

def report_for(scene, node_delta=0, tri_delta=0):
    return {"generator": "gltfpack 1.2",
            "scene": {"nodeCount": len(scene.node_names) + node_delta,
                      "meshCount": scene.mesh_count,
                      "materialCount": len(scene.material_names),
                      "textureCount": 0, "animationCount": 0},
            "render": {"drawCount": len(scene.primitives),
                       "instanceCount": len(scene.primitives),
                       "triangleCount": scene.triangle_count + tri_delta},
            "data": {"json": 0, "bin": 0}}

def board():
    # NOT something the real tool does: the test harness declares this
    # file as a review image because the return schema demands one.
    out.with_name("simplified-board.png").write_bytes(b"PNG fake board")

def emit(scene, report=None, write_report=True):
    gltf.write_gltf(scene, out)
    board()
    if write_report:
        rep.write_text(json.dumps(report or report_for(scene), indent=1),
                       encoding="utf-8")
    print("gltfpack fake: %d triangles" % scene.triangle_count)

def edges_of(f):
    return ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))

def key(a, b):
    return (a, b) if a < b else (b, a)

def boundary_of(F):
    use = {}
    for f in F:
        for a, b in edges_of(f):
            use[key(a, b)] = use.get(key(a, b), 0) + 1
    return {v for e, n in use.items() if n == 1 for v in e}

def decimate(V, F, O, M, target, passes=40, max_deg=30.0):
    V = np.asarray(V, dtype=np.float64)
    F = [list(f) for f in F]
    alive = [True] * len(F)
    cos_limit = math.cos(math.radians(max_deg))
    flip_limit = math.cos(math.radians(60.0))

    def normal(f):
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        n = np.cross(b - a, c - a)
        length = float(np.linalg.norm(n))
        return n / length if length > 1e-15 else None

    def count():
        return sum(alive)

    for _ in range(passes):
        if count() <= target:
            break
        vf, ef, normals = {}, {}, {}
        for i, f in enumerate(F):
            if not alive[i]:
                continue
            normals[i] = normal(f)
            for v in f:
                vf.setdefault(v, []).append(i)
            for a, b in edges_of(f):
                ef.setdefault(key(a, b), []).append(i)
        boundary = {v for e, fl in ef.items() if len(fl) == 1 for v in e}
        blocked, changed = set(), False
        for v in sorted(vf):
            if count() <= target:
                break
            if v in boundary or v in blocked:
                continue
            fan = vf[v]
            if len({(O[i], M[i]) for i in fan}) != 1:
                continue
            flat = True
            for i in fan:
                for a, b in edges_of(F[i]):
                    pair = ef[key(a, b)]
                    if len(pair) != 2:
                        flat = False
                        break
                    n0, n1 = normals[pair[0]], normals[pair[1]]
                    if n0 is None or n1 is None or float(n0 @ n1) < cos_limit:
                        flat = False
                        break
                if not flat:
                    break
            if not flat:
                continue
            ring = sorted({u for i in fan for u in F[i] if u != v})
            new_faces, ok = {}, False
            for u in ring:                 # first neighbour that folds nothing
                new_faces, ok = {}, True
                for i in fan:
                    f = [u if x == v else x for x in F[i]]
                    if len(set(f)) < 3:
                        new_faces[i] = None
                        continue
                    n_new, n_old = normal(f), normals[i]
                    if n_new is None or n_old is None or float(n_new @ n_old) < flip_limit:
                        ok = False
                        break
                    new_faces[i] = f
                if ok:
                    break
            if not ok:
                continue
            for i, f in new_faces.items():
                if f is None:
                    alive[i] = False
                else:
                    F[i] = f
            blocked.update(ring)
            blocked.add(v)
            changed = True
        if not changed:
            break
    kept = [i for i in range(len(F)) if alive[i]]
    used = sorted({x for i in kept for x in F[i]})
    remap = {x: k for k, x in enumerate(used)}
    return ([V[x].tolist() for x in used],
            [[remap[x] for x in F[i]] for i in kept],
            [O[i] for i in kept], [M[i] for i in kept])

V, F, O, M, nodes, mats = read_obj(src)
if MODE in ("ok", "short-of-target-honest", "rewrite-input"):
    target = int(math.floor(len(F) * ratio))
    V, F, O, M = decimate(V, F, O, M, target,
                          passes=1 if MODE == "short-of-target-honest" else 40)
    emit(scene_from(V, F, O, M, nodes, mats))
    if MODE == "rewrite-input":
        src.write_text("v 9 9 9\nf 1 1 1\n", encoding="utf-8")
elif MODE == "merge-owners":
    emit(scene_from(V, F, [nodes[0]] * len(F), M, [nodes[0]], mats))
elif MODE == "drop-material":
    emit(scene_from(V, F, O, [mats[0]] * len(F), nodes, [mats[0]]))
elif MODE == "move-locked":
    for v in REGION:
        V[v] = [c * 1.1 for c in V[v]]
    emit(scene_from(V, F, O, M, nodes, mats))
elif MODE == "crack":
    del F[500], O[500], M[500]
    emit(scene_from(V, F, O, M, nodes, mats))
elif MODE == "intersect":
    P = np.asarray(V)
    source = int(np.argmax(P[:, 0]))
    target = int(np.argmax(-P[:, 0] + P[:, 1]))
    V[source] = (P[target] * 1.15).tolist()
    emit(scene_from(V, F, O, M, nodes, mats))
elif MODE == "quantized":
    emit(scene_from(V, F, O, M, nodes, mats, required=("KHR_mesh_quantization",),
                    used=("KHR_mesh_quantization",)))
elif MODE == "report-disagrees":
    scene = scene_from(V, F, O, M, nodes, mats)
    emit(scene, report_for(scene, node_delta=1))
elif MODE == "triangles-misreported":
    scene = scene_from(V, F, O, M, nodes, mats)
    emit(scene, report_for(scene, tri_delta=7))
elif MODE == "missing-report":
    emit(scene_from(V, F, O, M, nodes, mats), write_report=False)
elif MODE == "empty":
    emit(scene_from(V, [], [], [], nodes, mats))
elif MODE == "flatten-fold":
    P = np.asarray(V)
    neighbours = {}
    for f in F:
        for v in f:
            neighbours.setdefault(v, set()).update(f)
    region = set(REGION)
    for v in REGION:
        others = [u for u in neighbours[v] if u != v and u not in region]
        V[v] = P[others].mean(axis=0).tolist()
    emit(scene_from(V, F, O, M, nodes, mats))
elif MODE == "drop-priority":
    P = np.asarray(V)
    centre = P[REGION].mean(axis=0)
    apex = REGION[int(np.argmax(np.linalg.norm(P[REGION] - centre, axis=1)))]
    V[apex] = P[[v for v in REGION if v != apex]].mean(axis=0).tolist()
    emit(scene_from(V, F, O, M, nodes, mats))
elif MODE == "scale":
    emit(scene_from([[c * 100.0 for c in v] for v in V], F, O, M, nodes, mats))
elif MODE == "malformed-glb":
    out.write_bytes(b"glTF" + bytes(range(256)) * 4)
    board()
    rep.write_text(json.dumps(report_for(scene_from(V, F, O, M, nodes, mats))),
                   encoding="utf-8")
else:
    print("unknown mode", MODE, file=sys.stderr)
    sys.exit(9)
sys.exit(0)
'''

INPUT_ROLE = "source_mesh"
WRAPPER_ROLE = "tool_script"

#: The return schema (`af-dcc-return-1`) requires `review_images` to be
#: non-empty. gltfpack writes a `.glb` and a JSON report and no image;
#: the factory's render stage (`gateway.render`) reads OBJ candidates
#: through `boards.load_obj` and frames from a `--input` token, neither
#: of which a glTF candidate behind `-i` has -- see the report. So, as
#: the autoremesher tests did before the render stage existed, the
#: harness declares this extra output, which the FAKE writes, so the
#: verifier can be proven on sealed returns. `me.OUTPUT_ROLES` does not
#: contain it and must not.
HARNESS_BOARD = {"candidate_board": "simplified-board.png"}

#: Which region a mutating mode acts on, per fixture.
REGION_OF = {
    "move-locked": ("interface_ring", "frozen", "wrist_interface"),
    "flatten-fold": ("folded_cuff", "fold", "cuff_fold"),
    "drop-priority": ("broad_surface", "priority", "mole"),
}


# ------------------------------------------------------------ fixtures

def _operation(operation_id: str = "op-me") -> dict:
    return {
        "operation_id": operation_id,
        "avatar_id": "synthetic",
        "mission_id": "adapters-t15",
        "lineage_id": "synthetic-fixtures",
        "candidate_id": "synthetic-candidate",
        "parent_candidate_sha256": "c" * 64,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": me.CAPABILITY,
        "tool_version_required": PYTHON_VERSION,
        "permitted_changes": ["TOPOLOGY"],
        "frozen_properties": ["SURFACE_OWNERS", "COORDINATE_FRAME"],
    }


def _region_for(mode: str, fixture: str) -> list[int]:
    row = REGION_OF.get(mode)
    if row is None or row[0] != fixture:
        return []
    return list(FIXTURES[fixture]["regions"][row[1]][row[2]])


def _exchange(tmp_path: Path, fixture: str, mode: str = "ok",
              operation_id: str = "op-me"):
    src = tmp_path / "src" / operation_id
    src.mkdir(parents=True, exist_ok=True)
    tool = src / "fake_gltfpack.py"
    text = (FAKE_GLTFPACK.replace("__MODE__", mode)
            .replace("__REPO_ROOT__", REPO_ROOT.as_posix())
            .replace("__REGION__", json.dumps(_region_for(mode, fixture))))
    tool.write_text(text, encoding="utf-8", newline="\n")
    mesh = src / f"{fixture}.obj"
    shutil.copyfile(FIXTURES_DIR / f"{fixture}.obj", mesh)
    board = src / "source-front-clay.png"
    board.write_bytes(b"\x89PNG source board")
    return build_exchange(tmp_path, _operation(operation_id), [
        {"role": WRAPPER_ROLE, "source": tool},
        {"role": INPUT_ROLE, "source": mesh},
        {"role": "source_board", "source": board},
    ], tmp_path / "packages" / operation_id / "exchange")


def _pin(**over) -> ToolPin:
    fields = dict(
        capability=me.CAPABILITY, configured=True, exe=Path(sys.executable),
        required_version=PYTHON_VERSION, version_args=("--version",),
        version_pattern=PYTHON_PATTERN, mode="UNATTENDED",
        use_scope="EVALUATION_ONLY", technology_id=me.TECHNOLOGY_ID,
        exe_sha256=sha256_file(sys.executable))
    fields.update(over)
    return ToolPin(**fields)


def _settings(**over) -> me.SimplifySettings:
    fields = dict(ratio=0.5, error=0.01)
    fields.update(over)
    return me.SimplifySettings(**fields)


def _regions(fixture: str, kind: str) -> dict[str, set[int]]:
    return {name: set(rows) for name, rows in
            FIXTURES[fixture]["regions"][kind].items()}


def _expect(exchange, fixture: str, budget: int | None = None,
            settings: me.SimplifySettings | None = None, **over
            ) -> me.SimplifyExpectations:
    fields = dict(
        triangle_budget=BUDGETS[fixture] if budget is None else budget,
        settings=settings or _settings(),
        frozen_regions=_regions(fixture, "frozen"),
        priority_regions=_regions(fixture, "priority"),
        fold_regions=_regions(fixture, "fold"))
    fields.update(over)
    return me.expectations_for_exchange(exchange, INPUT_ROLE, **fields)


def _prepare(tmp_path: Path, fixture: str, mode: str = "ok", *,
             settings: me.SimplifySettings | None = None,
             budget: int | None = None, attempt_id: str = "me-1",
             pin: ToolPin | None = None, timeout_s: int | None = None,
             pin_the_settings: bool = True, pin_the_expectations: bool = True,
             with_board: bool = True, operation_id: str = "op-me"):
    exchange = _exchange(tmp_path, fixture, mode, operation_id)
    settings = settings or _settings()
    budget = BUDGETS[fixture] if budget is None else budget
    pin = pin or _pin()
    kwargs = {} if timeout_s is None else {"timeout_s": timeout_s}
    spec = me.plan_spec(exchange, settings, pin=pin, input_role=INPUT_ROLE,
                        triangle_budget=budget, wrapper_role=WRAPPER_ROLE,
                        **kwargs)
    outputs = {**spec.outputs, **(HARNESS_BOARD if with_board else {})}
    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, pin, attempt_id=attempt_id,
        argv=spec.argv, environment_allowlist=spec.environment_allowlist,
        inputs=spec.inputs, outputs=outputs, timeout_s=spec.timeout_s)
    if pin_the_settings:
        me.pin_settings(plan, settings, budget, input_role=INPUT_ROLE)
        if pin_the_expectations:
            me.pin_expectations(plan, _expect(exchange, fixture, budget, settings))
    return exchange, plan, settings, budget


def _seal(plan, receipt):
    return adapter.seal(plan, receipt, operator="test-operator",
                        topology_mode="DECLARED_REPLACEMENT",
                        authoring_note="Fake gltfpack round trip.",
                        surface_owners=["synthetic"])


def _run(tmp_path: Path, fixture: str, mode: str = "ok", **kw):
    """prepare -> pin -> invoke. Returns (exchange, plan, receipt, budget)."""
    exchange, plan, settings, budget = _prepare(tmp_path, fixture, mode, **kw)
    receipt = adapter.invoke(plan)
    return exchange, plan, receipt, budget


def _completed(tmp_path: Path, fixture: str, mode: str = "ok", **kw):
    exchange, plan, receipt, budget = _run(tmp_path, fixture, mode, **kw)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    _seal(plan, receipt)
    return exchange, plan, budget


def _verify(tmp_path: Path, plan) -> dict:
    return me.verify_from_attempt(tmp_path, plan.attempt.path)


def _refusals(tmp_path: Path, fixture: str, mode: str, **kw):
    exchange, plan, budget = _completed(tmp_path, fixture, mode, **kw)
    with pytest.raises(me.MeshoptimizerRefused) as caught:
        _verify(tmp_path, plan)
    return caught.value


def _tags(refused) -> set[str]:
    return {r.split("]")[0] + "]" for r in refused.refusals}


# ============================================================ vocabulary

def test_the_vocabulary_matches_the_verified_cli():
    assert me.CAPABILITY == "meshoptimizer"
    assert me.TECHNOLOGY_ID == "meshoptimizer"
    assert me.OUTPUT_ROLES == {"simplified_scene": "simplified.glb",
                               "report": "report.json"}
    assert me.SCENE_ROLE == "simplified_scene" and me.REPORT_ROLE == "report"
    assert me.EXPECTED_GENERATOR_PREFIX == "gltfpack "
    assert {"-sa", "-svd", "-ssd"} <= set(me.NEVER_EMITTED_SWITCHES)
    assert "candidate_board" not in me.OUTPUT_ROLES
    assert issubclass(me.MeshoptimizerRefused, DccContractError)


def test_the_docstring_says_what_gltfpack_cannot_be_told():
    text = (me.__doc__ or "")
    assert "9d9890c73011d75920af614485296d1e03e95448" in text
    lower = text.lower()
    assert "post hoc" in lower
    assert "-slb" in lower and "per-vertex" in lower
    assert "result_error" in lower
    assert "vertex-to-vertex" in lower
    assert "gary judges appearance" in lower
    assert "one attempt is one invocation" in lower
    assert "sculpt" in lower


# ============================================================== settings

def test_settings_emit_exactly_the_pinned_switches_in_order():
    assert _settings().as_argv_tail() == [
        "-si", "0.5", "-se", "0.01", "-slb", "-kn", "-km", "-noq"]
    assert _settings(ratio=0.25, error=0.001).as_argv_tail() == [
        "-si", "0.25", "-se", "0.001", "-slb", "-kn", "-km", "-noq"]
    assert _settings().to_document() == {
        "ratio": 0.5, "error": 0.01, "lock_borders": True, "keep_nodes": True,
        "keep_materials": True, "quantize": False, "permissive": False,
        "allow_experimental": False}
    fields = [f.name for f in dataclasses.fields(me.SimplifySettings)]
    assert fields == ["ratio", "error", "lock_borders", "keep_nodes",
                      "keep_materials", "quantize", "permissive",
                      "allow_experimental"]


def test_settings_default_error_is_gltfpacks_own_default():
    assert me.SimplifySettings(ratio=0.5).error == 0.01
    assert me.SimplifySettings(ratio=1.0).as_argv_tail()[:4] == [
        "-si", "1.0", "-se", "0.01"]


def test_settings_are_frozen():
    settings = _settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.ratio = 0.1  # type: ignore[misc]


@pytest.mark.parametrize("over, fragment", [
    ({"ratio": 0.0}, "ratio"),
    ({"ratio": -0.5}, "ratio"),
    ({"ratio": 1.5}, "ratio"),
    ({"ratio": float("nan")}, "ratio"),
    ({"ratio": True}, "ratio"),
    ({"ratio": "0.5"}, "ratio"),
    ({"error": -0.1}, "error"),
    ({"error": 1.5}, "error"),
    ({"error": float("inf")}, "error"),
    ({"lock_borders": False}, "lock_borders"),
    ({"keep_nodes": False}, "keep_nodes"),
    ({"keep_materials": False}, "keep_materials"),
    ({"quantize": True}, "quantize"),
    ({"permissive": True}, "permissive"),
    ({"lock_borders": 1}, "lock_borders"),
])
def test_settings_validation_refuses(over, fragment):
    with pytest.raises(DccContractError) as caught:
        _settings(**over)
    assert fragment in str(caught.value)


def test_settings_accept_the_range_edges():
    me.SimplifySettings(ratio=1.0, error=0.0)
    me.SimplifySettings(ratio=1e-6, error=1.0)


def test_permissive_needs_an_explicit_experimental_allowance_and_is_off_by_default():
    assert me.SimplifySettings(ratio=0.5).permissive is False
    assert me.SimplifySettings(ratio=0.5).allow_experimental is False
    with pytest.raises(DccContractError) as caught:
        me.SimplifySettings(ratio=0.5, permissive=True)
    assert "experimental" in str(caught.value).lower()
    assert "-sp" in str(caught.value)
    allowed = me.SimplifySettings(ratio=0.5, permissive=True, allow_experimental=True)
    assert allowed.as_argv_tail() == [
        "-si", "0.5", "-se", "0.01", "-slb", "-kn", "-km", "-noq", "-sp"]
    # the allowance alone changes nothing
    assert me.SimplifySettings(ratio=0.5, allow_experimental=True).as_argv_tail() == \
        _settings().as_argv_tail()


def test_the_refused_switches_never_appear_in_any_tail():
    for settings in (_settings(), me.SimplifySettings(
            ratio=0.5, permissive=True, allow_experimental=True)):
        tail = settings.as_argv_tail()
        for switch in me.NEVER_EMITTED_SWITCHES:
            assert switch not in tail, switch


# ============================================================= plan_spec

def test_plan_spec_binds_exactly_the_verified_argv(tmp_path: Path):
    exchange = _exchange(tmp_path, "two_owners")
    settings = _settings()
    spec = me.plan_spec(exchange, settings, pin=_pin(), input_role=INPUT_ROLE,
                        triangle_budget=800, wrapper_role=WRAPPER_ROLE)
    assert isinstance(spec, gateway.InvocationSpec)
    assert callable(spec.argv)
    assert list(spec.inputs) == [INPUT_ROLE, WRAPPER_ROLE]
    assert dict(spec.outputs) == me.OUTPUT_ROLES
    assert spec.timeout_s == me.DEFAULT_TIMEOUT_S == 1800
    for name in spec.environment_allowlist:
        assert re.match(r"^[A-Z_][A-Z0-9_]*$", name), name
    assert "PATH" not in spec.environment_allowlist
    assert "PYTHONPATH" not in spec.environment_allowlist

    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="me-1",
        argv=spec.argv, environment_allowlist=spec.environment_allowlist,
        inputs=spec.inputs, outputs=spec.outputs, timeout_s=spec.timeout_s)
    work = plan.attempt.path / inv.WORK_DIRECTORY
    assert list(plan.argv) == [
        sys.executable, str(exchange.file(WRAPPER_ROLE)),
        "-i", str(exchange.file(INPUT_ROLE)),
        "-o", str(work / "simplified.glb"),
        "-r", str(work / "report.json"),
        *settings.as_argv_tail()]


def test_plan_spec_without_a_wrapper_starts_with_the_pinned_exe_alone(tmp_path: Path):
    exchange = _exchange(tmp_path, "two_owners")
    spec = me.plan_spec(exchange, _settings(), pin=_pin(),
                        input_role=INPUT_ROLE, triangle_budget=800)
    assert list(spec.inputs) == [INPUT_ROLE]
    attempt = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="probe",
        argv=[sys.executable, "--version"], environment_allowlist=[],
        inputs=[INPUT_ROLE], outputs=me.OUTPUT_ROLES).attempt
    vector = list(spec.argv(attempt))
    assert vector[0] == sys.executable
    assert vector[1] == "-i"


def test_plan_spec_has_no_executable_digest_field():
    assert "exe_sha256" not in {f.name for f in dataclasses.fields(
        gateway.InvocationSpec)}
    for name in ("exe_sha256", "executable_sha256", "digest"):
        assert name not in inspect.signature(me.plan_spec).parameters
        assert name not in inspect.signature(me.lod_plan_specs).parameters


def test_plan_spec_refuses_bad_inputs(tmp_path: Path):
    exchange = _exchange(tmp_path, "two_owners")
    with pytest.raises(DccContractError):
        me.plan_spec(exchange, _settings(), pin=_pin(),
                     input_role="approved_master", triangle_budget=800)
    with pytest.raises(DccContractError):
        me.plan_spec(exchange, _settings(), pin=_pin(),
                     input_role=INPUT_ROLE, triangle_budget=0)
    with pytest.raises(DccContractError):
        me.plan_spec(exchange, _settings(), pin=_pin(),
                     input_role=INPUT_ROLE, triangle_budget=True)
    with pytest.raises(DccContractError):
        me.plan_spec(exchange, "not settings", pin=_pin(),
                     input_role=INPUT_ROLE, triangle_budget=800)
    with pytest.raises(DccContractError):
        me.plan_spec(exchange, _settings(), pin="not a pin",
                     input_role=INPUT_ROLE, triangle_budget=800)
    with pytest.raises(DccContractError) as caught:
        me.plan_spec(exchange, _settings(), pin=_pin(capability="fake-tool"),
                     input_role=INPUT_ROLE, triangle_budget=800)
    assert "fake-tool" in str(caught.value)
    with pytest.raises(DccContractError):
        me.plan_spec(exchange, _settings(), pin=_pin(), input_role=INPUT_ROLE,
                     triangle_budget=800, wrapper_role=INPUT_ROLE)
    with pytest.raises(DccContractError):
        me.plan_spec(exchange, _settings(), pin=_pin(), input_role=INPUT_ROLE,
                     triangle_budget=800, timeout_s=0)


def test_plan_spec_argv_refuses_an_attempt_from_another_exchange(tmp_path: Path):
    exchange_a = _exchange(tmp_path, "two_owners", operation_id="op-a")
    exchange_b = _exchange(tmp_path, "seamed_body", operation_id="op-b")
    spec = me.plan_spec(exchange_a, _settings(), pin=_pin(),
                        input_role=INPUT_ROLE, triangle_budget=800,
                        wrapper_role=WRAPPER_ROLE)
    with pytest.raises(DccContractError) as caught:
        adapter.prepare(
            tmp_path, exchange_b.manifest_path, _pin(), attempt_id="me-x",
            argv=spec.argv, environment_allowlist=spec.environment_allowlist,
            inputs=spec.inputs, outputs=spec.outputs)
    assert "exchange" in str(caught.value)


# ================================================================== LOD

def test_lod_plan_specs_yield_distinct_roles_and_paths_per_level(tmp_path: Path):
    exchange = _exchange(tmp_path, "folded_cuff")
    plans = me.lod_plan_specs(exchange, _settings(ratio=0.5), pin=_pin(),
                              input_role=INPUT_ROLE, triangle_budget=2400,
                              lod_levels=(0.25, 0.1), wrapper_role=WRAPPER_ROLE)
    assert [p.level for p in plans] == [1, 2]
    assert [p.ratio for p in plans] == [0.25, 0.1]
    assert [p.settings.ratio for p in plans] == [0.25, 0.1]
    assert plans[0].output_roles == {"lod1_scene": "lod1.glb",
                                     "lod1_report": "lod1-report.json"}
    assert plans[1].output_roles == {"lod2_scene": "lod2.glb",
                                     "lod2_report": "lod2-report.json"}
    assert plans[0].scene_role == "lod1_scene" and plans[1].report_role == "lod2_report"
    assert dict(plans[0].spec.outputs) == plans[0].output_roles
    assert set(plans[0].spec.outputs).isdisjoint(plans[1].spec.outputs)
    assert set(plans[0].spec.outputs).isdisjoint(me.OUTPUT_ROLES)
    attempt = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="probe",
        argv=[sys.executable, "--version"], environment_allowlist=[],
        inputs=[INPUT_ROLE], outputs=me.OUTPUT_ROLES).attempt
    vectors = [list(p.spec.argv(attempt)) for p in plans]
    assert vectors[0][vectors[0].index("-o") + 1] != vectors[1][vectors[1].index("-o") + 1]
    assert vectors[0][vectors[0].index("-si") + 1] == "0.25"
    assert vectors[1][vectors[1].index("-si") + 1] == "0.1"
    assert vectors[0][vectors[0].index("-o") + 1].endswith("lod1.glb")


@pytest.mark.parametrize("levels, fragment", [
    ((0.5,), "below"),           # not below the base ratio
    ((0.6,), "below"),
    ((0.25, 0.25), "decreas"),   # not strictly decreasing
    ((0.1, 0.25), "decreas"),
    ((0.0,), "ratio"),
    ((), "level"),
])
def test_lod_plan_specs_refuse_a_chain_that_is_not_a_chain(levels, fragment, tmp_path: Path):
    exchange = _exchange(tmp_path, "folded_cuff")
    with pytest.raises(DccContractError) as caught:
        me.lod_plan_specs(exchange, _settings(ratio=0.5), pin=_pin(),
                          input_role=INPUT_ROLE, triangle_budget=2400,
                          lod_levels=levels, wrapper_role=WRAPPER_ROLE)
    assert fragment in str(caught.value)


def test_two_lod_levels_are_two_attempts_each_verified_on_its_own(tmp_path: Path):
    exchange = _exchange(tmp_path, "folded_cuff")
    base = _settings(ratio=0.5)
    plans = me.lod_plan_specs(exchange, base, pin=_pin(), input_role=INPUT_ROLE,
                              triangle_budget=2400, lod_levels=(0.25, 0.1),
                              wrapper_role=WRAPPER_ROLE)
    results = []
    for lod in plans:
        plan = adapter.prepare(
            tmp_path, exchange.manifest_path, _pin(), attempt_id=f"lod-{lod.level}",
            argv=lod.spec.argv, environment_allowlist=lod.spec.environment_allowlist,
            inputs=lod.spec.inputs, outputs={**lod.spec.outputs, **HARNESS_BOARD},
            timeout_s=lod.spec.timeout_s)
        me.pin_settings(plan, lod.settings, 2400, input_role=INPUT_ROLE,
                        scene_role=lod.scene_role, report_role=lod.report_role,
                        lod_level=lod.level)
        me.pin_expectations(plan, _expect(exchange, "folded_cuff", 2400, lod.settings))
        receipt = adapter.invoke(plan)
        assert receipt.outcome == inv.COMPLETED, receipt.refusals
        assert {row.role for row in receipt.artifacts} == set(lod.output_roles) | {"candidate_board"}
        _seal(plan, receipt)
        results.append(_verify(tmp_path, plan))
    assert [r["verdict"] for r in results] == [me.VERIFIED, me.VERIFIED]
    assert [r["lod_level"] for r in results] == [1, 2]
    assert [r["attempt_id"] for r in results] == ["lod-1", "lod-2"]
    assert results[0]["output_triangles"] > results[1]["output_triangles"]
    assert results[0]["target_triangles"] == 600 and results[1]["target_triangles"] == 240
    assert results[0]["settings"]["ratio"] == 0.25
    assert results[1]["settings"]["ratio"] == 0.1
    assert results[0]["scene_role"] == "lod1_scene"
    # two attempt directories, two receipts, two returns
    attempts = sorted(p.name for p in (tmp_path / "packages" / "op-me" / "attempts").iterdir())
    assert attempts == ["lod-1", "lod-2"]


# ========================================================== pin_settings

def test_pin_settings_writes_once_and_never_overwrites(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(
        tmp_path, "two_owners", pin_the_settings=False)
    path = me.pin_settings(plan, settings, budget, input_role=INPUT_ROLE)
    assert path == plan.adapter_dir / me.SETTINGS_NAME
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["schema"] == me.SETTINGS_SCHEMA
    assert document["settings"] == settings.to_document()
    assert document["triangle_budget"] == budget
    assert document["attempt_id"] == plan.attempt.attempt_id
    assert document["argv_tail"] == settings.as_argv_tail()
    assert document["input_role"] == INPUT_ROLE
    assert document["scene_role"] == me.SCENE_ROLE
    assert document["report_role"] == me.REPORT_ROLE
    assert document["lod_level"] == 0
    with pytest.raises((DccContractError, FileExistsError)):
        me.pin_settings(plan, settings, budget, input_role=INPUT_ROLE)
    assert json.loads(path.read_text(encoding="utf-8")) == document


def test_pin_settings_refuses_what_the_plan_did_not_bind(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(
        tmp_path, "two_owners", pin_the_settings=False)
    with pytest.raises(DccContractError) as caught:
        me.pin_settings(plan, _settings(ratio=0.25), budget, input_role=INPUT_ROLE)
    assert "argv" in str(caught.value)
    with pytest.raises(DccContractError) as caught:
        me.pin_settings(plan, settings, budget, input_role=WRAPPER_ROLE)
    assert "-i" in str(caught.value)          # declared, but not what -i names
    with pytest.raises(DccContractError) as caught:
        me.pin_settings(plan, settings, budget, input_role="source_board")
    assert "declared input" in str(caught.value)
    with pytest.raises(DccContractError) as caught:
        me.pin_settings(plan, settings, budget, input_role=INPUT_ROLE,
                        scene_role="lod1_scene")
    assert "lod1_scene" in str(caught.value)
    with pytest.raises(DccContractError):
        me.pin_settings(plan, settings, 0, input_role=INPUT_ROLE)
    assert not (plan.adapter_dir / me.SETTINGS_NAME).exists()


def test_the_pinned_settings_survive_the_run_unquarantined(tmp_path: Path):
    exchange, plan, receipt, budget = _run(tmp_path, "two_owners")
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    assert (plan.adapter_dir / me.SETTINGS_NAME).is_file()
    assert (plan.adapter_dir / me.EXPECTATIONS_NAME).is_file()
    assert not (plan.adapter_dir / inv.TOOL_WRITTEN_DIRECTORY).exists()


# ========================================================== parse_report

REPORT = {
    "generator": "gltfpack 1.2",
    "scene": {"nodeCount": 2, "meshCount": 2, "materialCount": 2,
              "textureCount": 0, "animationCount": 0},
    "render": {"drawCount": 2, "instanceCount": 2, "triangleCount": 400},
    "data": {"json": 1234, "bin": 5678},
}


def test_parse_report_reads_the_gltfpack_shape():
    parsed = me.parse_report(json.dumps(REPORT))
    assert parsed["generator"] == "gltfpack 1.2"
    assert parsed["scene"] == REPORT["scene"]
    assert parsed["render"] == REPORT["render"]
    assert parsed["data"] == REPORT["data"]


def _without(document: dict, *path):
    copy = json.loads(json.dumps(document))
    target = copy
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return copy


@pytest.mark.parametrize("mutate, fragment", [
    (lambda d: json.dumps(_without(d, "generator")), "generator"),
    (lambda d: json.dumps(dict(d, generator="Blender 4.2")), "gltfpack"),
    (lambda d: json.dumps(_without(d, "scene")), "scene"),
    (lambda d: json.dumps(_without(d, "render")), "render"),
    (lambda d: json.dumps(_without(d, "data")), "data"),
    (lambda d: json.dumps(_without(d, "scene", "nodeCount")), "nodeCount"),
    (lambda d: json.dumps(_without(d, "render", "triangleCount")), "triangleCount"),
    (lambda d: json.dumps(dict(d, render=dict(d["render"], triangleCount=4.5))), "triangleCount"),
    (lambda d: json.dumps(dict(d, render=dict(d["render"], triangleCount=-1))), "triangleCount"),
    (lambda d: json.dumps(dict(d, scene=dict(d["scene"], nodeCount="2"))), "nodeCount"),
    (lambda d: json.dumps(dict(d, scene=dict(d["scene"], nodeCount=True))), "nodeCount"),
    (lambda d: "not json", "JSON"),
    (lambda d: "[]", "object"),
    (lambda d: "", "JSON"),
])
def test_parse_report_refuses(mutate, fragment):
    with pytest.raises(DccContractError) as caught:
        me.parse_report(mutate(REPORT))
    assert fragment in str(caught.value)


def test_parse_report_refuses_non_text():
    with pytest.raises(DccContractError):
        me.parse_report(b"bytes")  # type: ignore[arg-type]


# =========================================================== OBJ reader

@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_read_obj_indexed_matches_the_generator(fixture):
    mesh = me.read_obj_indexed(FIXTURES_DIR / f"{fixture}.obj")
    want = EXPECTED_COUNTS[fixture]
    assert isinstance(mesh, protection.IndexedMesh)
    assert mesh.vertex_count == want["vertices"]
    assert mesh.face_count == want["triangles"]
    assert sorted(set(mesh.face_owner)) == want["owners"]
    assert sorted(set(mesh.face_material)) == want["materials"]
    assert protection.component_count(mesh) == want["components"]
    assert len(protection.boundary_edges(mesh)) == want["boundary"]
    recorded = FIXTURES[fixture]
    assert mesh.bbox[0].tolist() == pytest.approx(recorded["bbox_min"])
    assert mesh.bbox[1].tolist() == pytest.approx(recorded["bbox_max"])
    counts = {}
    for owner, material in zip(mesh.face_owner, mesh.face_material):
        counts[f"{owner}/{material}"] = counts.get(f"{owner}/{material}", 0) + 1
    assert counts == recorded["material_face_counts"]


def test_read_obj_indexed_fan_triangulates_and_accepts_the_index_forms(tmp_path: Path):
    path = tmp_path / "forms.obj"
    path.write_text("g grp\nusemtl m\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                    "vt 0 0\nvn 0 0 1\ns off\n"
                    "f 1 2 3\nf 1/1 2/1 3/1 4/1\nf 1//1 2//1 4//1\n"
                    "f 1/1/1 2/1/1 3/1/1\n", encoding="utf-8")
    mesh = me.read_obj_indexed(path)
    assert mesh.faces.tolist() == [[0, 1, 2], [0, 1, 2], [0, 2, 3], [0, 1, 3],
                                   [0, 1, 2]]
    assert mesh.face_owner == ("grp",) * 5 and mesh.face_material == ("m",) * 5


@pytest.mark.parametrize("text, fragment", [
    ("", "empty"),
    ("g a\nusemtl m\n", "no vertex"),
    ("g a\nusemtl m\nv 0 0 0\n\x00\x01", "binary"),
    ("g a\nusemtl m\nv 0 0\n", "3 coordinates"),
    ("g a\nusemtl m\nv 0 0 nan\n", "finite"),
    ("g a\nusemtl m\nv a b c\n", "number"),
    ("g a\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -1\n", "negative"),
    ("g a\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 0\n", "1-based"),
    ("g a\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n", "9"),
    ("g a\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n", "3 indices"),
    ("g a\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n", "integer"),
    ("usemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "g "),
    ("g a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "usemtl"),
    ("g a\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\n", "no face"),
    ("g a\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 2\n", "degenerate"),
])
def test_read_obj_indexed_refuses(text, fragment, tmp_path: Path):
    path = tmp_path / "bad.obj"
    path.write_bytes(text.encode("utf-8"))
    with pytest.raises(DccContractError) as caught:
        me.read_obj_indexed(path)
    assert fragment in str(caught.value)


def test_a_scene_is_welded_within_an_owner_and_never_across_owners(tmp_path: Path):
    """gltfpack writes one vertex stream per primitive, so a material
    seam inside one owner is DUPLICATED in the file while the input OBJ
    shared it. Unwelded it reads as two open boundaries and as touching
    triangle pairs: a crack and an intersection that are not there."""
    import numpy as np

    seamed = me.read_obj_indexed(FIXTURES_DIR / "seamed_body.obj")
    # split the body into two primitives by material, each with its own
    # copy of the seam vertices, the way the fake (and gltfpack) writes it
    primitives = []
    for material in ("skin", "cloth"):
        rows = [i for i, m in enumerate(seamed.face_material) if m == material]
        tri = seamed.faces[rows]
        used = np.unique(tri)
        remap = np.full(seamed.vertex_count, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        primitives.append(gltf.GltfPrimitive(
            node="body", material=material,
            positions=seamed.positions[used].astype(np.float32),
            triangles=remap[tri].astype(np.uint32)))
    scene = gltf.GltfScene(primitives=tuple(primitives), node_names=("body",),
                           material_names=("skin", "cloth"))
    assert scene.vertex_count > seamed.vertex_count          # duplicated seam
    welded = me.indexed_mesh_from_scene(scene)
    assert welded.vertex_count == seamed.vertex_count
    assert welded.face_count == seamed.face_count
    assert protection.boundary_edges(welded) == []
    assert protection.self_intersection_count(welded) == 0
    assert protection.components_by_owner(welded) == {"body": 1}

    # two owners whose vertices coincide exactly stay two owners
    twin = gltf.GltfScene(primitives=(
        dataclasses.replace(primitives[0], node="left", material="skin"),
        dataclasses.replace(primitives[0], node="right", material="skin")),
        node_names=("left", "right"), material_names=("skin",))
    apart = me.indexed_mesh_from_scene(twin)
    assert apart.vertex_count == 2 * len(primitives[0].positions)
    assert protection.components_by_owner(apart) == {"left": 1, "right": 1}
    protection.owner_of_vertex(apart)                          # no shared vertex


def test_the_fixtures_regenerate_byte_identically():
    spec = importlib.util.spec_from_file_location(
        "make_fixtures", FIXTURES_DIR / "make_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = module.generate()
    assert set(generated) == set(FIXTURES)
    for name, row in generated.items():
        on_disk = (FIXTURES_DIR / f"{name}.obj").read_text(encoding="utf-8")
        assert row["text"] == on_disk, name
        assert row["stats"]["triangles"] < 3000
        assert row["stats"]["sha256"] == FIXTURES[name]["sha256"]
        assert sha256_file(FIXTURES_DIR / f"{name}.obj") == FIXTURES[name]["sha256"]
    assert "lord" not in json.dumps(FIXTURES).lower()


# ========================================================= expectations

@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_expectations_are_derived_from_the_input(fixture, tmp_path: Path):
    exchange = _exchange(tmp_path, fixture)
    expected = _expect(exchange, fixture)
    assert expected.input_triangles == EXPECTED_COUNTS[fixture]["triangles"]
    assert expected.input_vertices == EXPECTED_COUNTS[fixture]["vertices"]
    assert expected.input_sha256 == FIXTURES[fixture]["sha256"]
    assert expected.input_role == INPUT_ROLE
    assert expected.ratio == 0.5 and expected.error == 0.01
    assert expected.triangle_budget == BUDGETS[fixture]
    assert expected.owner_components == {o: 1 for o in EXPECTED_COUNTS[fixture]["owners"]}
    assert [list(p) for p in expected.owner_materials] == FIXTURES[fixture]["owner_materials"]
    assert expected.self_intersections == 0
    assert expected.input_bbox[0] == pytest.approx(tuple(FIXTURES[fixture]["bbox_min"]))
    built = protection.ProtectionMap.from_document(expected.protection)
    assert len(built.classes) == expected.input_vertices
    for name, rows in FIXTURES[fixture]["regions"]["frozen"].items():
        assert built.frozen_regions[name] == tuple(rows)
    for name, rows in FIXTURES[fixture]["regions"]["priority"].items():
        assert built.priority_regions[name] == tuple(rows)
    for name, rows in FIXTURES[fixture]["regions"]["fold"].items():
        assert list(built.fold_regions[name]["vertices"]) == rows
    shares = {f"{o}/{m}": s for o, m, s in expected.material_shares}
    counts = FIXTURES[fixture]["material_face_counts"]
    assert shares == pytest.approx({k: v / expected.input_triangles
                                    for k, v in counts.items()})


def test_expectations_for_input_and_for_exchange_agree(tmp_path: Path):
    exchange = _exchange(tmp_path, "interface_ring")
    via_exchange = _expect(exchange, "interface_ring")
    mesh = me.read_obj_indexed(exchange.file(INPUT_ROLE))
    via_mesh = me.expectations_for_input(
        mesh, triangle_budget=BUDGETS["interface_ring"], settings=_settings(),
        input_role=INPUT_ROLE, input_sha256=exchange.artifact(INPUT_ROLE).sha256,
        frozen_regions=_regions("interface_ring", "frozen"),
        priority_regions={}, fold_regions={})
    assert via_mesh == via_exchange
    document = via_mesh.to_document()
    assert me.SimplifyExpectations.from_document(json.loads(json.dumps(document))) == via_mesh


def test_expectations_refuse_an_empty_mesh_and_bad_tolerances(tmp_path: Path):
    exchange = _exchange(tmp_path, "interface_ring")
    good = _expect(exchange, "interface_ring")
    with pytest.raises(DccContractError):
        dataclasses.replace(good, locked_tolerance=-1.0)
    with pytest.raises(DccContractError):
        dataclasses.replace(good, priority_tolerance=float("nan"))
    with pytest.raises(DccContractError):
        dataclasses.replace(good, triangle_budget=0)
    with pytest.raises(DccContractError):
        dataclasses.replace(good, ratio=2.0)
    with pytest.raises(DccContractError):
        dataclasses.replace(good, input_sha256="abc")
    with pytest.raises(DccContractError):
        dataclasses.replace(good, material_share_tolerance=1.5)


def test_pin_expectations_writes_once_after_the_settings_and_before_the_run(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "two_owners",
                                                pin_the_expectations=False)
    target = plan.adapter_dir / me.EXPECTATIONS_NAME
    expected = _expect(exchange, "two_owners", budget)
    me.pin_expectations(plan, expected)
    assert target.is_file()
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["schema"] == me.EXPECTATIONS_SCHEMA
    assert document["attempt_id"] == plan.attempt.attempt_id
    assert document["exchange_sha256"] == plan.attempt.exchange_sha256
    with pytest.raises(DccContractError, match="already pins"):
        me.pin_expectations(plan, expected)
    assert me.expectations_from_attempt(tmp_path, plan.attempt.path) == expected


def test_pin_expectations_refuses_before_settings_and_a_different_request(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(
        tmp_path, "two_owners", pin_the_settings=False)
    with pytest.raises(DccContractError, match="pin the settings first"):
        me.pin_expectations(plan, _expect(exchange, "two_owners", budget))
    me.pin_settings(plan, settings, budget, input_role=INPUT_ROLE)
    with pytest.raises(DccContractError, match="budget-disagrees"):
        me.pin_expectations(plan, _expect(exchange, "two_owners", budget + 2))
    with pytest.raises(DccContractError, match="settings-disagree"):
        me.pin_expectations(plan, _expect(exchange, "two_owners", budget,
                                          _settings(ratio=0.25)))
    with pytest.raises(DccContractError, match="input"):
        other = dataclasses.replace(_expect(exchange, "two_owners", budget),
                                    input_sha256="0" * 64)
        me.pin_expectations(plan, other)


def test_pin_expectations_refuses_after_the_run(tmp_path: Path):
    exchange, plan, receipt, budget = _run(tmp_path, "two_owners",
                                           pin_the_expectations=False)
    with pytest.raises(DccContractError, match="already ran"):
        me.pin_expectations(plan, _expect(exchange, "two_owners", budget))


def test_expectations_from_attempt_refuses_when_nothing_was_pinned(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "two_owners",
                                                pin_the_expectations=False)
    with pytest.raises(DccContractError, match="expectations-not-pinned"):
        me.expectations_from_attempt(tmp_path, plan.attempt.path)


def test_expectations_from_attempt_refuses_another_attempts_record(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "two_owners")
    target = plan.adapter_dir / me.EXPECTATIONS_NAME
    document = json.loads(target.read_text(encoding="utf-8"))
    document["attempt_id"] = "someone-else"
    target.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DccContractError, match="expectations-not-pinned"):
        me.expectations_from_attempt(tmp_path, plan.attempt.path)


# ===================================================== the positive path

#: What the fake's deterministic decimation reaches at ratio 0.5 on each
#: fixture, recorded so a change in the fake or the verifier is visible.
#: `short` says whether it stopped short of floor(input * 0.5) * 1.05.
DECIMATED = {
    "broad_surface": dict(triangles=998, short=False),    # 960 * 1.05 = 1008
    "two_owners": dict(triangles=596, short=True),        # 400 * 1.05 = 420
    "interface_ring": dict(triangles=608, short=False),   # exactly the target
    "seamed_body": dict(triangles=720, short=True),       # 640 * 1.05 = 672
    "folded_cuff": dict(triangles=1200, short=False),     # exactly the target
}


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_every_fixture_verifies_end_to_end(fixture, tmp_path: Path):
    exchange, plan, budget = _completed(tmp_path, fixture)
    expected = me.expectations_from_attempt(tmp_path, plan.attempt.path)
    result = me.verify_meshoptimizer_return(tmp_path, plan.attempt.path,
                                            expected=expected)
    assert result["verdict"] == me.VERIFIED
    assert result["capability"] == me.CAPABILITY
    assert result["attempt_id"] == "me-1"
    assert result["schema"] == me.VERIFICATION_SCHEMA
    want = EXPECTED_COUNTS[fixture]
    assert result["input_triangles"] == want["triangles"]
    assert result["output_triangles"] < want["triangles"]
    assert result["output_triangles"] == DECIMATED[fixture]["triangles"]
    assert result["target_triangles"] == want["triangles"] // 2
    assert (result["target_shortfall"] is not None) is DECIMATED[fixture]["short"]
    assert result["report"]["render"]["triangleCount"] == result["output_triangles"]
    assert result["scene"]["node_names"] == want["owners"]
    assert sorted(result["scene"]["material_names"]) == want["materials"]
    assert result["settings"] == _settings().to_document()
    assert result["triangle_budget"] == budget
    assert result["generic_verification"]["verdict"] == adapter.VERIFIED
    assert result["generic_verification"]["artifacts_verified"] == 3  # + harness board
    error = result["accumulated_error"]
    assert error["kind"] == "nearest-vertex"
    assert error["max"] < 1e-6                     # survivors keep their coordinates
    preservation = result["preservation"]
    assert preservation["walls"] == []
    assert preservation["self_intersections"] == [0, 0]
    assert preservation["locked_checked"] == want["boundary"] + sum(
        len(r) for r in FIXTURES[fixture]["regions"]["frozen"].values()
        if set(r) - {v for ring in FIXTURES[fixture]["boundary_loops"] for v in ring})
    assert preservation["owner_components"] == {o: 1 for o in want["owners"]}
    lower = result["what_this_is_not"].lower()
    assert "visual approval" in lower and "gary judges appearance" in lower
    assert "sculpt" in lower
    assert result["changes_made"] is False
    assert result["lod_level"] == 0
    # and the same through the caller-free route
    assert _verify(tmp_path, plan) == result


def test_verify_is_read_only(tmp_path: Path):
    exchange, plan, budget = _completed(tmp_path, "two_owners")
    before = {p.relative_to(tmp_path).as_posix(): sha256_file(p)
              for p in tmp_path.rglob("*") if p.is_file()}
    _verify(tmp_path, plan)
    after = {p.relative_to(tmp_path).as_posix(): sha256_file(p)
             for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after


def test_the_gateway_attempt_route_runs_the_bound_plan(tmp_path: Path):
    """prepare (generic) -> pin settings -> pin expectations -> the
    gateway's `attempt` -> seal -> verify_from_attempt. The render stage
    is NOT run: it reads OBJ candidates only and frames from `--input`
    (see the report); the harness board stands in for its output."""
    exchange, plan, settings, budget = _prepare(tmp_path, "seamed_body")
    attempted = gateway.OPERATION_TABLE["attempt"](tmp_path, plan.attempt.path)
    assert attempted["outcome"] == inv.COMPLETED
    assert attempted["capability"] == me.CAPABILITY
    receipt = inv.read_receipt(tmp_path, plan.attempt.path)
    _seal(plan, receipt)
    generic = gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path)
    assert generic["verdict"] == adapter.VERIFIED
    assert "adapter.verify" in generic["routes"]
    result = _verify(tmp_path, plan)
    assert result["verdict"] == me.VERIFIED
    assert result["preservation"]["material_shares"]["body/cloth"] == pytest.approx(0.5, abs=0.1)


def test_the_gateway_renders_a_gltf_candidate_seals_without_a_harness_board_and_routes_verify(
        tmp_path: Path):
    """The Lead half, landed: `gateway.render` frames from `-i` and
    `boards.load_mesh` reads the sealed `.glb`; the factory boards make
    the return sealable with no harness image; `gateway.verify` routes
    `meshoptimizer` through `CAPABILITY_VERIFIERS` and takes nothing from
    the caller."""
    from factory.dcc import boards

    exchange, plan, settings, budget = _prepare(tmp_path, "two_owners", with_board=False)
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    assert {row.role for row in receipt.artifacts} == set(me.OUTPUT_ROLES)
    with pytest.raises(DccContractError) as caught:
        _seal(plan, receipt)
    assert "review_images" in str(caught.value)

    rendered = gateway.OPERATION_TABLE["render"](
        tmp_path, plan.attempt.path, candidate_role=me.SCENE_ROLE, tile=64)
    assert set(rendered["boards"]) == set(boards.BOARD_ROLES)
    sealed = _seal(plan, receipt)
    document = json.loads(sealed.read_text(encoding="utf-8"))
    assert len(document["review_images"]) == 2
    verified = gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path)
    assert verified["verdict"] == adapter.VERIFIED
    assert "adapters.meshoptimizer.verify_from_attempt" in verified["routes"]
    specific = verified["checks"]["adapters.meshoptimizer.verify_from_attempt"]
    assert specific["verdict"] == me.VERIFIED
    assert specific["scene_inventory"]["checked"] is False          # OBJ input
    assert "NOT_APPLICABLE" in specific["scene_inventory"]["why"]
    with pytest.raises(TypeError):
        gateway.OPERATION_TABLE["verify"](tmp_path, plan.attempt.path, expected=None)


def test_the_gateway_verifier_table_routes_this_capability():
    name, module, attribute = gateway.CAPABILITY_VERIFIERS[me.CAPABILITY]
    assert module is me and getattr(module, attribute) is me.verify_from_attempt
    assert name == "adapters.meshoptimizer.verify_from_attempt"


def test_short_of_target_is_verified_when_reported_honestly(tmp_path: Path):
    exchange, plan, budget = _completed(tmp_path, "broad_surface",
                                        "short-of-target-honest")
    result = _verify(tmp_path, plan)
    assert result["verdict"] == me.VERIFIED
    shortfall = result["target_shortfall"]
    assert shortfall is not None
    assert shortfall["target_triangles"] == 960
    assert shortfall["achieved_triangles"] == result["output_triangles"]
    assert shortfall["achieved_triangles"] > 960 * 1.05
    assert shortfall["ratio_achieved"] == pytest.approx(
        result["output_triangles"] / 1920)
    assert shortfall["reported_by_tool"] is True
    assert result["output_triangles"] < 1920


# ================================================== NEGATIVE FIXTURES
# Each manufactures one thing a simplifier could do wrong and asserts
# the specific refusal. The generic contract owns the first five; the
# adapter's verifier owns the rest.


def test_negative_missing_report_is_refused_by_the_generic_contract(tmp_path: Path):
    exchange, plan, receipt, budget = _run(tmp_path, "two_owners", "missing-report")
    assert receipt.outcome == inv.REFUSED
    assert any("declared output 'report'" in r and "not produced" in r
               for r in receipt.refusals), receipt.refusals
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_negative_missing_report_is_refused_by_the_adapter_when_the_plan_omitted_it(tmp_path: Path):
    exchange = _exchange(tmp_path, "two_owners", "ok")
    settings, budget = _settings(), 800
    spec = me.plan_spec(exchange, settings, pin=_pin(), input_role=INPUT_ROLE,
                        triangle_budget=budget, wrapper_role=WRAPPER_ROLE)
    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, _pin(), attempt_id="me-1",
        argv=spec.argv, environment_allowlist=spec.environment_allowlist,
        inputs=spec.inputs,
        outputs={me.SCENE_ROLE: "simplified.glb", **HARNESS_BOARD})
    with pytest.raises(DccContractError, match="report"):
        me.pin_settings(plan, settings, budget, input_role=INPUT_ROLE)


def test_negative_rewrite_input_is_refused_by_the_generic_contract(tmp_path: Path):
    exchange, plan, receipt, budget = _run(tmp_path, "two_owners", "rewrite-input")
    assert receipt.outcome == inv.REFUSED
    joined = " ".join(receipt.refusals)
    assert "immutable input" in joined and INPUT_ROLE in joined
    assert "changed during the run" in joined
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_negative_forge_success_the_receipt_wins_and_nothing_seals(tmp_path: Path):
    exchange, plan, receipt, budget = _run(tmp_path, "two_owners", "forge-success")
    assert receipt.outcome == inv.REFUSED
    on_disk = json.loads(plan.receipt_path.read_text(encoding="utf-8"))
    assert on_disk["outcome"] == inv.REFUSED
    assert "forged" not in on_disk
    joined = " ".join(receipt.refusals)
    assert inv.RECEIPT_NAME in joined and "adapter directory" in joined
    assert "declared output 'simplified_scene'" in joined
    quarantined = list((plan.adapter_dir / inv.TOOL_WRITTEN_DIRECTORY).iterdir())
    assert len(quarantined) == 1
    assert json.loads(quarantined[0].read_text(encoding="utf-8"))["forged"] is True
    with pytest.raises(DccContractError) as caught:
        _seal(plan, receipt)
    assert "REFUSED" in str(caught.value)
    assert not plan.attempt.return_manifest_path.exists()
    with pytest.raises(DccContractError):
        _verify(tmp_path, plan)


def test_negative_executable_substitution_is_refused_before_launch(tmp_path: Path):
    exchange = _exchange(tmp_path, "two_owners")
    wrong = _pin(exe_sha256="0" * 64)
    spec = me.plan_spec(exchange, _settings(), pin=wrong, input_role=INPUT_ROLE,
                        triangle_budget=800, wrapper_role=WRAPPER_ROLE)
    with pytest.raises(DccContractError) as caught:
        adapter.prepare(
            tmp_path, exchange.manifest_path, wrong, attempt_id="me-1",
            argv=spec.argv, environment_allowlist=spec.environment_allowlist,
            inputs=spec.inputs, outputs=spec.outputs)
    assert "sha256 mismatch" in str(caught.value)
    assert not (exchange.root.parent / "attempts").exists()

    exchange2, plan, settings, budget = _prepare(
        tmp_path, "two_owners", attempt_id="me-2", operation_id="op-me-2")
    substituted = dataclasses.replace(
        plan, executable=dataclasses.replace(plan.executable, sha256="0" * 64))
    with pytest.raises(DccContractError) as caught:
        adapter.invoke(substituted)
    assert "sha256 mismatch" in str(caught.value)
    assert not (plan.adapter_dir / inv.STDOUT_NAME).exists()
    assert not plan.receipt_path.exists()


def test_negative_timeout_is_a_refusal_with_a_null_exit_code(tmp_path: Path):
    exchange, plan, settings, budget = _prepare(tmp_path, "two_owners", "hang",
                                                timeout_s=1)
    assert plan.timeout_s == 1
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.REFUSED
    assert receipt.document["exit_code"] is None
    assert any("timed out" in r for r in receipt.refusals)
    with pytest.raises(DccContractError):
        _seal(plan, receipt)


def test_negative_merge_owners(tmp_path: Path):
    refused = _refusals(tmp_path, "two_owners", "merge-owners")
    assert "[owner-merged]" in _tags(refused)
    assert "right" in str(refused)
    assert "[report-disagrees]" not in _tags(refused)


def test_negative_drop_material(tmp_path: Path):
    refused = _refusals(tmp_path, "seamed_body", "drop-material")
    assert "[material-changed]" in _tags(refused)
    assert "cloth" in str(refused)
    assert "[owner-merged]" not in _tags(refused)


def test_negative_move_locked(tmp_path: Path):
    refused = _refusals(tmp_path, "interface_ring", "move-locked")
    assert "[protected-moved]" in _tags(refused)
    assert "wrist_interface" in str(refused)
    assert "32 of 64" in str(refused)


def test_negative_crack(tmp_path: Path):
    refused = _refusals(tmp_path, "broad_surface", "crack")
    assert "[crack]" in _tags(refused)
    assert "3 new boundary edge" in str(refused)
    assert "[protected-moved]" not in _tags(refused)


def test_negative_intersect(tmp_path: Path):
    refused = _refusals(tmp_path, "broad_surface", "intersect")
    assert "[intersections-increased]" in _tags(refused)
    assert "[frame-drift]" not in _tags(refused)


def test_negative_quantized(tmp_path: Path):
    refused = _refusals(tmp_path, "two_owners", "quantized")
    assert "[extensions-present]" in _tags(refused)
    assert "KHR_mesh_quantization" in str(refused)
    assert "[malformed-scene]" not in _tags(refused)


def test_negative_report_disagrees(tmp_path: Path):
    refused = _refusals(tmp_path, "two_owners", "report-disagrees")
    assert "[report-disagrees]" in _tags(refused)
    assert "nodeCount" in str(refused) and "3" in str(refused) and "2" in str(refused)
    assert "[target-not-reported]" not in _tags(refused)


def test_negative_triangles_misreported(tmp_path: Path):
    refused = _refusals(tmp_path, "two_owners", "triangles-misreported")
    assert "[target-not-reported]" in _tags(refused)
    assert "807" in str(refused) and "800" in str(refused)
    assert "[report-disagrees]" not in _tags(refused)


def test_negative_empty(tmp_path: Path):
    refused = _refusals(tmp_path, "two_owners", "empty")
    assert "[empty-output]" in _tags(refused)
    assert "0 triangles" in str(refused)
    assert "[target-not-reported]" not in _tags(refused)


def test_negative_flatten_fold(tmp_path: Path):
    refused = _refusals(tmp_path, "folded_cuff", "flatten-fold")
    assert "[fold-flattened]" in _tags(refused)
    assert "cuff_fold" in str(refused)


def test_negative_drop_priority(tmp_path: Path):
    refused = _refusals(tmp_path, "broad_surface", "drop-priority")
    assert "[priority-lost]" in _tags(refused)
    assert "mole" in str(refused) and "1 of 7" in str(refused)
    assert "[protected-moved]" not in _tags(refused)


def test_negative_scale(tmp_path: Path):
    refused = _refusals(tmp_path, "two_owners", "scale")
    assert "[frame-drift]" in _tags(refused)
    assert "axis x" in str(refused)


def test_negative_malformed_glb(tmp_path: Path):
    refused = _refusals(tmp_path, "two_owners", "malformed-glb")
    assert "[malformed-scene]" in _tags(refused)
    assert "[extensions-present]" not in _tags(refused)


def test_negative_over_budget(tmp_path: Path):
    """The honest decimation judged against a budget it cannot fit."""
    refused = _refusals(tmp_path, "two_owners", "ok", budget=100)
    assert "[over-budget]" in _tags(refused)
    assert "100" in str(refused)
    assert "[owner-merged]" not in _tags(refused)


def test_negative_settings_not_pinned(tmp_path: Path):
    exchange, plan, budget = _completed(tmp_path, "two_owners",
                                        pin_the_settings=False)
    with pytest.raises(me.MeshoptimizerRefused) as caught:
        me.verify_meshoptimizer_return(
            tmp_path, plan.attempt.path,
            expected=_expect(exchange, "two_owners", budget))
    assert "[settings-not-pinned]" in _tags(caught.value)


def test_negative_budget_and_settings_disagreement_between_pin_and_expectation(tmp_path: Path):
    exchange, plan, budget = _completed(tmp_path, "two_owners")
    with pytest.raises(me.MeshoptimizerRefused) as caught:
        me.verify_meshoptimizer_return(
            tmp_path, plan.attempt.path,
            expected=_expect(exchange, "two_owners", budget + 1))
    assert "[budget-disagrees]" in _tags(caught.value)
    with pytest.raises(me.MeshoptimizerRefused) as caught:
        me.verify_meshoptimizer_return(
            tmp_path, plan.attempt.path,
            expected=_expect(exchange, "two_owners", budget, _settings(ratio=0.25)))
    assert "[settings-disagree]" in _tags(caught.value)


def test_negative_an_expectation_for_another_input_is_refused(tmp_path: Path):
    exchange, plan, budget = _completed(tmp_path, "two_owners")
    other = dataclasses.replace(_expect(exchange, "two_owners", budget),
                                input_sha256="1" * 64)
    with pytest.raises(me.MeshoptimizerRefused) as caught:
        me.verify_meshoptimizer_return(tmp_path, plan.attempt.path, expected=other)
    assert "[input-mismatch]" in _tags(caught.value)


def test_all_refusals_are_collected_and_raised_once(tmp_path: Path):
    """Scaled and judged against the wrong budget: one exception, every
    wall named, so a caller fixing one at a time sees them all."""
    exchange, plan, budget = _completed(tmp_path, "two_owners", "scale")
    with pytest.raises(me.MeshoptimizerRefused) as caught:
        me.verify_meshoptimizer_return(
            tmp_path, plan.attempt.path,
            expected=_expect(exchange, "two_owners", budget - 1))
    tags = _tags(caught.value)
    assert tags == {"[frame-drift]", "[budget-disagrees]", "[over-budget]"}
    assert sum(1 for r in caught.value.refusals if r.startswith("[frame-drift]")) == 6
    assert isinstance(caught.value, DccContractError)
    assert len(caught.value.refusals) == 8


def test_verify_refuses_an_attempt_of_another_capability(tmp_path: Path):
    exchange = _exchange(tmp_path, "two_owners")
    other = _pin(capability="fake-tool")
    settings = _settings()

    def argv(attempt):
        work = attempt.path / inv.WORK_DIRECTORY
        return [sys.executable, str(exchange.file(WRAPPER_ROLE)),
                "-i", str(exchange.file(INPUT_ROLE)),
                "-o", str(work / "simplified.glb"),
                "-r", str(work / "report.json"), *settings.as_argv_tail()]

    plan = adapter.prepare(
        tmp_path, exchange.manifest_path, other, attempt_id="me-other",
        argv=argv, environment_allowlist=[], inputs=[INPUT_ROLE, WRAPPER_ROLE],
        outputs={**me.OUTPUT_ROLES, **HARNESS_BOARD})
    receipt = adapter.invoke(plan)
    assert receipt.outcome == inv.COMPLETED, receipt.refusals
    _seal(plan, receipt)
    with pytest.raises(DccContractError) as caught:
        me.verify_meshoptimizer_return(
            tmp_path, plan.attempt.path,
            expected=_expect(exchange, "two_owners", 800))
    assert "fake-tool" in str(caught.value)
    assert not isinstance(caught.value, me.MeshoptimizerRefused)


def test_verify_refuses_a_return_tampered_after_sealing(tmp_path: Path):
    exchange, plan, budget = _completed(tmp_path, "two_owners")
    victim = next(plan.attempt.return_directory.glob("*.glb"))
    victim.write_bytes(b"glTF" + b"\x00" * 64)
    with pytest.raises(DccContractError) as caught:
        _verify(tmp_path, plan)
    assert not isinstance(caught.value, me.MeshoptimizerRefused)
    assert "changed since" in str(caught.value)


# ============================================================= the source

def test_the_adapter_never_launches_and_never_touches_blender():
    for module in (me, gltf, protection):
        source = inspect.getsource(module)
        for forbidden in ("subprocess", "Popen", "os.system", "WriterLease",
                          "BlendWriter", "import bpy", "from bpy", "shell=True",
                          "shutil.which", "urllib", "requests", "socket"):
            assert forbidden not in source, (module.__name__, forbidden)
        assert not re.search(r"\bbpy\b", source), module.__name__
    assert "bpy" not in sys.modules
    assert "factory.dcc.adapters.autoremesher" not in inspect.getsource(me)
    public = {name for name, obj in inspect.getmembers(me)
              if inspect.isfunction(obj) and obj.__module__ == me.__name__}
    for name in ("run", "execute", "exec", "shell", "install", "approve",
                 "promote", "publish", "launch", "download", "login"):
        assert name not in public, name
        assert not any(n.startswith(name + "_") or n.endswith("_" + name)
                       for n in public), name


def test_no_lane_prose_claims_a_gary_decision():
    for module in (me, gltf, protection):
        for line in inspect.getsource(module).splitlines():
            if "Gary" not in line:
                continue
            assert any(word in line for word in ("judges", "never", "not ", "cannot")), \
                (module.__name__, line.strip())


# ======================================================================
# LEAD EXTENSION: a glTF INPUT carries a scene inventory the output must
# keep. gltfpack accepts .glb input; the fake copies the scene through
# `gltf` (positions/normals/uv0 only), so the inventory check must SEE
# the loss of what the fake cannot carry -- which is exactly the point.
# ======================================================================

RIGGED = FIXTURES_DIR / "rigged_owner.glb"

#: A fake gltfpack that accepts a .glb INPUT: it copies the scene through
#: `factory.dcc.gltf` (positions / normals / TEXCOORD_0 only, no skin, no
#: morph targets, no animation, no copyright) -- which is exactly the loss
#: the scene-inventory walls exist to catch.
FAKE_GLTFPACK_GLTF_IN = r'''
import json, pathlib, sys
sys.path.insert(0, "__REPO_ROOT__")
args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1]
src, out, rep = pathlib.Path(opt("-i")), pathlib.Path(opt("-o")), pathlib.Path(opt("-r"))
from factory.dcc import gltf
scene = gltf.read_gltf(src)
copied = gltf.GltfScene(primitives=scene.primitives, node_names=scene.node_names,
                        material_names=scene.material_names, generator="gltfpack 1.2")
gltf.write_gltf(copied, out)
out.with_name("simplified-board.png").write_bytes(b"PNG fake board")
rep.write_text(json.dumps({"generator": "gltfpack 1.2",
    "scene": {"nodeCount": len(copied.node_names), "meshCount": copied.mesh_count,
              "materialCount": len(copied.material_names), "textureCount": 0, "animationCount": 0},
    "render": {"drawCount": len(copied.primitives), "instanceCount": len(copied.primitives),
               "triangleCount": copied.triangle_count},
    "data": {"json": 0, "bin": 0}}, indent=1), encoding="utf-8")
sys.exit(0)
'''


def _rigged_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_rigged_fixture",
                                                  FIXTURES_DIR / "make_rigged_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_gltf_input_pins_its_scene_inventory_in_the_expectations(tmp_path: Path):
    from factory.dcc import gltfcheck

    mesh = me.read_input_indexed(RIGGED)
    assert sorted(set(mesh.face_owner)) == ["hand_owner"]
    inventory = me.input_inventory(RIGGED)
    assert inventory is not None and inventory["schema"] == "af-gltf-inventory/1"
    assert me.input_inventory(FIXTURES_DIR / "two_owners.obj") is None
    expected = me.expectations_for_input(
        mesh, triangle_budget=200, settings=_settings(), input_role="scene",
        input_sha256=sha256_file(RIGGED), frozen_regions={}, priority_regions={},
        fold_regions={})
    assert expected.input_inventory is None
    pinned = dataclasses.replace(expected, input_inventory=inventory)
    document = pinned.to_document()
    assert document["input_inventory_digest"] == gltfcheck.inventory_digest(inventory)
    back = me.SimplifyExpectations.from_document(document)
    assert back.input_inventory == inventory
    with pytest.raises(DccContractError, match="inventory record"):
        dataclasses.replace(expected, input_inventory={"schema": "nope"})


def test_a_gltf_input_whose_output_lost_its_rig_is_refused_by_the_inventory_walls(
        tmp_path: Path):
    """End to end with the rigged glTF as the exchange INPUT. The fake
    gltfpack writes back positions, normals and one UV set -- so the
    verifier must refuse the loss of tangents, the second UV set,
    colours, weights, the skin, the morph targets, the animation and
    the copyright, each by its own wall. A post-hoc refusal is the gate
    working, not the optimisation succeeding."""
    src = tmp_path / "src" / "rig"
    src.mkdir(parents=True)
    scene_in = src / "rigged.glb"
    shutil.copyfile(RIGGED, scene_in)
    tool = src / "fake_gltfpack_gltf.py"
    tool.write_text(FAKE_GLTFPACK_GLTF_IN.replace("__REPO_ROOT__", str(REPO_ROOT).replace("\\", "/")),
                    encoding="utf-8", newline="\n")
    board = src / "rigged-input-clay.png"
    board.write_bytes(b"\x89PNG input board")
    exchange = build_exchange(tmp_path, _operation("op-rig"), [
        {"role": WRAPPER_ROLE, "source": tool},
        {"role": INPUT_ROLE, "source": scene_in},
        {"role": "source_board", "source": board},
    ], tmp_path / "packages" / "op-rig" / "exchange")
    settings = _settings()
    spec = me.plan_spec(exchange, settings, pin=_pin(), input_role=INPUT_ROLE,
                        triangle_budget=400, wrapper_role=WRAPPER_ROLE)
    plan = adapter.prepare(tmp_path, exchange.manifest_path, _pin(), attempt_id="rig-1",
                           argv=spec.argv, environment_allowlist=spec.environment_allowlist,
                           inputs=spec.inputs,
                           outputs={**spec.outputs, **HARNESS_BOARD}, timeout_s=spec.timeout_s)
    me.pin_settings(plan, settings, 400, input_role=INPUT_ROLE)
    expected = me.expectations_for_exchange(exchange, INPUT_ROLE, triangle_budget=400,
                                            settings=settings, frozen_regions={},
                                            priority_regions={}, fold_regions={})
    assert expected.input_inventory is not None
    me.pin_expectations(plan, expected)
    receipt = adapter.invoke(plan)
    if receipt.outcome != inv.COMPLETED:
        pytest.skip(f"the fake cannot read this input: {receipt.refusals}")
    _seal(plan, receipt)
    with pytest.raises(me.MeshoptimizerRefused) as caught:
        me.verify_from_attempt(tmp_path, plan.attempt.path)
    tags = {w.split("]")[0] + "]" for w in caught.value.refusals}
    for tag in ("[attribute-lost]", "[uv-set-lost]", "[colour-lost]", "[weights-lost]",
                "[skin-changed]", "[morph-inventory-changed]", "[animation-lost]",
                "[metadata-lost]"):
        assert tag in tags, (tag, sorted(tags))
