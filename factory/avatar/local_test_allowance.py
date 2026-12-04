"""A candidate-bound allowance for ONE measured SDK performance finding, for a Windows LOCAL_BUILD_TEST only.

WHY.  `unity/bridge/Alerts.cs` marks every VeryPoor performance category blocking and the pre-human-test gate refuses any blocking SDK finding.  That is the factory's ship
policy; VRChat itself shows a Very Poor avatar on PC.  Gary may rule (recorded in the allowance file, in his words) that ONE exact candidate with ONE exact measured finding may
be worn in a local test on this machine while its appearance is judged.

WHAT IT IS NOT.  It changes no report: the rating stays what the SDK measured and the receipt lists the finding as an open known defect.  It waives nothing else:

  * one alert, named by its alert id, metric, rating AND measured value; a different value, a second blocking alert or any SDK error still refuses;
  * Windows and LOCAL_BUILD_TEST only; never LIVE_SERVER, never Android, never the `release` feature;
  * honoured only while EVERY binding still matches the files on disk (manifest, FBX, staged FBX, runtime prefab and its base prefabs, the controllers and assets the prefab
    references, the source blend); any change makes it not apply and the gate refuses as before, saying why;
  * a successor never inherits it (`successors_inherit` must be false; the file names its avatar id and hashes);
  * `refuse_if_active` is called by the publish / upload path: an avatar that carries an allowance is never published or uploaded.
Standard library only; nothing here names an avatar."""
from __future__ import annotations

import json
from pathlib import Path

from factory.avatar import local_test_exception as _lte

SCHEMA = "af-local-test-sdk-allowance/1"
ALLOWANCE_DIR = Path("contracts") / "pipeline" / "local-test-sdk-allowances"
REQUIRED_FORBIDS = frozenset({"publish", "upload", "promotion", "release_acceptance", "android", "live_server", "successors"})
ENVIRONMENT = "LOCAL_BUILD_TEST"
BOUND_KEYS = ("avatar_id", "manifest_sha256", "fbx_sha256", "staged_fbx_sha256", "prefab", "prefab_sha256")


class AllowanceError(ValueError):
    """The allowance may not be used here."""


def documents_for(repo_root, avatar_id) -> list:
    d = Path(repo_root) / ALLOWANCE_DIR
    out = []
    if d.is_dir():
        for f in sorted(d.glob("*.json")):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and (doc.get("bound") or {}).get("avatar_id") == avatar_id:
                doc["_file"] = str(f)
                out.append(doc)
    return out


def refuse_if_active(repo_root, avatar_id, *, what):
    docs = documents_for(repo_root, avatar_id)
    if docs:
        raise AllowanceError(f"{what} refused: avatar {avatar_id!r} carries a local-test SDK allowance ({docs[0].get('id')}) for a blocking performance finding; "
                             f"that allowance covers a Windows local test only and never {what}.")


def _well_formed(doc) -> list:
    problems = []
    if doc.get("schema") != SCHEMA:
        problems.append("schema is not " + SCHEMA)
    scope = doc.get("scope") or {}
    if scope.get("platform") != "Windows":
        problems.append("scope.platform must be Windows")
    if scope.get("environment") != ENVIRONMENT:
        problems.append("scope.environment must be " + ENVIRONMENT)
    if doc.get("successors_inherit") is not False:
        problems.append("successors_inherit must be false")
    if not REQUIRED_FORBIDS <= set(doc.get("forbids") or []):
        problems.append("forbids must name " + ", ".join(sorted(REQUIRED_FORBIDS)))
    if doc.get("rating_stays_reported") is not True:
        problems.append("rating_stays_reported must be true")
    f = doc.get("finding") or {}
    if not (isinstance(f.get("alert"), str) and f["alert"].startswith("performance:") and isinstance(f.get("metric"), str) and isinstance(f.get("rating"), str)
            and isinstance(f.get("measured"), int) and not isinstance(f.get("measured"), bool)):
        problems.append("finding must name one performance alert, its metric, its rating and its measured integer value")
    auth = doc.get("authority") or {}
    if not (isinstance(auth.get("words"), str) and auth["words"].strip() and auth.get("by") and auth.get("recorded")):
        problems.append("authority (by, words, recorded) is missing")
    if not isinstance((doc.get("bound") or {}).get("source_blend_sha256"), str):
        problems.append("bound.source_blend_sha256 is missing")
    return problems


def _same_finding(alert, finding) -> bool:
    measured = alert.get("measured")
    try:
        same_value = float(measured) == float(finding["measured"]) and float(measured).is_integer()
    except (TypeError, ValueError):
        same_value = False
    return alert.get("alert") == finding["alert"] and alert.get("metric") == finding["metric"] and alert.get("rating") == finding["rating"] and same_value


def evaluate(repo_root, manifest, sdk_validation, *, platform, environment, feature, source_sha256) -> dict:
    """What remains blocking after the allowance, if one exists for this avatar and applies.  Never raises for a mismatch: a non-applying allowance allows nothing and says why."""
    avatar_id = (manifest.get("avatar") or {}).get("id")
    sdk = sdk_validation or {}
    declared = sdk.get("blocking")
    alerts = [a for a in (sdk.get("alerts") or []) if isinstance(a, dict)]
    blocking = [a for a in alerts if a.get("blocking")]
    out = {"schema": "af-local-test-sdk-allowance-result/1", "allowance_id": None, "allowance_file": None, "applies": False, "problems": [], "allowed": [],
           "blocking_reported": declared, "remaining_blocking": declared}
    docs = documents_for(repo_root, avatar_id)
    if not docs or not declared:
        return out
    doc = docs[0]
    out["allowance_id"], out["allowance_file"] = doc.get("id"), doc.get("_file")
    problems = _well_formed(doc)
    if len(docs) > 1:
        problems.append("more than one allowance file names this avatar")
    if platform != "Windows":
        problems.append(f"platform {platform!r} is not covered (Windows only)")
    if environment != ENVIRONMENT:
        problems.append(f"environment {environment!r} is not covered ({ENVIRONMENT} only)")
    if feature == "release":
        problems.append("the release feature is never covered")
    if len(blocking) != declared:
        problems.append(f"the report counts {declared} blocking finding(s) but lists {len(blocking)}: they cannot be attributed")
    bound = doc.get("bound") or {}
    now = _lte.measure(repo_root, manifest)
    for key in BOUND_KEYS:
        if not now.get(key) or bound.get(key) != now.get(key):
            problems.append(f"{key}: bound {bound.get(key)!r}, now {now.get(key)!r}")
    if (bound.get("base_prefabs") or {}) != now["base_prefabs"]:
        problems.append("base_prefabs differ from the bound ones")
    want = bound.get("referenced_controllers_and_assets") or {}
    if not want:
        problems.append("referenced_controllers_and_assets is not bound")
    if want != now["referenced_controllers_and_assets"]:
        problems.append("the controllers and assets the prefab references differ from the bound ones")
    if not source_sha256 or bound.get("source_blend_sha256") != source_sha256:
        problems.append(f"source_blend_sha256: bound {bound.get('source_blend_sha256')!r}, now {source_sha256!r}")
    out["problems"] = problems
    if problems:
        return out
    finding = doc["finding"]
    allowed = [a for a in blocking if _same_finding(a, finding)]
    if len(allowed) > 1:                                   # one finding is one alert
        out["problems"] = ["the allowed finding appears more than once in the report"]
        return out
    out["applies"] = bool(allowed)
    out["allowed"] = [{"alert": a["alert"], "metric": a["metric"], "rating": a["rating"], "measured": a["measured"], "still_reported_as": a["rating"]} for a in allowed]
    out["remaining_blocking"] = declared - len(allowed)
    out["authority"] = doc["authority"]
    out["restrictions"] = sorted(doc["forbids"])
    out["note"] = "local-test allowance only: the rating is unchanged; not a ship acceptance, a promotion, or permission to publish or upload; no successor inherits it"
    return out
