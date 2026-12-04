"""Read-only, per-product navigation; never infer a current candidate or pass."""
from pathlib import Path

from factory.avatar import project as P


def locate(repo_root, token):
    root = Path(repo_root).resolve()
    project = P.load_project(root, token)
    project_file = Path(project["_path"])
    return {
        "product_id": project["product_id"],
        "display_name": project.get("display_name", project["product_id"]),
        "aliases": list(project["aliases"]),
        "project_file": str(project_file),
        "project_directory": str(project_file.parent),
        "project_sha256": project["_sha256"],
        "declared_lineage_id": project.get("lineage_id"),
        "declared_status": project.get("status"),
        "runtime_readiness": "NOT_EVALUATED",
        "source_hash_verification": "NOT_RUN_BY_LOCATOR",
        "sources": [{
            "id": s["id"], "kind": s["kind"],
            "path": str((root / s["path"]).resolve()),
            "sha256": s["sha256"],
            "exists": (root / s["path"]).is_file(),
        } for s in project.get("sources", [])],
        "note": "Navigation only. A declared source/status does not establish current candidate identity, approval or runtime readiness.",
    }


def inventory(repo_root):
    root = Path(repo_root).resolve()
    return [locate(root, p.parent.name)
            for p in sorted((root / P.PROJECTS_DIR).glob("*/" + P.PROJECT_FILE))]
