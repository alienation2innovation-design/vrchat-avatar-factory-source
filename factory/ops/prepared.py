"""One immutable operation descriptor; scope data is never execution authority.

The bridge supplies authority and its epoch. The existing executor supplies job
receipts and recovery. This module neither schedules work nor chooses a repair.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from factory.ops import jobs as J, selection

SCHEMA = "af-prepared-operation/1"
FIELDS = {"schema", "label", "subject", "operation", "args", "scope", "authority_reference"}


class Prepared:
    def __init__(self, repo, path):
        self.repo, self.path = Path(repo), Path(path).resolve()
        self.doc, self.sha256, self.problem = {}, None, None
        try:
            raw = self.path.read_bytes()
            self.sha256 = hashlib.sha256(raw).hexdigest()
            self.doc = json.loads(raw)
            self.validate()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.problem = str(exc)

    @property
    def request_id(self):
        return "prepared-" + self.sha256 if self.sha256 else None

    @property
    def operation_id(self):
        job = self.doc["args"]["job"]
        return J.operation_id(self.doc["operation"], {"job": job}, job["candidate_sha256"])      # the executor derives the same id from the same operation name and job

    def validate(self):
        if not isinstance(self.doc, dict) or set(self.doc) != FIELDS or self.doc.get("schema") != SCHEMA:
            raise ValueError("expected one closed af-prepared-operation/1 descriptor")
        for key in ("label", "scope", "authority_reference"):
            if not isinstance(self.doc[key], str) or not self.doc[key].strip():
                raise ValueError("%s must be a nonempty description (not an authority grant)" % key)
        if self.doc["operation"] not in ("finish-repair", "controller-repair"):
            raise ValueError("only an existing finish-repair or controller-repair job is supported by this prepared profile")
        subject = self.doc["subject"]
        selected = selection.resolve(self.repo, subject)
        if selected["candidate"] is None:
            raise ValueError("a prepared operation requires an exact candidate tag and SHA-256")
        args = self.doc["args"]
        if not isinstance(args, dict) or set(args) != {"job", "avatar"}:
            raise ValueError("prepared args are exactly {job, avatar}; request_id and owner_epoch belong to the service")
        job = args["job"]
        want = "af-controller-repair/1" if self.doc["operation"] == "controller-repair" else "af-finish-repair/1"
        if not isinstance(job, dict) or job.get("schema") != want:
            raise ValueError("embed the immutable %s job; a mutable job path is not supported" % want)
        if "request_id" in job or "operation_id" in job or "owner_epoch" in job:
            raise ValueError("job execution identity belongs to the service and executor")
        if args["avatar"] != selected["avatar_id"] or job.get("product") != subject["product"] or job.get("candidate_sha256") != selected["candidate"]["sha256"]:
            raise ValueError("prepared job and avatar must match the exact selected candidate")
        if self.doc["operation"] == "controller-repair":
            if job.get("parent_tag") != selected["candidate"]["tag"]:
                raise ValueError("a prepared controller repair names the selected candidate's tag as its parent")
            source = self.at(job.get("blend"))
            if not source.is_file():
                raise ValueError("prepared repair input does not match the selected candidate bytes")
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != selected["candidate"]["sha256"]:
                    raise ValueError("prepared repair input does not match the selected candidate bytes")
            base = (J.builds(self.repo) / "_missions" / subject["product"] / "repairs").resolve()
            if not self.at(job.get("report")).resolve().is_relative_to(base):
                raise ValueError("the report must stay in the product's existing mission repairs namespace for recovery")
            if not isinstance(job.get("fx_spec"), dict) or not job.get("tag"):
                raise ValueError("a prepared controller repair embeds its full FX spec and names its successor tag")
            return selected
        spec = job.get("spec")
        if not isinstance(spec, dict) or not isinstance(spec.get("mutable_scope"), list) or not spec["mutable_scope"]:
            raise ValueError("prepared repair requires explicit, nonempty spec.mutable_scope")
        source = self.at(spec.get("blend"))
        if not source.is_file():
            raise ValueError("prepared repair input does not match the selected candidate bytes")
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != selected["candidate"]["sha256"]:
                raise ValueError("prepared repair input does not match the selected candidate bytes")
        base = (J.builds(self.repo) / "_missions" / subject["product"] / "repairs").resolve()
        paths = [self.at(spec.get(k)).resolve() for k in ("out_blend", "report")]
        if any(not p.is_relative_to(base) for p in paths):
            raise ValueError("output and report must stay in the product's existing mission repairs namespace for recovery")
        if len({source.resolve(), *paths}) != 3:
            raise ValueError("source, output and report must be distinct paths")
        return selected

    def at(self, value):
        if not isinstance(value, str) or not value:
            raise ValueError("prepared repair paths must be nonempty strings")
        path = Path(value)
        return path if path.is_absolute() else self.repo / path

    def revalidate(self, subject=None):
        if self.problem:
            raise ValueError(self.problem)
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.sha256:
            raise ValueError("the prepared descriptor changed after the service loaded it; restart and review the new descriptor")
        if subject is not None and subject != self.doc["subject"]:
            raise ValueError("native selection differs from the prepared operation's exact candidate")
        return self.validate()

    def args(self):
        return {**copy.deepcopy(self.doc["args"]), "request_id": self.request_id}

    def receipt(self):
        job = self.doc["args"]["job"]
        report = job["report"] if self.doc["operation"] == "controller-repair" else job["spec"]["report"]
        return self.at(report).with_suffix(".execution.json")

    def declared_output(self):
        """The output path this job declares: a controller repair's is its unchanged `blend`, a Blender repair's is `spec.out_blend`."""
        job = self.doc["args"]["job"]
        return job["blend"] if self.doc["operation"] == "controller-repair" else job["spec"]["out_blend"]

    def has_artifacts(self):
        job = self.doc["args"]["job"]
        if self.doc["operation"] == "controller-repair":
            return self.at(job["report"]).exists() or self.receipt().exists()
        spec = job["spec"]
        report = self.at(spec["report"])
        return any(p.exists() for p in (self.at(spec["out_blend"]), report, report.with_suffix(".spec.json")))

    def acceptance_path(self):
        return J.builds(self.repo) / "_studio" / "requests" / (self.request_id + ".request.json")

    def accept(self, record):
        """Exclusive durable acceptance BEFORE executor entry, not a new job ledger."""
        path = self.acceptance_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump({"schema": "af-studio-prepared-request/1", "descriptor_sha256": self.sha256, "state": "ACCEPTED", "request": record}, stream)
            stream.flush()
            os.fsync(stream.fileno())

    def completed(self, record):
        """Retain a refusal/outcome too; a restart must not repeat its submission."""
        path = self.acceptance_path()
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump({"schema": "af-studio-prepared-request/1", "descriptor_sha256": self.sha256, "state": "DONE", "request": record}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def summary(self):
        doc = self.doc if isinstance(self.doc, dict) else {}
        return {"configured": True, "descriptor_sha256": self.sha256, "request_id": self.request_id,
                **{k: copy.deepcopy(doc.get(k)) for k in ("label", "subject", "operation", "scope", "authority_reference")},
                "cancellation": {"supported": False, "detail": "Stopping native Claude stops its conversation only. Accepted factory work continues under its executor; no mid-save cancellation or retry is supported."}}
