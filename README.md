# VRChat Avatar Factory

**A Python and C# automation pipeline for moving generated character designs through rigging, Blender mechanics, Unity integration and evidence-based VRChat testing.**

[Browse the pipeline](factory/) | [Review command tooling](tools/af/) | [Inspect Unity integration](unity/) | [Read the tests](tests/)

## Why it matters

Taking a generated character from an approved image to a usable VR avatar is a multi-tool engineering problem. Geometry, appearance, rigging, deformation, Unity configuration and live behavior can fail independently. This project turns those stages into an explicit workflow with provenance, resource guards, verification gates and candidate evidence instead of treating export success as proof that an avatar works.

## Architecture

```mermaid
flowchart LR
    Brief[Approved design brief] --> Source[Tracked source and generation]
    Source --> Transfer[Appearance-preserving transfer]
    Transfer --> DCC[Blender and DCC mechanics]
    DCC --> Unity[Unity import and validation]
    Unity --> Runtime[Gated local VRChat test]
    Source --> Evidence[Provenance and evidence]
    Transfer --> Evidence
    DCC --> Evidence
    Unity --> Evidence
    Runtime --> Evidence
```

Each stage has a different authority boundary. Generated appearance is preserved as product input, DCC operations are serialized, Unity and runtime checks remain explicit, and numeric measurements do not replace visual or headset review.

## Key capabilities

- Tracks source authority, candidate lineage and evidence across a long-running production workflow.
- Coordinates generated inputs, Blender operations, Unity integration and local runtime gates.
- Includes rigging, deformation, topology, clothing, hand, motion and visual-QA tooling.
- Protects shared tools with leases, capacity controls and bounded execution paths.
- Records provenance and verification results instead of treating stored records as live state.
- Keeps private character assets and machine-specific bindings outside the public source snapshot.

## Code map

| Area | Start here |
| --- | --- |
| Workflow, avatar and verification logic | [`factory`](factory/) |
| Command-line and orchestration tools | [`tools/af`](tools/af/) |
| Blender authoring and export operations | [`blender_scripts`](blender_scripts/) |
| Unity editor integration | [`unity`](unity/) |
| Contracts and schemas | [`schema`](schema/) |
| Unit, integration and tool tests | [`tests`](tests/) |

## Verify locally

Requirements: Python 3.12 or newer. Blender, Unity, VRChat and model providers are not needed for the bounded source checks below.

```powershell
python -m compileall -q factory tools
python -c "import json, pathlib, tomllib; [json.loads(p.read_text(encoding='utf-8')) for p in pathlib.Path('.').rglob('*.json')]; tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8')); print('JSON and TOML syntax valid')"
```

The commands above check the publishable Python modules and structured files without launching project code. The full project suite includes tests that require omitted private fixtures, exact hash-bound inputs, pinned desktop applications or controlled local resources. Review [`VERIFICATION.md`](VERIFICATION.md) and test markers in [`pyproject.toml`](pyproject.toml) before running broader commands.

## Status and limits

This is active engineering source, not a completed avatar release or a guarantee of correct VRChat tracking. Candidate-specific work has included wrist alignment, crouching, clothing intersections and accessory placement. A successful build or improved geometry metric does not establish that an avatar looks correct or behaves correctly in a headset.

The public snapshot preserves first-party implementation and test code while excluding private character assets, textures, measurements, operational approvals, machine configuration and private history. Some tests deliberately refuse or fail when those private fixtures are absent. Historical diagnostic scripts are retained for traceability and are not a supported one-command product.

## Ownership and terms

Gary J. Barrios directs product requirements, generated appearance, automation development and verification workflow using AI-assisted engineering tools. Third-party components remain separately attributed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

[Publication notes](PUBLICATION.md) | [Verification record](VERIFICATION.md) | [Security reporting](SECURITY.md) | [Source terms](LICENSE.md)
