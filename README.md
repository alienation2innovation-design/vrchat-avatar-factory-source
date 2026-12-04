# VRChat Avatar Factory

**A Python and C# pipeline for transferring generated character designs into rigged, testable VRChat avatars.**

[Pipeline implementation](factory/) · [Command-line tools](tools/) · [Blender scripts](blender_scripts/) · [Unity integration](unity/) · [Tests](tests/) · [Publication notes](PUBLICATION.md)

## Engineering scope

The pipeline covers source tracking, appearance-preserving transfer, Blender mechanics, Unity import and validation, evidence capture, and controlled local runtime testing. Source code also includes scheduling, resource guards, provenance and backup tooling.

| Area | Browse |
| --- | --- |
| Avatar workflow and verification | [factory/avatar](factory/avatar/) |
| Factory commands and automation | [tools/af](tools/af/) |
| Rigging, deformation and export scripts | [blender_scripts](blender_scripts/) |
| Editor integration and inspection | [unity](unity/) |
| Unit and integration test definitions | [tests](tests/) |
| Data contracts | [schema](schema/) |

## Status and limits

This is an active engineering project. It is **not a completed avatar release or a guarantee of correct VRChat tracking**. Wrist alignment, crouching, clothing intersections and accessory placement have required candidate-specific investigation. Editor measurements and successful builds do not establish headset behavior.

All publishable implementation and test scripts are included, including historical diagnostic scripts outside the main source folders. Character assets, generated meshes and textures, personal instructions, private candidate evidence, operational approvals, environment bindings and private history are excluded. Diagnostic scripts under `avatar-projects` and `docs` retain their original paths for traceability; they are not a supported one-command product.

## Reviewing or adapting the source

Read [PUBLICATION.md](PUBLICATION.md) and [VERIFICATION.md](VERIFICATION.md) first. Python dependencies and command entry points are declared in `pyproject.toml`. Unity and Blender integrations require compatible local tools, your own assets and explicit project configuration. Some tests depend on private fixtures and will not run from this source-only distribution.

No model, Editor or production pipeline is launched by the publication checks. They validate source syntax and export integrity only. Do not run legacy diagnostic scripts against an existing project without reviewing their paths and write behavior.

## Engineering ownership

Gary J. Barrios directs the product requirements, generated appearance, automation development and verification workflow using AI-assisted engineering tools. Third-party components remain separately attributed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

[Copyright and source terms](LICENSE.md) · [Security reporting](SECURITY.md)
