"""Launch one explicit-landmark development candidate with current authority."""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    from factory.chronicle.iteration import require_open
    from tools.af.frontier import memory_headroom, MEMORY_FLOOR_GIB
    from tools.af.admitted_run import admission
    from tools.af.lord_z_replay import run_cli_stage
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'reference', 'targets', 'measurements', 'out'):
        ap.add_argument('--'+name, type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    spec = json.loads(a.targets.read_text())
    if sha(a.source) != spec['source_sha256']:
        raise ValueError('Source hash mismatch')
    writer = require_open(REPO, 'lord-z', expect={'source_sha256': sha(a.source)})
    if writer['iteration_id'] != spec['writer_iteration']:
        raise ValueError('Wrong writer iteration')
    head = memory_headroom()
    ok, why = admission(head['free_gib'], MEMORY_FLOOR_GIB, .5)
    if not ok:
        raise RuntimeError(why)
    a.out.mkdir(parents=True, exist_ok=False)
    auth = a.out/'authorization.json'
    auth.write_text(json.dumps({'iteration_id': writer['iteration_id'], 'source_sha256': sha(a.source),
                               'targets_sha256': sha(a.targets), 'writer': writer}, indent=2)+'\n')
    args = []
    for name in ('source', 'reference', 'targets', 'measurements'):
        args += ['--'+name, str(getattr(a, name).resolve())]
    args += ['--out', str(a.out/'candidate'), '--authorization', str(auth.resolve())]
    result = run_cli_stage(REPO/'blender_scripts/authoring/limb/arm_chain_relocate.py', args,
        out_dir=a.out/'run', stage='arm_chain', run_id=a.out.name, source_path=a.source,
        repo_root=REPO, timeout=300, launcher='tools/af/arm_chain_dev.py')
    result['resource_admission'] = why
    # A stale writer during the run cannot become a successful result.
    require_open(REPO, 'lord-z', expect={'source_sha256': sha(a.source)})
    (a.out/'launch.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    return result['returncode']


if __name__ == '__main__':
    raise SystemExit(main())
