"""Create a fresh evaluation derivative from a hash-bound UV proposal.

Uses the existing DCC invocation/exchange as provenance. Never upgrades the
proposal receipt, edits its report or creates a production seal. Source-chart
selection is a new operation with full independent geometric checks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from factory.dcc import invocation, chart_candidate
from factory.dcc.adapters import meshoptimizer_js as js
from factory.dcc.exchange import read_exchange_record, sha256_file, verify_exchange, write_json_exclusive
from factory.dcc.model import DccContractError


def _need(ok, reason):
    if not ok:
        raise DccContractError('source-chart candidate: '+reason)


def _bind(root, attempt):
    root=Path(root).resolve()
    attempt=invocation.contained(root,Path(attempt).resolve(),'attempt')
    receipt=invocation.verify_receipt(root,attempt)
    _need(receipt['outcome']==invocation.COMPLETED and receipt['exit_code']==0,
          'completed proposal invocation required')
    plan=invocation.load_plan(root,attempt)
    _need(plan.capability==js.CAPABILITY and plan.technology_id=='meshoptimizer', 'wrong proposal capability')
    execution=receipt['executable']
    _need(receipt['capability']==plan.capability and receipt['technology_id']==plan.technology_id
          and receipt['environment_allowlist']==list(plan.environment_allowlist), 'receipt execution scope differs from plan')
    _need(Path(execution['path']).resolve()==plan.executable.path.resolve()
          and Path(plan.argv[0]).resolve()==plan.executable.path.resolve()
          and execution['version']==plan.executable.version
          and all(execution.get(key)==plan.executable.sha256 for key in ('sha256','sha256_pre_run','sha256_post_run')),
          'receipt executable identity differs from plan')
    verify_exchange(root,plan.input_manifest_path)
    exchange=read_exchange_record(root,plan.input_manifest_path)
    _need(sha256_file(plan.input_manifest_path)==plan.input_manifest_sha256, 'exchange identity drift')
    for row in plan.inputs:
        _need(sha256_file(root/row.path)==row.sha256, 'proposal input drift')
    argv=list(plan.argv)
    def arg(name):
        _need(argv.count('--'+name)==1, 'ambiguous proposal argv')
        return Path(argv[argv.index('--'+name)+1]).resolve()
    paths={key:arg(key) for key in ('input','output','report','protection','settings','library','package')}
    _need(sha256_file(argv[1])==sha256_file(js.RUNNER), 'proposal runner differs from verified implementation')
    _need(sha256_file(paths['library'])==js.LIBRARY_SHA256 and sha256_file(paths['package'])==js.PACKAGE_SHA256,
          'proposal library/package mismatch')
    by_role={row['role']:root/row['path'] for row in receipt['artifacts']}
    _need(by_role.get('simplified_scene')==paths['output'] and by_role.get('report')==paths['report'],
          'proposal paths do not match receipt artifacts')
    for name,role in js.ROLES.items():
        file=Path(argv[1]).resolve() if name=='runner' else paths[name]
        _need(file==exchange.file(role).resolve(),'argv file differs from sealed exchange')
    setting_doc=json.loads(paths['settings'].read_text())
    settings=js.Settings.from_document(setting_doc)
    _need(settings.solver_domain=='uv_chart', 'UV-chart proposal required')
    source,proposal,p,u=chart_candidate.inspect_pair(paths['input'],paths['output'])
    frozen=json.loads(paths['protection'].read_text())
    _need(set(frozen)=={'schema','source_sha256','face_ids'} and frozen['schema']==js.PROTECTION_SCHEMA
          and frozen['source_sha256']==sha256_file(paths['input']), 'protection identity mismatch')
    ids=frozen['face_ids']
    _need(isinstance(ids,list) and all(type(v)is int and 0<=v<len(source) for v in ids)
          and ids==sorted(set(ids)), 'invalid protected face IDs')
    _need(np.array_equal(proposal[:len(ids)],source[ids]), 'proposal changed frozen source prefix')
    record=dict(schema='af-source-chart-candidate/1',acceptance_gate=False,
        status='VERIFIED_LIMITED_MEASUREMENTS_VISUAL_REVIEW_PENDING',
        attempt=attempt.relative_to(root).as_posix(),
        lineage={key:exchange.manifest[key] for key in ('avatar_id','mission_id','lineage_id','candidate_id','parent_candidate_sha256')},
        inputs={key:dict(path=path.relative_to(root).as_posix(),sha256=sha256_file(path)) for key,path in paths.items()},
        receipt_sha256=sha256_file(plan.receipt_path), exchange_sha256=sha256_file(plan.input_manifest_path),
        settings=setting_doc,source_triangles=len(source),proposal_triangles=len(proposal),
        requested_triangles=settings.target_triangles,production_seal='NOT_CREATED',
        proposal_status='PROVISIONAL_SOURCE_OF_INDICES; no proposal surface verdict inferred',
        verification_implementation={name:sha256_file(Path(__file__).parents[2]/name) for name in (
            'factory/dcc/chart_candidate.py','factory/dcc/uv_chart_select.py',
            'factory/dcc/uv_surface.py','factory/dcc/uv_planar.py','tools/af/uv_chart_candidate.py')})
    return record,source,proposal,p,u,ids,paths


def _protected(source,selected,ids):
    # Full original winding/order is required; selection only regroups charts.
    available={tuple(map(int,row)) for row in selected}
    _need(all(tuple(map(int,row)) in available for row in source[ids]), 'selected candidate changed protected faces')


def _locks(source,selected,p,ids):
    boundaries=js._derive_uv_boundaries(source,p)
    held=set(boundaries['position_keys'])
    held.update(tuple(row) for row in p[source[ids]].reshape(-1,3))
    mask=np.asarray([tuple(row) in held for row in p],dtype=bool)
    return dict(boundaries=js._check_uv_boundaries(boundaries,selected),
                vertices=js.locked_vertex_retention(source,selected,mask))


def create(repo_root,attempt_path,output_dir):
    from factory.dcc.uv_chart_select import select
    root=Path(repo_root).resolve()
    destination=invocation.contained(root,Path(output_dir).resolve(),'selection output')
    _need(not destination.exists(), 'selection output already exists')
    record,source,proposal,p,u,ids,paths=_bind(root,attempt_path)
    _locks(source,proposal,p,ids)
    selected,selection=select(source,proposal,p,u)
    _protected(source,selected,ids)
    locks=_locks(source,selected,p,ids)
    # An unchanged source/proposal is still an explicit measured outcome, not a
    # claim that an optimization target was achieved.
    destination.mkdir(parents=True,exist_ok=False)
    output=chart_candidate.write_indices(paths['input'],destination/'candidate.glb',selected)
    for row in record['inputs'].values():
        _need(sha256_file(root/row['path'])==row['sha256'], 'input changed during selection')
    record.update(selection=selection,locks=locks,output=dict(path=output.relative_to(root).as_posix(),sha256=sha256_file(output)),
                  actual_triangles=len(selected), target_shortfall=max(0,len(selected)-record['requested_triangles']),
                  frozen_source_triangles=len(ids))
    write_json_exclusive(destination/'selection.json',record)
    return record


def verify(repo_root,output_dir):
    from factory.dcc.uv_chart_select import verify_selection
    root=Path(repo_root).resolve()
    destination=invocation.contained(root,Path(output_dir).resolve(),'selection output')
    recorded=json.loads((destination/'selection.json').read_text())
    bound,s,q,p,u,ids,paths=_bind(root,root/recorded['attempt'])
    for key,value in bound.items():
        _need(chart_candidate._same_json(recorded.get(key),value),'bound identity or implementation differs: '+key)
    output=destination/'candidate.glb'
    _need(recorded['output']==dict(path=output.relative_to(root).as_posix(),sha256=sha256_file(output)),
          'selected output identity mismatch')
    _,selected,_,_=chart_candidate.inspect_pair(paths['input'],output)
    _protected(s,selected,ids)
    _locks(s,q,p,ids)
    _need(chart_candidate._same_json(recorded.get('locks'),_locks(s,selected,p,ids)), 'selected locks differ')
    _need(recorded['actual_triangles']==len(selected) and
          recorded['target_shortfall']==max(0,len(selected)-bound['requested_triangles']) and
          recorded['frozen_source_triangles']==len(ids),'candidate counts differ')
    return verify_selection(s,q,p,u,selected,recorded['selection'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repo',default=str(Path(__file__).parents[2]))
    parser.add_argument('--attempt')
    parser.add_argument('--output',required=True)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args(argv)
    if not args.verify and not args.attempt:
        parser.error('--attempt is required for creation')
    try:
        result=verify(args.repo,args.output) if args.verify else create(args.repo,args.attempt,args.output)
    except (DccContractError,OSError,ValueError,KeyError) as error:
        print(json.dumps(dict(status='REFUSED',reason=str(error))))
        return 1
    print(json.dumps({k:result[k] for k in ('status','acceptance_gate')} | {
        'triangles':result.get('actual_triangles',result.get('output_faces')),
        'target_shortfall':result.get('target_shortfall')}))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
