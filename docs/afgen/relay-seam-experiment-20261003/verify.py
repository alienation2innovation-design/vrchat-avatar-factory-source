"""Capture/recheck four historical refusals. Does not invoke an optimizer."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = Path('C:/Projects/vrchat-avatar-factory')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def put(path, data):
    payload = (json.dumps(data, indent=2, allow_nan=False)+'\n').encode()
    if path.exists():
        assert path.read_bytes()==payload, str(path)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload)

def capture(root):
    references = {}
    archived = []
    def reference(path, expected=None, size=None):
        path=path.resolve()
        value=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size)
        assert expected is None or value['sha256']==expected, str(path)
        assert size is None or value['bytes']==size, str(path)
        references[str(path)]=value
        return value
    def copy(path,dest):
        meta=reference(path)
        target=HERE/dest
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            assert target.read_bytes()==path.read_bytes()
        else:
            target.write_bytes(path.read_bytes())
        archived.append(dict(archive_path=dest,source_path=meta['path'],sha256=meta['sha256'],bytes=meta['bytes']))
    findings=[]
    previous_settings={}
    scope_hashes={}
    executable_path=None
    for label in ('experiment','followup'):
        base=root/'.local'/f'relay-seam-{label}-20261003'
        scope_path=base/'scope.json'
        scope=read(scope_path)
        scope_hashes[label]=sha(scope_path)
        assert scope['max_transformation_invocations']==2 and scope['max_per_component']==1
        assert scope['acceptance_gate'] is False
        if label=='followup':
            assert scope['parent_scope_sha256']==scope_hashes['experiment']
        for path,digest in scope['bound_files'].items():
            reference(root/path,digest)
        copy(scope_path,f'{label}/scope.json')
        for component in ('body','hand'):
            source=scope['sources'][component]
            reference(root/source['path'],source['sha256'])
            reference(root/source['protection'],source['protection_sha256'])
            reference(root/source['seam_mask'],source['seam_mask_sha256'])
            reference(Path(source['measurement_path']),source['measurement_sha256'])
            attempts=list((base/component/'attempts').iterdir())
            expected_id=f'relay-{component}-seam-{label}-20261003'
            assert len(attempts)==1 and attempts[0].name==expected_id
            attempt=attempts[0]
            plan_path=attempt/'adapter/invocation-plan.json'
            receipt_path=attempt/'adapter/invocation-receipt.json'
            plan=read(plan_path)
            receipt=read(receipt_path)
            result=read(base/component/'result.json')
            reservation=read(base/component/'execution-reservation.json')
            assert receipt['attempt_id']==expected_id and receipt['exit_code']==1
            assert receipt['outcome']=='FAILED' and receipt['artifacts']==[]
            assert result['receipt']==receipt and result['result']['exit_code']==1
            assert result['source_unchanged'] is True and result['production_seal']=='NOT_CREATED'
            assert reservation['scope_sha256']==sha(scope_path)
            assert reservation['driver_sha256']==sha(base/'run_once.py')
            assert reservation['prepared']['argv']==plan['argv']==receipt['argv']
            manifest=root/plan['input_manifest_path']
            reference(manifest,plan['input_manifest_sha256'])
            assert receipt['input_manifest_sha256']==plan['input_manifest_sha256']==reservation['prepared']['exchange_sha256']
            assert sha(manifest.parent/'scope.json')==sha(scope_path)
            by_role={}
            for row in plan['inputs']:
                path=root/row['path']
                reference(path,row['sha256'],row['bytes'])
                by_role[row['role']]=path
            assert sha(by_role['scene'])==source['sha256']
            assert sha(by_role['protection'])==source['protection_sha256']
            assert sha(by_role['seam_mask'])==source['seam_mask_sha256']
            settings=read(by_role['settings'])
            assert settings['seam_mask_sha256']==sha(by_role['seam_mask'])
            assert settings['target_triangles']==source['requested_target_triangles']
            for key,value in scope['settings'].items():
                assert settings[key]==value
            if label=='followup':
                assert {k:v for k,v in settings.items() if k!='seam_mask_sha256'}=={k:v for k,v in previous_settings[component].items() if k!='seam_mask_sha256'}
            previous_settings[component]=settings
            executable=receipt['executable']
            executable_path=Path(executable['path'])
            reference(executable_path,executable['sha256'])
            assert executable['sha256']==executable['sha256_pre_run']==executable['sha256_post_run']==plan['executable']['sha256']
            assert executable['version']==plan['executable']['version']=='24.19.0'
            stderr=attempt/'adapter/stderr.log'
            stdout=attempt/'adapter/stdout.log'
            reference(stderr,receipt['stderr_sha256'])
            reference(stdout,receipt['stdout_sha256'])
            diagnostic=json.loads(stderr.read_text().splitlines()[0])
            assert diagnostic['status']=='REFUSED' and diagnostic['acceptance_gate'] is False
            assert diagnostic['output_glb_written'] is False
            for role in ('source','settings','protection','library','runner'):
                assert diagnostic[role+'_sha256']==sha(by_role['scene' if role=='source' else role])
            absent=[]
            for output in plan['outputs']:
                path=root/output['path']
                assert not path.exists(),str(path)
                absent.append(str(path))
            prefix=f'{label}/{component}'
            for path,filename in ((plan_path,'invocation-plan.json'),(receipt_path,'invocation-receipt.json'),
                                  (stderr,'refusal.stderr.txt'),(base/component/'execution-reservation.json','execution-reservation.json'),
                                  (by_role['settings'],'settings.json'),(by_role['protection'],'protection.json'),
                                  (manifest,'exchange.json')):
                copy(path,f'{prefix}/{filename}')
            findings.append(dict(scope=label,component=component,attempt_id=expected_id,exit_code=1,outcome='FAILED',
                source_sha256=source['sha256'],scope_sha256=sha(scope_path),
                proposed_triangles=diagnostic['proposed_output_triangles'],frozen_triangles=diagnostic['frozen_triangles'],
                diagnostic_schema=diagnostic['schema'],counts=diagnostic.get('counts'),
                duplicate_pair_count=diagnostic.get('total_pair_count'),absent_outputs=absent))
    version=subprocess.run([str(executable_path),'--version'],capture_output=True,text=True,check=True)
    assert version.stdout.strip()=='v24.19.0'
    repair=root/'.local/relay-seam-experiment-repair-20261003'
    for filename in ('proposal.json','REPORT.md','verification.json','body-attribution.json','hand-attribution.json',
                     'body-exclusions-proposed.json','hand-exclusions-proposed.json'):
        copy(repair/filename,'proposal/'+filename)
    # Complete proposal-linked evidence, without copying the large masks.
    proposal=read(repair/'proposal.json')
    for info in proposal['components'].values():
        for value in info.values():
            if isinstance(value,dict) and {'path','sha256','bytes'}<=set(value):
                reference(root/value['path'],value['sha256'],value['bytes'])
    value=proposal['script']
    reference(root/value['path'],value['sha256'],value['bytes'])
    put(HERE/'inventory.json',dict(schema='relay-seam-experiment-evidence/1',acceptance_gate=False,
        result='ALL_FOUR_REFUSED_NO_CANDIDATE',node_version_stdout=version.stdout.strip(),
        attempts=findings,archived_files=archived,external_references=sorted(references.values(),key=lambda r:r['path']),
        limits=['Original large masks, measurement arrays, GLBs, tools and source code remain referenced by exact path/hash.',
                'No new transformation or production acceptance; two scopes and four attempts exhausted as documented.']))
    return verify(root)

def verify(root):
    inventory=read(HERE/'inventory.json')
    for row in inventory['archived_files']:
        path=HERE/row['archive_path']
        assert sha(path)==row['sha256'] and path.stat().st_size==row['bytes'],str(path)
    for row in inventory['external_references']:
        path=Path(row['path'])
        assert sha(path)==row['sha256'] and path.stat().st_size==row['bytes'],str(path)
    for attempt in inventory['attempts']:
        assert attempt['exit_code']==1 and attempt['outcome']=='FAILED'
        for path in attempt['absent_outputs']:
            assert not Path(path).exists(),path
    result=dict(status='EVIDENCE_VERIFIED',acceptance_gate=False,attempts=len(inventory['attempts']),
                archived_files=len(inventory['archived_files']),external_references=len(inventory['external_references']),
                absent_outputs=sum(len(a['absent_outputs']) for a in inventory['attempts']),
                inventory_sha256=sha(HERE/'inventory.json'),new_optimizer_invocations=0)
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--capture',action='store_true')
    args=parser.parse_args()
    if args.capture:
        capture(ROOT)
    else:
        verify(ROOT)
