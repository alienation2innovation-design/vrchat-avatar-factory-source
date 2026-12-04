"""Real synthetic gateway lineage through a fresh source-selection derivative."""
import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.dcc import gateway
from factory.dcc.model import DccContractError


@pytest.fixture
def attempt(tmp_path):
    spec=importlib.util.spec_from_file_location('meshopt_stage_test_helpers',Path(__file__).with_name('test_meshoptimizer_js.py'))
    helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
    inputs=helpers.prepared_inputs.__wrapped__(tmp_path,SimpleNamespace(param='uv_chart'))
    prepared=helpers.prepare_it(tmp_path,inputs)
    path=tmp_path/prepared['attempt_path']
    assert gateway.attempt(tmp_path,path)['exit_code']==0
    return path,inputs[1]


def test_stage_creates_new_identity_without_changing_proposal(tmp_path,attempt):
    stage=importlib.import_module('tools.af.uv_chart_candidate')
    path,exchange=attempt
    proposal=path/'work/simplified.glb';before=proposal.read_bytes()
    output=tmp_path/'selected'
    result=stage.create(tmp_path,path,output)
    assert result['acceptance_gate'] is False
    assert result['status']=='VERIFIED_LIMITED_MEASUREMENTS_VISUAL_REVIEW_PENDING'
    assert (output/'candidate.glb').is_file()
    assert proposal.read_bytes()==before
    assert not (path/'return.json').exists()
    assert result['lineage']['avatar_id']=='synthetic'
    assert result['selection']['final_surface']['status']=='LOCAL_SURFACE_CHECKS_PASSED'
    assert stage.verify(tmp_path,output)['status']=='SELECTION_VERIFIED'
    with pytest.raises((DccContractError,FileExistsError)):stage.create(tmp_path,path,output)


def test_stage_refuses_receipt_artifact_tamper_before_writing(tmp_path,attempt):
    stage=importlib.import_module('tools.af.uv_chart_candidate')
    path,_=attempt
    proposal=path/'work/simplified.glb';proposal.write_bytes(proposal.read_bytes()+b'changed')
    output=tmp_path/'selected'
    with pytest.raises(DccContractError):stage.create(tmp_path,path,output)
    assert not output.exists()


def test_stage_verifier_rejects_report_identity_tamper(tmp_path,attempt):
    stage=importlib.import_module('tools.af.uv_chart_candidate')
    path,_=attempt;output=tmp_path/'selected'
    stage.create(tmp_path,path,output)
    file=output/'selection.json';doc=json.loads(file.read_text())
    doc['lineage']['avatar_id']='other-avatar';file.write_text(json.dumps(doc))
    with pytest.raises(DccContractError):stage.verify(tmp_path,output)


@pytest.mark.record_not_live
@pytest.mark.parametrize('key',['capability','technology_id','sha256_post_run','version','environment_allowlist'])
def test_stage_refuses_receipt_execution_identity_drift(tmp_path,attempt,key):
    stage=importlib.import_module('tools.af.uv_chart_candidate')
    path,_=attempt
    file=path/'adapter/invocation-receipt.json';doc=json.loads(file.read_text())
    if key in ('sha256_post_run','version'):doc['executable'][key]='0'*64 if 'sha256' in key else '0.0.0'
    elif key=='environment_allowlist':doc[key]=[]
    else:doc[key]='foreign-tool'
    file.write_text(json.dumps(doc))
    output=tmp_path/'selected'
    with pytest.raises(DccContractError):stage.create(tmp_path,path,output)
    assert not output.exists()
