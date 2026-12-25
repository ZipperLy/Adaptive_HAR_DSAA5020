from pathlib import Path
import json,subprocess,sys
import pytest
ROOT=Path(__file__).resolve().parents[1]

def test_main_matrix_and_proposed_constraint_and_equal_conditions():
    plan=json.loads((ROOT/'configs/ready_plan.json').read_text(encoding='utf-8'))
    assert len(plan['models'])==9
    assert {m['seed'] for m in plan['models']}=={42,43,44}
    assert all(m['handoff']['kind']=='p000_main' and m['controlled_training_settings']['group_dropout']['enabled'] is False for m in plan['models'])
    assert plan['search']['macro_f1_tolerance']==.01
    assert len(plan['search']['condition_weights'])==10 and set(plan['search']['condition_weights'].values())=={.1}
    assert len(plan['supplementary_model_ids'])==12
    assert all(s['quality_observation']=='unavailable' for split in plan['data'].values() for s in split)

@pytest.mark.parametrize('command',['calibrate','run'])
def test_unresolved_quality_protocol_cannot_start_research(command,tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'scripts/experiment.py'),command,'--plan',str(ROOT/'configs/ready_plan.json'),'--output',str(tmp_path/'forbidden')],capture_output=True,text=True)
    assert result.returncode!=0 and 'Quality main study blocked' in result.stderr
    assert not (tmp_path/'forbidden').exists()
