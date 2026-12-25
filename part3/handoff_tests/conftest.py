import os,sys,json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
os.environ['KERAS_BACKEND']='torch'
os.environ['KERAS_HOME']=str(ROOT/'.keras-acceptance')
os.environ['MPLCONFIGDIR']=str(ROOT/'.matplotlib-experiments')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'framework_tests')]
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
EVIDENCE={'scope':'trained_checkpoint_software_acceptance_not_recognition_evaluation','models':{},'outcomes':[]}

@pytest.fixture(scope='session')
def evidence():return EVIDENCE

def pytest_runtest_logreport(report):
    if report.when=='call' or (report.when in ('setup','teardown') and report.failed):
        EVIDENCE['outcomes'].append({'test':report.nodeid,'phase':report.when,'outcome':report.outcome})

def pytest_sessionfinish(session,exitstatus):
    EVIDENCE['exitstatus']=int(exitstatus)
    target=os.environ.get('PART3_HANDOFF_REPORT')
    if target:
        with Path(target).open('x',encoding='utf-8') as f:json.dump(EVIDENCE,f,ensure_ascii=False,indent=2,allow_nan=False)
