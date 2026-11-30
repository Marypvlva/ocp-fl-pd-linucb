"""Frozen selected controller from the development study; no network side effects."""
from pathlib import Path
from hashlib import sha256
import importlib.util

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('selected_probe_controller',HERE/'feasibility_probe.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
RULE={'credit_reserve':2,'reliability_barrier':True,'cost_filter':True,'probe_minimum':3,'quality_mode':'ucb'}


def source_hashes():
    files=[HERE/'finite_credit.py',HERE/'feasibility_probe.py',HERE/'selected_controller.py',
           HERE.parent/'deeper/deferral_pd.py']
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in files}


def make_controller(*args,**kwargs):
    actions=kwargs.get('actions',args[2] if len(args)>2 else None)
    if actions is not None and (not actions or tuple(actions)[-1]!='defer'):
        raise ValueError('The selected controller requires defer as its last action')
    for key,value in RULE.items():
        if key in kwargs and kwargs[key]!=value:raise ValueError(f'{key} differs from the frozen selected rule')
        kwargs[key]=value
    return probe.FeasibilityProbePDLinUCB(*args,**kwargs)
