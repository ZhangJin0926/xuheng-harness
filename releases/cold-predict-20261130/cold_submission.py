"""SDK-compatible lazy prediction bridge; training stays in the frozen submission."""
from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path
from stat import S_ISREG

from contest_harness.errors import HarnessError

TASKS = ('classification', 'regression')
_TASKS = {'A':'classification','B':'regression','C':'regression'}

def train(rnd):
    from contest_submission import train as original
    return original(rnd)

def _original(sample, model_dir):
    from contest_submission import predict as original
    return original(sample, model_dir)

@lru_cache(maxsize=8)
def _model(dataset, selected, identity):
    module=import_module('cold_prediction.'+dataset+'.predictor')
    try:
        if dataset=='C':
            return module.Predictor(selected,forest_library='/app/contest_baselines/C/forest.so')
        return module.Predictor(selected)
    except module.UnsupportedModel:
        return None

def predict(sample, model_dir):
    dataset=sample.dataset_key or os.environ.get('CONTEST_DATASET_KEY')
    if not dataset and sample.task=='classification':
        dataset='A'
    if dataset not in _TASKS or _TASKS[dataset]!=sample.task:
        raise HarnessError('PREDICTION_DATASET_REQUIRED',sample.task)
    if dataset=='A':
        return _original(sample,model_dir)
    root=Path(model_dir).resolve()
    selected=Path(os.environ.get('CONTEST_ARTIFACT_PATH',root/'checkpoint.npz'))
    if not selected.is_absolute():
        selected=root/selected
    if selected.is_symlink() or not selected.resolve().is_relative_to(root) or not selected.is_file():
        raise HarnessError('PREDICTION_CHECKPOINT_INVALID')
    state=selected.stat(follow_symlinks=False)
    if not S_ISREG(state.st_mode):
        raise ValueError('Checkpoint must be a regular file')
    identity=(state.st_dev,state.st_ino,state.st_size,state.st_mtime_ns,state.st_ctime_ns)
    model=_model(dataset,str(selected.absolute()),identity)
    if model is None:
        return _original(sample,model_dir)
    return {'value':model.predict(sample.inputs)}
