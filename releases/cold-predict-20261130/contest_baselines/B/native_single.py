"""B single-row traversal only; unchanged adapted features and tree summation order."""
import ctypes
from pathlib import Path
import numpy as np
if __package__:
    from . import bounded_forest as base
else:
    try:
        import bounded_forest as base
    except ModuleNotFoundError as error:
        if error.name != "bounded_forest":
            raise
        from contest_baselines.B import bounded_forest as base

KERNEL=Path(base.__file__).parents[1]/'C/forest.so'
try:
    _dll=ctypes.CDLL(str(KERNEL))
    _score=_dll.score_forest
    _f=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
    _i=np.ctypeslib.ndpointer(dtype=np.intp,ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
    _x=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
    _n=ctypes.c_size_t
    _score.argtypes=[_x,_n,_n,_i,_n,_i,_f,_i,_i,_f,_n,_n,ctypes.c_double,_f]
    _score.restype=ctypes.c_int
except (OSError,AttributeError):
    _score=None

COUNTS={'native':0,'fallback':0}


def wrap(original):
    def estimate(transformed,forest):
        arrays=(forest.features,forest.thresholds,forest.left,forest.right,forest.values)
        nodes=len(forest.values)
        normal=(_score is not None and isinstance(transformed,np.ndarray) and transformed.shape==(1,base._WIDTH)
                and transformed.dtype==np.float64 and transformed.flags.c_contiguous and transformed.flags.aligned
                and type(forest.depth) is int and 0<=forest.depth<=base._MAX_NODES
                and isinstance(forest.roots,np.ndarray) and forest.roots.shape==(base._ROUNDS,)
                and forest.roots.dtype==np.intp and forest.roots.flags.c_contiguous and forest.roots.flags.aligned
                and 0<nodes<=base._ROUNDS*base._MAX_NODES)
        if normal:
            for array,kind in zip(arrays,(np.intp,np.float64,np.intp,np.intp,np.float64)):
                if (not isinstance(array,np.ndarray) or array.shape!=(nodes,) or array.dtype!=kind
                        or not array.flags.c_contiguous or not array.flags.aligned):
                    normal=False;break
        if normal:
            output=np.empty(1,dtype=np.float64)
            code=_score(transformed,1,base._WIDTH,forest.roots,len(forest.roots),forest.features,forest.thresholds,
                        forest.left,forest.right,forest.values,nodes,forest.depth,forest.bias,output)
            if code==0:
                COUNTS['native']+=1
                return output
        # Missing library/layout, unsupported internals or checked C error preserves NumPy/error behavior.
        COUNTS['fallback']+=1
        return original(transformed,forest)
    return estimate
