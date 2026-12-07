"""Strict finite JSON reports: preserve NumPy numeric values as native JSON types."""
import json,os,tempfile
from pathlib import Path
import numpy as np

def numpy_default(value):
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    raise TypeError('Unsupported report value: '+type(value).__name__)

def dump(path,value):
    # Serialize before touching the destination. NaN/Inf and unknown objects still fail.
    payload=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=numpy_default)+'\n'
    path=Path(path);temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',newline='\n',
                dir=str(path.parent),prefix='.'+path.name+'.',suffix='.tmp',delete=False) as f:
            temporary=Path(f.name);f.write(payload)
        os.replace(str(temporary),str(path));temporary=None
    finally:
        if temporary is not None and temporary.exists():temporary.unlink()
