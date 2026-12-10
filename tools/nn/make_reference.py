"""Generates reference inputs/outputs for NnSelfTest using ONNX Runtime on the published ONNX models.

Usage: python make_reference.py <dir with *_model.onnx> <output dir>
Requires: pip install onnxruntime numpy
Output format per model (<name>.bin): int32 count, then per array: int32 ndim, int32 dims[ndim], float32 data.
Arrays: x, noise_labels, cond_0..cond_k, expected output.
"""
import numpy as np, onnxruntime as ort, sys, os
M=os.path.join(sys.argv[1], '')
out=os.path.join(sys.argv[2], '')
os.makedirs(out, exist_ok=True)
rng=np.random.default_rng(1234)
def save(name, arrs):
    # simple format: count, then per array: ndim, dims..., float32 data
    with open(out+name,'wb') as f:
        f.write(np.int32(len(arrs)).tobytes())
        for a in arrs:
            a=np.ascontiguousarray(a,dtype=np.float32)
            f.write(np.int32(a.ndim).tobytes()); f.write(np.array(a.shape,dtype=np.int32).tobytes()); f.write(a.tobytes())
cases={
 'coarse':  dict(x=(1,11,64,64), conds=[(1,)]*5),
 'base':    dict(x=(3,5,64,64),  conds=[(3,58)]),
 'base_b1': dict(x=(1,5,64,64),  conds=[(1,58)]),
 'base_b2': dict(x=(2,5,64,64),  conds=[(2,58)]),
 'base_b4': dict(x=(4,5,64,64),  conds=[(4,58)]),
 'decoder': dict(x=(1,5,256,256),conds=[]),
}
for n,c in cases.items():
    # '<model>_<variant>' cases reuse <model>_model.onnx
    s=ort.InferenceSession(M+n.split('_')[0]+'_model.onnx', providers=['CPUExecutionProvider'])
    B=c['x'][0]
    x=rng.standard_normal(c['x']).astype(np.float32)
    nl=rng.uniform(0.2,1.4,(B,)).astype(np.float32)
    conds=[rng.standard_normal(sh).astype(np.float32) for sh in c['conds']]
    feed={'x':x,'noise_labels':nl}
    for i,cc in enumerate(conds): feed['cond_%d'%i]=cc
    y=s.run(None,feed)[0]
    print(n, y.shape, float(np.abs(y).mean()))
    save(n+'.bin',[x,nl,*conds,y])
