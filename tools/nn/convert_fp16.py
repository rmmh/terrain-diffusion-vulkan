"""Builds the fp16 model repository the mod downloads (upload the output folder as-is, e.g. to Hugging Face).

Usage:
  python convert_fp16.py <fp32 diffusers repo dir> <pipeline_data.json> <output dir>

<fp32 repo dir> is a local copy of xandergos/terrain-diffusion-30m (config.json plus
{coarse,base,decoder}_model/{config.json,diffusion_pytorch_model.safetensors}). pipeline_data.json comes
from xandergos/terrain-diffusion-30m-onnx.

Output layout (what build.gradle's manifest expects when nn_model_repo points at the uploaded repo):
  config.json                                  world pipeline config (unchanged)
  pipeline_data.json                           (unchanged)
  {coarse,base,decoder}_model/config.json      (unchanged)
  {coarse,base,decoder}_model/diffusion_pytorch_model.safetensors
      weights with >= 2 dimensions converted to F16; scalars and 1-D tensors (gains, Fourier
      frequencies/phases) stay F32, they are tiny and precision-sensitive.

Only needs numpy.
"""
import json, os, shutil, struct, sys
import numpy as np

def convert(src, dst):
    with open(src, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out_header, blobs, offset = {}, [], 0
        meta = header.pop('__metadata__', None)
        for key in sorted(header, key=lambda k: header[k]['data_offsets'][0]):
            e = header[key]
            if e['dtype'] != 'F32':
                raise SystemExit(f'{src}: unexpected dtype {e["dtype"]} for {key}')
            f.seek(base + e['data_offsets'][0])
            a = np.frombuffer(f.read(e['data_offsets'][1] - e['data_offsets'][0]), dtype='<f4')
            if len(e['shape']) >= 2:
                h = a.astype('<f2')
                if not np.all(np.isfinite(h)):
                    raise SystemExit(f'{src}: {key} overflows fp16')
                data, dtype = h.tobytes(), 'F16'
            else:
                data, dtype = a.tobytes(), 'F32'
            out_header[key] = {'dtype': dtype, 'shape': e['shape'], 'data_offsets': [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
    if meta is not None:
        out_header['__metadata__'] = meta
    hb = json.dumps(out_header, separators=(',', ':')).encode()
    hb += b' ' * ((8 - len(hb) % 8) % 8)  # keep tensor data 8-byte aligned
    with open(dst, 'wb') as f:
        f.write(struct.pack('<Q', len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)

def main():
    src, pipeline_data, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(os.path.join(src, 'config.json'), os.path.join(out, 'config.json'))
    shutil.copyfile(pipeline_data, os.path.join(out, 'pipeline_data.json'))
    for m in ('coarse_model', 'base_model', 'decoder_model'):
        os.makedirs(os.path.join(out, m), exist_ok=True)
        shutil.copyfile(os.path.join(src, m, 'config.json'), os.path.join(out, m, 'config.json'))
        s = os.path.join(src, m, 'diffusion_pytorch_model.safetensors')
        d = os.path.join(out, m, 'diffusion_pytorch_model.safetensors')
        convert(s, d)
        print(f'{m}: {os.path.getsize(s) / 2**20:.1f} MiB -> {os.path.getsize(d) / 2**20:.1f} MiB')

if __name__ == '__main__':
    main()
