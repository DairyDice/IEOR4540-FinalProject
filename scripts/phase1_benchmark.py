"""Independent cached CPU inference measurements. Run after all nine fits finish."""
import csv
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from phase1 import CFG, REPORT, cache_path, make_model, model_at, read, reference, save_csv


def tensor_bytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with (REPORT/"new_fits.csv").open() as stream:
        new=list(csv.DictReader(stream))
    if len(new)!=9:
        raise RuntimeError("Finish and verify the nine training runs before timing")
    cases=[]
    for mesh in CFG["meshes"]:
        cases.append((mesh,"pe",0,0,reference(mesh,"pe",0,"none")))
        for k in (16,32,64,128):
            for name,m in [("modulated",0),("efficient",256)]:
                cases.append((mesh,name,k,m,reference(mesh,name,k)))
        for r in new:
            if r["mesh"]==mesh and r["model"]=="efficient":
                cases.append((mesh,"efficient",32,int(r["features"]),Path(r["artifact"])))
    for k in (256,512,1024):
        for name,m in [("modulated",0),("efficient",256)]:
            cases.append(("synthetic",name,k,m,None))
    rng=np.random.default_rng(4540)
    rng.shuffle(cases)
    summaries=[];blocks=[]
    for mesh,name,k,m,out in cases:
        if out is None:
            torch.manual_seed(4540)
            p=torch.rand(k,3)*2-1
            normals=torch.nn.functional.normalize(torch.randn(k,3))
            model=make_model(name,p,normals,4540,m or 256).eval()
            x=torch.rand(128,3)*2-1
        else:
            spec=read(out/"config.json")
            model=model_at(out)
            with np.load(cache_path(mesh,spec["data_id"])) as d:
                x=torch.tensor(d["val_x"][:128])
        x1=x[:1]
        assert x.dtype==torch.float32
        aggregate=()
        operations={}
        if name=="efficient":
            aggregate=model.cache()
            def query(batch):
                return model.predict_cached(batch,aggregate)
            operations["build"]=model.cache
        else:
            query=model
        operations["batch1"]=lambda: query(x1)
        operations["batch128"]=lambda: query(x)
        info=dict(mesh=mesh,model=name,k=k,features=m,source=str(out) if out else "timing-only",
                  parameter_bytes=tensor_bytes(model.parameters()),buffer_bytes=tensor_bytes(model.buffers()),
                  cache_bytes=tensor_bytes(aggregate),cache_shapes=str([list(t.shape) for t in aggregate]))
        info["model_bytes"]=info["parameter_bytes"]+info["buffer_bytes"]
        for fn in operations.values():
            for _ in range(12):
                fn()
        times={key:[] for key in operations}
        for block in range(9):
            for key in rng.permutation(list(operations)):
                fn=operations[key]
                start=time.perf_counter_ns()
                for _ in range(12):
                    fn()
                ms=(time.perf_counter_ns()-start)/12e6
                times[key].append(ms)
                blocks.append(dict(mesh=mesh,model=name,k=k,features=m,operation=key,block=block,mean_ms=ms))
        for key,measurements in times.items():
            for quantile,tag in [(0.25,"p25"),(.5,"median"),(.75,"p75")]:
                info[f"{key}_{tag}_ms"]=float(np.quantile(measurements,quantile))
        summaries.append(info)
        save_csv(REPORT/"benchmark.csv",summaries)
        save_csv(REPORT/"benchmark_blocks.csv",blocks)
    hardware=subprocess.run(["system_profiler","SPHardwareDataType"],capture_output=True,text=True)
    chip=next((line.split(":",1)[1].strip() for line in hardware.stdout.splitlines()
              if line.strip().startswith("Chip:")),platform.processor())
    env=dict(chip=chip,platform=platform.platform(),torch=str(torch.__version__),
             threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),dtype="float32",
             process="CPU inference_mode, eval; validation inputs preloaded; no project fit, download or screening",
             protocol="12 warmups per operation; 9 blocks x 12 calls; report median and IQR of block means in ms; reproducibly shuffled case and within-block operation order",
             model_bytes="parameters + registered buffers, excluding tensor-object/allocator overhead and the separate aggregate cache",
             cache_bytes="sum of aggregate tensor numel x element_size; excludes temporary construction workspace")
    (REPORT/"benchmark_environment.json").write_text(json.dumps(env,indent=2)+"\n")
    print(len(summaries),"benchmark configurations",flush=True)


if __name__=="__main__":
    main()
