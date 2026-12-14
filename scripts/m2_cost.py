"""Interleaved CPU timing for the fixed M2 and PE-MLP forward methods."""
from pathlib import Path
import json
import platform
import subprocess
import time

import numpy as np
import torch

from m2_cost_restore import REPORT
from m2_seeds import FROZEN, arch, factory, parameter_count, paths, read, save_csv

MODES = {1:(40,32),128:(12,12),8192:(2,1)}
BLOCKS = 11


def load(kind,out,seed,k):
    state = torch.load(Path(out)/"checkpoint.pt",weights_only=True)
    assert state["step"]==10000
    w = state["best_weights"]
    points = w.get("points",torch.empty(0,3))
    normals = w.get("normals",torch.empty(0,3))
    assert len(points)==(k if kind=="M2" else 0)
    net = factory(kind,points,normals,seed)
    net.load_state_dict(w)
    net.eval()
    assert parameter_count(net)==(3676+16*k if kind=="M2" else 4265)
    assert all(p.dtype==torch.float32 for p in net.parameters())
    return net


def cost(net,k):
    # Count dense dot products from the actual tensor shapes for one query.
    counts = {}
    hooks = []
    def measure(name):
        def record(layer,args,output):
            counts[name] = output.numel()*layer.in_features
        return record
    for name,layer in net.named_modules():
        if isinstance(layer,torch.nn.Linear):
            hooks.append(layer.register_forward_hook(measure(name)))
    net(torch.zeros(1,3))
    for handle in hooks:
        handle.remove()
    linear = sum(counts.values())
    attention = k*16
    tangent = k*3
    mix = k
    buffers = sum(b.numel()*b.element_size() for b in net.buffers())
    parameters = parameter_count(net)
    return dict(parameters=parameters,buffer_bytes=buffers,model_bytes=buffers+4*parameters,
                dense_macs=linear,attention_macs=attention,tangent_macs=tangent,mix_macs=mix,
                dot_macs=linear+attention+tangent+mix)


def predict(net,chunks):
    if len(chunks)==1:
        return net(chunks[0])
    return torch.cat([net(x) for x in chunks])


def benchmark(nets,inputs,rng):
    samples = []
    for n,(warm,calls) in MODES.items():
        chunks = inputs[:n].split(256)
        for net in nets.values():
            for _ in range(warm):
                predict(net,chunks)
        for block in range(BLOCKS):
            for order,kind in enumerate(rng.permutation(list(nets))):
                model = nets[kind]
                start = time.perf_counter_ns()
                for _ in range(calls):
                    predict(model,chunks)
                ms = (time.perf_counter_ns()-start)/(calls*1e6)
                samples.append(dict(queries=n,chunk=min(n,256),model=str(kind),block=block,
                                    order=order,calls=calls,ms=ms))
    return samples


def cases():
    pairs = arch.rows("reports/m2_seeds/pairs.csv")
    runs = {(r["mesh"],int(r["seed"]),r["model"]):r for r in arch.rows("reports/m2_seeds/verified.csv")}
    restored = {r["mesh"]:r for r in arch.rows(REPORT/"restore.csv")}
    assert len(restored)==12 and len(pairs)==36
    for pair in pairs:
        m,s = pair["mesh"],int(pair["seed"])
        pe = restored[m]["artifact"] if s==4540 else runs[m,s,"pe"]["artifact"]
        pea = restored[m]["actual_mae"] if s==4540 else pair["pe_mae"]
        m2 = str(arch.ROOT/m/"M2") if s==4540 else runs[m,s,"M2"]["artifact"]
        yield m,s,32,pe,m2,float(pea),float(pair["m2_mae"])
    for r in arch.rows("reports/m2_k/verified.csv"):
        m,k = r["mesh"],int(r["k"])
        if k!=32:
            yield m,4540,k,restored[m]["artifact"],r["artifact"],float(restored[m]["actual_mae"]),float(r["mae"])


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert arch.digest(Path(arch.__file__))==FROZEN
    rng = np.random.default_rng(4540)
    plan = list(cases())
    assert len(set(t[:3] for t in plan))==len(plan)==42
    rng.shuffle(plan)
    blocks,info = [],[]
    for mesh,seed,k,pe,m2,pea,m2a in plan:
        cache,hold,identity = paths(mesh)
        with np.load(cache) as ar:
            val = torch.from_numpy(ar["val_x"]).contiguous()
        with np.load(hold) as ar:
            x,y = torch.tensor(ar["x"]),torch.tensor(ar["y"])
        assert val.shape==(8192,3) and val.dtype==torch.float32
        nets = {"pe":load("pe",pe,seed,k),"M2":load("M2",m2,seed,k)}
        key = dict(mesh=mesh,seed=seed,k=k)
        for kind,net in nets.items():
            mae = float((predict(net,x.split(256))-y).abs().mean())
            np.testing.assert_allclose(mae,m2a if kind=="M2" else pea,atol=2e-8,rtol=2e-5)
            info.append(dict(**key,model=kind,mae=mae,artifact=m2 if kind=="M2" else pe,
                             data_id=identity,**cost(net,k if kind=="M2" else 0)))
        blocks.extend(dict(**key,**r) for r in benchmark(nets,val,rng))
        print("Timed",mesh,seed,k,flush=True)
    save_csv(REPORT/"blocks.csv",blocks)
    save_csv(REPORT/"models.csv",info)
    hw = subprocess.run(["system_profiler","SPHardwareDataType"],capture_output=True,text=True)
    chip = next((l.split(":",1)[1].strip() for l in hw.stdout.splitlines()
                 if l.strip().startswith("Chip:")),platform.processor())
    env = dict(chip=chip,platform=platform.platform(),torch=str(torch.__version__),cpu_threads=4,
               interop_threads=1,dtype="float32",blocks=BLOCKS,warmups_and_calls=MODES,
               timer="perf_counter_ns",shuffle_seed=4540,source=FROZEN)
    (REPORT/"environment.json").write_text(json.dumps(env,indent=2)+"\n")


if __name__=="__main__":
    main()
