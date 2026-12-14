"""Matched tube diagnostics from frozen V1 best weights and saved anchors."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import torch
import trimesh
from phase1 import REPORT, reference, read, cache_path, model_at
from sdf.data import labels


@torch.inference_mode()
def predict(model, x):
    return torch.cat([model(part) for part in torch.from_numpy(x.astype("float32")).split(256)]).numpy()


def main():
    torch.set_num_threads(1)
    mesh="thingi-36069"
    ref=reference(mesh,"modulated",32)
    spec=read(ref/"config.json")
    with np.load(cache_path(mesh,spec["data_id"])) as d:
        pool,normals=d["pool"],d["normals"]
        surface=trimesh.Trimesh(d["vertices"],d["faces"],process=False)
        vx,vy=d["val_x"],d["val_y"]
    neighbors=cKDTree(pool).query(pool,k=16)[1]
    dispersion=1-np.linalg.norm(normals[neighbors].mean(axis=1),axis=1)
    # The dispersion calculation above includes the center, matching training.
    dots=(normals[neighbors]*normals[:,None]).sum(axis=2)
    opposite=dots.min(axis=1)<-.5
    delta=pool[neighbors]-pool[:,None]
    # A neighbor on a facing sheet should have separated positions along the normal.
    projected=np.abs((delta*normals[:,None]).sum(axis=2))
    distance=np.linalg.norm(delta,axis=2)
    facing=(dots<-.95) & (distance>1e-6) & (projected>.7*distance)
    high=dispersion>=np.quantile(dispersion,.9)
    # Orthographic oblique view with depth-sorted points. Endcaps and near wall are visible.
    eye=np.array([.79,.52,.32]);eye/=np.linalg.norm(eye)
    right=np.cross([0,0,1],eye);right/=np.linalg.norm(right)
    up=np.cross(eye,right)
    px,py=pool@right,pool@up
    order=np.argsort(pool@eye)
    gx=np.linspace(-.36,.36,151)
    gz=np.linspace(-.88,.88,301)
    xx,zz=np.meshgrid(gx,gz)
    section=np.column_stack([xx.ravel(),np.zeros(xx.size),zz.ravel()]).astype("float32")
    truth=labels(surface,section).reshape(xx.shape)
    cols=[]
    stats=dict(mesh=mesh,data_id=spec["data_id"],surface_points=len(pool),section_plane="y=0",
               opposed_definition="any of 16 Euclidean neighbors has normal dot < -0.5",
               opposed_fraction=float(opposite.mean()),high_dispersion_threshold=float(np.quantile(dispersion,.9)),
               opposed_fraction_high=float(opposite[high].mean()),opposed_fraction_other=float(opposite[~high].mean()))
    stats.update(facing_pair_definition="dot < -0.95, separation > 1e-6, normal displacement > 70% of separation",
                 facing_neighbor_fraction=float(facing.any(axis=1).mean()),
                 facing_neighbor_fraction_high=float(facing.any(axis=1)[high].mean()),
                 facing_neighbor_fraction_other=float(facing.any(axis=1)[~high].mean()),
                 median_facing_normal_gap=float(np.median(projected[facing])) if facing.any() else None)
    for placement in ("fps","curvature"):
        out=reference(mesh,"modulated",32,placement)
        model=model_at(out)
        idx=np.load(out/"anchor_indices.npy")
        tree=cKDTree(pool[idx])
        dist=tree.query(pool)[0]
        err=np.abs(predict(model,pool))
        pred=predict(model,section).reshape(xx.shape)
        valerr=np.abs(predict(model,vx)-vy)
        stats[placement]=dict(artifact=str(out),anchor_ids=idx.tolist(),mean_coverage=float(dist.mean()),
            max_coverage=float(dist.max()),mean_surface_error=float(err.mean()),high_dispersion_anchors=int(high[idx].sum()),
            opposed_neighbor_anchors=int(opposite[idx].sum()),near_validation_mae=float(valerr[np.abs(vy)<=.03].mean()),
            validation_mae=float(valerr.mean()),coverage_error_spearman=float(spearmanr(dist,err).statistic))
        cols.append((idx,dist,err,pred))
    dd=cols[1][1]-cols[0][1]
    de=cols[1][2]-cols[0][2]
    stats["paired_coverage_error_change_spearman"]=float(spearmanr(dd,de).statistic)
    for name,mask in [("coverage_worsened",dd>1e-8),("coverage_improved",dd< -1e-8)]:
        stats[name]=dict(n=int(mask.sum()),mean_change_abs_surface_error=float(de[mask].mean()))
    (REPORT/"tube_diagnostics.json").write_text(json.dumps(stats,indent=2)+"\n")
    fig,axes=plt.subplots(2,4,figsize=(11,8.6),layout="constrained")
    limits=[max(dispersion.max(),1e-7),max(c[1].max() for c in cols),
            np.quantile(np.concatenate([c[2] for c in cols]),.99),
            np.quantile(np.concatenate([abs(c[3]-truth).ravel() for c in cols]),.99)]
    captions=["Normal dispersion + anchors","Nearest anchor distance","Surface |predicted SDF|","Slice |SDF error| at y=0"]
    for i,(idx,dist,err,pred) in enumerate(cols):
        for j,values in enumerate((dispersion,dist,err,abs(pred-truth))):
            ax=axes[i,j]
            if j<3:
                im=ax.scatter(px[order],py[order],c=values[order],s=3,lw=0,vmin=0,vmax=limits[j],cmap="viridis",rasterized=True)
                if j==0:
                    ax.scatter(px[idx],py[idx],s=24,facecolor="none",edgecolor="orangered",lw=1)
                ax.set_xticks([]);ax.set_yticks([])
            else:
                im=ax.pcolormesh(gx,gz,values,shading="auto",cmap="magma",vmin=0,vmax=limits[j])
                ax.contour(gx,gz,truth,levels=[0],colors="cyan",linewidths=.65)
                ax.contour(gx,gz,pred,levels=[0],colors="white",linewidths=.65,linestyles="dashed")
                ax.set_xlabel("x");ax.set_ylabel("z")
            ax.set_aspect("equal")
            if i==0: ax.set_title(captions[j],fontsize=10)
            if j==0: ax.set_ylabel(("FPS","Curvature-weighted FPS")[i])
            if i==1: fig.colorbar(im,ax=axes[:,j],location="bottom",shrink=.8,extend="max" if j>=2 else "neither")
    fig.suptitle("Tube · matched K=32 anchors, coverage and signed-distance error")
    fig.savefig(REPORT/"tube_comparison.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
