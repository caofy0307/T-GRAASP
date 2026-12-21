# -*- coding: utf-8 -*-
"""Replot top-2 PC combined maps for the completed LR_ridge_v4 directories."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT   = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out"
RAW   = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw"
MODELS = ["best_model_edge_noy_test_76","best_model_edge_y_MT_76","best_model_knn_noy_test","best_model_knn_y_run"]
POINT_ALPHA = 0.70
LAYER_COLORS = {0:"#A8E890",1:"#EA047E",2:"#FF9A00",3:"#FCE38A",4:"red",5:"#00ADB5",6:"#775F56"}

def scatter_cells_by_layer(ax, coords_pts, layer_vals, node_size=6, alpha=0.5):
    uniq=np.unique(layer_vals); handles=[]
    for lv in uniq:
        mask=layer_vals==lv
        _lab="WM" if int(lv)==0 else f"Layer{int(lv)}"
        _col=LAYER_COLORS.get(int(lv), plt.cm.tab10(int(lv)%10))
        h=ax.scatter(coords_pts[mask,0],coords_pts[mask,1],s=node_size,c=[_col],alpha=alpha,linewidths=0,label=_lab)
        handles.append(h)
    return handles

def plot_pcs2(coords, node_labels, analysis_nodes, plot_u_orig, plot_v_orig,
              pc_vals2, vmin, vmax, outpath):
    n=2; fig,axes=plt.subplots(1,2,figsize=(18,8),dpi=200)
    segs=np.stack([coords[plot_u_orig],coords[plot_v_orig]],axis=1)
    norm=plt.Normalize(vmin=vmin,vmax=vmax); cmap=plt.cm.Greys
    vc=~np.isnan(coords[:,0])&~np.isnan(coords[:,1])
    am=np.zeros(len(coords),dtype=bool); am[analysis_nodes]=True
    bg=vc&(~am)
    xmn,xmx=np.nanmin(coords[vc,0]),np.nanmax(coords[vc,0])
    ymn,ymx=np.nanmin(coords[vc,1]),np.nanmax(coords[vc,1])
    xp=max(xmx-xmn,1)*0.03; yp=max(ymx-ymn,1)*0.03
    for i,ax in enumerate(axes):
        lc=LineCollection(segs,colors=cmap(norm(pc_vals2[i])),linewidths=1.2,alpha=0.85)
        ax.add_collection(lc)
        ax.scatter(coords[bg,0],coords[bg,1],s=3,c="lightgray",alpha=0.15)
        hs=scatter_cells_by_layer(ax,coords[analysis_nodes],node_labels[analysis_nodes],node_size=14,alpha=POINT_ALPHA)
        ax.legend(handles=hs,fontsize=8,loc="best",framealpha=0.6)
        ax.set_xlim(xmn-xp,xmx+xp); ax.set_ylim(ymn-yp,ymx+yp)
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
        ax.set_title(f"PC{i}",fontsize=13)
    sm=plt.cm.ScalarMappable(cmap=cmap,norm=norm); sm.set_array([])
    fig.subplots_adjust(left=0.02,right=0.92,bottom=0.05,top=0.90,wspace=0.03)
    cax=fig.add_axes([0.94,0.18,0.015,0.64]); fig.colorbar(sm,cax=cax).set_label("Edge importance")
    fig.suptitle(f"{os.path.basename(outpath)}: Top 2 PCs",fontsize=14)
    fig.savefig(outpath,bbox_inches="tight",dpi=200)
    fig.savefig(os.path.splitext(outpath)[0]+".pdf",bbox_inches="tight")
    plt.close(fig)
    print("saved",outpath)

def load_ctx(model):
    idir=f"{OUT}/attribution_151676_{model}"
    ei=np.load(f"{idir}/pos_edge_index_run1_epoch1.npy").astype(int)
    tr=pd.read_csv(f"{RAW}/151676_truth.txt",sep=" ",header=0,index_col=0)
    tr.columns=[str(c).strip().strip('"').strip("'") for c in tr.columns]
    lab=pd.to_numeric(tr["layer"],errors="coerce").values
    valid=~np.isnan(lab); lab=lab[valid].astype(float)
    pos=pd.read_csv(f"{RAW}/151676_position.txt",sep=" ",header=0,index_col=0)
    coords=pos.iloc[:,[4,5]].to_numpy(float)[valid]
    coords=coords[:,[1,0]]
    u,v=ei[0],ei[1]
    bm=lab[u]!=lab[v]
    b_nodes=np.unique(np.concatenate([u[bm],v[bm]]))
    return coords,lab,b_nodes,u[bm],v[bm]

def main():
    for model in MODELS:
        for N in [100,250]:
            d=f"{OUT}/前额叶_v2/{model}/LR_ridge_v4_{N}"
            eaf=f"{d}/151676_edge_z_attr_boundary_GradAbs.npy"
            if not os.path.exists(eaf):
                print(f"skip {d}: no edge_attr"); continue
            ea=np.load(eaf)   # [E, k]
            coords,lab,bn,pu,pv=load_ctx(model)
            # Which rows of ea correspond to boundary edges? ea holds importance for all 13414 edges, but we only plot boundary edges
            # Need the index of boundary edges in pos_edge_index
            ei=np.load(f"{OUT}/attribution_151676_{model}/pos_edge_index_run1_epoch1.npy").astype(int)
            u,v=ei[0],ei[1]
            bm=lab[u]!=lab[v]
            pc_vals2=ea[bm,:2].T   # [2, n_boundary]
            # global endpoints of boundary edges in coords
            outpath=f"{d}/151676_boundary_edges_all_2PCs_GradAbs.png"
            plot_pcs2(coords,lab,bn,u[bm],v[bm],pc_vals2,
                      float(pc_vals2.min()),float(pc_vals2.max()),outpath)
    print("LR top2 replot done")

if __name__=="__main__":
    main()
