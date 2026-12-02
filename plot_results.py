"""Render measured benchmark/inverse outputs; never invent missing results."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def benchmark(path):
    d=json.loads(path.read_text(encoding='utf-8'))
    rows=d['rows']; out=path.parent
    resolutions=sorted({r['N'] for r in rows})
    series=list(dict.fromkeys((r['backend'],r['dtype']) for r in rows))
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    x=np.arange(len(resolutions)); width=.8/len(series)
    labels={'numpy':'NumPy','torch_cpu_eager':'Torch CPU','torch_cuda_eager':'Torch CUDA eager','torch_cuda_graph':'Torch CUDA graph'}
    colors=['#000000','#0072B2','#E69F00','#009E73','#CC79A7','#D55E00']
    markers=['o','s','^','D','v','P']
    for j,(backend,dtype) in enumerate(series):
        subset=[next(r for r in rows if r['N']==n and r['backend']==backend and r['dtype']==dtype) for n in resolutions]
        label=labels[backend]+' '+dtype.replace('float','FP')
        pos=x-.4+width/2+j*width
        color=colors[j%len(colors)]
        axes[0].bar(pos,[r['ms_per_step'] for r in subset],width,label=label,color=color,alpha=.65,
                    hatch='//' if dtype=='float32' else None)
        # 重复次数少，显示全部原始耗时；柱高只是中位数，不画虚构误差条。
        for at,row in zip(pos,subset):
            values=np.asarray(row['seconds'])/row['steps']*1000
            axes[0].scatter(at+np.linspace(-.2,.2,len(values))*width,values,
                            color='black',marker=markers[j%len(markers)],s=12,zorder=3)
        axes[1].plot(x,[r['speedup_vs_numpy64'] for r in subset],marker=markers[j%len(markers)],
                     ls='--' if dtype=='float32' else '-',color=color,label=label)
    for ax in axes:
        ax.set_xticks(x,[f'N={n}\n'+str(next(r['shape'][1] for r in rows if r['N']==n))+' x '+str(next(r['shape'][0] for r in rows if r['N']==n)) for n in resolutions])
        ax.grid(axis='y',alpha=.25)
    axes[0].set_yscale('log');axes[0].set_ylabel('Milliseconds / step (log scale)')
    axes[0].set_title('Median time; points show all repeats')
    axes[1].set_ylabel('Speedup relative to NumPy FP64');axes[1].set_title('Same boundaries and Bouzidi cylinder')
    axes[1].axhline(1,color='k',ls='--',lw=.8)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{d['environment']['gpu']} | {d['steps']} steps x {d['repeats']} repeats\nForward only; setup/capture/I-O excluded; FP32 is NOT equal precision",fontsize=12)
    fig.savefig(out/'benchmark.png',dpi=180);plt.close(fig)
    import csv
    with (out/'benchmark.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        keys=['N','backend','dtype','ms_per_step','mlups','speedup_vs_numpy64','relative_velocity_l2_error','max_abs_f_error','setup_seconds','peak_allocated_MiB']
        writer=csv.DictWriter(fp,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def inverse(path):
    d=json.loads(path.read_text(encoding='utf-8'));out=path.parent
    records=d['trajectory'];control=d['scalar_control']
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    evaluations=[r['evaluation'] for r in records]
    scalar_x=np.arange(1,len(control['trajectory'])+1)
    axes[0].plot(evaluations,[r['nu'] for r in records],'o-',color='#0072B2',label='AD + L-BFGS-B')
    axes[0].plot(scalar_x,[r['nu'] for r in control['trajectory']],'s--',color='#D55E00',label='Scalar bounded')
    axes[0].axhline(d['true_nu'],color='k',ls='--',label='True viscosity')
    axes[0].set_ylabel('Lattice kinematic viscosity');axes[0].set_xlabel('Objective evaluation');axes[0].legend()
    axes[1].semilogy(evaluations,[max(r['loss'],1e-30) for r in records],'o-',color='#0072B2')
    axes[1].semilogy(scalar_x,[max(r['loss'],1e-30) for r in control['trajectory']],'s--',color='#D55E00')
    axes[1].set_ylabel('Scaled velocity mismatch');axes[1].set_xlabel('Objective evaluation')
    for ax in axes:ax.grid(alpha=.25)
    fig.suptitle(f"Conditional short-window recovery | N={d['case']['N']} | {d['window_steps']} steps | {d['device']} FP64\nAD: {d['inverse_seconds']:.2f}s, scalar control: {control['seconds']:.2f}s; noise-free synthetic observations",fontsize=11)
    fig.savefig(out/'inverse_convergence.png',dpi=180);plt.close(fig)
    with np.load(out/'inverse_fields.npz') as a:
        target=a['target_velocity'];pred=a['predicted_velocity'];solid=a['solid'];roi=a['roi']
    n=d['case']['N'];u=d['case']['U'];ny,nx=solid.shape
    extent=(0,(nx-1)/n,0,(ny-1)/n)
    maps=[np.linalg.norm(target,axis=-1)/u,np.linalg.norm(pred,axis=-1)/u,np.linalg.norm(pred-target,axis=-1)/u]
    fig,axes=plt.subplots(3,1,figsize=(11,12),layout='constrained')
    vmax=max(maps[0][~solid].max(),maps[1][~solid].max())
    for i,(ax,data,title) in enumerate(zip(axes,maps,['NumPy target','PyTorch recovered','Velocity error / inlet U'])):
        im=ax.imshow(np.ma.array(data,mask=solid),origin='lower',extent=extent,cmap='viridis' if i<2 else 'magma',vmin=0,vmax=vmax if i<2 else None)
        ax.add_patch(Circle(((nx-1)/(4*n),(ny-1)/(2*n)),.5,color='gray'))
        ax.contour(np.linspace(0,(nx-1)/n,nx),np.linspace(0,(ny-1)/n,ny),roi.astype(float),levels=[.5],colors='cyan',linewidths=.7)
        ax.set_title(title);ax.set_xlabel('x / D');ax.set_ylabel('y / D');fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('Short transient, NOT a developed vortex-street validation. Cyan: observed region.',fontsize=12)
    fig.savefig(out/'inverse_fields.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('json',type=Path,nargs='+');args=p.parse_args()
    for path in args.json:
        if path.name=='benchmark.json':benchmark(path)
        elif path.name=='inverse.json':inverse(path)
        else:raise ValueError(path)
        print('Rendered',path.parent)
