"""Run reproducible parity, speed and one-parameter inverse experiments.

Examples:
  python run_experiment.py benchmark --resolutions 16 32 64
  python run_experiment.py inverse --device cpu --N 16
  python -B -m pytest test_torch_solver.py -q
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import torch
from scipy.optimize import minimize,minimize_scalar
from torch_solver import Case,CylinderTorch
from numpy_reference import NumpyReference
from cuda_graph import CudaGraphForward

BASE=Path(__file__).resolve().parent


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def environment():
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch_cpu_threads=torch.get_num_threads(),platform=platform.platform())


def verify_sources(*,check_external=False):
    """Verify frozen inputs; optionally audit the independently editable source.

    The returned count refers to unchanged files in original/, not to the live
    project recorded as provenance in the manifest.
    """
    manifest=json.loads((BASE/'source_manifest.json').read_text(encoding='utf-8'))
    roots=[BASE/'original']
    if check_external:
        roots.append(BASE / manifest['source'])
    for relative,info in manifest['files'].items():
        for root in roots:
            if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=info['sha256']:
                raise ValueError(f'Source integrity check failed: {root/relative}')
    return len(manifest['files'])


def benchmark(args,out):
    rows=[]
    for n in args.resolutions:
        c=Case(N=n)
        ref=NumpyReference(c)
        (out/'numpy_step_extracted.py').write_text(ref.extracted_source,encoding='utf-8')
        ref.advance(ref.initial.copy(),c.tau,args.warmup)
        times=[]
        for _ in range(args.repeats):
            f=ref.initial.copy()
            start=time.perf_counter()
            for _ in range(args.steps):
                f,fx,fy=ref.step(f,c.tau)
            times.append(time.perf_counter()-start)
        expected=f.copy(); expected_u=ref.velocity(f)
        median=float(np.median(times)); nodes=int(f.shape[0]*f.shape[1])
        row=dict(N=n,shape=list(f.shape),backend='numpy',dtype='float64',steps=args.steps,
                 seconds=times,median_seconds=median,ms_per_step=median/args.steps*1000,
                 mlups=nodes*args.steps/median/1e6,speedup_vs_numpy64=1.,max_abs_f_error=0.,
                 relative_velocity_l2_error=0.,setup_seconds=None,peak_allocated_MiB=None,
                 Cd=float(fx/(.5*c.U*c.U*n)),Cl=float(fy/(.5*c.U*c.U*n)))
        rows.append(row); print(row,flush=True)
        variants=[('cpu',torch.float64,False)]
        if torch.cuda.is_available():
            variants += [('cuda',torch.float64,False),('cuda',torch.float64,True),
                         ('cuda',torch.float32,False),('cuda',torch.float32,True)]
        for device,dtype,use_graph in variants:
            gc.collect()
            if device=='cuda':
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
            m=CylinderTorch(c,device,dtype)
            tau=torch.tensor(c.tau,device=device,dtype=dtype)
            graph=CudaGraphForward(m,tau) if use_graph else None
            with torch.no_grad():
                if graph:
                    graph.advance(args.warmup)
                else:
                    m.advance(m.initial,tau,args.warmup)
            sync(device)
            setup=time.perf_counter()-begin
            times=[]
            with torch.no_grad():
                for _ in range(args.repeats):
                    if graph:
                        graph.reset(m.initial)
                    else:
                        f=m.initial.clone()
                    sync(device); begin=time.perf_counter()
                    if graph:
                        f=graph.advance(args.steps); tx,ty=graph.fx,graph.fy
                    else:
                        for _ in range(args.steps):
                            f,tx,ty=m.step(f,tau)
                    sync(device); times.append(time.perf_counter()-begin)
                velocity=m.velocity(f).cpu().numpy()
                actual=f.cpu().numpy()
                diagnostics=m.diagnostics(f)
            assert diagnostics['finite']
            error=float(np.max(np.abs(actual-expected)))
            relative=float(np.linalg.norm((velocity-expected_u)[~ref.solid])/np.linalg.norm(expected_u[~ref.solid]))
            density_error=float(np.max(np.abs(actual.sum(-1)-expected.sum(-1))))
            force_error=float(np.max(np.abs(np.array([float(tx),float(ty)])-np.array([fx,fy]))))/(.5*c.U*c.U*n)
            assert relative < (2e-3 if dtype==torch.float32 else 1e-9),(n,device,dtype,relative)
            assert error < (2e-5 if dtype==torch.float32 else 3e-12),(n,device,dtype,'F',error)
            assert density_error < (5e-5 if dtype==torch.float32 else 1e-11),(n,device,dtype,'rho',density_error)
            assert force_error < (5e-3 if dtype==torch.float32 else 1e-8),(n,device,dtype,'force coefficient',force_error)
            med=float(np.median(times))
            row=dict(N=n,shape=list(actual.shape),backend='torch_'+device+('_graph' if graph else '_eager'),
                     dtype=str(dtype).split('.')[-1],steps=args.steps,seconds=times,median_seconds=med,
                     ms_per_step=med/args.steps*1000,mlups=nodes*args.steps/med/1e6,
                     speedup_vs_numpy64=median/med,max_abs_f_error=error,
                     relative_velocity_l2_error=relative,max_abs_density_error=density_error,
                     max_abs_force_coefficient_error=force_error,setup_seconds=setup,
                     peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
                     Cd=float(tx)/(.5*c.U*c.U*n),Cl=float(ty)/(.5*c.U*c.U*n),diagnostics=diagnostics)
            rows.append(row); print(row,flush=True)
            save_json(out/'benchmark.json',dict(environment=environment(),rows=rows,
                scope='Forward-only; same source numerical operations, no I/O/diagnostics in timed loops. Geometry/setup/warmup/H2D/D2H excluded for ALL; CUDA synchronized. Graph capture cost separately included in setup_seconds. FP32 is a separate approximate-precision comparison, not like-for-like with NumPy FP64.',
                steps=args.steps,warmup=args.warmup,repeats=args.repeats))
            del f,m,graph,tau,tx,ty
    save_json(out/'source_verification.json',dict(unchanged_files=verify_sources()))


def inverse(args,out):
    c=Case(N=args.N,Re=args.Re)
    ref=NumpyReference(c)
    # The known initial full population snapshot is shared by every candidate.
    # It is generated once using the copied NumPy solver, NOT differentiated.
    started=time.perf_counter()
    initial=ref.advance(ref.initial.copy(),c.tau,args.warmup)
    target_state=initial.copy()
    observations=[]
    for _ in range(args.samples):
        target_state=ref.advance(target_state,c.tau,args.interval)
        observations.append(ref.velocity(target_state))
    reference_seconds=time.perf_counter()-started
    m=CylinderTorch(c,args.device,torch.float64)
    yy,xx=np.mgrid[:m.ny,:m.nx]
    xc,yc=(m.nx-1)/4,(m.ny-1)/2
    roi=(~ref.solid)&(xx>xc-.8*c.N)&(xx<xc+2*c.N)&(np.abs(yy-yc)<c.N)
    mask=torch.as_tensor(roi,device=args.device)
    f0=torch.as_tensor(initial,device=args.device,dtype=torch.float64)
    target=torch.as_tensor(np.stack(observations)[:,roi,:],device=args.device,dtype=torch.float64)
    lower,upper=np.log([c.nu/args.nu_factor,c.nu*args.nu_factor])
    theta0=float(np.log(c.U*c.N/args.initial_re))
    records=[]
    optimization_started=None
    def predict(theta):
        # Strictly positive nu, hence tau > 0.5; bounds keep this experiment
        # away from excessively small viscosity. This is not a stability proof.
        tau=.5+3*torch.exp(theta)
        f=f0
        pred=[]
        for _ in range(args.samples):
            f=m.advance(f,tau,args.interval,checkpoint_every=args.checkpoint)
            pred.append(m.velocity(f)[mask])
        return torch.stack(pred),f
    def objective(theta):
        pred,_=predict(theta)
        return (((pred-target)/c.U)**2).mean()*1e4
    def value(x):
        with torch.no_grad():
            return float(objective(torch.tensor(float(x),device=args.device,dtype=torch.float64)))
    def value_grad(x):
        theta=torch.tensor(float(x[0]),device=args.device,dtype=torch.float64,requires_grad=True)
        loss=objective(theta)
        grad=torch.autograd.grad(loss,theta)[0]
        val,g=float(loss.detach()),float(grad.detach())
        records.append(dict(evaluation=len(records)+1,nu=float(np.exp(x[0])),Re=float(c.U*c.N/np.exp(x[0])),loss=val,gradient_log_nu=g,
                            elapsed_seconds=time.perf_counter()-optimization_started if optimization_started is not None else None))
        return val,np.array([g])
    # Independent finite difference check of the actual inverse loss.
    value(theta0)
    value_grad([theta0]) # warm up backward too, before any timing
    ad_times=[]
    for _ in range(3):
        sync(args.device); t=time.perf_counter()
        test_loss,ad=value_grad([theta0]); sync(args.device)
        ad_times.append(time.perf_counter()-t)
    ad_seconds=float(np.median(ad_times))
    checks=[]
    for h in [1e-3,1e-4,1e-5]:
        fd_times=[]
        for _ in range(3):
            sync(args.device); t=time.perf_counter()
            fd=(value(theta0+h)-value(theta0-h))/(2*h)
            sync(args.device);fd_times.append(time.perf_counter()-t)
        checks.append(dict(h=h,autodiff=float(ad[0]),finite_difference=fd,
                           relative_error=abs(fd-ad[0])/max(abs(fd),abs(ad[0]),1e-15),
                           two_forward_seconds=float(np.median(fd_times)),raw_seconds=fd_times))
    gradient_ok=min(x['relative_error'] for x in checks)<1e-4
    save_json(out/'gradient_checks.json',dict(passed=bool(gradient_ok),checks=checks))
    if not gradient_ok:
        raise RuntimeError('Gradient check failed; see gradient_checks.json')
    records.clear()
    if args.device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    sync(args.device); t=time.perf_counter(); optimization_started=t
    result=minimize(value_grad,[theta0],jac=True,method='L-BFGS-B',bounds=[(lower,upper)],
                    options=dict(maxiter=args.maxiter,ftol=1e-13,gtol=1e-9,maxls=30))
    sync(args.device); inverse_seconds=time.perf_counter()-t
    peak=torch.cuda.max_memory_allocated()/2**20 if args.device=='cuda' else None
    # Scalar derivative-free control uses the SAME solver/precision/objective.
    scalar_records=[]
    def scalar_objective(x):
        v=value(x); scalar_records.append(dict(nu=float(np.exp(x)),loss=v,elapsed_seconds=time.perf_counter()-scalar_started)); return v
    sync(args.device); t=time.perf_counter(); scalar_started=t
    scalar=minimize_scalar(scalar_objective,bounds=(lower,upper),method='bounded',
                          options=dict(xatol=1e-8,maxiter=100))
    sync(args.device); scalar_seconds=time.perf_counter()-t
    estimated=float(np.exp(result.x[0]))
    with torch.no_grad():
        pred,final=predict(torch.tensor(float(result.x[0]),device=args.device,dtype=torch.float64))
        velocity=m.velocity(final).cpu().numpy()
    relative_nu=abs(estimated-c.nu)/c.nu
    def time_to_goal(trajectory):
        passed=[r['elapsed_seconds'] for r in trajectory if abs(r['nu']-c.nu)/c.nu<1e-3 and r['loss']<1e-8]
        return min(passed) if passed else None
    diagnostics=m.diagnostics(final)
    validation=dict(gradient=bool(gradient_ok),ad_optimizer=bool(result.success),
        scalar_optimizer=bool(scalar.success),ad_recovery=bool(relative_nu<1e-3 and result.fun<1e-8),
        scalar_recovery=bool(abs(np.exp(scalar.x)-c.nu)/c.nu<1e-3 and scalar.fun<1e-8),
        loss_nonincreasing=bool(result.fun<=test_loss+1e-15),
        finite_density=bool(diagnostics['finite'] and diagnostics['rho_min']>.5 and diagnostics['rho_max']<1.5))
    report=dict(environment=environment(),case=asdict(c),device=args.device,dtype='float64',
        scope='Noise-free same-discretization synthetic recovery, targets generated by copied NumPy solver. Known FULL initial distribution after warmup is fixed for all candidates. Short transient window, not full-history/steady-state inversion or independent physical validation.',
        warmup_steps=args.warmup,sample_interval=args.interval,samples=args.samples,
        window_steps=args.interval*args.samples,window_tstar=args.interval*args.samples*c.U/c.N,
        checkpoint_every=args.checkpoint,roi_nodes=int(roi.sum()),reference_generation_seconds=reference_seconds,
        nu_bounds=[float(np.exp(lower)),float(np.exp(upper))],validation=validation,
        validation_passed=all(validation.values()),
        true_nu=c.nu,true_tau=c.tau,true_Re=c.Re,initial_Re=args.initial_re,
        estimated_nu=estimated,estimated_tau=.5+3*estimated,estimated_Re=c.U*c.N/estimated,
        relative_nu_error=relative_nu,initial_loss=test_loss,final_loss=float(result.fun),
        optimization_success=bool(result.success),message=str(result.message),
        optimizer='L-BFGS-B on log(nu), exact reverse-mode gradient',iterations=int(result.nit),
        evaluations=int(result.nfev),inverse_seconds=inverse_seconds,peak_allocated_MiB=peak,
        gradient_checks=checks,one_forward_backward_seconds=ad_seconds,forward_backward_raw_seconds=ad_times,trajectory=records,
        timing_scope='Optimization only, excludes target creation, gradient validation and saving; native termination tolerances differ. Compare first_goal_seconds for shared threshold, not a general speed claim.',
        shared_goal=dict(relative_nu_error=1e-3,scaled_loss=1e-8),first_goal_seconds=time_to_goal(records),
        scalar_control=dict(method='bounded scalar minimization on log(nu)',nu=float(np.exp(scalar.x)),
            relative_nu_error=float(abs(np.exp(scalar.x)-c.nu)/c.nu),loss=float(scalar.fun),
            success=bool(scalar.success),evaluations=int(scalar.nfev),seconds=scalar_seconds,
            first_goal_seconds=time_to_goal(scalar_records),trajectory=scalar_records),
        diagnostics=diagnostics,unchanged_source_files=verify_sources())
    save_json(out/'inverse.json',report)
    np.savez_compressed(out/'inverse_fields.npz',initial_F=initial,target_F=target_state,
        predicted_F=final.detach().cpu().numpy(),target_velocity=observations[-1],
        predicted_velocity=velocity,roi=roi,solid=ref.solid)
    # 保留所有实际观测时刻、区域和预测，支持从磁盘独立复算目标函数。
    np.savez_compressed(out/'observations.npz',target_roi=target.cpu().numpy(),
        predicted_roi=pred.detach().cpu().numpy(),roi=roi,
        steps=args.warmup+np.arange(1,args.samples+1)*args.interval,
        t_star=(args.warmup+np.arange(1,args.samples+1)*args.interval)*c.U/c.N,
        U=c.U,loss_scale=1e4)
    print(json.dumps({k:v for k,v in report.items() if k not in ['trajectory','scalar_control']},indent=2),flush=True)
    print('SCALAR CONTROL',json.dumps({k:v for k,v in report['scalar_control'].items() if k!='trajectory'}),flush=True)
    if not report['validation_passed']:
        raise RuntimeError('Inverse validation failed; results preserved in inverse.json for diagnosis')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['benchmark','inverse'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--resolutions',type=int,nargs='+',default=[16,32,64])
    parser.add_argument('--steps',type=int,default=50)
    parser.add_argument('--warmup',type=int,default=None)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--N',type=int,default=16)
    parser.add_argument('--Re',type=float,default=200.,help='true Re for synthetic inverse observations')
    parser.add_argument('--nu-factor',type=float,default=8.,help='nu bounds: true_nu/factor to true_nu*factor')
    parser.add_argument('--interval',type=int,default=8)
    parser.add_argument('--samples',type=int,default=3)
    parser.add_argument('--checkpoint',type=int,default=0)
    parser.add_argument('--initial-re',type=float,default=80.)
    parser.add_argument('--maxiter',type=int,default=40)
    args=parser.parse_args(argv)
    if args.warmup is None:
        args.warmup=10 if args.mode=='benchmark' else 300
    for name in ('threads','steps','repeats','interval','samples','maxiter'):
        if getattr(args,name)<=0:parser.error(f'{name} must be positive')
    for name in ('warmup','checkpoint'):
        if getattr(args,name)<0:parser.error(f'{name} must be nonnegative')
    try:
        if args.mode=='inverse':
            Case(N=args.N,Re=args.Re)
            if not np.isfinite(args.nu_factor) or args.nu_factor<=1:
                parser.error('nu-factor must be finite and > 1')
            if not np.isfinite(args.initial_re) or not args.Re/args.nu_factor<=args.initial_re<=args.Re*args.nu_factor:
                parser.error('initial-re must lie inside the viscosity bounds expressed as Re')
            if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable')
        else:
            for n in args.resolutions:Case(N=n)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(args.threads)
    if hasattr(torch.backends.cuda.matmul,'allow_tf32'):
        torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(0)
    out=args.output or BASE/'results'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.mode)
    out.mkdir(parents=True,exist_ok=False)
    print('OUTPUT',out,flush=True)
    save_json(out/'arguments.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    verify_sources()
    if args.mode=='benchmark': benchmark(args,out)
    else: inverse(args,out)
    return out

if __name__=='__main__':
    main()
