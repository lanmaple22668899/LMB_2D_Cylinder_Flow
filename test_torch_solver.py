import contextlib
import io
import json
import hashlib
from pathlib import Path
import numpy as np
import pytest
import torch
from torch_solver import Case,CylinderTorch
from numpy_reference import NumpyReference
from original import solver as original
from cuda_graph import CudaGraphForward

torch.set_num_threads(1)

@pytest.mark.parametrize('n,re,steps,lx,ly',[(8,50.,1,10.,2.5),(8,100.,7,12.,4.),(16,200.,101,15.,8.)])
def test_original_adapter(n,re,steps,lx,ly):
    c=Case(N=n,Re=re,Lx_D=lx,Ly_D=ly)
    ref=NumpyReference(c)
    f=ref.initial.copy()
    for _ in range(steps):
        f,fx,fy=ref.step(f,c.tau)
    with contextlib.redirect_stdout(io.StringIO()):
        actual,h,solid=original.solve(n,re,c.U,(steps-0.01)*c.U/n,c.U/n,c.perturbation,Lx_D=lx,Ly_D=ly)
    np.testing.assert_array_equal(actual,f)
    np.testing.assert_array_equal(solid,ref.solid)
    np.testing.assert_allclose(h[-1,2:4],[fx/(.5*c.U**2*n),fy/(.5*c.U**2*n)],atol=1e-13)

@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('n,steps',[(8,1),(8,31),(16,101)])
def test_torch_parity(device,n,steps):
    c=Case(N=n)
    model=CylinderTorch(c,device=device)
    ref=NumpyReference(c)
    np.testing.assert_array_equal(model.initial.cpu().numpy(),ref.initial)
    f=ref.initial.copy(); ft=model.initial.clone()
    with torch.no_grad():
        for _ in range(steps):
            f,fx,fy=ref.step(f,c.tau)
            ft,tx,ty=model.step(ft,c.tau)
    np.testing.assert_allclose(ft.cpu().numpy(),f,atol=3e-13,rtol=3e-12)
    np.testing.assert_allclose([float(tx),float(ty)],[fx,fy],atol=5e-13,rtol=5e-10)
    rho,ux,uy=model.macro(ft[:,0])
    torch.testing.assert_close(ux,torch.full_like(ux,c.U),atol=1e-13,rtol=0)
    torch.testing.assert_close(uy,torch.zeros_like(uy),atol=1e-13,rtol=0)
    assert model.diagnostics(ft)['finite']


def test_gradient_and_checkpoint():
    m=CylinderTorch(Case(N=8),dtype=torch.float64)
    def loss(tau,ckpt=0):
        f=m.advance(m.initial,tau,17,checkpoint_every=ckpt)
        return (m.velocity(f)[m.fluid]**2).mean()
    tau=torch.tensor(.53,dtype=torch.float64,requires_grad=True)
    value=loss(tau)
    grad=torch.autograd.grad(value,tau)[0]
    h=1e-5
    with torch.no_grad():
        fd=(loss(tau+h)-loss(tau-h))/(2*h)
    torch.testing.assert_close(grad,fd,rtol=2e-5,atol=1e-10)
    value_ckpt=loss(tau,5)
    grad_ckpt=torch.autograd.grad(value_ckpt,tau)[0]
    torch.testing.assert_close(value,value_ckpt,rtol=1e-13,atol=1e-15)
    torch.testing.assert_close(grad,grad_ckpt,rtol=1e-12,atol=1e-14)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_graph():
    c=Case(N=8)
    m=CylinderTorch(c,'cuda')
    graph=CudaGraphForward(m,c.tau)
    with torch.no_grad():
        expected=m.initial.clone()
        for _ in range(25):
            expected,fx,fy=m.step(expected,c.tau)
    actual=graph.advance(25)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual,expected,rtol=1e-11,atol=1e-13)
    torch.testing.assert_close(graph.fx,fx,rtol=1e-10,atol=1e-13)
    torch.testing.assert_close(graph.fy,fy,rtol=1e-10,atol=1e-13)


def test_original_snapshot_untouched():
    base=Path(__file__).parent
    manifest=json.loads((base/'source_manifest.json').read_text())
    for relative,info in manifest['files'].items():
        root=base/'original'
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==info['sha256']
