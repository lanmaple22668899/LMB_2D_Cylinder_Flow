"""Differentiable, source-parity D2Q9 cylinder solver (channel-last).

Preserves original/solver.py direction numbering, Bouzidi links, open sides,
non-equilibrium inlet and convective rho/u outlet. Geometry is fixed, NOT
shape-differentiable. No force/periodic-wall model is substituted.
"""
from dataclasses import dataclass
import math
from numbers import Integral
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Case:
    N: int = 16
    Re: float = 200.0
    U: float = 0.03
    Lx_D: float = 15.0
    Ly_D: float = 8.0
    perturbation: float = 0.001

    def __post_init__(self):
        # 在分配 CPU/GPU 网格之前拒绝无效参数，避免 NaN 或负尺寸进入求解。
        if isinstance(self.N, bool) or not isinstance(self.N, Integral) or self.N < 8 or self.N % 2:
            raise ValueError('N must be an even integer >= 8')
        for name in ('Re', 'U', 'Lx_D', 'Ly_D', 'perturbation'):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f'{name} must be finite')
        if self.Re <= 0 or not 0 < self.U <= .08 or min(self.Lx_D, self.Ly_D) <= 0:
            raise ValueError('Require Re > 0, 0 < U <= 0.08 and positive domain sizes')
        if self.perturbation < 0:
            raise ValueError('perturbation must be nonnegative')
        if self.tau <= .5 or not math.isfinite(self.tau):
            raise ValueError('Viscosity must give a finite, representable tau > 0.5')

    @property
    def nu(self):
        return self.U*self.N/self.Re

    @property
    def tau(self):
        return 0.5 + 3*self.nu


class CylinderTorch:
    def __init__(self, case=Case(), device='cpu', dtype=torch.float64):
        self.case, self.device, self.dtype = case, torch.device(device), dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError('Only float32 and float64 are supported')
        if float(torch.tensor(case.tau, dtype=dtype)) <= .5:
            raise ValueError('tau rounds to 0.5 in the selected dtype')
        cx = np.array([0,0,1,1,1,0,-1,-1,-1])
        cy = np.array([0,1,1,0,-1,-1,-1,0,1])
        opposite = np.array([0,5,6,7,8,1,2,3,4])
        weights = np.array([4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36])
        self.nx = int(np.floor(case.Lx_D*case.N+.5))+1
        self.ny = int(np.floor(case.Ly_D*case.N+.5))+1
        nx, ny = self.nx, self.ny
        xc, yc, r = (nx-1)/4, (ny-1)/2, .5*case.N
        if min(xc-r,yc-r,nx-1-xc-r,ny-1-yc-r) < 2:
            raise ValueError('Cylinder needs two lattice spacings from boundaries')
        X,Y = np.meshgrid(np.arange(nx),np.arange(ny))
        solid = (X-xc)**2+(Y-yc)**2 <= r*r
        inner = (~solid).copy()
        inner[[0,-1],:] = False
        inner[:,[0,-1]] = False
        wx,wy,wk,wq = [],[],[],[]
        for k in range(1,9):
            y,x = np.nonzero(inner)
            hit = solid[y+cy[k],x+cx[k]]
            x,y = x[hit],y[hit]
            a = float(cx[k]**2+cy[k]**2)
            b = (x-xc)*cx[k]+(y-yc)*cy[k]
            c = (x-xc)**2+(y-yc)**2-r*r
            q = (-b-np.sqrt(np.maximum(b*b-a*c,0)))/a
            if np.any(q<=0) or np.any(q>1+1e-12):
                raise ValueError('Invalid Bouzidi intersection')
            if np.any(solid[y-cy[k],x-cx[k]] & (q<.5)):
                raise ValueError('Missing second fluid node')
            wx.extend(x); wy.extend(y); wk.extend([k]*len(x)); wq.extend(np.minimum(q,1))
        x,y,k,q = np.array(wx),np.array(wy),np.array(wk),np.array(wq)
        def integer(a):
            return torch.as_tensor(a,device=self.device,dtype=torch.long)
        def real(a):
            return torch.as_tensor(a,device=self.device,dtype=dtype)
        self.cx,self.cy,self.w = real(cx),real(cy),real(weights)
        self.solid_np = solid
        self.solid = torch.as_tensor(solid,device=self.device)
        self.fluid = ~self.solid
        # Precomputed nonperiodic pull indices; outside cells retain old F.
        indices = np.arange(ny*nx*9).reshape(ny,nx,9)
        stream = indices.copy()
        for i,ci,cj in zip(range(9),cx,cy):
            stream[1:-1,1:-1,i] = indices[1-cj:ny-1-cj,1-ci:nx-1-ci,i]
        update = inner[...,None] & np.ones((1,1,9),dtype=bool)
        self.stream = integer(stream.reshape(-1))
        self.update = torch.as_tensor(update,device=self.device)
        self.outgoing_index = integer((y*nx+x)*9+k)
        self.behind_index = integer(((y-cy[k])*nx+x-cx[k])*9+k)
        self.return_index = integer((y*nx+x)*9+opposite[k])
        assert len(np.unique(((y*nx+x)*9+opposite[k]))) == len(k)
        self.q = real(q)
        self.link_cx,self.link_cy = real(cx[k]),real(cy[k])
        rho = np.ones((ny,nx))
        ux = np.full((ny,nx),case.U)
        uy = case.perturbation*case.U*np.exp(-((X/case.N-xc/case.N-1)/.5)**2-((Y/case.N-yc/case.N)/.4)**2)
        uy[[0,-1],:] = 0; uy[:,[0,-1]] = 0
        ux[solid] = 0; uy[solid] = 0
        # Construct initial f in NumPy to share exact source initialization.
        initial = np.empty((ny,nx,9))
        for i in range(9):
            cu = cx[i]*ux+cy[i]*uy
            initial[...,i] = rho*weights[i]*(1+3*cu+4.5*cu*cu-1.5*(ux*ux+uy*uy))
        self.initial_np = initial
        self.initial = real(initial)
        self.inlet_u = torch.full((ny,),case.U,device=self.device,dtype=dtype)
        self.inlet_v = torch.zeros(ny,device=self.device,dtype=dtype)

    def macro(self, f):
        rho = f.sum(-1)
        ux = (f*self.cx).sum(-1)/rho
        uy = (f*self.cy).sum(-1)/rho
        return rho,ux,uy

    def equilibrium(self,rho,ux,uy):
        cu = ux[...,None]*self.cx + uy[...,None]*self.cy
        return rho[...,None]*self.w*(1+3*cu+4.5*cu*cu-1.5*(ux*ux+uy*uy)[...,None])

    def reconstruct(self,neighbor,rho,ux,uy):
        ri,ui,vi = self.macro(neighbor)
        return self.equilibrium(rho,ux,uy)+neighbor-self.equilibrium(ri,ui,vi)

    def step(self,f,tau):
        rho,ux,uy = self.macro(f)
        post = f-(f-self.equilibrium(rho,ux,uy))/tau
        post = torch.where(self.solid[...,None],f,post)
        pulled = post.reshape(-1)[self.stream].reshape(self.ny,self.nx,9)
        new = torch.where(self.update,pulled,f)
        flat = post.reshape(-1)
        outgoing = flat[self.outgoing_index]
        q = self.q
        incoming = torch.where(q<.5,
            2*q*outgoing+(1-2*q)*flat[self.behind_index],
            outgoing/(2*q)+(2*q-1)/(2*q)*flat[self.return_index])
        new = new.reshape(-1).scatter(0,self.return_index,incoming).reshape_as(f)
        fx = ((outgoing+incoming)*self.link_cx).sum()
        fy = ((outgoing+incoming)*self.link_cy).sum()
        # Side reconstruction is intentionally retained, including original
        # arithmetic/order, even though its prescribed macros equal the neighbor.
        bottom = self.reconstruct(new[1,1:-1],*self.macro(new[1,1:-1]))
        top = self.reconstruct(new[-2,1:-1],*self.macro(new[-2,1:-1]))
        bottom = torch.cat((new[0,:1],bottom,new[0,-1:]),0)
        top = torch.cat((new[-1,:1],top,new[-1,-1:]),0)
        new = torch.cat((bottom[None],new[1:-1],top[None]),0)
        rb,_,_ = self.macro(new[:,1])
        left = self.reconstruct(new[:,1],rb,self.inlet_u,self.inlet_v)
        r0,u0,v0 = self.macro(f[:,-1])
        ri,ui,vi = self.macro(f[:,-2])
        U = self.case.U
        right = self.reconstruct(new[:,-2],(1-U)*r0+U*ri,(1-U)*u0+U*ui,(1-U)*v0+U*vi)
        new = torch.cat((left[:,None],new[:,1:-1],right[:,None]),1)
        return new,fx,fy

    def advance(self,f,tau,steps,checkpoint_every=0):
        for name, value in (('steps', steps), ('checkpoint_every', checkpoint_every)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if checkpoint_every and torch.is_grad_enabled():
            for start in range(0,steps,checkpoint_every):
                count = min(checkpoint_every,steps-start)
                def block(state,param,count=count):
                    for _ in range(count):
                        state,_,_ = self.step(state,param)
                    return state
                f = checkpoint(block,f,tau,use_reentrant=False)
        else:
            for _ in range(steps):
                f,_,_ = self.step(f,tau)
        return f

    def velocity(self,f):
        _,ux,uy = self.macro(f)
        return torch.stack((ux,uy),-1)

    def diagnostics(self,f):
        with torch.no_grad():
            rho,ux,uy = self.macro(f[self.fluid])
            return dict(finite=bool(torch.isfinite(f).all()),rho_min=float(rho.min()),
                        rho_max=float(rho.max()),rho_mean=float(rho.mean()),
                        max_mach=float(torch.sqrt(ux*ux+uy*uy).max()*np.sqrt(3)),
                        fluid_mass=float(rho.sum()))
