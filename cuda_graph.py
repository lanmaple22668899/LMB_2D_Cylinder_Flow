"""Optional CUDA graph replay for fixed-shape, forward-only stepping.

No autograd is supported by this wrapper. Capture cost is reported separately.
"""
import torch
from numbers import Integral


class CudaGraphForward:
    def __init__(self,solver,tau):
        if solver.device.type != 'cuda':
            raise ValueError('CUDA required')
        self.state = solver.initial.clone()
        self.tau = torch.as_tensor(tau,device=solver.device,dtype=solver.dtype)
        if self.tau.numel()!=1 or self.tau.requires_grad or not bool(torch.isfinite(self.tau)) or float(self.tau)<=.5:
            raise ValueError('Forward graph requires a finite scalar tau > 0.5 without gradients')
        stream = torch.cuda.Stream(device=solver.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                f,fx,fy = solver.step(self.state,self.tau)
                self.state.copy_(f)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.state.copy_(solver.initial)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(),torch.cuda.graph(self.graph):
            f,self.fx,self.fy = solver.step(self.state,self.tau)
            self.state.copy_(f)
        torch.cuda.synchronize()
        self.reset(solver.initial)

    def reset(self,state):
        if state.shape!=self.state.shape or state.dtype!=self.state.dtype or state.device!=self.state.device:
            raise ValueError('Reset state shape, dtype and device must match graph state')
        with torch.no_grad():
            self.state.copy_(state)

    def advance(self,steps):
        if isinstance(steps,bool) or not isinstance(steps,Integral) or steps<0:
            raise ValueError('steps must be a nonnegative integer')
        for _ in range(steps):
            self.graph.replay()
        return self.state
