"""Extract the ORIGINAL numerical loop without timing I/O or geometry.

AST selection changes no numerical expressions. Regression tests compare this
adapter against original.solver.solve, including forces and all boundaries.
"""
import ast
import contextlib
import io
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).parent/'original'/'solver.py'


class NumpyReference:
    def __init__(self,case):
        tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
        definition = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='solve')
        loop = next(n for n in definition.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='it')
        before = definition.body[:definition.body.index(loop)]
        body = []
        for node in loop.body:
            body.append(node)
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='F' for t in node.targets):
                break
        assert isinstance(body[-1],ast.Assign)
        namespace = {}
        # Load definitions only, never execute a time integration here.
        exec(compile(tree,str(SOURCE),'exec'),namespace)
        namespace.update(N=case.N,Re=case.Re,U=case.U,t_end=case.U/case.N,
                         sample_dt=case.U/case.N,perturbation=case.perturbation,
                         frame_dt=1.,on_frame=None,Lx_D=case.Lx_D,Ly_D=case.Ly_D)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(ast.fix_missing_locations(ast.Module(body=before,type_ignores=[])),str(SOURCE),'exec'),namespace)
        self.initial = namespace['F'].copy()
        self.solid = namespace['cylinder'].copy()
        self.tau = namespace['tau']
        fn = ast.parse('def numerical_step(F, tau):\n    pass\n').body[0]
        fn.body = body + [ast.Return(value=ast.Tuple(elts=[ast.Name(id=x,ctx=ast.Load()) for x in ['F','Fx','Fy']],ctx=ast.Load()))]
        module = ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
        self.extracted_source = ast.unparse(module)
        exec(compile(module,str(SOURCE),'exec'),namespace)
        self.step = namespace['numerical_step']

    def advance(self,f,tau,steps):
        for _ in range(steps):
            f,_,_ = self.step(f,tau)
        return f

    @staticmethod
    def velocity(f):
        cx=np.array([0,0,1,1,1,0,-1,-1,-1])
        cy=np.array([0,1,1,0,-1,-1,-1,0,1])
        rho=f.sum(-1)
        return np.stack(((f*cx).sum(-1)/rho,(f*cy).sum(-1)/rho),-1)
