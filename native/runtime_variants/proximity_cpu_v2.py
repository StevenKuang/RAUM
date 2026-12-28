"""Explicit exact proximity-selector variant; stock graph/native source unchanged.

Derived solely from the maintained stock FactorGraph method at runtime. This
module changes its greedy control placement, never distance, sort or graph math.
"""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap
from types import SimpleNamespace


def _source(method):
    return getattr(method, '__variant_source__', None) or textwrap.dedent(inspect.getsource(method))


def _loop(tree):
    loops=[node for node in tree.body[0].body if isinstance(node,ast.For)
           and isinstance(node.target,ast.Name) and node.target.id=='k'
           and isinstance(node.iter,ast.Name) and node.iter.id=='ix']
    if len(loops)!=1: raise ValueError('Authentic proximity greedy loop structure changed')
    return loops[0]


def reference_selector(stock_method):
    """Compile the actual stock loop AST, with no rewritten selection proxy."""
    source=_source(stock_method); tree=ast.parse(source); loop=copy.deepcopy(_loop(tree))
    signature='def selector(self,d,ii,jj,ix,es,t0,t1,t,nms,thresh):\n pass\n'
    function=ast.parse(signature).body[0]; function.body=[loop,ast.Return(value=ast.Name(id='es',ctx=ast.Load()))]
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    import numpy as np
    namespace={'np':np}; exec(compile(module,'<authentic stock proximity greedy AST>','exec'),namespace)
    original=namespace['selector']
    def select(d,ii,jj,ix,es,t0,t1,t,nms,thresh,max_factors):
        return original(SimpleNamespace(max_factors=max_factors),d,ii,jj,ix,es,t0,t1,t,nms,thresh)
    select.__stock_source_sha256__=hashlib.sha256(source.encode()).hexdigest()
    return select


def cpu_select(d,ii,jj,ix,es,t0,t1,t,nms,thresh,max_factors):
    """Copy actual GPU-prepared operands; preserve their supplied order exactly.

    d is private scratch and never copied back. The original FP32 scalar is
    converted to Python float before comparing ORIGINAL Python thresh.
    """
    if ix.numel()==0:
        return es
    distance=d.detach().to(device='cpu').clone().numpy()
    source_i=ii.detach().to(device='cpu').numpy()
    source_j=jj.detach().to(device='cpu').numpy()
    order=ix.detach().to(device='cpu').numpy()
    edges=list(es)
    for index in order:
        k=int(index)
        if float(distance[k]) > thresh:
            continue
        if len(edges) > max_factors:
            break
        i,j=int(source_i[k]),int(source_j[k])
        edges.append((i,j));edges.append((j,i))
        radius=max(min(abs(i-j)-2,nms),0)
        for di in range(-nms,nms+1):
            for dj in range(-nms,nms+1):
                if abs(di)+abs(dj)<=radius:
                    i1,j1=i+di,j+dj
                    if (t0<=i1<t) and (t1<=j1<t):
                        distance[(i1-t0)*(t-t1)+(j1-t1)]=float('inf')
    return edges


def _transformed(source,optimized):
    tree=ast.parse(source); function=tree.body[0]; loop=_loop(tree)
    before=ast.parse('if _proximity_hooks is not None:\n _proximity_hooks.before_selection(self,locals())').body[0]
    before_add=ast.parse('if _proximity_hooks is not None:\n _proximity_hooks.before_add_factors(self,ii,jj)').body[0]
    after=ast.parse('if _proximity_hooks is not None:\n _proximity_hooks.after_add_factors(self,ii,jj)').body[0]
    replacement=ast.parse('es = _proximity_cpu_select(d,ii,jj,ix,es,t0,t1,t,nms,thresh,self.max_factors)').body[0]
    body=[]; found_add=0
    for node in function.body:
        if node is loop:
            body.extend([before,replacement if optimized else node])
        else:
            if (isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)
                and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='add_factors'):
                body.append(copy.deepcopy(before_add))
            body.append(node)
        if (isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)
            and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='add_factors'):
            body.append(copy.deepcopy(after));found_add+=1
    if found_add!=1: raise ValueError('Authentic add_factors boundary changed')
    function.body=body
    return ast.fix_missing_locations(tree)


def verify(method,stock_method=None,optimized=None):
    stock_method=stock_method or method.__variant_stock_method__
    if optimized is None: optimized=method.__variant_optimized__
    expected=_transformed(_source(stock_method),optimized)
    if ast.dump(expected,include_attributes=False)!=ast.dump(ast.parse(_source(method)),include_attributes=False):
        raise ValueError('Proximity method differs outside declared loop/hooks allowlist')
    return True


def make_adapter(factor_graph_module,optimized=False,hooks=None):
    if type(optimized) is not bool: raise TypeError('optimized must be Boolean')
    base=factor_graph_module.FactorGraph; stock=base.add_proximity_factors
    source=_source(stock); tree=_transformed(source,optimized);generated=ast.unparse(tree)
    namespace={}; globals_copy=dict(stock.__globals__)
    globals_copy.update(_proximity_hooks=hooks,_proximity_cpu_select=cpu_select)
    exec(compile(tree,'<proximity_cpu_v2 explicit adapter>','exec'),globals_copy,namespace)
    method=namespace['add_proximity_factors']
    method.__variant_source__=generated;method.__variant_stock_method__=stock;method.__variant_optimized__=optimized
    verify(method)
    class ProximityCPUFactorGraph(base): pass
    ProximityCPUFactorGraph.add_proximity_factors=method
    ProximityCPUFactorGraph.__experimental_base__=base
    ProximityCPUFactorGraph.__experimental_hooks__=hooks
    ProximityCPUFactorGraph.__experimental_proximity_receipt__=dict(optimized=optimized,
        stock_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        adapted_source_sha256=hashlib.sha256(generated.encode()).hexdigest(),
        variant_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cpu_helper_source_sha256=hashlib.sha256(inspect.getsource(cpu_select).encode()).hexdigest())
    return ProximityCPUFactorGraph
