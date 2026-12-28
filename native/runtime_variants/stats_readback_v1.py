"""Explicit stats-readback variant; stock source/native bindings remain intact."""
import ast
import copy
import hashlib
import inspect
import textwrap
from pathlib import Path

ERROR = 'Dynamic uncertainty optimizer produced non-finite state'


def static_weight(uncertainty, offset=35.0, scale=45.0):
    return (scale * uncertainty - offset).clamp_min(0.1).reciprocal().clamp(0, 1)


def original_tail(u, theta, weight_fn=static_weight):
    import torch
    if not torch.isfinite(u).all() or not torch.isfinite(theta).all():
        raise FloatingPointError(ERROR)
    return u.mean().item(), (weight_fn(u) < 0.2).float().mean().item()


def packed_tail(u, theta, weight_fn=static_weight):
    import torch
    finite_u = torch.isfinite(u).all()
    finite_theta = torch.isfinite(theta).all()
    mean = u.mean()
    suppressed = (weight_fn(u) < 0.2).float().mean()
    values = torch.stack((finite_u.to(mean.dtype), finite_theta.to(mean.dtype), mean, suppressed)).cpu().tolist()
    if not values[0] or not values[1]:
        raise FloatingPointError(ERROR)
    return values[2], values[3]


def _source(fn):
    return getattr(fn,'__variant_source__',None) or textwrap.dedent(inspect.getsource(fn))


def _transformed(source, packed):
    tree=ast.parse(source);func=tree.body[0]
    replacements=0;finite_count=0;stats_count=0
    for index,node in enumerate(func.body):
        if isinstance(node,ast.Import) and ast.unparse(node)=='import raum_dynamics':
            func.body[index]=ast.parse('raum_dynamics = self._native').body[0];replacements+=1
        if isinstance(node,ast.If) and ast.unparse(node.test)=='not torch.isfinite(u).all() or not torch.isfinite(self.theta).all()':
            finite_count+=1
            if packed:func.body[index]=ast.parse('_packed_stats = _variant_packed_tail(u, self.theta)').body[0]
        if isinstance(node,ast.Assign) and len(node.targets)==1 and ast.unparse(node.targets[0])=='self.last_stats':
            stats_count+=1
            if packed:
                if not isinstance(node.value,ast.Dict):raise ValueError('stats must be literal dictionary')
                expected={'mean_uncertainty':'u.mean().item()','suppressed_fraction':'(static_weight(u) < 0.2).float().mean().item()'}
                for i,key in enumerate(node.value.keys):
                    name=ast.literal_eval(key)
                    if name in expected:
                        if ast.unparse(node.value.values[i])!=expected[name]:raise ValueError('stock statistics expression changed')
                        node.value.values[i]=ast.parse('_packed_stats[0]' if name=='mean_uncertainty' else '_packed_stats[1]',mode='eval').body
    if (replacements,finite_count,stats_count)!=(1,1,1):raise ValueError('stock AST allowlist did not match')
    return ast.fix_missing_locations(tree)


def verify(method, stock_method=None, packed=None):
    stock_method=stock_method or getattr(method,'__variant_stock_method__',None)
    if stock_method is None:raise ValueError('Missing authentic stock method')
    packed=getattr(method,'__variant_packed__',None) if packed is None else packed
    expected=_transformed(_source(stock_method),packed)
    if ast.dump(expected,include_attributes=False)!=ast.dump(ast.parse(_source(method)),include_attributes=False):
        raise ValueError('Method differs outside declared native import/stats tail')
    return True


def make_adapter(dynamics_module, provider, packed=False):
    base=dynamics_module.DynamicUncertainty;stock=base._fit
    source=_source(stock);tree=_transformed(source,packed);generated=ast.unparse(tree)
    namespace={};globals_copy=dict(stock.__globals__)
    weight_fn=stock.__globals__['static_weight']
    globals_copy['_variant_packed_tail']=lambda u,theta:packed_tail(u,theta,weight_fn=weight_fn)
    exec(compile(tree,'<stats_readback_v1 explicit adapter>','exec'),globals_copy,namespace)
    fit=namespace['_fit'];fit.__variant_source__=generated;fit.__variant_stock_method__=stock;fit.__variant_packed__=packed
    verify(fit)
    class StatsReadbackDynamicUncertainty(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self._native=provider
    StatsReadbackDynamicUncertainty._fit=fit
    StatsReadbackDynamicUncertainty.__experimental_base__=base
    StatsReadbackDynamicUncertainty.__experimental_provider__=provider
    StatsReadbackDynamicUncertainty.__experimental_fit_receipt__=dict(packed=packed,
        stock_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        stock_weight_callable_identity=id(weight_fn),
        stock_weight_source_sha256=hashlib.sha256(_source(weight_fn).encode()).hexdigest(),
        adapted_source_sha256=hashlib.sha256(generated.encode()).hexdigest(),
        variant_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return StatsReadbackDynamicUncertainty
