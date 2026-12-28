import torch
import warnings

EP=1e-1
LM=1e-4

class CholeskySolver(torch.autograd.Function):
    @staticmethod
    def forward(ctx, H, b):
        # Reject each failed system as a whole. A zero factor is a failure
        # sentinel, never a usable factor or a claim of zero uncertainty.
        valid = _finite_matrix(H) & _finite_matrix(b)
        eye = torch.eye(H.shape[-1], dtype=H.dtype, device=H.device)
        safe_H = torch.where(valid[..., None, None], H, eye)
        U, info = torch.linalg.cholesky_ex(safe_H, check_errors=False)
        valid = valid & (info == 0) & _finite_matrix(U)
        safe_U = torch.where(valid[..., None, None], U, eye)
        safe_b = torch.where(valid[..., None, None], b, 0)
        xs = torch.cholesky_solve(safe_b, safe_U)
        valid = valid & _finite_matrix(xs)
        _warn_rejected(valid, 'Cholesky factorization/solve')
        xs = torch.where(valid[..., None, None], xs, 0)
        safe_U = torch.where(valid[..., None, None], safe_U, eye)
        ctx.save_for_backward(safe_U, xs, valid)
        ctx.set_materialize_grads(False)
        return xs, torch.where(valid[..., None, None], U, 0)

    @staticmethod
    def backward(ctx, grad_x, grad_U):
        U, xs, valid = ctx.saved_tensors
        mask = valid[..., None, None]
        dH, db = torch.zeros_like(U), torch.zeros_like(xs)
        if grad_x is not None:
            db = torch.cholesky_solve(torch.where(mask, grad_x, 0), U)
            dH = -db @ xs.transpose(-1, -2)
        if grad_U is not None:
            # Adjoint of Cholesky, including callers that use the factor for
            # covariance. Failed batches use an identity only for safe math.
            phi = torch.tril(U.transpose(-1, -2) @ torch.where(mask, grad_U, 0))
            phi = phi - .5 * torch.diag_embed(phi.diagonal(dim1=-2, dim2=-1))
            left = torch.linalg.solve_triangular(U.transpose(-1, -2), phi, upper=True)
            dH = dH + torch.linalg.solve_triangular(
                U.transpose(-1, -2), left.transpose(-1, -2), upper=True).transpose(-1, -2)
        # Normal equations are symmetric; match native Cholesky gradients.
        dH = .5 * (dH + dH.transpose(-1, -2))
        return torch.where(mask, dH, 0), torch.where(mask, db, 0)


def _finite_matrix(value):
    return torch.isfinite(value).all(dim=-1).all(dim=-1)


def _warn_rejected(valid, stage):
    if not bool(valid.all()):
        warnings.warn(f'{stage} rejected a non-finite or non-positive-definite '
                      'system; all increments for that system are skipped.',
                      RuntimeWarning, stacklevel=3)


def _inverse_depth_precision(C, B, M, HW):
    valid = torch.isfinite(C) & (C > 0)
    inverse = 1.0 / torch.where(valid, C, 1)
    return torch.where(valid, inverse, float('nan')).view(B, M * HW, 1)


def _solve_schur(H, E, Q, v, w):
    """Return joint increments and a factor; failed batches get zero increments."""
    valid = (_finite_matrix(H) & _finite_matrix(E) & _finite_matrix(Q)
             & _finite_matrix(v) & _finite_matrix(w) & (Q > 0).all(dim=-1).all(dim=-1))
    mask = valid[:, None, None]
    # Sanitize only rejected batches before products, including their gradients.
    H, E, Q, v, w = (torch.where(mask, value, 0) for value in (H, E, Q, v, w))
    Et = E.transpose(1, 2)
    S = H - torch.matmul(E, Q * Et)
    rhs = v - torch.matmul(E, Q * w)
    eye = torch.eye(S.shape[-1], dtype=S.dtype, device=S.device)
    S = torch.where(mask, S, -eye)  # Explicit failure, not a fabricated solve.
    dx, L = CholeskySolver.apply(S, rhs)
    valid = valid & (L.diagonal(dim1=-2, dim2=-1) > 0).all(dim=-1)
    mask = valid[:, None, None]
    safe_Q, safe_w, safe_Et = (torch.where(mask, value, 0) for value in (Q, w, Et))
    dz = safe_Q * (safe_w - safe_Et @ dx)
    finite_depth = _finite_matrix(dz)
    _warn_rejected(finite_depth, 'Schur depth back-substitution')
    valid = valid & finite_depth
    mask = valid[:, None, None]
    return (torch.where(mask, dx, 0), torch.where(mask, dz, 0),
            torch.where(mask, L, 0), Q, E, valid)


def _disparity_covariance(L, E, Q, valid, B, M, HW):
    """Failed covariance is unavailable (+inf), not falsely certain (zero)."""
    mask = valid[:, None, None]
    eye = torch.eye(L.shape[-1], dtype=L.dtype, device=L.device)
    safe_L = torch.where(mask, L, eye)
    # Preserve the existing arithmetic for successful covariance outputs.
    safe_E, safe_Q = (torch.where(mask, value, 0) for value in (E, Q))
    F = torch.linalg.inv(safe_L) @ (safe_E * safe_Q.transpose(1, 2))
    covariance = torch.sum(torch.square(F), dim=1) + safe_Q[..., 0]
    covariance = torch.where(valid[:, None], covariance, float('inf')).reshape(B, M, HW)
    # Existing single-system callers expect [M, HW]. Support batch tests too.
    return covariance[0] if B == 1 else covariance

def block_solve(H, b, ep=0.1, lm=0.0001):
    """ solve normal equations """
    B, N, _, D, _ = H.shape
    I = torch.eye(D).to(H.device)
    H = H + (ep + lm*H) * I

    H = H.permute(0,1,3,2,4)
    H = H.reshape(B, N*D, N*D)
    b = b.reshape(B, N*D, 1)

    x, _ = CholeskySolver.apply(H,b)
    return x.reshape(B, N, D)

def block_solve_imu(H, b, Hgdir=None, vgdir=None, Hi_gdir=None, Hj_gdir=None, H_gba=None, v_gba=None, ep=EP, lm=LM, fix_front=0):
    """ solve normal equations """
    B, N, _, D, _ = H.shape
    H = H.permute(0,1,3,2,4)
    H = H.reshape(B, N*D, N*D)
    b = b.reshape(B, N*D, 1)

    if Hgdir is not None:
        _, G, _ = Hgdir.shape
        H = torch.cat((H, torch.zeros((B,G,N*D), device='cuda')), dim=1)
        H = torch.cat((H, torch.zeros((B,N*D+G,G), device='cuda')), dim=2)
        H[:,-G:,-G:] = Hgdir[:,:G,:G]
        Hgdir_i = Hi_gdir.transpose(2,3)
        Hgdir_j = Hj_gdir.transpose(2,3)
        for i in range(N-1):
            # print(i, i*D,i*D+D, (i+1)*D,(i+1)*D+D)
            H[:, -G:, i*D:i*D+D] += Hgdir_i[:,i,:G]
            H[:, i*D:i*D+D, -G:] += Hi_gdir[:,i,:,:G]
            H[:, -G:, (i+1)*D:(i+1)*D+D] += Hgdir_j[:,i,:G]
            H[:, (i+1)*D:(i+1)*D+D, -G:] += Hj_gdir[:,i,:,:G]

        b = torch.cat((b, torch.zeros((B,G,1), device='cuda')), dim=1)
        b[:,-G:,:] = vgdir[:,:G,:]
        I = torch.eye(N*D+G).to(H.device)
    else:
        I = torch.eye(N*D).to(H.device)

    if H_gba is not None:
        H[:, N*D:N*D+3, N*D:N*D+3] = H_gba[:, :3, :3]
        b[:, N*D:N*D+3, :] += v_gba[:, :3, :]
        H[:, 6:9, 6:9] += H_gba[:, 3:, 3:]
        b[:, 6:9, :] += v_gba[:, 3:, :]

    H = H + (ep + lm*H) * I
    H = H[:,fix_front:,fix_front:]
    b = b[:,fix_front:,:]
    x, U = CholeskySolver.apply(H,b)
    x = torch.cat((torch.zeros_like(x)[:,:fix_front,:], x), dim=1)

    if Hgdir is not None:
        return x[:,:-G].reshape(B, N, D), x[:,-G:]
    return x.reshape(B, N, D)


def schur_solve(H, E, C, v, w, ep=0.1, lm=0.0001, sless=False):
    """ solve using shur complement """
    
    B, P, M, D, HW = E.shape
    H = H.permute(0,1,3,2,4).reshape(B, P*D, P*D)
    E = E.permute(0,1,3,2,4).reshape(B, P*D, M*HW)
    Q = _inverse_depth_precision(C, B, M, HW)

    # damping
    I = torch.eye(P*D).to(H.device)
    H = H + (ep + lm*H) * I
    
    v = v.reshape(B, P*D, 1)
    w = w.reshape(B, M*HW, 1)

    dx, dz, L, Q, E, valid = _solve_schur(H, E, Q, v, w)
    if sless:
        return dx.reshape(B, P, D)
    dx = dx.reshape(B, P, D)
    dz = dz.reshape(B, M, HW)
    dzcov = _disparity_covariance(L, E, Q, valid, B, M, HW)
    return dx, dz, dzcov


def schur_solve_imu(H, E, C, v, w, Hgdir=None, vgdir=None, Hi_gdir=None, Hj_gdir=None, ep=EP, lm=LM, sless=False, fix_front=0):
    """ solve using shur complement """
    
    B, P, M, D, HW = E.shape
    H = H.permute(0,1,3,2,4).reshape(B, P*D, P*D)
    E = E.permute(0,1,3,2,4).reshape(B, P*D, M*HW)
    v = v.reshape(B, P*D, 1)
    w = w.reshape(B, M*HW, 1)
    Q = _inverse_depth_precision(C, B, M, HW)

    if Hgdir is not None:
        G = 1
        H = torch.cat((H, torch.zeros((B,G,P*D), device='cuda')), dim=1)
        H = torch.cat((H, torch.zeros((B,P*D+G,G), device='cuda')), dim=2)
        H[:,-G:,-G:] = Hgdir[:,-G:,-G:]
        Hgdir_i = Hi_gdir.transpose(2,3)
        Hgdir_j = Hj_gdir.transpose(2,3)
        for i in range(P-1):
            # print(i, i*D,i*D+D, (i+1)*D,(i+1)*D+D)
            H[:, -G:, i*D:i*D+D] += Hgdir_i[:,i,-G:]
            H[:, i*D:i*D+D, -G:] += Hi_gdir[:,i,:,-G:]
            H[:, -G:, (i+1)*D:(i+1)*D+D] += Hgdir_j[:,i,-G:]
            H[:, (i+1)*D:(i+1)*D+D, -G:] += Hj_gdir[:,i,:,-G:]

        v = torch.cat((v, torch.zeros((B,G,1), device='cuda')), dim=1)
        v[:,-G:,:] = vgdir[:,-G,:]

        E = torch.cat((E, torch.zeros((B,G,M*HW), device='cuda')), dim=1)
        I = torch.eye(P*D+G).to(H.device)
    else:
        I = torch.eye(P*D).to(H.device)

    # damping
    H = H + (ep + lm*H) * I

    H = H[:,fix_front:,fix_front:]
    E = E[:,fix_front:,:]
    v = v[:,fix_front:,:]

    dx, dz, _, _, _, _ = _solve_schur(H, E, Q, v, w)
    if sless:
        return dx.reshape(B, P, D)
    dx = torch.cat((torch.zeros_like(dx)[:,:fix_front,:], dx), dim=1)
    dz = dz.reshape(B, M, HW)

    if Hgdir is not None:
        return dx[:,:-G].reshape(B, P, D), dz, dx[:,-G:]

    dx = dx.reshape(B, P, D)
    return dx, dz

def schur_solve_mono_prior(C, w, Hs, Es, vs, ep=0.1, lm=0.0001, dzcov=False,
                           return_success=False):
    """Solve the joint scale/depth step; unrequested covariance is None.

    Failure rejects both increments. Requested covariance is +inf for failed
    systems, explicitly indicating that uncertainty could not be estimated.
    return_success appends a per-system boolean so callers can also skip
    post-update processing, such as disparity clipping, after a failed solve.
    """
    D = Hs.shape[-1]
    B, M, HW = C.shape
    Q = _inverse_depth_precision(C, B, M, HW)
    w = w.reshape(B, M*HW, 1)

    H = Hs.permute(0,1,3,2,4).reshape(B, M*D, M*D)
    E = Es.permute(0,1,3,2,4).reshape(B, M*D, M*HW)
    v = vs.reshape(B, M*D, 1)

    # damping
    I = torch.eye(M*D).to(H.device)
    H = H + (ep + lm*H) * I
    
    dso, dz, L, Q, E, valid = _solve_schur(H, E, Q, v, w)
    dz = dz.reshape(B, M, HW)
    dso = dso.reshape(B, M, D)

    covariance = _disparity_covariance(L, E, Q, valid, B, M, HW) if dzcov else None
    if return_success:
        return dso, dz, covariance, valid
    return dso, dz, covariance

def solve_dR(H, b, ep=EP, lm=LM):
    B, D, _ = H.shape
    I = torch.eye(D).to(H.device)
    H = H + (ep + lm*H) * I

    x, U = CholeskySolver.apply(H,b)
    return x
