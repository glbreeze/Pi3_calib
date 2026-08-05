"""Pose evaluation metrics: Sim(3) alignment + ATE / RPE / RRA / RTA.

All poses are 4x4 cam->world (OpenCV convention), numpy float64 arrays (N,4,4).
Predictions are gauge-free (frame-0-relative, unknown scale), so every metric
first aligns pred to GT with a Sim(3) (Umeyama) fit on camera centers.
"""
import numpy as np


def umeyama(src, dst, with_scale=True):
    """Least-squares Sim(3): returns (s, R, t) s.t. s*R@src + t ~= dst. src/dst: (N,3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_s if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def rot_angle_deg(R):
    """Geodesic angle of rotation matrix (batched ok, shape (...,3,3))."""
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    return np.degrees(np.arccos(tr))


def align_sim3(pred, gt):
    """Align pred poses to gt with Sim(3) on camera centers. Returns aligned copy of pred."""
    s, R, t = umeyama(pred[:, :3, 3], gt[:, :3, 3])
    out = pred.copy()
    out[:, :3, 3] = (s * (R @ pred[:, :3, 3].T)).T + t
    out[:, :3, :3] = R @ pred[:, :3, :3]
    return out, s


def ate_rmse(pred_aligned, gt):
    err = np.linalg.norm(pred_aligned[:, :3, 3] - gt[:, :3, 3], axis=-1)
    return float(np.sqrt((err ** 2).mean()))


def rpe(pred_aligned, gt, delta=1):
    """Relative pose error between frames i and i+delta. Returns (trans_rmse_m, rot_mean_deg)."""
    def rel(P):
        return np.linalg.inv(P[:-delta]) @ P[delta:]
    dp, dg = rel(pred_aligned), rel(gt)
    e = np.linalg.inv(dg) @ dp
    t_err = np.linalg.norm(e[:, :3, 3], axis=-1)
    r_err = rot_angle_deg(e[:, :3, :3])
    return float(np.sqrt((t_err ** 2).mean())), float(r_err.mean())


def rra_rta(pred, gt, taus=(5, 10, 15)):
    """Pairwise relative rotation / translation-direction accuracy (scale-free, no alignment needed).

    For every pair (i,j): RRA err = angle(R_rel_pred, R_rel_gt);
    RTA err = angle between relative translation directions.
    Returns dict {f'RRA@{tau}': frac, f'RTA@{tau}': frac, 'RRA_mean_deg', 'RTA_mean_deg'}.
    """
    N = len(pred)
    ii, jj = np.triu_indices(N, k=1)
    rel_p = np.linalg.inv(pred[ii]) @ pred[jj]
    rel_g = np.linalg.inv(gt[ii]) @ gt[jj]

    r_err = rot_angle_deg(np.transpose(rel_g[:, :3, :3], (0, 2, 1)) @ rel_p[:, :3, :3])

    def unit(v):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.maximum(n, 1e-12), n[:, 0]

    tp, np_ = unit(rel_p[:, :3, 3])
    tg, ng_ = unit(rel_g[:, :3, 3])
    t_err = np.degrees(np.arccos(np.clip((tp * tg).sum(-1), -1.0, 1.0)))
    # pairs where GT baseline is ~0 have undefined direction; drop them
    valid = ng_ > 1e-4
    out = {'RRA_mean_deg': float(r_err.mean()), 'RTA_mean_deg': float(t_err[valid].mean())}
    for tau in taus:
        out[f'RRA@{tau}'] = float((r_err < tau).mean())
        out[f'RTA@{tau}'] = float((t_err[valid] < tau).mean())
    return out


def evaluate(pred, gt, rpe_delta=1):
    """Full report. pred/gt: (N,4,4) cam->world."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    aligned, scale = align_sim3(pred, gt)
    rpe_t, rpe_r = rpe(aligned, gt, delta=rpe_delta)
    res = {
        'ATE_RMSE_m': ate_rmse(aligned, gt),
        'RPE_trans_RMSE_m': rpe_t,
        'RPE_rot_mean_deg': rpe_r,
        'sim3_scale': float(scale),
        'n_frames': int(len(pred)),
    }
    res.update(rra_rta(pred, gt))
    return res
