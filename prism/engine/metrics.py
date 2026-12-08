"""Registration and patch retrieval metrics recorded by the PRISM trainer."""

import faiss
import numpy as np
import torch

from prism.modules.ops import apply_transform


@torch.no_grad()
def registration_metrics(output, truth, cfg):
    """Score the predicted pose, verification matches and selected coarse patches."""
    src, ref, scores = output["verification_set"]
    valid = scores > 0
    estimated = output["estimated_transform"]
    relative = estimated[:3, :3].T @ truth[:3, :3]
    trace = relative[0, 0] + relative[1, 1] + relative[2, 2]
    rre = 180 * torch.acos(((trace - 1) * 0.5).clamp(-1, 1)) / np.pi
    rte = torch.linalg.norm(truth[:3, 3] - estimated[:3, 3])
    residuals = torch.linalg.norm(apply_transform(src[valid], truth) - ref[valid], dim=-1)
    pose_residuals = torch.linalg.norm(apply_transform(src[valid], estimated) - ref[valid], dim=-1)
    inliers = residuals < cfg.fine_matching.acceptance_radius
    _, counts = torch.unique(src, return_counts=True, dim=0)
    # IR is measured on correspondences with a positive verification weight.
    fine_precision = (residuals < cfg.eval.acceptance_radius).float()
    metrics = {
        "PIR": (output["predicted_patch_overlap"] > cfg.eval.acceptance_overlap).float().mean(),
        "IR": fine_precision.mean() if fine_precision.numel() else 0.0,
        "RRE_deg": rre,
        "RTE_m": rte,
        "RR": (rre < cfg.eval.rre_threshold) & (rte < cfg.eval.rte_threshold),
        "inlier_ratio_ver_set": inliers.float().mean(),
        "est_inlier_ratio_ver_set": (pose_residuals < cfg.fine_matching.acceptance_radius).float().mean(),
        "len_ver_set": valid.sum(),
        "valid_ver_set_length": inliers.sum(),
        "corr_max_match_per_src": counts.max() if counts.numel() else 0,
        "corr_mean_match_per_src": counts.float().mean(),
        "valid_knn_num_per_node": output["valid_knn_num_per_node"],
    }

    # PRISM uses exact L2 retrieval on the selected patch descriptors.
    overlaps = output["node_overlap_ratios"]
    labels = (overlaps > cfg.eval.acceptance_overlap).cpu().numpy()
    src_feats = output["ri_src_feats_n"].cpu().numpy()
    ref_feats = output["ri_ref_feats_n"].cpu().numpy()
    index = faiss.IndexFlatL2(ref_feats.shape[1])
    index.add(ref_feats)
    ranks = [n for n in cfg.eval.recall_at_n if n <= len(src_feats)]
    _, neighbors = index.search(src_feats, max(ranks))
    relevant = labels.any(axis=1).sum()
    hits = np.take_along_axis(labels, neighbors, axis=1)
    for n in ranks:
        metrics[f"Rec@{n}"] = hits[:, :n].any(axis=1).sum() / (relevant + 1e-16)
    diagonal = overlaps.diagonal()[:max(cfg.eval.precision_at_n)].contiguous()
    for n in cfg.eval.precision_at_n:
        metrics[f"Prec@{n}"] = float((diagonal[:n] > cfg.eval.acceptance_overlap).sum()) / n if len(diagonal) >= n else 0.0
    metrics["matching_node_pair_length"] = len(overlaps)
    metrics["max_corr_overlap_ratio"] = diagonal.max()
    metrics["mean_corr_overlap_ratio"] = diagonal.mean()
    return metrics
