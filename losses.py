import torch
import torch.nn as nn
import torch.nn.functional as F


def target_distribution(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Classic DEC target distribution p_ij ∝ q_ij^2 / f_j."""
    q = q.clamp_min(eps)
    freq = q.sum(dim=0, keepdim=True).clamp_min(eps)
    p = (q.pow(2.0)) / freq
    p = p / p.sum(dim=1, keepdim=True).clamp_min(eps)
    return p


def soft_assign_dec(
    z: torch.Tensor,
    mu_raw: torch.Tensor,
    v: float = 1.0,
    tau: float = 1.0,
    normalize: bool = False,
) -> torch.Tensor:
    """Student-t soft assignment used by DEC, with temperature tau and optional L2 normalization.
    z, mu_raw are raw embeddings/centers; if normalize=True they are L2-normalized first.
    Returns q: [N, K]
    """
    if normalize:
        z = F.normalize(z, dim=1)
        mu_raw = F.normalize(mu_raw, dim=1)
    # Pairwise squared Euclidean distances with temperature scaling
    dist2 = torch.cdist(z, mu_raw, p=2).pow(2)
    denom_scale = max(v, 1e-6) * (max(tau, 1e-6) ** 2)
    num = (1.0 + dist2 / denom_scale).pow(-(v + 1.0) / 2.0)
    denom = num.sum(dim=1, keepdim=True).clamp_min(1e-8)
    q = num / denom
    return q


def proto_contrastive_loss(emb, centers, q=None, temperature=0.18):
    # emb: [N, D], centers: [K, D]
    emb = F.normalize(emb, dim=1)
    centers = F.normalize(centers, dim=1)
    logits = emb @ centers.t() / max(float(temperature), 1e-6)
    if q is None:
        labels = logits.argmax(dim=1)
        return F.cross_entropy(logits, labels)
    else:
        q = torch.clamp(q, 1e-10, 1.0)
        logp = F.log_softmax(logits, dim=1)
        return -(q * logp).sum(dim=1).mean()


def variance_loss(z, eps=1e-4):
    z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    var = torch.var(z, dim=0, unbiased=False)
    std = torch.sqrt(torch.clamp(var, min=0.0) + eps)
    return torch.mean(F.relu(1 - std))


def view_consistency_loss(z_list, temperature: float = 0.8):
    total_loss = 0.0
    count = 0
    scale = max(temperature, 1e-6)
    for i in range(len(z_list)):
        for j in range(i + 1, len(z_list)):
            zi = torch.nan_to_num(z_list[i], nan=0.0, posinf=0.0, neginf=0.0)
            zj = torch.nan_to_num(z_list[j], nan=0.0, posinf=0.0, neginf=0.0)
            sim = F.cosine_similarity(zi, zj, dim=1)
            total_loss += (1 - sim.mean()) / scale
            count += 1
    return total_loss / max(count, 1)


def global_contrastive_loss(z_all, temperature=0.8, top_k=5):
    z_all = torch.nan_to_num(z_all, nan=0.0, posinf=0.0, neginf=0.0)
    z_all = F.normalize(z_all, dim=1)
    sim = torch.matmul(z_all, z_all.T) / temperature
    mask = torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
    sim = sim.masked_fill(mask, -9e15)
    exp_sim = torch.exp(sim)
    pos_idx = sim.topk(top_k, dim=1).indices
    pos_sim = torch.gather(sim, 1, pos_idx)
    pos_exp = torch.exp(pos_sim)
    loss = -torch.log(pos_exp.sum(1) / exp_sim.sum(1))
    return loss.mean()


def cross_view_contrastive_loss(z_list, temperature=0.8):
    if len(z_list) < 2:
        return torch.tensor(0.0, device=z_list[0].device)
    total_loss = torch.tensor(0.0, device=z_list[0].device)
    pairs = 0
    for i in range(len(z_list)):
        for j in range(i + 1, len(z_list)):
            z_i = torch.nan_to_num(z_list[i], nan=0.0, posinf=0.0, neginf=0.0)
            z_j = torch.nan_to_num(z_list[j], nan=0.0, posinf=0.0, neginf=0.0)
            z_i = F.normalize(z_i, dim=1)
            z_j = F.normalize(z_j, dim=1)
            logits = torch.matmul(z_i, z_j.t()) / temperature
            labels = torch.arange(z_i.size(0), device=z_i.device)
            total_loss += F.cross_entropy(logits, labels)
            total_loss += F.cross_entropy(logits.t(), labels)
            pairs += 2
    return total_loss / max(pairs, 1)


def cluster_loss_DEC(q, alpha=1.5):
    q = torch.clamp(q, 1e-10, 1.0)
    p = (q ** alpha)
    p = p / torch.sum(p, dim=1, keepdim=True)
    loss = F.kl_div(q.log(), p, reduction="batchmean")
    return loss


def cross_view_alignment_loss(q_list, eps: float = 1e-8):
    if not q_list:
        return None
    device = q_list[0].device
    stacked = torch.stack([torch.clamp(q, min=eps) for q in q_list], dim=0)
    mean_q = torch.clamp(stacked.mean(dim=0), min=eps)
    loss = torch.tensor(0.0, device=device)
    for q in q_list:
        loss = loss + F.kl_div(q.clamp_min(eps).log(), mean_q, reduction="batchmean")
    return loss / len(q_list)


def cluster_level_contrastive_loss(q_views, temperature: float = 0.5, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Cluster-level InfoNCE between per-view DEC assignments.

    Args:
        q_views: list of [N, K] tensors (per-view soft assignments).
        temperature: scalar temperature for cluster-level logits.
    Returns:
        Scalar loss tensor on the same device as q_views.
    """
    if q_views is None or not isinstance(q_views, list) or len(q_views) <= 1:
        if q_views and isinstance(q_views, list) and len(q_views) == 1:
            return torch.tensor(0.0, device=q_views[0].device)
        return torch.tensor(0.0)
    device = q_views[0].device
    # Filter and sanitise
    q_views_clean = [torch.nan_to_num(qv, nan=0.0, posinf=0.0, neginf=0.0) for qv in q_views if qv is not None]
    # Optional confidence gating: down-weight low-confidence samples by zeroing their contributions
    if mask is not None and torch.is_tensor(mask):
        m = mask.to(device=device, dtype=q_views_clean[0].dtype).view(-1, 1)
        q_views_clean = [qv * m for qv in q_views_clean]
    if len(q_views_clean) <= 1:
        return torch.tensor(0.0, device=device)
    p_views = [target_distribution(qv) for qv in q_views_clean]
    cluster_cols = [pv.t() for pv in p_views]  # each: [K, N]
    loss_acc = torch.tensor(0.0, device=device)
    pair_count = 0
    for i in range(len(cluster_cols)):
        for j in range(i + 1, len(cluster_cols)):
            pi = F.normalize(cluster_cols[i], dim=1)
            pj = F.normalize(cluster_cols[j], dim=1)
            sim_ij = torch.matmul(pi, pj.t()) / max(float(temperature), 1e-6)  # [K, K]
            labels_ij = torch.arange(sim_ij.size(0), device=device)
            loss_acc = loss_acc + F.cross_entropy(sim_ij, labels_ij)
            loss_acc = loss_acc + F.cross_entropy(sim_ij.t(), labels_ij)
            pair_count += 2
    if pair_count == 0:
        return torch.tensor(0.0, device=device)
    return loss_acc / pair_count


def proto_view_contrast_loss(proto_list):
    """Prototype-level contrastive loss between per-view cluster prototypes.

    Args:
        proto_list: list of [K, D] tensors, one per view. Each row is a cluster prototype.
    """
    if not proto_list:
        return torch.tensor(0.0)
    device = proto_list[0].device
    num_views = len(proto_list)
    if num_views <= 1:
        return torch.tensor(0.0, device=device)
    loss = 0.0
    pairs = 0
    for i in range(num_views):
        for j in range(i + 1, num_views):
            ci = F.normalize(proto_list[i], dim=1)
            cj = F.normalize(proto_list[j], dim=1)
            sim = F.cosine_similarity(ci, cj, dim=1)
            loss = loss + (1.0 - sim.mean())
            pairs += 1
    if pairs == 0:
        return torch.tensor(0.0, device=device)
    return loss / pairs


def prototype_level_ccl(
    projections,
    q_views,
    temperature: float = 0.5,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prototype-level cluster contrast across views.

    For each view v, compute K cluster prototypes as q-weighted means of E^(v),
    then apply cross-view InfoNCE-style contrast over these prototypes.

    Args:
        projections: list of [N, D] tensors (per-view embeddings E^(v)).
        q_views:     list of [N, K] tensors (per-view soft assignments).
        temperature: scalar temperature for prototype contrast.
    Returns:
        Scalar loss tensor.
    """
    if projections is None or q_views is None:
        return torch.tensor(0.0)
    if not isinstance(projections, list) or not isinstance(q_views, list):
        return torch.tensor(0.0)
    V = min(len(projections), len(q_views))
    if V <= 1:
        return torch.tensor(0.0, device=projections[0].device)

    device = projections[0].device
    proto_views: list[torch.Tensor] = []
    for v in range(V):
        Ev = torch.nan_to_num(projections[v], nan=0.0, posinf=0.0, neginf=0.0)
        qv = torch.nan_to_num(q_views[v], nan=0.0, posinf=0.0, neginf=0.0)
        if mask is not None and torch.is_tensor(mask):
            m = mask.to(device=device, dtype=qv.dtype).view(-1, 1)
            if m.size(0) == qv.size(0):
                qv = qv * m
        if Ev.ndim != 2 or qv.ndim != 2 or Ev.size(0) != qv.size(0):
            continue
        # q-normalised weights per cluster j: sum_i w_ij = 1
        cluster_mass = qv.sum(dim=0, keepdim=True) + 1e-12
        w = qv / cluster_mass  # [N, K]
        # prototypes: [K, D]
        proto = w.t() @ Ev
        proto = F.normalize(proto, dim=1)
        proto_views.append(proto)

    if len(proto_views) <= 1:
        return torch.tensor(0.0, device=device)

    loss_acc = torch.tensor(0.0, device=device)
    count = 0
    tau = max(float(temperature), 1e-6)
    for i in range(len(proto_views)):
        for j in range(len(proto_views)):
            if i == j:
                continue
            pi = proto_views[i]  # [K, D]
            pj = proto_views[j]  # [K, D]
            sim = (pi @ pj.t()) / tau  # [K, K]
            # InfoNCE: positive is diagonal
            pos = sim.diag()
            log_denom = torch.logsumexp(sim, dim=1)
            loss_ij = - (pos - log_denom).mean()
            loss_acc = loss_acc + loss_ij
            count += 1

    if count == 0:
        return torch.tensor(0.0, device=device)
    return loss_acc / float(count)


def sample_info_nce(
    z_views,
    q=None,
    temperature: float = 0.8,
    topk_pos: int = 5,
    min_prob: float = 1e-3,
    eps: float = 1e-12,
):
    if not z_views:
        raise ValueError("z_views must contain at least one tensor.")

    device = z_views[0].device
    z_views = [torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0) for z in z_views]
    cat = torch.cat(z_views, dim=1)
    cat = F.normalize(cat, dim=1)
    n = cat.size(0)
    if n <= 1:
        return torch.tensor(0.0, device=device)

    sim = torch.matmul(cat, cat.t()) / temperature
    sim = sim - sim.max(dim=1, keepdim=True)[0].detach()
    mask = torch.eye(n, dtype=torch.bool, device=device)
    sim = sim.masked_fill(mask, -1e9)
    exp_sim = torch.exp(sim)

    if q is not None:
        weights = torch.matmul(q, q.t())
        weights = weights.masked_fill(mask, 0.0)
        weights = torch.where(weights > min_prob, weights, torch.zeros_like(weights))
        row_sum = weights.sum(dim=1, keepdim=True)
        fallback_mask = (row_sum.squeeze(-1) <= eps)
        positive_weights = weights
    else:
        row_sum = torch.zeros((n, 1), device=device)
        fallback_mask = torch.ones(n, dtype=torch.bool, device=device)
        positive_weights = torch.zeros_like(sim)

    if fallback_mask.any():
        k = min(max(topk_pos, 1), n - 1)
        fallback_weights = torch.zeros_like(sim[fallback_mask])
        if k > 0:
            topk_idx = torch.topk(sim[fallback_mask], k=k, dim=1).indices
            fallback_weights.scatter_(1, topk_idx, 1.0 / k)
        positive_weights = positive_weights.clone()
        positive_weights[fallback_mask] = fallback_weights
        row_sum[fallback_mask] = fallback_weights.sum(dim=1, keepdim=True)

    positive_weights = positive_weights / (row_sum + eps)
    log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + eps)
    log_prob = sim - log_denom
    loss = -(positive_weights * log_prob).sum(dim=1)
    return loss.mean()


def assignment_alignment_loss(
    q: torch.Tensor, s: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Eq. (18): batch mean of KL(Q || S) + KL(S || Q).

    Both inputs contain sample-by-cluster probabilities with corresponding
    cluster columns. Neither branch is detached. This does not match cluster
    indices across independent K-means refreshes.
    """
    if q.ndim != 2 or q.shape != s.shape or q.shape[0] == 0:
        raise ValueError("Q and S must have the same nonempty [batch, clusters] shape")
    q_safe = q.clamp_min(eps)
    s_safe = s.clamp_min(eps)
    q_safe = q_safe / q_safe.sum(dim=1, keepdim=True)
    s_safe = s_safe / s_safe.sum(dim=1, keepdim=True)
    log_ratio = q_safe.log() - s_safe.log()
    return ((q_safe - s_safe) * log_ratio).sum(dim=1).mean()


def compute_total_loss(
      z_views,
      q=None,
      q_views=None,
      loss_weights=None,
      temperature: float = None,
      q_dec=None,
      s=None,
  ):
    if loss_weights is None:
        loss_weights = {}
    temp = temperature if temperature is not None else 0.8
    lambda_inst = loss_weights.get("lambda_inst", 1.0)
    lambda_view = loss_weights.get("lambda_view", 0.3)
    lambda_cluster = loss_weights.get("lambda_cluster", 0.3)
    lambda_var = loss_weights.get("lambda_var", 5e-2)
    lambda_global = loss_weights.get("lambda_global", 0.3)
    lambda_cross = loss_weights.get("lambda_cross", 0.0)
    lambda_align = loss_weights.get("lambda_align", 0.0)
    # Cluster-level contrastive loss (CL-InfoNCE) over DEC assignments
    lambda_ccl = float(loss_weights.get("lambda_ccl", 0.0))
    tau_cluster = float(loss_weights.get("tau_cluster", 0.5))
    # Prototype-level cluster contrast over per-view prototypes (optional)
    lambda_proto_ccl = float(loss_weights.get("lambda_proto_ccl", 0.0))
    tau_proto_ccl = float(loss_weights.get("tau_proto_ccl", 0.5))
    topk_pos = int(loss_weights.get("topk_pos", 5))
    cluster_dec_scale = float(loss_weights.get("cluster_dec_scale", 0.1))
    # Optional confidence mask for cluster-level contrastive terms
    ccl_mask = loss_weights.get("ccl_mask", None)
    device = z_views[0].device
  
    z_views_clean = [torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0) for z in z_views]
    loss_inst = torch.tensor(0.0, device=device)
    loss_view = view_consistency_loss(z_views_clean, temperature=temp) * lambda_view
    z_cat = torch.cat(z_views_clean, dim=0)
    loss_global = global_contrastive_loss(z_cat, temperature=temp) * lambda_global
    loss_cross = cross_view_contrastive_loss(z_views_clean, temperature=temp) * lambda_cross * 0.64
    # Prefer externally provided q (from framework), fall back to q_dec or q
    q_for_dec = loss_weights.get("q", None)
    if q_for_dec is None:
        q_for_dec = q_dec if q_dec is not None else q
    dec_alpha = float(loss_weights.get("dec_alpha", 0.5))
    dec_alpha = max(dec_alpha, 1e-4)
    sharp_power = 1.0 / dec_alpha
    # DEC KL with target p_ij ∝ q_ij^{power} / f_j (classic DEC uses power=2); no confidence mask
    if q_for_dec is not None and lambda_cluster > 0.0:
        q_use = q_for_dec.clamp_min(1e-8)
        freq = q_use.sum(dim=0, keepdim=True).clamp_min(1e-8)   # f_j
        p = (q_use.pow(sharp_power)) / freq                      # q^{power} / f
        p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)
        p = p.detach()  # do not backprop through target distribution
        loss_cluster = (p * (p.add(1e-8).log() - q_use.add(1e-8).log())).sum(dim=1).mean()
        loss_cluster = loss_cluster * lambda_cluster * cluster_dec_scale
    else:
        loss_cluster = torch.tensor(0.0, device=device)
    if lambda_var > 0.0:
        loss_var_acc = torch.tensor(0.0, device=device)
        for z in z_views_clean:
            loss_var_acc = loss_var_acc + variance_loss(z)
        loss_var = loss_var_acc / max(len(z_views_clean), 1) * lambda_var
    else:
        loss_var = torch.tensor(0.0, device=device)
    if lambda_align > 0.0:
        # Align structural Q with attention-aggregated semantic S, not the
        # individual view assignments used by optional cluster contrast losses.
        q_struct = q_dec if q_dec is not None else q
        if q_struct is None or s is None:
            raise ValueError("Positive lambda_align requires structural Q and semantic S")
        loss_align = lambda_align * assignment_alignment_loss(q_struct, s)
    else:
        loss_align = torch.tensor(0.0, device=device)

    if lambda_inst > 0.0:
        mode = str(loss_weights.get("instance_loss_mode", "supcon")).lower()
        if mode == "info_nce":
            # classic InfoNCE over concatenated views
            loss_inst = sample_info_nce(
                z_views_clean,
                q=q,
                temperature=temp,
                topk_pos=topk_pos,
            ) * lambda_inst
        else:
            # SupCon-style instance loss over all views of the same sample
            # Build stacked embeddings [V*B, D] and positive mask for same-sample across views
            z_stack = [F.normalize(z, dim=1) for z in z_views_clean]
            z_all = torch.cat(z_stack, dim=0)
            n_views = len(z_views_clean)
            batch_size = z_views_clean[0].size(0) if n_views > 0 else 0
            if batch_size > 0 and n_views > 0:
                sim = z_all @ z_all.t()
                mask_self = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
                sim = sim.masked_fill(mask_self, -1e9)
                # ids marks which original sample each row comes from
                ids = torch.arange(batch_size, device=sim.device)
                ids_rep = ids.repeat(n_views)
                pos_mask = ids_rep.unsqueeze(0) == ids_rep.unsqueeze(1)
                pos_mask = pos_mask & (~mask_self)
                logits = sim / max(temp, 1e-6)
                logits = logits - logits.max(dim=1, keepdim=True)[0]
                log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
                pos_count = pos_mask.sum().clamp_min(1).float()
                loss_sup = -(log_prob.masked_select(pos_mask).sum() / pos_count)
                loss_inst = loss_sup * lambda_inst
            else:
                loss_inst = torch.tensor(0.0, device=device)
    else:
        loss_inst = torch.tensor(0.0, device=device)

    # Prototype contrastive (sample ↔ cluster centers), optional
    lambda_proto = float(loss_weights.get("lambda_proto", 0.0))
    centers = loss_weights.get("centers", None)
    q_soft_in = loss_weights.get("q", None)
    mask_hiconf = loss_weights.get("mask_highconf", None)
    use_soft_targets = bool(loss_weights.get("proto_use_soft", False))
    loss_proto = torch.tensor(0.0, device=device)
    if lambda_proto > 0.0 and centers is not None:
        fused = loss_weights["fused_embeddings"]  # use framework-provided fused embeddings
        if mask_hiconf is not None and torch.is_tensor(mask_hiconf) and mask_hiconf.dtype == torch.bool and mask_hiconf.numel() == fused.size(0) and mask_hiconf.any():
            emb_use = fused[mask_hiconf]
            q_use = None
            if use_soft_targets and q_soft_in is not None and torch.is_tensor(q_soft_in) and q_soft_in.size(0) == mask_hiconf.size(0):
                q_use = q_soft_in[mask_hiconf]
        else:
            emb_use = fused
            q_use = q_soft_in if (use_soft_targets and q_soft_in is not None) else (q_dec if (use_soft_targets and q_dec is not None) else (q if (use_soft_targets and q is not None) else None))
        loss_proto = proto_contrastive_loss(emb_use, centers.detach() if torch.is_tensor(centers) else centers, q=q_use, temperature=0.18) * lambda_proto

    # Cluster-level contrast between per-view assignments (optional)
    if lambda_ccl > 0.0:
        loss_ccl = cluster_level_contrastive_loss(q_views, temperature=tau_cluster, mask=ccl_mask) * lambda_ccl
        if not torch.is_tensor(loss_ccl):
            loss_ccl = torch.tensor(float(loss_ccl), device=device)
    else:
        loss_ccl = torch.tensor(0.0, device=device)

    # Prototype-level cluster contrast across views (optional)
    if lambda_proto_ccl > 0.0 and q_views is not None and isinstance(q_views, list) and len(q_views) > 1:
        # Use the first len(q_views) views as the base projections (exclude fused embedding if present)
        base_projections = z_views_clean[: len(q_views)]
        loss_proto_ccl = prototype_level_ccl(base_projections, q_views, temperature=tau_proto_ccl, mask=ccl_mask) * lambda_proto_ccl
        if not torch.is_tensor(loss_proto_ccl):
            loss_proto_ccl = torch.tensor(float(loss_proto_ccl), device=device)
    else:
        loss_proto_ccl = torch.tensor(0.0, device=device)

    loss_total = (
        loss_inst
        + loss_view
        + loss_cluster
        + loss_var
        + loss_global
        + loss_cross
        + loss_align
        + loss_proto
        + loss_ccl
        + loss_proto_ccl
    )
    return {
        "loss_total": loss_total,
        "loss_inst": loss_inst,
        "loss_view": loss_view,
        "loss_cluster": loss_cluster,
        "loss_var": loss_var,
        "loss_global": loss_global,
        "loss_cross": loss_cross,
        "loss_align": loss_align,
        "loss_proto": loss_proto,
        "loss_ccl": loss_ccl,
        "loss_proto_ccl": loss_proto_ccl,
    }
