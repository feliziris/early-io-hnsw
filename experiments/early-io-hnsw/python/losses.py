"""Losses for node-wise prefetch decisions over complete query sequences."""

import math

import torch
import torch.nn.functional as F


def loss_search_progress(lengths, time_count, dtype):
    """Return zero-based t/(T-1) progress for each valid query timestep."""
    steps = torch.arange(time_count, device=lengths.device, dtype=dtype)[None, :]
    denominators = (lengths - 1).clamp_min(1).to(dtype=dtype)[:, None]
    progress = steps / denominators
    valid = steps < lengths[:, None]
    return progress.masked_fill(~valid, 0)


def soft_first_crossing_probabilities(
    node_logits, present, threshold=0.5, temperature=0.5,
):
    """Return per-timestep first-crossing mass and never-trigger mass.

    node_logits and present have shape [time, node]. Absent timesteps have
    exactly zero trigger probability. Survival products are accumulated in
    log-space, so long sequences do not multiply many small values directly.
    """
    if node_logits.ndim != 2 or present.shape != node_logits.shape:
        raise ValueError("node_logits and present must have matching [time,node] shapes")
    if node_logits.shape[0] == 0:
        raise ValueError("soft first-crossing requires at least one timestep")
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("soft first-crossing threshold must be in (0, 1)")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("soft first-crossing temperature must be positive")

    threshold_logit = math.log(threshold / (1.0 - threshold))
    scaled = (node_logits - threshold_logit) / temperature
    log_trigger = F.logsigmoid(scaled).masked_fill(~present, -torch.inf)
    log_no_trigger = F.logsigmoid(-scaled).masked_fill(~present, 0.0)
    cumulative = torch.cumsum(log_no_trigger, dim=0)
    exclusive_log_survival = torch.cat(
        [torch.zeros_like(cumulative[:1]), cumulative[:-1]], dim=0
    )
    first_crossing = torch.exp(exclusive_log_survival + log_trigger)
    never_trigger = torch.exp(cumulative[-1])
    return first_crossing, never_trigger


def _node_sequences(logits, node_ids, target_ids):
    """Map rank-slot logits to node-ID sequences for one query."""
    if target_ids.numel() == 0:
        return logits.new_empty((logits.shape[0], 0)), torch.empty(
            (logits.shape[0], 0), dtype=torch.bool, device=logits.device
        )
    matches = (
        (node_ids.unsqueeze(-1) == target_ids[None, None, :])
        & (node_ids.unsqueeze(-1) >= 0)
    )
    present = matches.any(dim=1)
    node_logits = logits.unsqueeze(-1).masked_fill(~matches, -torch.inf).amax(dim=1)
    return node_logits, present


def soft_first_crossing_loss(
    logits,
    node_ids,
    final_ids,
    lengths,
    threshold=0.5,
    temperature=0.5,
    gamma_delay=1.0,
    gamma_fp=1.0,
    fn_cost=1.0,
):
    """Return (total, TP-delay, FP) query-averaged soft first-crossing loss.

    The loss is node-ID-aware: a node keeps one probability history while its
    queue rank changes. It contains no BCE term. Positive nodes are the final
    top-k IDs; negatives are unique observed IDs not in that final set.
    """
    for name, value in (
        ("gamma_delay", gamma_delay),
        ("gamma_fp", gamma_fp),
        ("fn_cost", fn_cost),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("soft first-crossing threshold must be in (0, 1)")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("soft first-crossing temperature must be positive")
    if logits.ndim != 3 or logits.shape != node_ids.shape:
        raise ValueError("logits and node_ids must have matching [batch,time,k] shapes")
    batch, time_count, k = logits.shape
    if (
        not batch
        or not k
        or final_ids.shape != (batch, k)
        or lengths.shape != (batch,)
    ):
        raise ValueError("invalid sequence, lengths, or final_ids shape")
    if bool(((lengths <= 0) | (lengths > time_count)).any()):
        raise ValueError("each length must be in [1, time_count]")

    query_delay_losses = []
    query_fp_losses = []
    length_values = lengths.detach().cpu().tolist()
    for batch_index, count in enumerate(length_values):
        query_logits = logits[batch_index, :count]
        query_ids = node_ids[batch_index, :count]
        positive_ids = torch.unique(final_ids[batch_index][final_ids[batch_index] >= 0])
        if positive_ids.numel() == 0:
            raise ValueError("each query must contain at least one valid final node ID")

        observed_ids = torch.unique(query_ids[query_ids >= 0])
        negative_ids = observed_ids[~torch.isin(observed_ids, positive_ids)]

        positive_logits, positive_present = _node_sequences(
            query_logits, query_ids, positive_ids
        )
        positive_q, positive_miss = soft_first_crossing_probabilities(
            positive_logits,
            positive_present,
            threshold=threshold,
            temperature=temperature,
        )
        first_entry = positive_present.to(torch.int64).argmax(dim=0)
        timestep = torch.arange(
            count, device=logits.device, dtype=logits.dtype
        )[:, None]
        first_entry_float = first_entry.to(dtype=logits.dtype)
        denominator = (count - first_entry_float).clamp_min(1)
        delay_cost = (
            (timestep - first_entry_float[None, :]).clamp_min(0) / denominator
        )
        per_positive = (positive_q * delay_cost).sum(dim=0) + fn_cost * positive_miss
        query_delay_losses.append(per_positive.mean())

        if negative_ids.numel() == 0:
            query_fp_losses.append(query_logits.sum() * 0.0)
        else:
            negative_logits, negative_present = _node_sequences(
                query_logits, query_ids, negative_ids
            )
            _, negative_miss = soft_first_crossing_probabilities(
                negative_logits,
                negative_present,
                threshold=threshold,
                temperature=temperature,
            )
            query_fp_losses.append((1.0 - negative_miss).mean())

    delay_loss = torch.stack(query_delay_losses).mean()
    fp_loss = torch.stack(query_fp_losses).mean()
    total = gamma_delay * delay_loss + gamma_fp * fp_loss
    return total, delay_loss, fp_loss


def weighted_bce_with_tp_delay(
    logits, labels, search_progress, node_ids, final_ids, lengths,
    threshold=0.5, delay_weight=1.0,
):
    """Return (total, BCE, delay), averaging each normalized query equally.

    BCE averages valid slots within each timestep, then valid timesteps.
    Delay tracks probabilities by node ID (not rank), carrying the running
    maximum through any absence. Only times from first entry are penalized.
    The BCE weight uses zero-based t/(T-1) progress derived from lengths. The
    stored search_progress argument remains the model input feature source and
    is deliberately not used as the loss weight.
    """
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("delay loss requires 0 < threshold <= 1")
    if not math.isfinite(delay_weight) or delay_weight < 0:
        raise ValueError("delay_weight must be finite and non-negative")
    if logits.ndim != 3 or logits.shape != labels.shape or logits.shape != node_ids.shape:
        raise ValueError("logits, labels and node_ids must have matching [batch,time,k] shapes")
    batch, time_count, k = logits.shape
    if (not batch or not k or final_ids.shape != (batch, k)
            or search_progress.shape != (batch, time_count) or lengths.shape != (batch,)):
        raise ValueError("invalid sequence or final_ids shape")
    if bool(((lengths <= 0) | (lengths > time_count)).any()):
        raise ValueError("each length must be in [1, time_count]")

    time_valid = torch.arange(time_count, device=logits.device)[None, :] < lengths[:, None]
    slot_valid = time_valid.unsqueeze(-1) & (node_ids >= 0)
    progress = loss_search_progress(lengths, time_count, logits.dtype).unsqueeze(-1)
    weights = labels + (1 - labels) * (1 + progress)
    bce_slots = F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights
    timestep_bce = bce_slots.masked_fill(~slot_valid, 0).sum(-1) / slot_valid.sum(-1).clamp_min(1)
    bce = (timestep_bce.sum(-1) / lengths).mean()

    probabilities = logits.sigmoid()
    delays = []
    # Build ID matches per query to avoid a batch*time*k*k floating tensor.
    for b in range(batch):
        count = int(lengths[b])
        ids = node_ids[b, :count]
        matches = ((ids.unsqueeze(-1) == final_ids[b][None, None, :])
                   & (ids.unsqueeze(-1) >= 0))
        per_node = torch.where(matches, probabilities[b, :count, :, None], 0).amax(dim=1)
        running_max = per_node.cummax(dim=0).values
        has_entered = matches.any(dim=1).cumsum(dim=0) > 0
        penalties = F.relu(threshold - running_max) / threshold
        delays.append((penalties * has_entered).sum() / (k * count))
    delay = torch.stack(delays).mean()
    return bce + delay_weight * delay, bce, delay
