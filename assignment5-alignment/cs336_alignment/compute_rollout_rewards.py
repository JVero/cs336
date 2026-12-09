from typing import Callable, Literal
import torch
from collections import defaultdict

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str,float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    raw_rewards: torch.Tensor = torch.zeros((len(rollout_responses),))
    metadata = defaultdict(float)
    for i, (response, truth) in enumerate(zip(rollout_responses, repeated_ground_truths)):
        reward = reward_fn(response, truth)
        raw_rewards[i] = reward["reward"]
        metadata["reward"] += reward["reward"]
        metadata["format_reward"] += reward["format_reward"]
        
    for k in metadata.keys():
        metadata[k] = metadata[k] / len(rollout_responses)
    return (raw_rewards, dict(metadata))

def compute_group_normalized_rewards_grpo(
    raw_rewards: torch.Tensor, # flat tensor with 
    group_size: int, 
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]] :
    # if advantage_normalizer not in ["std", "mean"]: raise NotImplementedError()
    reshaped_rewards = raw_rewards.reshape((-1, group_size)) # (num_groups, group_size)
    match baseline:
        case "mean":
            baseline_value = reshaped_rewards.mean(1, keepdim=True)
        case "none":
            baseline_value = 0
        case _:
            raise NotImplementedError(f"{baseline} not supported")
    match advantage_normalizer:
        case "mean":
            k = reshaped_rewards.mean(1)
        case "std":
            k = reshaped_rewards.std(1, keepdim=True) # group is the 1st dimension
        case "none":
            k = 0
        case _:
            raise NotImplementedError(f"{advantage_normalizer} not supported")
    reshaped_rewards = (reshaped_rewards - baseline_value)/(advantage_eps + k)
    advantages = reshaped_rewards.reshape((-1))
    metadata = defaultdict(float) # empty until I need it for something
    return (advantages, metadata)

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] ="none", # skip
    old_log_probs: torch.Tensor | None = None, # skip
    cliprange: float | None = None, # skip
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    match importance_reweighting_method:
        case "none":
            pass
        case _:
            raise NotImplementedError(f"{importance_reweighting_method}")
    if len(raw_rewards_or_advantages.shape) == 1:
        # if 1D make it 2D
        raw_rewards_or_advantages = raw_rewards_or_advantages.reshape((-1, 1))
    prod = - (raw_rewards_or_advantages * policy_log_probs)
    
    return (prod, {})

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence","constant"] ="sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:

    masked_loss = per_token_policy_gradient_loss * mask
    
    match loss_normalization:
        case "sequence":
            return ((masked_loss.sum(1) / mask.sum(1).clamp(min=1)).sum() / mask.shape[0])
        case "constant":
            assert isinstance(normalization_constant, int)
            return (masked_loss / normalization_constant).sum() 
        case _:
            raise NotImplementedError(f"{loss_normalization} not yet supported")