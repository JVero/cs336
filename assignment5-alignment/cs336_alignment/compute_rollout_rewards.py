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
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std"
) -> tuple[torch.Tensor, dict[str, float]] :
    
    advantages = torch.zeros_like(raw_rewards)
    metadata = defaultdict(float)

    return advantages, metadata