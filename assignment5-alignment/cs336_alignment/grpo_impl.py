from cs336_alignment.get_response_log_probs import get_response_log_probs
from cs336_alignment.compute_rollout_rewards import compute_rollout_rewards, compute_group_normalized_rewards_grpo, \
    compute_policy_gradient_loss, aggregate_loss_across_microbatch
from cs336_alignment.tokenize_prompt_and_output import tokenize_prompt_and_output
from transformers import PreTrainedModel, PreTrainedTokenizer
from torch.optim import Optimizer
import torch
from typing import Callable, Literal
def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    num_responses = len(rollout_responses)
    microbatch_size = num_responses // gradient_accumulation_steps
    rewards, _ = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    floss = torch.scalar_tensor(0)
    for i in range(0, num_responses, microbatch_size):
        responses_microbatch = rollout_responses[i:i+microbatch_size]
        prompt_microbatch = repeated_prompts[i:i+microbatch_size]
        labels_microbatch = repeated_ground_truths[i:i+microbatch_size]
        output = tokenize_prompt_and_output(prompt_microbatch, responses_microbatch, tokenizer)
        mask, toks, labels = [output[k] for k in ["response_mask", "input_ids", "labels"]]
        rewards, _ = compute_rollout_rewards(reward_fn, responses_microbatch, labels_microbatch)
        r, _ = compute_group_normalized_rewards_grpo(rewards, group_size, baseline, advantage_eps, advantage_normalizer)
        
        # log pi 
        log_probs = get_response_log_probs(model, toks, labels, False)["log_probs"]
        per_token_policy_gradient_loss, _ = compute_policy_gradient_loss(r, log_probs, importance_reweighting_method, old_log_probs, cliprange, mask)
        loss = aggregate_loss_across_microbatch(per_token_policy_gradient_loss, mask, loss_normalization, normalization_constant) * (len(responses_microbatch) / num_responses)
        loss.backward()
        floss = floss+loss.detach()
    if max_grad_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()
    return (floss, {})