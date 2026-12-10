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
    device = str(model.device)
    num_responses = len(rollout_responses)
    microbatch_size = num_responses // gradient_accumulation_steps
    floss = torch.scalar_tensor(0)
    total_rewards = torch.scalar_tensor(0, device=device)
    total_format_reward = torch.scalar_tensor(0, device=device)
    metadata = {}

    longest_response = max([len(tokenizer.encode(x)) for x in rollout_responses])
    total_entropy = torch.zeros(longest_response, device=device)
    total_responses = torch.zeros(longest_response, device=device)
    for i in range(0, num_responses, microbatch_size):
        responses_microbatch = rollout_responses[i:i+microbatch_size]
        prompt_microbatch = repeated_prompts[i:i+microbatch_size]
        labels_microbatch = repeated_ground_truths[i:i+microbatch_size]
        output = tokenize_prompt_and_output(prompt_microbatch, responses_microbatch, tokenizer)
        mask, toks, labels = [output[k].to(device) for k in ["response_mask", "input_ids", "labels"]]
        rewards, metadata = compute_rollout_rewards(reward_fn, responses_microbatch, labels_microbatch)
        r, _ = compute_group_normalized_rewards_grpo(rewards, group_size, baseline, advantage_eps, advantage_normalizer)
        r = r.to(device=device)
        # log pi 
        response = get_response_log_probs(model, toks, labels, True)
        log_probs = response["log_probs"]
        
        for b in range(mask.shape[0]):
            row_entropy = response["token_entropy"][b, mask[b, :].to(torch.bool)].detach()
            total_entropy[:mask[b].sum()] += row_entropy
            total_responses[:mask[b].sum()] += 1
        per_token_policy_gradient_loss, _ = compute_policy_gradient_loss(r, log_probs, importance_reweighting_method, old_log_probs, cliprange, mask)
        loss = aggregate_loss_across_microbatch(per_token_policy_gradient_loss, mask, loss_normalization, normalization_constant) * (len(responses_microbatch) / num_responses)
        loss.backward()
        floss = floss+loss.detach()
        total_rewards += metadata["reward"]
        total_format_reward += metadata["format_reward"]
        
    stats = {}
    # stats["Loss"] = floss # full loss
    stats["GradNorm"] = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None], norm_type=2.0)
    stats["TrainReward"] = (total_rewards / gradient_accumulation_steps, total_format_reward / gradient_accumulation_steps)
    # total_responses is length of the longest response so guaranteed no zeros in denominator
    stats["TokenEntropy"] = total_entropy / total_responses
    stats["entropy"] = total_entropy.sum() / total_responses.sum()
    if max_grad_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()
    return (floss, stats)