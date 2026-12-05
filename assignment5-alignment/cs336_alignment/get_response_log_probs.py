from transformers import PreTrainedModel, AutoTokenizer
import torch

def get_response_log_probs(
    model: PreTrainedModel | torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False
) -> dict[str, torch.Tensor]:
    output = {}
    logits = model(input_ids).logits
    labels = labels.unsqueeze(-1)
    print(labels.shape, logits.shape)
    lp = torch.log_softmax(logits, dim=-1)
    output["log_probs"] = torch.gather(lp, 2, labels).squeeze(-1)
    print(output["log_probs"].shape)
    if return_token_entropy:
        probs = torch.softmax(logits, dim=-1)
        print(probs.shape, "probs")
        output["token_entropy"] = - torch.sum(probs * lp, dim=-1)
    return output

if __name__ == "__main__":
    from cs336_alignment.tokenize_prompt_and_output import tokenize_prompt_and_output, get_model_and_tokenizer
    model, tokenizer = get_model_and_tokenizer("gpt2", "mps")
    d = tokenize_prompt_and_output(["hello "], ["world"], tokenizer)
    get_response_log_probs(model, d["input_ids"], d["labels"], tokenizer)
    