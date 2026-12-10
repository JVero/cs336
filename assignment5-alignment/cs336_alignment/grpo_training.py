import torch
from cs336_alignment.grpo_impl import grpo_train_step
from cs336_alignment.compute_rollout_rewards import compute_rollout_rewards
from cs336_alignment.vllm_utils import VLLMServer
from scripts.prompting_baselines import load_data
import argparse
import transformers
from pathlib import Path
import random
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
import wandb
import time

### THIS ONLY RUNS ON CUDA DEVICES, LETS NOT PRETEND OTHERWISE
training_device = f"cuda:0"
vLLM_device = f"cuda:1"

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", choices=["allenai/OLMo-2-0425-1B"], default="allenai/OLMo-2-0425-1B")
parser.add_argument("--prompt_file", default="r1_zero.prompt", choices=["question_only.prompt", "r1_zero_three_shot_gsm8k.prompt", "r1_zero.prompt"])
parser.add_argument("--train_path", default="data/gsm8k/train.jsonl")
parser.add_argument("--val_path", default="data/gsm8k/test.jsonl")
parser.add_argument("--optim", default="adamw", choices=["adamw"])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--grouplabel")

# Training hyperparameters
parser.add_argument("--n_train_examples", default=6400, type=int)
parser.add_argument("--n_val_examples", default=1024, type=int)
parser.add_argument("--num_rollout_steps", default=200, type=int)
parser.add_argument("--learning_rate", "--lr", type=float, default=1e-5)
parser.add_argument("--grad_accumulation_steps", type=int, default=32)
parser.add_argument("--rollout_batch_size", type=int, default=32 * 8) # 32 prompts with 8 rollouts each
parser.add_argument("--group_size", type=int, default=8)
parser.add_argument("--max_grad_norm", type=float, default=1.0)
parser.add_argument("--baseline", choices=["mean"], default="mean")
parser.add_argument("--advantage_eps", type=float, default=1e-5)

reward_fn = {"question_only.prompt": question_only_reward_fn, "r1_zero_three_shot_gsm8k.prompt": r1_zero_reward_fn, "r1_zero.prompt": r1_zero_reward_fn}

# Sampling hyperparameters
parser.add_argument("--temp", type=float, default=1.0)
parser.add_argument("--max_tokens", type=int, default=512)

def run_grpo(model_name, prompt_file, train_path, val_path, train_params, samp_params, optim_type, seed):
    torch.random.manual_seed(seed)
    random.seed(seed)
    wandb.init(project=f"assignment5", name=f"grpo_rollout_{seed}_{int(time.time())}", config=train_params | samp_params, group=train_params["grouplabel"])
    trained_policy = transformers.AutoModelForCausalLM.from_pretrained(model_name, device_map=training_device, torch_dtype=torch.bfloat16,attn_implementation="eager" if training_device in ['cpu', 'mps'] else "flash_attention_2",)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    p: Path = Path("cs336_alignment/prompts/") / prompt_file
    if not p.exists():
        raise FileNotFoundError(f"{prompt_file} is not valid")
    prompt = p.read_text(encoding="utf-8")
    
    print("Starting vLLM Server")
    vllm_model = VLLMServer(model_name, gpu=1, seed=seed)
    samples_per_rollout = train_params["rollout_batch_size"] // train_params["group_size"]
    vllm_model.start()
    vllm_model.init_weight_sync(training_device)
    print("vLLM Server started!")
    
    n_samples = train_params["n_train_examples"]
    train = load_data(train_path, only_answers=True, num_samples=n_samples)
    val = load_data(val_path, num_samples=train_params["n_val_examples"])
    random.shuffle(train)
    random.shuffle(val)
    X = [sample["question"] for sample in train]
    Y = [sample["answer"] for sample in train]
    Xv = [prompt.format(question=sample["question"])for sample in val]
    Yv = [sample["answer"] for sample in val]

    match optim_type:
        case "adamw":
            optimizer = torch.optim.AdamW(
                trained_policy.parameters(), lr=train_params["lr"], betas=(0.9, 0.95), weight_decay=0.0
            )
        case _:
            raise NotImplementedError(f"{optim_type}")
    for i in range(train_params["n_rollout_steps"]):
        vllm_model.sync_policy_weights(trained_policy)
        val_metadata = {}
        if i % 10 == 0: # validation step
            # Generate the score
            rollouts = vllm_model.generate_completions(Xv, samp_params | {"n": 1})
            wandb.log({"val/average_response_length": sum([len(ro.token_ids) for ro in rollouts]) / len(rollouts)}, step=i)
            rollouts = [ro.text for ro in rollouts]
            # val_metadata = {"val/" + k: v for k, v in metadata.items()}
            rollouts, val_metadata = compute_rollout_rewards(reward_fn[prompt_file], rollouts, Yv)
            val_metadata = {"val/"+k: float(v) for k, v in val_metadata.items()}
                   
        x = [prompt.format(question=xi) for xi in X[samples_per_rollout*i:samples_per_rollout*i+samples_per_rollout]]
        x_repeated = [xi for xi in x for _ in range(train_params["group_size"])]
        y = Y[samples_per_rollout*i:samples_per_rollout*i+samples_per_rollout]
        y_repeated = [yi for yi in y for _ in range(train_params["group_size"])]
        # Generate completions
        rollouts = vllm_model.generate_completions(x, samp_params)
        rollouts = [ro.text for ro in rollouts]
        # todo gradient stuff
        
        if i % 20 == 0: # save the rollout text
            table = wandb.Table(columns=["step","rollout_number","question", "response", "ground_truth"]) 
            for rollout_number, text in enumerate(rollouts):
                table.add_data(i, rollout_number, x_repeated[rollout_number], text, y_repeated[rollout_number])
            wandb.log({"train/rollouts": table}, step=i)
        loss, metadata = grpo_train_step(trained_policy, tokenizer, optimizer, train_params["grad_accumulation_steps"], train_params["max_grad_norm"], \
           reward_fn[prompt_file], x_repeated, rollouts, y_repeated, train_params["group_size"], advantage_eps=train_params["advantage_eps"], baseline=train_params["baseline"])
        reward_value, format_reward_value = metadata.pop("TrainReward") #type:ignore
        metadata["reward"] = reward_value
        metadata["reward_format"] = format_reward_value
        # if i % 40 == 0:
        #     wandb.Table(torch.arange(metadata["TokenEntropy"].shape[0]))
        #     wandb.log({"PositionEntropy": metadata["TokenEntropy"]}, step=i)
        del metadata["TokenEntropy"]
        
        train_metadata = {"train/" + k: float(v) for k, v in metadata.items()}
        if i % 10 == 0:
            metadata = {"train/loss": loss} | train_metadata | val_metadata
        else:
            metadata = {"train/loss": loss} | train_metadata
        wandb.log(metadata, step=i)
    wandb.finish()
    
if __name__ == "__main__":
    args = parser.parse_args()
    microbatch_size = args.rollout_batch_size // args.grad_accumulation_steps
    assert args.rollout_batch_size % args.grad_accumulation_steps == 0
    assert microbatch_size % args.group_size == 0
    train_params = {
        "n_train_examples": args.n_train_examples,
        "n_val_examples": args.n_val_examples,
        "n_rollout_steps": args.num_rollout_steps,
        "lr": args.learning_rate,
        "rollout_batch_size": args.rollout_batch_size,
        "microbatch_size": microbatch_size,
        "group_size": args.group_size,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "max_grad_norm": args.max_grad_norm,
        "baseline": args.baseline,
        "advantage_eps": args.advantage_eps,
        "grouplabel": args.grouplabel
    }
    samp_params = {
        "temperature": args.temp,
        "max_tokens": args.max_tokens,
        "seed": args.seed, 
        "n": args.group_size,
        "stop": "</answer>","include_stop_str_in_output": True
    }
    run_grpo(args.model_name, args.prompt_file, args.train_path, args.val_path, \
        train_params, samp_params, args.optim, seed=args.seed)