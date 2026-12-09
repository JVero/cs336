GRPO Training Loop
# Preamble (may be redundant since I'm writing top to bottom)
[ ] Load model and datasets
[ ] Logging, vLLM server, optimizer
[ ] Perform the RL training loop
[ ] Run a validation step every 10 steps
    [ ] Evaluating should be done with at least 1024 validation examples
[ ] Log training rollouts for the current batch of rollouts every 40 rollout batches
    [x] Use data/gsm8k/train.jsonl for training examples and data/gsm8k/test.jsonl for validation examples
[ ] Run experiment 4 times to control for run-to-run variance
[ ] Make plots of mean with error bars to quantify the variance of the run (this might need to be refined when I better understand what the runs look like)
    [ ] Their default of 1.96 * sigma/sqrt(N) isn't the best, I'll use tcrit(3) @ 0.05. = 3.18
    [ ] They state to plot the mean along with min and max at each "step" for whatever the definition of a step is (I'll figure that out)

# Fixing old functions
[x] Implement logging, per "Implementing the train step"
    [x] On grpo_train_step
        [x] Loss
        [x] Gradient norm
        [x] Token entropy
        [x] Train rewards (total, format)

# Inside the question
# Part A
[x] Load the requisite information, preferrably through argparse so it can be done on modal
    [x] Model name
    [x] Prompt
    [x] Training set filepath
    [x] Validation set filepath
    [x] Training hyperparameters
    [x] Sampling hyperparameters
    [x] RNG Seed
[x] Initialize vLLM
[ ] Use wandb logging
[ ] Load
    [ ] Training data
    [ ] Validation data
    [ ] Model
        [x] Load "raw" model on one GPU for training
        [x] Load vLLM model on other GPU for inference (kv cache, etc)
[x] Initialize Optimizer
[ ] Write training loop
    [x] Sync weights from training model -> vLLM server
    [ ] Produce training rollouts
        # my idea of what that is
        [x] Get the prompts (Each rollout takes a batch of prompts)
        [x] Feed the prompt into the vLLM model, getting group_size responses
    [ ] Take policy gradients on training batches
    [ ] Periodicially check performance on validation set (line 7 says it should be every 10 steps)
        [ ] Validation reward (total, format)
    [ ] Log the generations actual output