# Tinker Cookbook: Complete Architecture Analysis

## Overview
The tinker-cookbook implements a sophisticated reinforcement learning and supervised learning training framework built on top of the Tinker API. The architecture emphasizes:
- Asynchronous training loops with multiple execution modes
- Environment-based RL with stateful trajectory generation
- Data processing pipelines for converting trajectories to training data
- Flexible dataset builders for multiple problem domains

---

## 1. Basic Training Scripts

### 1.1 SL Basic (Supervised Learning)
**File**: `/tmp/tinker-cookbook/tinker_cookbook/recipes/sl_basic.py`

```python
def build_config_blueprint() -> chz.Blueprint[train.Config]:
    model_name = "meta-llama/Llama-3.1-8B"
    renderer_name = model_info.get_recommended_renderer_name(model_name)
    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=model_name,
        renderer_name=renderer_name,
        max_length=32768,
        batch_size=128,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset = chat_datasets.NoRobotsBuilder(common_config=common_config)
    return chz.Blueprint(train.Config).apply({
        "log_path": "/tmp/tinker-examples/sl_basic",
        "model_name": model_name,
        "dataset_builder": dataset,
        "learning_rate": 2e-4,
        "lr_schedule": "linear",
        "num_epochs": 1,
        "eval_every": 8,
    })

def main(config: train.Config):
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="ask")
    asyncio.run(train.main(config))
```

**Key Points**:
- Uses `chz.Blueprint` for configuration management
- Chains configuration with `.apply()` method
- Async main training loop

### 1.2 RL Basic (Reinforcement Learning)
**File**: `/tmp/tinker-cookbook/tinker_cookbook/recipes/rl_basic.py`

```python
def build_config_blueprint() -> chz.Blueprint[train.Config]:
    model_name = "meta-llama/Llama-3.1-8B"
    renderer_name = model_info.get_recommended_renderer_name(model_name)
    builder = Gsm8kDatasetBuilder(
        batch_size=128,
        group_size=16,
        renderer_name=renderer_name,
        model_name_for_tokenizer=model_name,
    )
    return chz.Blueprint(train.Config).apply({
        "model_name": model_name,
        "log_path": "/tmp/tinker-examples/rl_basic",
        "dataset_builder": builder,
        "learning_rate": 4e-5,
        "max_tokens": 256,
        "eval_every": 0,
    })
```

**Key Points**:
- Uses `Gsm8kDatasetBuilder` - a concrete RLDatasetBuilder
- Batch size = 128, Group size = 16 (multiple environments per group)
- Max tokens = 256 for generation

---

## 2. Core RL Types and Interfaces

**File**: `/tmp/tinker-cookbook/tinker_cookbook/rl/types.py`

### 2.1 Basic Type Aliases
```python
Action: TypeAlias = list[int]  # Tokens
Observation: TypeAlias = tinker.ModelInput  # Model input
Logprobs: TypeAlias = list[float]  # Log probabilities
Metrics: TypeAlias = dict[str, float | int]

@dataclass
class StepResult:
    reward: float
    episode_done: bool
    next_observation: Observation
    next_stop_condition: StopCondition
    metrics: Metrics = field(default_factory=dict)

@dataclass
class Transition:
    ob: Observation  # State
    ac: TokensWithLogprobs  # Action with log probabilities
    reward: float  # Immediate reward
    episode_done: bool
    metrics: Metrics = field(default_factory=dict)
```

### 2.2 Environment Interface
```python
class Env(ABC):
    """Stateful environment for single agent interaction."""
    
    @abstractmethod
    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        pass
    
    @abstractmethod
    async def step(self, action: Action) -> StepResult:
        pass

@dataclass(frozen=True)
class Trajectory:
    """A sequence of transitions from running one agent in one environment."""
    transitions: list[Transition]
    final_ob: Observation
```

### 2.3 Environment Group Builder
```python
class EnvGroupBuilder(ABC):
    """
    Builds a group of environments.
    
    Use cases:
    - Define multi-agent environments
    - Implement group-level reward centering (GRPO)
    - Support pairwise reward models for preference learning
    """
    
    @abstractmethod
    async def make_envs(self) -> Sequence[Env]:
        pass
    
    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        """
        Compute final rewards based on entire group.
        Note: Per-timestep rewards come from Env.step()
        Total reward = sum(per-timestep rewards) + group reward
        """
        return [(0.0, {}) for _ in trajectory_group]
    
    def logging_tags(self) -> list[str]:
        """Return logging tags like ['gsm', 'math', 'rlvr']"""
        return []

@dataclass
class TrajectoryGroup:
    """Result of running a group of environments."""
    trajectories_G: list[Trajectory]
    final_rewards_G: list[float]  # From EnvGroupBuilder
    metrics_G: list[Metrics]
    
    def get_total_rewards(self) -> list[float]:
        return [
            sum(transition.reward for transition in trajectory.transitions) + final_reward
            for trajectory, final_reward in zip(self.trajectories_G, self.final_rewards_G)
        ]
```

### 2.4 Dataset Interface
```python
class RLDataset(ABC):
    """Produces batches of EnvGroups for training."""
    
    @abstractmethod
    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        pass

@chz.chz
class RLDatasetBuilder:
    """Abstract class for building RL datasets."""
    
    @abstractmethod
    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        """Return (training_dataset, optional_test_dataset)"""
        pass
```

---

## 3. Rollout and Trajectory Generation

**File**: `/tmp/tinker-cookbook/tinker_cookbook/rl/rollouts.py`

### 3.1 Single Environment Rollout
```python
@logtree.scope_header_decorator
async def do_single_rollout(policy: TokenCompleter, env: Env) -> Trajectory:
    """Run a single agent in one environment to completion."""
    transitions = []
    ob, stop_condition = await env.initial_observation()
    
    while True:
        # Policy generates action tokens with log probabilities
        ac_with_logprobs = await policy(ob, stop_condition)
        
        # Environment takes step and returns reward
        step_result = await env.step(ac_with_logprobs.tokens)
        
        # Record transition
        transition = Transition(
            ob=ob,
            ac=ac_with_logprobs,
            reward=step_result.reward,
            episode_done=step_result.episode_done,
            metrics=step_result.metrics,
        )
        transitions.append(transition)
        ob = step_result.next_observation
        stop_condition = step_result.next_stop_condition
        
        if step_result.episode_done:
            break
    
    return Trajectory(transitions=transitions, final_ob=ob)
```

### 3.2 Group Rollout with Logging
```python
@logtree.scope_header_decorator
async def do_group_rollout(
    env_group_builder: EnvGroupBuilder, policy: TokenCompleter
) -> TrajectoryGroup:
    """
    Run a group of environments in parallel.
    Compute group-level rewards (e.g., for GRPO centering).
    """
    # Create environments
    envs_G: Sequence[Env] = await env_group_builder.make_envs()
    
    # Run rollouts in parallel
    trajectories_G = await asyncio.gather(*[
        do_single_rollout(policy, env) for env in envs_G
    ])
    
    # Compute group-level rewards
    rewards_and_metrics_G = await env_group_builder.compute_group_rewards(
        trajectories_G, envs_G
    )
    rewards_G, metrics_G = zip(*rewards_and_metrics_G, strict=True)
    
    # Log trajectory tables
    with logtree.scope_header("Trajectory Summary"):
        for i, (traj, final_reward) in enumerate(zip(trajectories_G, rewards_G)):
            rows = []
            step_reward_sum = 0.0
            for t_idx, t in enumerate(traj.transitions):
                step_reward_sum += t.reward
                rows.append({
                    "step": t_idx,
                    "ob_len": t.ob.length,
                    "ac_len": len(t.ac.tokens),
                    "reward": f"{t.reward:.3f}",
                })
            # Add final row
            rows.append({
                "step": "final",
                "ob_len": traj.final_ob.length,
                "ac_len": "-",
                "reward": f"{final_reward:.3f}",
            })
            # Add total reward row
            rows.append({
                "step": "total",
                "ob_len": "-",
                "ac_len": "-",
                "reward": f"{step_reward_sum + final_reward:.3f}",
            })
            logtree.table(rows, caption=f"Trajectory {i}")
    
    return TrajectoryGroup(trajectories_G, list(rewards_G), list(metrics_G))
```

---

## 4. Data Processing Pipeline

**File**: `/tmp/tinker-cookbook/tinker_cookbook/rl/data_processing.py`

### 4.1 Advantage Computation
```python
def compute_advantages(trajectory_groups_P: List[TrajectoryGroup]) -> List[torch.Tensor]:
    """Compute advantages, centered within groups (for GRPO)."""
    advantages_P: list[torch.Tensor] = []
    
    for traj_group in trajectory_groups_P:
        rewards_G = torch.tensor(traj_group.get_total_rewards())
        # Center advantages within the group
        advantages_G = rewards_G - rewards_G.mean()
        advantages_P.append(advantages_G)
    
    return advantages_P
```

### 4.2 Trajectory to Training Data
```python
def trajectory_to_data(traj: Trajectory, traj_advantage: float) -> list[tinker.Datum]:
    """
    Convert a trajectory to training data (tinker.Datum objects).
    
    Key insight: If observations grow by appending (prefix property),
    merge into single Datum. Otherwise, create new Datum.
    
    Example:
    - (O1, A1) + (O1+A1+O2, A2) -> merged (single Datum)
    - (O3, A3) -> new Datum
    """
    
    class SequenceAccumulator:
        full_sequence: list[FlatObElem] = []
        sampled_logprobs: list[float] = []
        advantages: list[float] = []
        mask: list[float] = []
    
    def make_datum_from_state():
        all_tokens_T = _flat_ob_to_model_input(SequenceAccumulator.full_sequence)
        input_tokens_T, target_tokens_T = _to_input_targets(all_tokens_T)
        sampled_logprobs_T = SequenceAccumulator.sampled_logprobs[1:]
        advantages_T = SequenceAccumulator.advantages[1:]
        mask_T = SequenceAccumulator.mask[1:]
        
        return tinker.Datum(
            model_input=input_tokens_T,
            loss_fn_inputs={
                "target_tokens": TensorData.from_torch(torch.tensor(target_tokens_T)),
                "logprobs": TensorData.from_torch(torch.tensor(sampled_logprobs_T)),
                "advantages": TensorData.from_torch(torch.tensor(advantages_T)),
                "mask": TensorData.from_torch(torch.tensor(mask_T)),
            },
        )
    
    data: list[tinker.Datum] = []
    for transition in traj.transitions:
        ob = transition.ob
        ob_flat = _flatten_chunks(ob.chunks)
        ac_with_logprobs = transition.ac
        
        # Check if observation is a prefix extension
        if len(SequenceAccumulator.full_sequence) == 0:
            delta_ob_flat = ob_flat
        elif _is_prefix(SequenceAccumulator.full_sequence, ob_flat):
            delta_ob_flat = ob_flat[len(SequenceAccumulator.full_sequence):]
        else:
            # New sequence, save previous datum
            data.append(make_datum_from_state())
            SequenceAccumulator.clear()
            delta_ob_flat = ob_flat
        
        # Accumulate observation and action
        delta_ob_len = _flat_ob_token_len(delta_ob_flat)
        SequenceAccumulator.full_sequence.extend(delta_ob_flat)
        SequenceAccumulator.full_sequence.extend(ac_with_logprobs.tokens)
        SequenceAccumulator.sampled_logprobs.extend(
            [0.0] * delta_ob_len + ac_with_logprobs.logprobs
        )
        SequenceAccumulator.advantages.extend(
            [0] * delta_ob_len + [traj_advantage] * len(ac_with_logprobs.tokens)
        )
        SequenceAccumulator.mask.extend(
            [0.0] * delta_ob_len + [1.0] * len(ac_with_logprobs.tokens)
        )
    
    if SequenceAccumulator.full_sequence:
        data.append(make_datum_from_state())
    
    return data

def assemble_training_data(
    trajectory_groups_P: List[TrajectoryGroup],
    advantages_P: List[torch.Tensor],
) -> tuple[List[tinker.Datum], List[dict[str, int]]]:
    """Convert all trajectories to training data format."""
    data_D: list[tinker.Datum] = []
    metadata_D: list[dict[str, int]] = []
    
    for i_group, (traj_group, advantages_G) in enumerate(zip(trajectory_groups_P, advantages_P)):
        for i_traj, (traj, traj_advantage) in enumerate(zip(traj_group.trajectories_G, advantages_G)):
            new_data = trajectory_to_data(traj, float(traj_advantage))
            data_D.extend(new_data)
            metadata_D.extend([dict(group_idx=i_group, traj_idx=i_traj) for _ in new_data])
    
    return data_D, metadata_D
```

---

## 5. Training Cycle Architecture

**File**: `/tmp/tinker-cookbook/tinker_cookbook/rl/train.py`

### 5.1 Training Configuration
```python
@chz.chz
class Config:
    learning_rate: float
    dataset_builder: RLDatasetBuilder  # determines batch size
    model_name: str
    max_tokens: int
    temperature: float = 1.0
    compute_post_kl: bool = False
    evaluator_builders: list[SamplingClientEvaluatorBuilder] = chz.field(default_factory=list)
    lora_rank: int = 32
    
    # Reward shaping
    kl_penalty_coef: float = 0.0
    kl_discount_factor: float = 0.0
    
    # Loss function
    loss_fn: Literal["importance_sampling", "ppo"] = "importance_sampling"
    num_substeps: int = 1
    
    # Logging and checkpointing
    wandb_project: str | None = None
    wandb_name: str | None = None
    log_path: str = chz.field(munger=lambda _, s: os.path.expanduser(s))
    base_url: str | None = None
    enable_trace: bool = False
    
    # Algorithm variants
    remove_constant_reward_groups: bool = False
    eval_every: int = 20
    save_every: int = 20
    load_checkpoint_path: str | None = None
    
    async_config: AsyncConfig | None = None  # For async off-policy training
    stream_minibatch_config: StreamMinibatchConfig | None = None  # For minibatch streaming
    
    num_groups_to_log: int = 4  # Number of groups to log per iteration
```

### 5.2 Training Step
```python
@scope
async def train_step(
    data_D: List[tinker.Datum],
    training_client: tinker.TrainingClient,
    learning_rate: float,
    num_substeps: int,
    loss_fn: Literal["importance_sampling", "ppo"],
) -> List[torch.Tensor]:
    """Train the model on collected trajectories via minibatches."""
    batches_md = split_list(data_D, min(num_substeps, len(data_D)))
    training_logprobs_D: list[torch.Tensor] = []
    
    for batch_d in batches_md:
        # Forward-backward pass
        training_logprobs = await forward_backward(training_client, batch_d, loss_fn)
        training_logprobs_D.extend(training_logprobs)
        
        # Optimizer step
        await optim_step(training_client, learning_rate)
    
    return training_logprobs_D

@scope
async def forward_backward(
    training_client: tinker.TrainingClient,
    batch_d: List[tinker.Datum],
    loss_fn: Literal["importance_sampling", "ppo"],
) -> List[torch.Tensor]:
    """Accumulate gradients on a minibatch."""
    fwd_bwd_future = await training_client.forward_backward_async(
        list(map(remove_mask, batch_d)), loss_fn=loss_fn
    )
    fwd_bwd_result = await fwd_bwd_future.result_async()
    
    # Extract training logprobs from loss_fn_outputs
    training_logprobs_D: list[torch.Tensor] = []
    for output in fwd_bwd_result.loss_fn_outputs:
        training_logprobs = output["logprobs"].to_torch()
        training_logprobs_D.append(training_logprobs)
    
    return training_logprobs_D

@scope
async def optim_step(
    training_client: tinker.TrainingClient,
    learning_rate: float,
) -> None:
    """Apply accumulated gradients to update model weights."""
    adam_params = tinker.AdamParams(
        learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8
    )
    optim_step_future = await training_client.optim_step_async(adam_params)
    await optim_step_future.result_async()
```

### 5.3 Synchronous Training Loop
```python
@scope
async def do_sync_training(
    start_batch: int,
    end_batch: int,
    num_batches: int,
    cfg: Config,
    training_client: tinker.TrainingClient,
    service_client: tinker.ServiceClient,
    evaluators: list[SamplingClientEvaluator],
    dataset: RLDataset,
    ml_logger: ml_log.Logger,
    tokenizer: Tokenizer,
):
    """Fully synchronous on-policy training."""
    # Initialize sampling client
    sampling_client, _ = await save_checkpoint_and_get_sampling_client(
        training_client, start_batch, cfg.log_path, cfg.save_every, start_batch
    )
    
    for i_batch in range(start_batch, end_batch):
        metrics = {
            "progress/batch": i_batch,
            "optim/lr": cfg.learning_rate,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }
        t_start = time.time()
        
        # Run evaluations
        if (cfg.eval_every > 0 and i_batch % cfg.eval_every == 0) or i_batch == end_batch - 1:
            with timed("run_evals", metrics):
                eval_metrics = await run_evaluations_parallel(
                    evaluators, sampling_client, cfg, i_batch
                )
                metrics.update(eval_metrics)
        
        # Get batch and sample trajectories in parallel
        env_group_builders_P = dataset.get_batch(i_batch)
        
        with _get_logtree_scope(
            log_path=cfg.log_path,
            num_groups_to_log=cfg.num_groups_to_log,
            f_name=f"train_iteration_{i_batch:06d}",
            scope_name=f"RL Iteration {i_batch}",
        ):
            trajectory_groups_P = await asyncio.gather(*[
                asyncio.create_task(
                    do_group_rollout_and_filter_constant_reward(
                        sampling_client,
                        builder,
                        max_tokens=cfg.max_tokens,
                        temperature=cfg.temperature,
                        do_remove_constant_reward_groups=cfg.remove_constant_reward_groups,
                        enable_logging=i < cfg.num_groups_to_log,
                    ),
                    name=f"sample_task_{i}",
                )
                for i, builder in enumerate(env_group_builders_P)
            ])
        
        # Filter None results
        trajectory_groups_P = [
            trajectory_group
            for trajectory_group in trajectory_groups_P
            if trajectory_group is not None
        ]
        
        # Train step
        sampling_client, train_step_metrics = await do_train_step_and_get_sampling_client(
            cfg,
            i_batch,
            training_client,
            service_client,
            tokenizer,
            env_group_builders_P,
            trajectory_groups_P,
        )
        
        # Log metrics
        metrics.update(train_step_metrics)
        metrics["time/total"] = time.time() - t_start
        ml_logger.log_metrics(metrics, step=i_batch)
```

### 5.4 Main Entry Point
```python
@scope
async def main(cfg: Config):
    """Main training loop orchestrator."""
    # Setup logging
    ml_logger = ml_log.setup_logging(
        log_dir=cfg.log_path,
        wandb_project=cfg.wandb_project,
        config=cfg,
        wandb_name=cfg.wandb_name,
    )
    
    # Load checkpoint if resuming
    resume_info = checkpoint_utils.get_last_checkpoint(cfg.log_path)
    if resume_info:
        start_batch = resume_info["batch"]
    else:
        start_batch = 0
    
    # Create training client
    service_client = tinker.ServiceClient(base_url=cfg.base_url)
    load_state_path: str | None = (
        resume_info["state_path"] if resume_info else cfg.load_checkpoint_path
    )
    if load_state_path:
        training_client = await service_client.create_training_client_from_state_async(
            load_state_path
        )
        logger.info(f"Loaded state from {load_state_path}")
    else:
        training_client = await service_client.create_lora_training_client_async(
            cfg.model_name, rank=cfg.lora_rank
        )
    
    # Get tokenizer
    tokenizer = training_client.get_tokenizer()
    
    # Create dataset and evaluators
    dataset, maybe_test_dataset = await cfg.dataset_builder()
    evaluators = [evaluator() for evaluator in cfg.evaluator_builders]
    if maybe_test_dataset is not None:
        evaluators.append(RLTestSetEvaluator(maybe_test_dataset, max_tokens=cfg.max_tokens))
    
    num_batches = len(dataset)
    logger.info(f"Will train on {num_batches} batches")
    
    # Select training function based on configuration
    if cfg.async_config is not None:
        training_func = do_async_training
    elif cfg.stream_minibatch_config is not None:
        training_func = do_sync_training_with_stream_minibatch
    else:
        training_func = do_sync_training
    
    # Run training
    await training_func(
        start_batch=start_batch,
        end_batch=num_batches,
        num_batches=num_batches,
        cfg=cfg,
        training_client=training_client,
        service_client=service_client,
        evaluators=evaluators,
        dataset=dataset,
        ml_logger=ml_logger,
        tokenizer=tokenizer,
    )
    
    # Save final checkpoint
    if start_batch < num_batches:
        _ = await checkpoint_utils.save_checkpoint_async(
            training_client=training_client,
            name="final",
            log_path=cfg.log_path,
            kind="both",
            loop_state={"batch": num_batches},
        )
    else:
        logger.info("Training was already complete; nothing to do")
    
    # Cleanup
    ml_logger.close()
```

---

## 6. Environment Implementation Example

**File**: `/tmp/tinker-cookbook/tinker_cookbook/rl/problem_env.py`

### 6.1 Problem Environment Base Class
```python
class ProblemEnv(Env):
    def __init__(
        self,
        renderer: renderers.Renderer,
        convo_prefix: list[renderers.Message] | None = None,
        format_coef: float = 0.1,
    ):
        self.renderer = renderer
        self.convo_prefix = convo_prefix or []
        self.format_coef = format_coef
    
    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.get_stop_sequences()
    
    @abstractmethod
    def get_question(self) -> str:
        pass
    
    @abstractmethod
    def check_answer(self, sample_str: str) -> bool:
        pass
    
    @abstractmethod
    def check_format(self, sample_str: str) -> bool:
        pass
    
    @abstractmethod
    def get_reference_answer(self) -> str:
        """Return reference answer for logging."""
        pass
    
    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        convo = self.convo_prefix + [
            {"role": "user", "content": self.get_question()},
        ]
        return self.renderer.build_generation_prompt(convo), self.stop_condition
    
    async def step(self, action: Action) -> StepResult:
        message, parse_success = self.renderer.parse_response(action)
        correct_format = float(parse_success) and float(self.check_format(message["content"]))
        correct_answer = float(self.check_answer(message["content"]))
        total_reward = self.format_coef * (correct_format - 1) + correct_answer
        
        # Log the attempt
        logtree.log_text(f"Problem: {self.get_question()}")
        logtree.log_text(f"Response: {message['content']}")
        logtree.log_text(f"Reference Answer: {self.get_reference_answer()}")
        logtree.log_text(
            f"Format Valid: {'✓' if correct_format else '✗'}, "
            f"Correct: {'✓' if correct_answer else '✗'}, "
            f"Reward: {total_reward:.2f}"
        )
        
        return StepResult(
            reward=total_reward,
            episode_done=True,  # Problem-solving is single-step
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_condition,
            metrics={
                "format": correct_format,
                "correct": correct_answer,
            },
        )

@dataclass(frozen=True)
class ProblemGroupBuilder(EnvGroupBuilder):
    env_thunk: Callable[[], ProblemEnv]
    num_envs: int
    dataset_name: str = "problems"
    
    async def make_envs(self) -> Sequence[Env]:
        return [self.env_thunk() for _ in range(self.num_envs)]
    
    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        """No additional group reward for problems."""
        return [(0.0, {}) for _ in range(len(trajectory_group))]
    
    def logging_tags(self) -> list[str]:
        return [self.dataset_name]
```

### 6.2 Math Environment Concrete Implementation
**File**: `/tmp/tinker-cookbook/tinker_cookbook/recipes/math_rl/math_env.py`

```python
class MathEnv(ProblemEnv):
    def __init__(
        self,
        problem: str,
        answer: str,
        renderer: renderers.Renderer,
        convo_prefix: list[renderers.Message] | None = None,
        grader: Literal["sympy", "math_verify"] = "sympy",
        timeout: float = 1.0,
    ):
        super().__init__(renderer, convo_prefix)
        self.problem = problem
        self.answer = answer
        self.grader = grader
        self.timeout = timeout
    
    @classmethod
    def question_suffix(cls) -> str:
        return " Write your answer in \\boxed{} format."
    
    def get_question(self) -> str:
        return self.problem + self.question_suffix()
    
    def check_format(self, sample_str: str) -> bool:
        try:
            _ = extract_boxed(sample_str)
            return True
        except ValueError:
            return False
    
    def check_answer(self, sample_str: str) -> bool:
        try:
            answer = extract_boxed(sample_str)
        except ValueError:
            return False
        return safe_grade(answer, self.answer, self.grader, self.timeout)
    
    def get_reference_answer(self) -> str:
        return self.answer
```

### 6.3 Dataset Implementation
```python
class Gsm8kDataset(RLDataset):
    def __init__(
        self,
        batch_size: int,
        group_size: int,
        renderer: renderers.Renderer,
        convo_prefix: list[renderers.Message] | None = None,
        split: Literal["train", "test"] = "train",
        seed: int = 0,
    ):
        self.ds = load_dataset("openai/gsm8k", name="main", split=split)
        if split == "train":
            self.ds = self.ds.shuffle(seed=seed)
        self.batch_size = batch_size
        self.group_size = group_size if split == "train" else 1
        self.renderer = renderer
        self.convo_prefix = convo_prefix
    
    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        batch_start = index * self.batch_size
        batch_end = min((index + 1) * self.batch_size, len(self.ds))
        assert batch_start < batch_end, "Incorrect batch size"
        
        return [
            builder
            for row in self.ds.select(range(batch_start, batch_end))
            if (builder := self._make_env_group_builder(row, self.group_size)) is not None
        ]
    
    def __len__(self) -> int:
        return math.ceil(len(self.ds) / self.batch_size)
    
    def _make_env_group_builder(
        self, x: dict[str, str], group_size: int
    ) -> ProblemGroupBuilder | None:
        try:
            problem = x["question"]
            answer = extract_gsm8k_final_answer(x["answer"])
        except Exception as e:
            logger.warning(f"Failed to parse GSM8K row: {e}")
            return None
        return ProblemGroupBuilder(
            env_thunk=partial(
                MathEnv, problem, answer, self.renderer, convo_prefix=self.convo_prefix
            ),
            num_envs=group_size,
        )

@chz.chz
class Gsm8kDatasetBuilder(RLDatasetBuilder):
    batch_size: int
    model_name_for_tokenizer: str
    renderer_name: str
    group_size: int
    convo_prefix: list[renderers.Message] | None | Literal["standard"] = "standard"
    seed: int = 0
    
    async def __call__(self) -> tuple[Gsm8kDataset, Gsm8kDataset]:
        if self.convo_prefix == "standard":
            convo_prefix = MathEnv.standard_fewshot_prefix()
        else:
            convo_prefix = self.convo_prefix
        
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        
        datasets = [
            Gsm8kDataset(
                batch_size=self.batch_size,
                group_size=self.group_size,
                renderer=renderer,
                convo_prefix=convo_prefix,
                split=split,
                seed=self.seed,
            )
            for split in ("train", "test")
        ]
        return (datasets[0], datasets[1])
```

---

## 7. Training Cycle Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    RL Training Main Loop                          │
│                    (main() function)                              │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────────┐
                    │ Create Training     │
                    │ Client (LoRA)       │
                    │ Load Checkpoint     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Create Dataset &    │
                    │ Evaluators          │
                    └──────────┬──────────┘
                               │
                               ▼
            ┌──────────────────────────────────────┐
            │     Select Training Algorithm        │
            ├──────────────────────────────────────┤
            │ ┌─────────────────────────────────┐  │
            │ │  do_sync_training (default)     │  │
            │ │  - Sequential sampling/training │  │
            │ └─────────────────────────────────┘  │
            │ ┌─────────────────────────────────┐  │
            │ │  do_sync_training_with_         │  │
            │ │  stream_minibatch               │  │
            │ │  - Overlapped minibatch streams │  │
            │ └─────────────────────────────────┘  │
            │ ┌─────────────────────────────────┐  │
            │ │  do_async_training              │  │
            │ │  - Off-policy with staleness    │  │
            │ │    limits                       │  │
            │ └─────────────────────────────────┘  │
            └──────────┬───────────────────────────┘
                       │
                       ▼
         ┌─────────────────────────────────────┐
         │  for i_batch in range(num_batches): │
         └────────┬────────────────────────────┘
                  │
                  ▼
    ┌─────────────────────────────────────────┐
    │ Get batch of EnvGroupBuilders from      │
    │ dataset.get_batch(i_batch)              │
    └────────┬────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────┐
│ Parallel Rollouts (asyncio.gather)                │
├────────────────────────────────────────────────────┤
│ For each EnvGroupBuilder:                         │
│   do_group_rollout(env_group_builder, policy)     │
│   ├─ await env_group_builder.make_envs()          │
│   │  Returns Sequence[Env]                        │
│   ├─ asyncio.gather all single rollouts:          │
│   │  do_single_rollout(policy, env)               │
│   │  ├─ ob, stop = env.initial_observation()      │
│   │  ├─ while True:                               │
│   │  │  ├─ ac = policy(ob, stop)                  │
│   │  │  │  [returns tokens + logprobs]            │
│   │  │  ├─ step_result = env.step(ac)             │
│   │  │  │  [returns reward, obs, done]            │
│   │  │  ├─ Transition(ob, ac, reward, done)       │
│   │  │  ├─ if done: break                         │
│   │  │  └─ Update ob, stop from step_result       │
│   │  └─ Return Trajectory                         │
│   └─ Group rewards from compute_group_rewards()   │
│   └─ Return TrajectoryGroup                       │
└────────┬───────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│ Data Processing                         │
├────────────────────────────────────────┤
│ advantages = compute_advantages()       │
│   - Center within groups                │
│ data_D, metadata = assemble_training   │
│   - Convert trajectories to Datums      │
│   - Compute advantages per token        │
│   - Create mask for action tokens       │
└────────┬────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│ Training Step                           │
├────────────────────────────────────────┤
│ for i_substep in range(num_substeps):  │
│   Split data into minibatches           │
│   for batch in minibatches:             │
│     forward_backward(batch)             │
│       - Compute loss_fn_outputs         │
│       - Extract training logprobs       │
│     optim_step(learning_rate)           │
│       - Apply gradients                 │
│       - Update model weights            │
└────────┬────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│ Checkpoint & Sampling Client Update    │
├────────────────────────────────────────┤
│ if i_batch % save_every == 0:          │
│   Save checkpoint                       │
│   Create new sampling client            │
└────────┬────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│ Log Metrics                             │
├────────────────────────────────────────┤
│ ml_logger.log_metrics(metrics)          │
│   - Batch progress                      │
│   - Learning rate                       │
│   - Trajectory metrics                  │
│   - KL divergences                      │
└────────┬────────────────────────────────┘
         │
         ▼
    ┌────────────┐
    │ Next batch │
    └────────────┘
         │
         ▼
    ┌─────────────┐
    │ Final       │
    │ Checkpoint  │
    └─────────────┘
```

---

## 8. Key Architectural Patterns

### 8.1 Async Composition Pattern
- `asyncio.gather()` for parallel execution
- Context managers for scoped operations
- Async/await throughout for non-blocking I/O

### 8.2 Importance Sampling Loss
```
advantages = rewards - mean(rewards)  # Centered within groups
loss = -advantages * log_prob
```
Where:
- `advantages` come from trajectory rewards
- `log_prob` is the action log probability under current policy
- Advantages are masked to only apply to action tokens

### 8.3 Modular Environment Design
- `Env`: Single stateful interaction
- `EnvGroupBuilder`: Creates groups of environments
- `RLDataset`: Provides batches of environment groups
- This enables multi-agent, preference-based, and single-agent setups

### 8.4 Training Mode Selection
The main function selects between three training strategies:
1. **Synchronous** (default): Simple on-policy training
2. **Stream Minibatch**: Overlap sampling with training
3. **Async**: Off-policy with staleness limits

### 8.5 Metric Computation
- Per-transition metrics from environment
- Per-trajectory metrics from environment
- Per-group metrics from EnvGroupBuilder
- Global training metrics (KL, loss, etc.)

---

## 9. RL Loop (Simplified Example)

**File**: `/tmp/tinker-cookbook/tinker_cookbook/recipes/rl_loop.py`

```python
# Main training loop (synchronous, non-abstracted)
for batch_idx in range(start_batch, n_train_batches):
    # 1. Sample trajectories
    for question in batch_rows["question"]:
        model_input = renderer.build_generation_prompt(convo)
        for _ in range(group_size):
            sample_futures.append(
                sampling_client.sample(model_input, sampling_params)
            )
    
    # 2. Compute rewards
    for sample_future, answer in zip(sample_futures, answers):
        sampled_tokens = sample_future.result().sequences[0].tokens
        sampled_logprobs = sample_future.result().sequences[0].logprobs
        
        parsed_message, _ = renderer.parse_response(sampled_tokens)
        reward = get_reward(parsed_message["content"], answer)
        group_rewards.append(reward)
    
    # 3. Compute advantages (group-centered)
    advantages = [
        reward - (sum(group_rewards) / len(group_rewards))
        for reward in group_rewards
    ]
    
    # 4. Create training data
    for tokens, logprob, advantage in zip(group_tokens, group_logprobs, advantages):
        input_tokens = tokens[:-1]
        target_tokens = tokens[1:]
        datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(tokens=input_tokens),
            loss_fn_inputs={
                "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                "logprobs": TensorData.from_torch(torch.tensor(logprobs)),
                "advantages": TensorData.from_torch(torch.tensor(advantages)),
            },
        )
        training_datums.append(datum)
    
    # 5. Training step
    fwd_bwd_future = training_client.forward_backward(
        training_datums, loss_fn="importance_sampling"
    )
    optim_step_future = training_client.optim_step(adam_params)
    fwd_bwd_future.result()
    optim_step_future.result()
    
    # 6. Log metrics
    metrics["reward/mean"] = sum(batch_rewards) / len(batch_rewards)
    ml_logger.log_metrics(metrics, step=batch_idx)
```

---

## Summary

The tinker-cookbook architecture provides:

1. **Flexible Environment Interface**: Abstract `Env` and `EnvGroupBuilder` for various RL domains
2. **Async Trajectory Sampling**: Parallel rollout generation with logging
3. **Data Processing Pipeline**: Converts trajectories to training data with advantages
4. **Multiple Training Modes**: Sync, async off-policy, and streaming minibatch variants
5. **Scalable Training**: LoRA fine-tuning with checkpoint/resume support
6. **Comprehensive Logging**: Per-step, per-trajectory, per-group metrics
7. **Modular Design**: Dataset builders, environments, and training loops are independently configurable

The complete training cycle: **Environment creation** → **Rollout sampling** → **Data processing** → **Training step** → **Checkpoint/log** → **Repeat**.
