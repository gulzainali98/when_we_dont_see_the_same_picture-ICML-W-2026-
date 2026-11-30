# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc
import math
import os
import textwrap
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import broadcast, gather_object
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import (
    BaseImageProcessor,
    DataCollatorWithPadding,
    FeatureExtractionMixin,
    GenerationConfig,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
    TrainerControl,
    is_wandb_available,
)
from transformers.integrations import get_reporting_integration_callbacks
from transformers.trainer import DEFAULT_CALLBACKS, DEFAULT_PROGRESS_CALLBACK
from transformers.trainer_callback import CallbackHandler, ExportableState, PrinterCallback
from transformers.utils import is_peft_available, is_rich_available

from ..core import masked_mean, masked_whiten
from ..models import create_reference_model
from ..models.utils import unwrap_model_for_generation
from .ppo_config import PPOConfig
from .utils import (
    OnlineTrainerState,
    batch_generation,
    disable_dropout_in_model,
    empty_cache,
    exact_div,
    first_true_indices,
    forward,
    generate_model_card,
    get_comet_experiment_url,
    get_reward,
    log_table_to_comet_experiment,
    peft_module_casting_to_bf16,
    prepare_deepspeed,
    print_rich_table,
    selective_log_softmax,
    truncate_response,
)


if is_peft_available():
    from peft import PeftConfig, PeftModel, get_peft_model

if is_wandb_available():
    import wandb


INVALID_LOGPROB = 1.0


# taken from https://github.com/OpenLMLab/MOSS-RLHF/blob/40b91eb2f2b71b16919addede0341d2bef70825d/ppo/ppo_trainer.py#L29
# we did this we can do a single `model = accelerator.prepare(model)`
import subprocess

def print_gpu_usage():
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            encoding='utf-8'
        )
        for line in result.strip().split('\n'):
            index, name, mem_used, mem_total, util = line.split(', ')
            print(f"GPU {index} ({name}):")
            print(f"  Memory Used: {mem_used} MB")
            print(f"  Total Memory: {mem_total} MB")
            print(f"  GPU Utilization: {util}%")
            print()
    except FileNotFoundError:
        print("nvidia-smi not found. Make sure you have NVIDIA drivers installed.")
    except subprocess.CalledProcessError as e:
        print("Error occurred while calling nvidia-smi:", e)
# updated value model
class PolicyAndValueWrapper(nn.Module):
    def __init__(self, policy, value_model) -> None:
        super().__init__()
        self.policy = policy # This is agent1_model (AutoModelForCausalLMWithValueHead)
        self.passed_value_model = value_model # This can be None

        if self.passed_value_model is not None:
            # Setup for a separate value model
            self.critic_backbone_for_separate_value = getattr(self.passed_value_model, self.passed_value_model.base_model_prefix)
        else:
            # No separate value model; value will come from self.policy
            self.critic_backbone_for_separate_value = None

    def forward(self, **kwargs):
        return_dict_in_kwargs = kwargs.get('return_dict', True) # Preserve what was passed

        if self.passed_value_model is not None:
            # Logic for a separate value model
            policy_model_outputs = self.policy(**kwargs) # Get policy outputs
            
            # Ensure kwargs for critic don't conflict if they are specific
            critic_kwargs = {k: v for k, v in kwargs.items() if k not in ['output_attentions', 'output_hidden_states', 'return_dict']} 
            critic_kwargs['return_dict'] = True # Critic backbone should return dict for hidden_states
            critic_kwargs['output_hidden_states'] = True

            value_backbone_output = self.critic_backbone_for_separate_value(**critic_kwargs)
            value_prediction = self.passed_value_model.score(value_backbone_output.hidden_states[-1])
        else:
            # No separate value_model. Value comes from self.policy (AutoModelForCausalLMWithValueHead)
            # self.policy is AutoModelForCausalLMWithValueHead. It should internally call its pretrained_model
            # and then its value_head. If it's returning a tuple, its internal logic is problematic.

            # Force call to self.policy (AutoModelForCausalLMWithValueHead) ensuring it knows we want a dict for its base model call
            # and that we need hidden states for its value head.
            internal_kwargs = kwargs.copy()
            internal_kwargs['output_hidden_states'] = True # Ensure hidden_states are outputted for the value head
            internal_kwargs['return_dict'] = True      # Crucial for pretrained_model call inside AutoModelForCausalLMWithValueHead
            
            policy_outputs_object = self.policy(**internal_kwargs)


            if hasattr(policy_outputs_object, 'value') and policy_outputs_object.value is not None:
                value_prediction = policy_outputs_object.value
                # The policy_outputs_object itself can be returned as it contains logits and other things
                policy_model_outputs_for_return = policy_outputs_object
            elif isinstance(policy_outputs_object, tuple) and len(policy_outputs_object) > 0:
                # Assuming AutoModelForCausalLMWithValueHead.forward() structure when it fails to return dict:
                # It might return (logits, past_key_values, hidden_states_tuple)
                # Or (logits, value_tensor_directly) if it computed value but didn't package it.
                # The TRL AutoModelForCausalLMWithValueHead calculates value from the *last* hidden state of its pretrained_model.
                
                # Let's try to get hidden_states from the tuple if possible (often the last non-None tensor before values)
                # This is very brittle.
                # We need to ensure the underlying `self.policy.pretrained_model` is called with output_hidden_states=True.
                # The `internal_kwargs` above should have done this.

                # Re-calling pretrained_model to get hidden states reliably for value calculation: 
                # Construct kwargs for the pretrained_model call, including visual inputs
                pretrained_model_kwargs = {
                    "input_ids": kwargs.get('input_ids'),
                    "attention_mask": kwargs.get('attention_mask'),
                    "output_hidden_states": True,
                    "return_dict": True
                }
                if 'pixel_values' in kwargs:
                    pretrained_model_kwargs['pixel_values'] = kwargs['pixel_values']
                if 'image_grid_thw' in kwargs: # Qwen specific or other models
                    pretrained_model_kwargs['image_grid_thw'] = kwargs['image_grid_thw']
                # print(kwargs['pixel_values'].shape)
                # print('===============')
                # Add any other relevant kwargs that pretrained_model might need from the original kwargs

                base_model_output = self.policy.pretrained_model(**pretrained_model_kwargs)
                last_hidden_state = base_model_output.hidden_states[-1]
                # Ensure last_hidden_state is on the same device as the v_head's summary layer
                last_hidden_state = last_hidden_state.to(self.policy.v_head.summary.weight.device)
                value_prediction = self.policy.v_head(last_hidden_state).squeeze(-1)
                # print(f"[PolicyAndValueWrapper V2] Manually computed value. Shape: {value_prediction.shape}")
                
                # For policy_model_outputs_for_return, we need something with .logits
                # base_model_output should have .logits if PeftModel/base model respects return_dict=True
                if hasattr(base_model_output, 'logits'):
                    policy_model_outputs_for_return = base_model_output
                elif isinstance(policy_outputs_object[0], torch.Tensor): # Assume first element of tuple is logits
                    # Create a mock object with logits if the main call returned tuple with logits as first item
                    class MockOutput:
                        def __init__(self, logits_tensor, original_tuple):
                            self.logits = logits_tensor
                            # Carry over other parts like past_key_values if they are in the tuple
                            if len(original_tuple) > 1 and isinstance(original_tuple[1], dict):
                                self.past_key_values = original_tuple[1]
                    policy_model_outputs_for_return = MockOutput(policy_outputs_object[0], policy_outputs_object)
                    # print(f"[PolicyAndValueWrapper V2] Using mock object for policy output with logits from tuple.")
                else:
                    raise RuntimeError("[PolicyAndValueWrapper V2] Could not determine logits from policy model output.")
            else:
                raise AttributeError(
                    "[PolicyAndValueWrapper V2] The output of the policy model is neither an object with '.value' nor a recognized tuple structure."
                )

        # The trainer expects (policy_main_output_object_with_logits, value_prediction_tensor)
        return policy_model_outputs_for_return, value_prediction


# class PolicyAndValueWrapper(nn.Module):
#     def __init__(self, policy, value_model) -> None:
#         super().__init__()
#         self.policy = policy
#         self.value_model = value_model
#         self.critic_backbone = getattr(value_model, value_model.base_model_prefix)

#     def forward(self, **kwargs):
#         output = self.critic_backbone(**kwargs)
#         logits = self.value_model.score(output.hidden_states[-1])
#         return self.policy(**kwargs), logits


class PPOTrainer(Trainer):
    _tag_names = ["trl", "ppo"]

    def __init__(
        self,
        args: PPOConfig,
        processing_class: Optional[
            Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, ProcessorMixin]
        ],
        model: nn.Module,
        ref_model: Optional[nn.Module],
        reward_model: nn.Module,
        train_dataset: Dataset,
        value_model: Optional[nn.Module] = None,
        data_collator: Optional[DataCollatorWithPadding] = None,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
        # less commonly used
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        callbacks: Optional[list[TrainerCallback]] = None,
        peft_config: Optional["PeftConfig"] = None,
        custom_reward_handler_args: Optional[dict] = None,
        is_peft_model: bool = False,
    ) -> None:
        if ref_model is model:
            raise ValueError(
                "`model` and `ref_model` cannot be the same object. If you want `ref_model` to be the "
                "same as `model`, you must make a copy of it, or `None` if you use peft."
            )
        
        self.args = args
        self.processing_class = processing_class
        self.policy_model = model
        self.custom_reward_handler_args = custom_reward_handler_args

        # Define the collator if not provided
        if data_collator is None:
            data_collator = DataCollatorWithPadding(self.processing_class)

        # Handle stop token settings: update policy model's generation_config to use provided stop token
        if args.stop_token and args.stop_token_id:
            raise ValueError("You cannot set both `stop_token` and `stop_token_id`.")
        elif args.stop_token:
            if args.stop_token == "eos":
                try:
                    self.policy_model.generation_config.eos_token_id = self.stop_token_id = processing_class.tokenizer.eos_token_id
                except AttributeError:
                    self.policy_model.pretrained_model.generation_config.eos_token_id = self.stop_token_id = processing_class.tokenizer.eos_token_id
            else:
                raise ValueError(
                    f"Unknown `stop_token` {args.stop_token}. Allowed values are: `'eos'` and `None` (no stop token)."
                )
        else:
            try:
                self.policy_model.generation_config.eos_token_id = self.stop_token_id = args.stop_token_id  # None or int
            except AttributeError:
                self.policy_model.pretrained_model.generation_config.eos_token_id = self.stop_token_id = args.stop_token_id  # None or int

        # Check that the kl estimator is valid
        if self.args.kl_estimator not in {"k1", "k3"}:
            raise ValueError(
                "kl_estimator must be either 'k1' (straightforward, unbiased) or 'k3' (lower variance, unbiased, "
                "appears to be a strictly better estimator). See "
                "[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) for details."
            )

        # peft support
        if not is_peft_available() and peft_config is not None:
            raise ImportError(
                "PEFT is not installed and you passed a `peft_config` in the trainer's kwargs, please install it to use the PEFT models"
            )
        elif is_peft_available() and peft_config is not None:
            # if model is a peft model and we have a peft_confg, we merge and unload it first
            
            if isinstance(self.policy_model, PeftModel):
                self.policy_model = self.policy_model.merge_and_unload()

            # get peft model with the given config
            self.policy_model = get_peft_model(self.policy_model, peft_config)
            if args.bf16 and getattr(self.policy_model, "is_loaded_in_4bit", False):
                peft_module_casting_to_bf16(self.policy_model)
        
        # print(isinstance(self.policy_model, PeftModel))
        # hj()
        self.is_peft_model = is_peft_available() and isinstance(self.policy_model, PeftModel)
        self.model_adapter_name = args.model_adapter_name
        self.ref_adapter_name = args.ref_adapter_name
        self.is_peft_model = is_peft_model
        # print(self.is_peft_model)
        # hj()
        if ref_model:
            self.ref_model = ref_model
        elif self.is_peft_model:
            self.ref_model = None
        else:
            self.ref_model = create_reference_model(self.policy_model)

        self.reward_model = reward_model
        self.train_dataset = train_dataset
        self.train_dataset_len = len(train_dataset)
        self.value_model = value_model
        self.data_collator = data_collator
        self.eval_dataset = eval_dataset
        self.optimizer, self.lr_scheduler = optimizers
        self.optimizer_cls_and_kwargs = None  # needed for transformers >= 4.47

        #########
        # calculate various batch sizes
        #########
        if args.total_episodes is None:  # allow the users to define episodes in terms of epochs.
            args.total_episodes = int(args.num_train_epochs * self.train_dataset_len)
        accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps)
        self.accelerator = accelerator
        args.world_size = accelerator.num_processes
        args.local_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps
        args.micro_batch_size = int(args.per_device_train_batch_size * args.world_size)
        args.batch_size = int(args.local_batch_size * args.world_size)
        # print('printing batch size')
        # print(args.per_device_train_batch_size)
        # print(args.gradient_accumulation_steps)
        # print(args.batch_size,args.mini_batch_size)
        # print(args.num_mini_batches)
        # print(args.local_batch_size)
        # print(args.batch_size)
        # hj()
        args.mini_batch_size = exact_div(
            args.batch_size, args.num_mini_batches, "`batch_size` must be a multiple of `num_mini_batches`"
        )
        args.local_mini_batch_size = exact_div(
            args.local_batch_size, args.num_mini_batches, "`local_batch_size` must be a multiple of `num_mini_batches`"
        )
        if args.whiten_rewards:
            assert args.local_mini_batch_size >= 8, (
                f"Per-rank minibatch size {args.local_mini_batch_size} is insufficient for whitening"
            )
        # `per_rank_rollout_batch_size` is our `args.local_batch_size`
        # `per_rank_minibatch_size` is our `args.local_mini_batch_size`
        args.num_total_batches = math.ceil(
            args.total_episodes / args.batch_size
        )  # we may train for more than `total_episodes`
        time_tensor = torch.tensor(int(time.time()), device=accelerator.device)
        time_int = broadcast(time_tensor, 0).item()  # avoid different timestamps across processes
        args.run_name = f"{args.exp_name}__{args.seed}__{time_int}"
        self.local_seed = args.seed + accelerator.process_index * 100003  # Prime
        if args.num_sample_generations > 0:
            self.sample_generations_freq = max(1, args.num_total_batches // args.num_sample_generations)
        self.local_dataloader_batch_size = args.local_batch_size

        #########
        # setup model, optimizer, and others
        #########
        for module in [self.policy_model, self.ref_model, self.value_model, self.reward_model]:
            if module is not None:
                disable_dropout_in_model(module)
        self.model = PolicyAndValueWrapper(self.policy_model, self.value_model)
        self.model.config = self.policy_model.config  # needed for pushing to hub
        self.create_optimizer_and_scheduler(
            num_training_steps=args.num_total_batches
        )  # note that we are calling `self.lr_scheduler.step()` manually only at the batch level

        #########
        ### trainer specifics
        #########
        default_callbacks = DEFAULT_CALLBACKS + get_reporting_integration_callbacks(self.args.report_to)
        self.callbacks = default_callbacks if callbacks is None else default_callbacks + callbacks
        self.callback_handler = CallbackHandler(
            self.callbacks, self.model, self.processing_class, self.optimizer, self.lr_scheduler
        )
        self.add_callback(PrinterCallback if self.args.disable_tqdm else DEFAULT_PROGRESS_CALLBACK)
        self.control = TrainerControl()
        self.state = OnlineTrainerState(
            is_local_process_zero=self.is_local_process_zero(),
            is_world_process_zero=self.is_world_process_zero(),
            stateful_callbacks=[
                cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)
            ],
        )
        self.current_flos = 0
        self.hp_search_backend = None
        self.is_deepspeed_enabled = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None
        # Create distant repo and output directory if needed
        self.hub_model_id = None
        if self.args.push_to_hub:
            self.init_hf_repo()
        if self.args.should_save:
            os.makedirs(self.args.output_dir, exist_ok=True)

        # Add tags for models that have been loaded with the correct transformers version
        if hasattr(self.model, "add_model_tags"):
            self.model.add_model_tags(self._tag_names)

        #########
        ### setup dataloader
        #########
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.local_dataloader_batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
            drop_last=True,  # needed; otherwise the last batch will be of ragged shape
        )
        # sync random states for DataLoader(shuffle=True) before `accelerator.prepare`
        # see https://gist.github.com/vwxyzjn/2581bff1e48e185e0b85b6dfe1def79c
        torch.manual_seed(args.seed)
        self.model, self.optimizer, self.dataloader = accelerator.prepare(self.model, self.optimizer, self.dataloader)
        torch.manual_seed(self.local_seed)  # reset the local seed again

        self.eval_dataloader = DataLoader(
            self.eval_dataset,
            batch_size=args.per_device_eval_batch_size,
            collate_fn=self.data_collator,
            drop_last=True,
        )  # no need to shuffle eval dataset
        self.eval_dataloader = accelerator.prepare(self.eval_dataloader)

        if self.is_deepspeed_enabled:
            self.reward_model = prepare_deepspeed(
                self.reward_model, args.per_device_train_batch_size, args.fp16, args.bf16
            )

            if self.ref_model is None:
                if not self.is_peft_model:
                    raise ValueError("No reference model and model is not a Peft model.")
            else:
                self.ref_model = prepare_deepspeed(
                    self.ref_model, args.per_device_train_batch_size, args.fp16, args.bf16
                )
        else:
            if self.ref_model is None:
                if not self.is_peft_model:
                    raise ValueError("No reference model and model is not a Peft model.")
            else:
                self.ref_model = self.ref_model.to(self.accelerator.device)
            if self.reward_model is not None:
                self.reward_model = self.reward_model.to(self.accelerator.device)

    def get_train_dataloader(self) -> DataLoader:
        return self.dataloader

    def get_eval_dataloader(self) -> DataLoader:
        return self.eval_dataloader

    @contextmanager
    def null_ref_context(self):
        """Context manager for handling null reference model (that is, peft adapter manipulation)."""
        policy_model_to_manage_adapters = self.accelerator.unwrap_model(self.model.policy)
        
        actual_peft_model = None
        # Check if the direct policy model is PEFT or if it wraps a PEFT model (e.g., AutoModelForCausalLMWithValueHead)
        if is_peft_available():
            if isinstance(policy_model_to_manage_adapters, PeftModel):
                actual_peft_model = policy_model_to_manage_adapters
            elif hasattr(policy_model_to_manage_adapters, 'pretrained_model') and \
                 isinstance(policy_model_to_manage_adapters.pretrained_model, PeftModel):
                actual_peft_model = policy_model_to_manage_adapters.pretrained_model

        if self.is_peft_model and actual_peft_model is not None:
            if not self.ref_adapter_name:
                # If no specific ref_adapter_name, and it's a PEFT model, disable adapters for the ref context
                with actual_peft_model.disable_adapter():
                    yield
            else:
                # If ref_adapter_name is specified, switch to it and ensure restoration
                original_adapter_name = actual_peft_model.active_adapter
                try:
                    # self.accelerator.print(f"[null_ref_context] Switching to ref_adapter: {self.ref_adapter_name}")
                    actual_peft_model.set_adapter(self.ref_adapter_name)
                    yield
                finally:
                    # self.accelerator.print(f"[null_ref_context] Switching back to model_adapter: {self.model_adapter_name or original_adapter_name}")
                    actual_peft_model.set_adapter(self.model_adapter_name or original_adapter_name)
        else:
            # Not a PEFT model or PEFT model could not be identified, so use a null context
            with nullcontext():
                yield

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        backup_model = self.model
        self.model = self.model.policy  # save only the policy

        if self.is_deepspeed_enabled:
            backup_deepspeed = self.deepspeed
            self.deepspeed = self.model

        super().save_model(output_dir, _internal_call)

        self.model = backup_model

        if self.is_deepspeed_enabled:
            self.deepspeed = backup_deepspeed

    def _get_task_scores(
        self,
        query_inputs: torch.Tensor, # Original query input tensor for this segment
        generated_responses: torch.Tensor, # Generated response part tensor for this segment (postprocessed)
        processed_query_responses: torch.Tensor, # Tensor of (query + postprocessed_response) for this segment
        original_batch_data: tuple, # Full batch data: (all_query_tensors, all_extra_info)
        current_batch_segment_indices: torch.Tensor, # Indices for this segment within the original batch
        context_length: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Computes the task-specific scores for the PPO algorithm.
        This method is designed to be overridden by subclasses for custom reward logic.
        By default, it uses the self.reward_model.

        Args:
            query_inputs: The input part of the text for the current processing segment.
            generated_responses: The generated part of the text (postprocessed) for the current segment.
            processed_query_responses: Concatenation of query_inputs and generated_responses.
            original_batch_data: The tuple (all_query_tensors, all_extra_info) from collate_fn for the entire batch.
            current_batch_segment_indices: Tensor of indices that map items in this segment back to their original positions in the full batch from original_batch_data.
            context_length: The length of the query_inputs part.
            device: The torch device for the output tensor.
        """
        if self.reward_model is None:
            self.accelerator.print(
                "Warning: No reward_model provided via PPOTrainer constructor and _get_task_scores not overridden. "
                "Returning zero scores. If you are using a custom reward function, ensure it's implemented by "
                "subclassing PPOTrainer and overriding _get_task_scores."
            )
            # Ensure the shape matches the number of items in the current segment
            return torch.zeros(processed_query_responses.shape[0], device=device)

        # Default behavior: use self.reward_model and the get_reward utility
        _, scores_tensor, _ = get_reward(
            self.reward_model, 
            processed_query_responses, 
            self.processing_class.tokenizer.pad_token_id, 
            context_length
        )
        return scores_tensor.to(device)

    def train(self):
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        model = self.model
        ref_policy = self.ref_model
        reward_model = self.reward_model
        processing_class = self.processing_class
        dataloader = self.dataloader
        device = accelerator.device
        # device = torch.device('cuda:1')

        def repeat_generator():
            while True:
                yield from dataloader

        iter_dataloader = iter(repeat_generator())
        generation_config = GenerationConfig(
            max_new_tokens=args.response_length,
            temperature=(args.temperature + 1e-7),
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
        )

        accelerator.print("===training policy===")
        start_time = time.time()
        stats_shape = (args.num_ppo_epochs, args.num_mini_batches, args.gradient_accumulation_steps)
        approxkl_stats = torch.zeros(stats_shape, device=device)
        pg_clipfrac_stats = torch.zeros(stats_shape, device=device)
        pg_loss_stats = torch.zeros(stats_shape, device=device)
        vf_loss_stats = torch.zeros(stats_shape, device=device)
        vf_clipfrac_stats = torch.zeros(stats_shape, device=device)
        entropy_stats = torch.zeros(stats_shape, device=device)
        ratio_stats = torch.zeros(stats_shape, device=device)
        model.train()

        # trainer state initialization
        self.state.global_step = 0
        self.state.episode = 0
        self.state.max_steps = args.num_total_batches
        self.state.num_train_epochs = args.total_episodes / self.train_dataset_len
        # Compute absolute values for logging, eval, and save if given as ratio
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(self.state.max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        if args.eval_steps is not None:
            if args.eval_steps < 1:
                self.state.eval_steps = math.ceil(self.state.max_steps * args.eval_steps)
            else:
                self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(self.state.max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        # backward compatibility
        if self.is_deepspeed_enabled:
            self.deepspeed = self.model
            self.model_wrapped = self.model

        for update in range(1, args.num_total_batches + 1):
            self.state.episode += 1 * args.batch_size
            data = next(iter_dataloader)
            with torch.no_grad():
                queries = data[0].to(device) # queries are input_ids
                extra_info = data[1]

                # Get full batch visual features and calculate image structure params once
                batch_pixel_values = extra_info.get("pixel_values_for_generate")
                batch_image_grid_thw = extra_info.get("image_grid_thw")
                
                N_img_per_prompt = 0
                num_patches_per_image = 0
                has_batch_visual_inputs = False

                if batch_pixel_values is not None and batch_image_grid_thw is not None:
                    batch_pixel_values = batch_pixel_values.to(device)
                    batch_image_grid_thw = batch_image_grid_thw.to(device)
                    has_batch_visual_inputs = True
                    num_total_images_in_batch = batch_image_grid_thw.shape[0]
                    original_batch_size_prompts = queries.shape[0]

                    if original_batch_size_prompts > 0 and num_total_images_in_batch > 0:
                        if num_total_images_in_batch % original_batch_size_prompts == 0:
                            N_img_per_prompt = num_total_images_in_batch // original_batch_size_prompts
                        else:
                            # This case might indicate an issue with data collation or assumptions
                            self.accelerator.print(f"Warning: num_total_images_in_batch ({num_total_images_in_batch}) is not divisible by original_batch_size_prompts ({original_batch_size_prompts}). Visual features might be misaligned.")
                            has_batch_visual_inputs = False # Mark as false to avoid slicing errors

                        total_patches_in_batch = batch_pixel_values.shape[0]
                        if N_img_per_prompt > 0 and num_total_images_in_batch > 0 and total_patches_in_batch % num_total_images_in_batch == 0:
                            num_patches_per_image = total_patches_in_batch // num_total_images_in_batch
                        elif N_img_per_prompt > 0: # if N_img_per_prompt is 0, this branch won't be hit
                            self.accelerator.print(f"Warning: total_patches_in_batch ({total_patches_in_batch}) is not divisible by num_total_images_in_batch ({num_total_images_in_batch}). Visual features might be misaligned.")
                            has_batch_visual_inputs = False # Mark as false
                    else:
                        has_batch_visual_inputs = False # Not enough info or zero prompts/images
                else:
                    # One or both visual features are None
                    batch_pixel_values = None
                    batch_image_grid_thw = None

                # Prepare generate_kwargs for batch_generation (expects full batch visuals)
                generate_kwargs_for_policy = {}
                if "attention_mask" in extra_info and extra_info["attention_mask"] is not None:
                    generate_kwargs_for_policy["attention_mask"] = extra_info["attention_mask"].to(device)
                if has_batch_visual_inputs: # Pass full batch visuals if they are valid
                    generate_kwargs_for_policy["pixel_values"] = batch_pixel_values
                    generate_kwargs_for_policy["image_grid_thw"] = batch_image_grid_thw
                
                # === Debug Print Start ===
                # (Removed as per user request and successful identification of previous issue)
                # === Debug Print End ===

                context_length = queries.shape[1]
                responses = []
                postprocessed_responses = []
                logprobs = []
                ref_logprobs = []
                scores = []
                sequence_lengths = []
                values = []
                with unwrap_model_for_generation(
                    self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model:
                    # print_gpu_memory()
                    # print_gpu_usage()
                    query_responses, logitss = batch_generation(
                        unwrapped_model.policy,
                        queries,
                        args.local_rollout_forward_batch_size,
                        processing_class.tokenizer.pad_token_id,
                        generation_config,
                        **generate_kwargs_for_policy
                    )

                for i in range(0, queries.shape[0], args.local_rollout_forward_batch_size):
                    query = queries[i : i + args.local_rollout_forward_batch_size]
                    query_response = query_responses[i : i + args.local_rollout_forward_batch_size]
                    response = query_response[:, context_length:]
                    logits = logitss[i : i + args.local_rollout_forward_batch_size]
                    logprob = selective_log_softmax(logits, response)
                    del logits
                    empty_cache()

                    # --- Prepare kwargs for ref_model and value_model calls for this chunk ---
                    model_call_kwargs_for_chunk = {}
                    current_attention_mask = query_response != processing_class.tokenizer.pad_token_id
                    model_call_kwargs_for_chunk["attention_mask"] = current_attention_mask

                    if has_batch_visual_inputs and N_img_per_prompt > 0 and num_patches_per_image > 0:
                        query_slice_original_start_idx = i
                        current_chunk_num_prompts = query.shape[0]

                        pv_start = query_slice_original_start_idx * N_img_per_prompt * num_patches_per_image
                        pv_end = (query_slice_original_start_idx + current_chunk_num_prompts) * N_img_per_prompt * num_patches_per_image
                        model_call_kwargs_for_chunk["pixel_values"] = batch_pixel_values[pv_start:pv_end]
                        
                        igt_start = query_slice_original_start_idx * N_img_per_prompt
                        igt_end = (query_slice_original_start_idx + current_chunk_num_prompts) * N_img_per_prompt
                        model_call_kwargs_for_chunk["image_grid_thw"] = batch_image_grid_thw[igt_start:igt_end]
                    # --- End Prepare kwargs ---

                    # Create attention mask for the calls (already done and put in model_call_kwargs_for_chunk)
                    # attention_mask = query_response != processing_class.tokenizer.pad_token_id 
                    if ref_policy is None:
                        with self.null_ref_context(): 
                            if hasattr(model.policy, 'pretrained_model'):
                                ref_output = model.policy.pretrained_model(input_ids=query_response, return_dict=True, **model_call_kwargs_for_chunk)
                            else:
                                self.accelerator.print(f"  ERROR: model.policy has no pretrained_model but ref_policy is None and is_peft_model is likely True.")
                                ref_output = model.policy(input_ids=query_response, return_dict=True, **model_call_kwargs_for_chunk)
                    else:
                        ref_output = ref_policy(input_ids=query_response, return_dict=True, **model_call_kwargs_for_chunk)
                    
                    ref_logits = ref_output.logits[:, context_length - 1 : -1]
                    ref_logits /= args.temperature + 1e-7
                    ref_logprob = selective_log_softmax(ref_logits, response)
                    del ref_output, ref_logits
                    empty_cache()

                    # Response Processing 1. truncate response after the first occurrence of `stop_token_id`
                    postprocessed_response = response # This is just the response part, post-truncation by stop_token_id
                    if self.stop_token_id is not None:  # handle the edge case when stop_token_id exists but is 0
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.tokenizer.pad_token_id, response # response is query_response[:, context_length:]
                        )

                    # Response Processing 2. run reward model on the truncated responses
                    # Construct (query + postprocessed_response) for score calculation
                    postprocessed_query_response_for_scoring = torch.cat((query, postprocessed_response), 1)
                    sequence_length = first_true_indices(postprocessed_response == processing_class.tokenizer.pad_token_id) - 1 # Used for masking/padding later
                    
                    # Get value from value_model (or policy if AutoModelForCausalLMWithValueHead and no separate value_model)
                    # Note: self.model is PolicyAndValueWrapper. Its forward pass returns (policy_output, value_prediction)
                    # The value calculation in the original TRL PPOTrainer is a bit complex, often getting values for the whole query_response. 
                    # Here, we get `full_value` then slice it.
                    # We need to ensure our `model` (PolicyAndValueWrapper) when called with `query_response` yields appropriate value structure if value_model is None.
                    # The `get_reward` utility is used for convenience in TRL but it primarily extracts logits/values.
                    # For value, the PolicyAndValueWrapper should return the value directly if value_model is None.
                    
                    # Get value estimates
                    # model is PolicyAndValueWrapper.
                    # Its forward pass returns (policy_output_object, value_prediction_tensor)
                    # We need the value_prediction_tensor for query_response.
                    # current_attention_mask_for_value = query_response != processing_class.tokenizer.pad_token_id # Already in model_call_kwargs_for_chunk
                    
                    _, value_preds_for_query_response = model(
                        input_ids=query_response, 
                        return_dict=True, # Ensures underlying policy model (part of the wrapper) uses dicts
                        **model_call_kwargs_for_chunk # Pass sliced visuals and attention mask
                    )
                    # value_preds_for_query_response is the tensor of value predictions from the wrapper

                    current_values = value_preds_for_query_response[:, context_length - 1 : -1].squeeze(-1)

                    # === Custom Score Calculation ===
                    # `data` is the original batch from dataloader: (query_tensors_from_collate, extra_info_from_collate)
                    # `query` is the current chunk of `queries` (which is `data[0]`).
                    # `postprocessed_response` is the current chunk of generated & truncated responses.
                    # `postprocessed_query_response_for_scoring` is `query` + `postprocessed_response`.
                    current_scores = self._get_task_scores(
                        query_inputs=query,
                        generated_responses=postprocessed_response,
                        processed_query_responses=postprocessed_query_response_for_scoring, 
                        original_batch_data=data, # Pass the full data tuple from dataloader
                        current_batch_segment_indices=torch.arange(query.shape[0], device=device), # Pass indices for this segment
                        context_length=context_length, 
                        device=device
                    )
                    # === End Custom Score Calculation ===

                    responses.append(response) # response is the untruncated response part from generation
                    postprocessed_responses.append(postprocessed_response) # postprocessed_response is the truncated response part
                    logprobs.append(logprob)
                    ref_logprobs.append(ref_logprob)
                    sequence_lengths.append(sequence_length)
                    scores.append(current_scores) # Use the scores from our custom method
                    values.append(current_values)
                responses = torch.cat(responses, 0).to(device)
                postprocessed_responses = torch.cat(postprocessed_responses, 0).to(device)
                logprobs = torch.cat(logprobs, 0).to(device)
                ref_logprobs = torch.cat(ref_logprobs, 0).to(device)
                sequence_lengths = torch.cat(sequence_lengths, 0).to(device)
                scores = torch.cat(scores, 0).to(device)
                values = torch.cat(values, 0).to(device)
                # del (logprob, ref_logprob, full_value, value, score, unwrapped_model)
                # del (logprob, ref_logprob, score, unwrapped_model)
                empty_cache()
                gc.collect()

                # Response Processing 3. Filter completion. Ensure that the sample contains stop_token_id
                # Completions not passing that filter will receive a lower score.
                contain_eos_token = torch.any(postprocessed_responses == processing_class.tokenizer.eos_token_id, dim=-1)
                if self.args.missing_eos_penalty is not None:
                    scores[~contain_eos_token] -= self.args.missing_eos_penalty
                # accelerator.print(f"{scores=}, {(contain_eos_token.sum() / len(contain_eos_token))=}")

                # be very careful with `padding_mask_p1`; see https://excalidraw.com/#json=LWnzG4w2k5DjF_EOL_xPt,e2w3a-hFJ_gX5vOfeyXGTw
                response_idxs = torch.arange(responses.shape[1], device=responses.device).repeat(responses.shape[0], 1)
                padding_mask = response_idxs > sequence_lengths.unsqueeze(1)
                logprobs = torch.masked_fill(logprobs, padding_mask, INVALID_LOGPROB)
                ref_logprobs = torch.masked_fill(ref_logprobs, padding_mask, INVALID_LOGPROB)
                sequence_lengths_p1 = sequence_lengths + 1
                padding_mask_p1 = response_idxs > (sequence_lengths_p1.unsqueeze(1))
                values = torch.masked_fill(values, padding_mask_p1, 0)

                # 4. compute rewards
                # Formula used by http://joschu.net/blog/kl-approx.html for the k1 and k3 estimators
                logr = ref_logprobs - logprobs
                kl = -logr if args.kl_estimator == "k1" else (logr.exp() - 1) - logr  # Else statement is k3
                non_score_reward = -args.kl_coef * kl
                rewards = non_score_reward.clone()
                actual_start = torch.arange(rewards.size(0), device=rewards.device)
                actual_end = torch.where(sequence_lengths_p1 < rewards.size(1), sequence_lengths_p1, sequence_lengths)
                rewards[[actual_start, actual_end]] += scores

                # 5. whiten rewards
                if args.whiten_rewards:
                    rewards = masked_whiten(rewards, mask=~padding_mask_p1, shift_mean=False)
                    rewards = torch.masked_fill(rewards, padding_mask_p1, 0)

                # 6. compute advantages and returns
                lastgaelam = 0
                advantages_reversed = []
                gen_length = responses.shape[1]
                for t in reversed(range(gen_length)):
                    nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
                    delta = rewards[:, t] + args.gamma * nextvalues - values[:, t]
                    lastgaelam = delta + args.gamma * args.lam * lastgaelam
                    advantages_reversed.append(lastgaelam)
                advantages = torch.stack(advantages_reversed[::-1], axis=1)
                returns = advantages + values
                advantages = masked_whiten(advantages, ~padding_mask)
                advantages = torch.masked_fill(advantages, padding_mask, 0)
                empty_cache()

            # Do multiple epochs of PPO training, with a fresh random shuffle in each epoch
            for ppo_epoch_idx in range(args.num_ppo_epochs):
                b_inds = np.random.permutation(args.local_batch_size)
                minibatch_idx = 0
                for mini_batch_start in range(0, args.local_batch_size, args.local_mini_batch_size):
                    mini_batch_end = mini_batch_start + args.local_mini_batch_size
                    mini_batch_inds = b_inds[mini_batch_start:mini_batch_end]
                    gradient_accumulation_idx = 0
                    for micro_batch_start in range(0, args.local_mini_batch_size, args.per_device_train_batch_size):
                        with accelerator.accumulate(model):
                            micro_batch_end = micro_batch_start + args.per_device_train_batch_size
                            micro_batch_inds_in_ppo_batch = mini_batch_inds[micro_batch_start:micro_batch_end]
                            
                            mb_query_responses = query_responses[micro_batch_inds_in_ppo_batch]
                            # mb_responses and other mb_ variables are derived from mb_query_responses or full batch tensors sliced by micro_batch_inds_in_ppo_batch
                            mb_attention_mask = (mb_query_responses != processing_class.tokenizer.pad_token_id)

                            # --- Prepare visual kwargs for PPO loop model call ---
                            ppo_loop_model_kwargs = {"attention_mask": mb_attention_mask}
                            if has_batch_visual_inputs and N_img_per_prompt > 0 and num_patches_per_image > 0:
                                # Need to gather pixel_values and image_grid_thw based on micro_batch_inds_in_ppo_batch
                                current_mb_pixel_values_list = []
                                current_mb_image_grid_thw_list = []
                                for original_idx_in_full_batch in micro_batch_inds_in_ppo_batch:
                                    # original_idx_in_full_batch is an index into the `queries` tensor of the current PPO update batch
                                    pv_start_idx_mb = original_idx_in_full_batch * N_img_per_prompt * num_patches_per_image
                                    pv_end_idx_mb = pv_start_idx_mb + N_img_per_prompt * num_patches_per_image
                                    current_mb_pixel_values_list.append(batch_pixel_values[pv_start_idx_mb:pv_end_idx_mb])

                                    igt_start_idx_mb = original_idx_in_full_batch * N_img_per_prompt
                                    igt_end_idx_mb = igt_start_idx_mb + N_img_per_prompt
                                    current_mb_image_grid_thw_list.append(batch_image_grid_thw[igt_start_idx_mb:igt_end_idx_mb])
                                
                                ppo_loop_model_kwargs["pixel_values"] = torch.cat(current_mb_pixel_values_list, dim=0)
                                ppo_loop_model_kwargs["image_grid_thw"] = torch.cat(current_mb_image_grid_thw_list, dim=0)
                            # --- End PPO loop visual kwargs ---

                            mb_advantage = advantages[micro_batch_inds_in_ppo_batch]
                            mb_responses = responses[micro_batch_inds_in_ppo_batch] # ensure `responses` is from full batch, not just postprocessed
                            mb_logprobs = logprobs[micro_batch_inds_in_ppo_batch]
                            mb_return = returns[micro_batch_inds_in_ppo_batch]
                            mb_values = values[micro_batch_inds_in_ppo_batch]

                            output, vpred_temp = model(input_ids=mb_query_responses, return_dict=True, **ppo_loop_model_kwargs)
                            logits = output.logits[:, context_length - 1 : -1]
                            logits /= args.temperature + 1e-7
                            new_logprobs = selective_log_softmax(logits, mb_responses)
                            new_logprobs = torch.masked_fill(
                                new_logprobs, padding_mask[micro_batch_inds_in_ppo_batch], INVALID_LOGPROB
                            )
                            vpred = vpred_temp[:, context_length - 1 : -1].squeeze(-1)
                            vpred = vpred.to(device) # Ensure vpred is on the accelerator device
                            vpred = torch.masked_fill(vpred, padding_mask_p1[micro_batch_inds_in_ppo_batch], 0)
                            vpredclipped = torch.clamp(
                                vpred,
                                mb_values - args.cliprange_value,
                                mb_values + args.cliprange_value,
                            )
                            vf_losses1 = torch.square(vpred - mb_return)
                            vf_losses2 = torch.square(vpredclipped - mb_return)
                            vf_loss_max = torch.max(vf_losses1, vf_losses2)
                            vf_loss = 0.5 * masked_mean(vf_loss_max, ~padding_mask_p1[micro_batch_inds_in_ppo_batch])
                            vf_clipfrac = masked_mean(
                                (vf_losses2 > vf_losses1).float(), ~padding_mask_p1[micro_batch_inds_in_ppo_batch]
                            )
                            logprobs_diff = new_logprobs - mb_logprobs
                            ratio = torch.exp(logprobs_diff)
                            pg_losses = -mb_advantage * ratio
                            pg_losses2 = -mb_advantage * torch.clamp(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
                            pg_loss_max = torch.max(pg_losses, pg_losses2)
                            pg_loss = masked_mean(pg_loss_max, ~padding_mask[micro_batch_inds_in_ppo_batch])
                            loss = pg_loss + args.vf_coef * vf_loss
                            accelerator.backward(loss)
                            optimizer.step()
                            optimizer.zero_grad()
                            with torch.no_grad():
                                pg_clipfrac = masked_mean(
                                    (pg_losses2 > pg_losses).float(), ~padding_mask[micro_batch_inds_in_ppo_batch]
                                )
                                prob_dist = torch.nn.functional.softmax(logits, dim=-1)
                                entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)
                                approxkl = 0.5 * (logprobs_diff**2).mean()
                                approxkl_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = approxkl
                                pg_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = (
                                    pg_clipfrac
                                )
                                pg_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = pg_loss
                                vf_loss_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = vf_loss
                                vf_clipfrac_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = (
                                    vf_clipfrac
                                )
                                entropy_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = entropy.mean()
                                ratio_stats[ppo_epoch_idx, minibatch_idx, gradient_accumulation_idx] = ratio.mean()
                        gradient_accumulation_idx += 1
                    minibatch_idx += 1
                    # del everything and empty cache
                    # fmt: off
                    del (
                        output, vpred_temp, logits, new_logprobs, vpred, vpredclipped,
                        vf_losses1, vf_losses2, vf_loss, vf_clipfrac, logprobs_diff, ratio, pg_losses, pg_losses2, pg_loss_max,
                        pg_loss, loss, pg_clipfrac, prob_dist, entropy, approxkl, mb_return,
                        mb_advantage, mb_values, mb_responses, mb_query_responses, mb_logprobs,
                    )
                    # fmt: on
                    empty_cache()
            with torch.no_grad():
                mean_kl = kl.sum(1).mean()
                mean_entropy = (-logprobs).sum(1).mean()
                mean_non_score_reward = non_score_reward.sum(1).mean()
                rlhf_reward = mean_non_score_reward + scores.mean()
                eps = int(self.state.episode / (time.time() - start_time))
                metrics = {}
                metrics["eps"] = eps
                metrics["objective/kl"] = self.accelerator.gather_for_metrics(mean_kl).mean().item()
                metrics["objective/entropy"] = self.accelerator.gather_for_metrics(mean_entropy).mean().item()
                metrics["objective/non_score_reward"] = (
                    self.accelerator.gather_for_metrics(mean_non_score_reward).mean().item()
                )
                metrics["objective/rlhf_reward"] = self.accelerator.gather_for_metrics(rlhf_reward).mean().item()
                metrics["objective/scores"] = self.accelerator.gather_for_metrics(scores.mean()).mean().item()
                metrics["policy/approxkl_avg"] = self.accelerator.gather_for_metrics(approxkl_stats).mean().item()
                metrics["policy/clipfrac_avg"] = self.accelerator.gather_for_metrics(pg_clipfrac_stats).mean().item()
                metrics["loss/policy_avg"] = self.accelerator.gather_for_metrics(pg_loss_stats).mean().item()
                metrics["loss/value_avg"] = self.accelerator.gather_for_metrics(vf_loss_stats).mean().item()
                metrics["val/clipfrac_avg"] = self.accelerator.gather_for_metrics(vf_clipfrac_stats).mean().item()
                metrics["policy/entropy_avg"] = self.accelerator.gather_for_metrics(entropy_stats).mean().item()
                metrics["val/ratio"] = self.accelerator.gather_for_metrics(ratio_stats).mean().item()
                metrics["val/ratio_var"] = self.accelerator.gather_for_metrics(ratio_stats).var().item()
                metrics["val/num_eos_tokens"] = (responses == processing_class.tokenizer.eos_token_id).sum().item()
                metrics["lr"] = self.lr_scheduler.get_last_lr()[0]
                metrics["episode"] = self.state.episode
                self.state.epoch = self.state.episode / self.train_dataset_len  # used by self.log
                self.state.global_step += 1
                self.log(metrics)

            self.lr_scheduler.step()
            self.control = self.callback_handler.on_step_end(args, self.state, self.control)
            if self.control.should_save:
                self._save_checkpoint(model, trial=None)
                self.control = self.callback_handler.on_save(self.args, self.state, self.control)
            del kl, mean_kl, mean_entropy, mean_non_score_reward, scores, metrics, non_score_reward
            empty_cache()
            gc.collect()

            if args.num_sample_generations > 0 and (update - 1) % self.sample_generations_freq == 0:
                self.generate_completions(sampling=True)
                empty_cache()
            del (
                query_responses,
                responses,
                postprocessed_responses,
                logprobs,
                ref_logprobs,
                values,
                sequence_lengths,
                contain_eos_token,
                sequence_lengths_p1,
                response_idxs,
                padding_mask,
                padding_mask_p1,
                rewards,
                actual_start,
                actual_end,
                advantages,
                returns,
            )
            empty_cache()

        # HF trainer specifics
        self.control = self.callback_handler.on_train_end(args, self.state, self.control)
        if self.control.should_save:
            self._save_checkpoint(model, trial=None, metrics=None)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)

    def generate_completions(self, sampling: bool = False):
        args = self.args
        processing_class = self.processing_class
        generation_config = GenerationConfig(
            max_new_tokens=self.args.response_length,
            temperature=(0.01 + 1e-7),
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
        )

        table = defaultdict(list)
        with unwrap_model_for_generation(
            self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
        ) as unwrapped_model:
            for batch in self.eval_dataloader:
                query = batch[0]
                with torch.no_grad():
                    context_length = query.shape[1]
                    query_response, _ = batch_generation(
                        unwrapped_model.policy,
                        query,
                        query.shape[0],
                        processing_class.tokenizer.pad_token_id,
                        generation_config,
                    )
                    response = query_response[:, context_length:]
                    postprocessed_response = response
                    if self.stop_token_id is not None:  # handle the edge case when stop_token_id exists but is 0
                        postprocessed_response = truncate_response(
                            self.stop_token_id, processing_class.tokenizer.pad_token_id, response
                        )
                    table["query"].extend(
                        gather_object(processing_class.batch_decode(query, skip_special_tokens=True))
                    )
                    table["model response"].extend(
                        gather_object(processing_class.batch_decode(postprocessed_response))
                    )

                    postprocessed_query_response = torch.cat((query, postprocessed_response), 1)
                    _, score, _ = get_reward(
                        self.reward_model, postprocessed_query_response, processing_class.tokenizer.pad_token_id, context_length
                    )
                    table["score"].extend(self.accelerator.gather_for_metrics(score).float().cpu().numpy())

                if sampling:
                    break
        df = pd.DataFrame(table)

        if self.accelerator.is_main_process:
            if is_rich_available():
                print_rich_table(df.iloc[0 : 0 + 5])
            if "wandb" in args.report_to:
                import wandb

                if wandb.run is not None:
                    wandb.log({"completions": wandb.Table(dataframe=df)})

            if "comet_ml" in args.report_to:
                log_table_to_comet_experiment(
                    name="completions.csv",
                    table=df,
                )

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent("""\
        @article{mziegler2019fine-tuning,
            title        = {{Fine-Tuning Language Models from Human Preferences}},
            author       = {Daniel M. Ziegler and Nisan Stiennon and Jeffrey Wu and Tom B. Brown and Alec Radford and Dario Amodei and Paul F. Christiano and Geoffrey Irving},
            year         = 2019,
            eprint       = {arXiv:1909.08593}
        }""")

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="PPO",
            trainer_citation=citation,
            paper_title="Fine-Tuning Language Models from Human Preferences",
            paper_id="1909.08593",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
