import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from PIL import Image, ImageFilter, ImageOps, ImageDraw
import random
from transformers import AutoTokenizer, AutoProcessor, BitsAndBytesConfig, AutoConfig, AutoModelForCausalLM, GenerationConfig
from trl import PPOConfig # PPOTrainer will be our custom one
from trl.trainer.ppo_trainer import PPOTrainer # Import base class to subclass
from trl.trainer.grpo_trainer import GRPOTrainer
from trl.trainer.grpo_config import GRPOConfig
from trl.models import AutoModelForCausalLMWithValueHead
from torchvision.transforms.functional import to_pil_image # For converting back if needed
import numpy as np
import os
import json
from pathlib import Path # For scene_image_dataset.py
from dataset.scene_image_dataset import SceneImageDataset
from dataset.communicate import get_distortion_function, extract_rgb_alpha, reattach_alpha, simulate_grayscale, simulate_blur, simulate_central_scotoma, AdaptiveCommunicationDataset
from dataset.collate_ppo import collate_fn
import argparse
from datetime import datetime # For wandb_run_name default
import functools # Added for functools.partial
from transformers import (
    BaseImageProcessor,
    DataCollator, # Added DataCollator for type hint
    FeatureExtractionMixin,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
    TrainerControl,
    is_wandb_available,
)
# TRL utility imports needed for overridden generate_completions
from collections import defaultdict # Already used elsewhere, but good to confirm
import pandas as pd # Already used elsewhere, but good to confirm
from accelerate.utils import gather_object, gather # Import gather_object directly from accelerate
from trl.trainer.utils import (
    print_rich_table, 
    log_table_to_comet_experiment, 
    is_rich_available, 
    truncate_response, 
    batch_generation,
    pad
)
from trl.models.utils import unwrap_model_for_generation
from typing import TYPE_CHECKING, Any, Callable, Optional, Union, Dict, Tuple, List
from models.actor import Actor # Added import for your Actor class
from torch.nn.utils.rnn import pad_sequence
from transformers.utils import is_peft_available # Corrected import
from peft import PeftModel # Added import for PeftModel
import warnings
import torch.amp as amp
from contextlib import nullcontext
import copy # Add this import at the top of the file
from transformers.trainer_utils import EvalLoopOutput # Added for custom evaluation_loop
from tqdm.auto import tqdm # Added for progress bar in custom evaluation_loop
from trl.extras.profiling import profiling_decorator
from trainers.utils import get_agent2_reward_grpo as get_agent2_reward

def nanstd(tensor: torch.Tensor) -> torch.Tensor:
    variance = torch.nanmean((tensor - torch.nanmean(tensor, keepdim=True)) ** 2)
    count = torch.sum(~torch.isnan(tensor))
    variance *= count / (count - 1)
    return torch.sqrt(variance)

def split_tensor_dict(
    tensor_dict: dict[str, Optional[torch.Tensor]], num_chunks: int
) -> list[dict[str, Optional[torch.Tensor]]]:
    first_tensor = next(tensor for tensor in tensor_dict.values() if tensor is not None)
    chunk_size = first_tensor.shape[0] // num_chunks
    return [
        {
            key: tensor[i * chunk_size : (i + 1) * chunk_size] if tensor is not None else None
            for key, tensor in tensor_dict.items()
        }
        for i in range(num_chunks)
    ]

def shuffle_tensor_dict(tensor_dict: dict[str, Optional[torch.Tensor]]) -> dict[str, Optional[torch.Tensor]]:
    first_tensor = next(tensor for tensor in tensor_dict.values() if tensor is not None)
    batch_size = first_tensor.shape[0]
    permutation = torch.randperm(batch_size)
    return {key: tensor[permutation] if tensor is not None else None for key, tensor in tensor_dict.items()}


# Helper function (similar to get_agent2_reward_for_ppo from train_ppo.py)
# This will be called inside the trainer.
# def get_agent2_reward(
#     agent1_generated_text: str,
#     agent2_image_A_pil: Image.Image,
#     agent2_image_B_pil: Image.Image,
#     agent2_correct_choice_is_A: bool,
#     agent2_components: dict,
#     device_for_eval: torch.device, # Device for agent2 model and inputs
#     is_eureka_model: bool = False
# ) -> float: # Returns 1.0 if Agent 2 was correct, 0.0 otherwise
#     description_for_agent2 = agent1_generated_text
#     if is_eureka_model:
#         try:
#             # Step 1: Find content within <answer> tags
#             answer_start_tag = "<answer>"
#             answer_end_tag = "</answer>"
#             start_index = agent1_generated_text.find(answer_start_tag)
#             end_index = agent1_generated_text.find(answer_end_tag)

#             if start_index == -1 or end_index <= start_index:
#                 return 0.0 # <answer> tags not found or in wrong order

#             answer_content = agent1_generated_text[start_index + len(answer_start_tag):end_index].strip()
            
#             # Step 2: Find content within \boxed{} inside the answer
#             boxed_start_tag = "\\boxed{"
#             boxed_start_index = answer_content.find(boxed_start_tag)

#             if boxed_start_index == -1:
#                 return 0.0 # \boxed{ not found inside <answer>

#             boxed_content_start = boxed_start_index + len(boxed_start_tag)
            
#             # Find the matching closing brace for \boxed{...}
#             brace_level = 1
#             boxed_end_index = -1
#             for i in range(boxed_content_start, len(answer_content)):
#                 if answer_content[i] == '{':
#                     brace_level += 1
#                 elif answer_content[i] == '}':
#                     brace_level -= 1
#                     if brace_level == 0:
#                         boxed_end_index = i
#                         break
            
#             if boxed_end_index == -1:
#                 return 0.0 # Matching closing brace for \boxed not found

#             # We have correct format, now extract the content for Agent 2
#             boxed_content = answer_content[boxed_content_start:boxed_end_index].strip()

#             # Step 3: Find content within \text{...} inside the boxed content
#             text_start_tag = "\\text{"
#             if boxed_content.startswith(text_start_tag) and boxed_content.endswith("}"):
#                 # Extract the final description
#                 description_for_agent2 = boxed_content[len(text_start_tag):-1].strip()
#             else:
#                 # \text{} format is incorrect
#                 return 0.0

#         except Exception:
#             # Any parsing error results in 0 reward
#             return 0.0

#     if not description_for_agent2.strip():
#         return 0.0 # Treat empty or whitespace-only generation/extraction as incorrect
#     # print('--------------------------------')
#     # print(description_for_agent2)
#     # print('$$$$$$$$$$$$$$$$$$')
#     # hj()
#     agent2_model = agent2_components["model"]
#     agent2_processor = agent2_components["processor"]
#     agent2_tokenizer = agent2_components["tokenizer"]
#     agent2_generation_kwargs = agent2_components["generation_kwargs"]
#     # agent2_generation_kwargs['max_new_tokens'] = 100
#     # agent2_generation_kwargs['do_sample'] = False
#       # eval_device_for_agent2 = agent2_components["eval_device"] # Already passed as device_for_eval
#     messages_for_agent2 = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image", "image": agent2_image_A_pil},
#                 {"type": "image", "image": agent2_image_B_pil},
#                 {
#                     "type": "text",
#                     "text": f"""Given the description of the image below, choose which image the description refers to. Please only choose the answer from the options provided. You have to choose one of the options. \n\n Given the description choose which image this description refers to. \n\n "{description_for_agent2}". \n Does this description refer to 'Image 1' (First Image) or 'Image 2' (Second Image)? \nASSISTANT:"""
#                 }
#             ]
#         }
#     ]
#                     # "text": f"""Please solve the mutliple choice question. Please do not describe the image or reasoning. Only choose from the options given below. \n\n Given the description, choose which image this description refers to. \n Answer with only "a" or "b". Choose from the options provided.\n\n (a) image 1 (First Image) (b) image 2 (Second Image)"""
# #
#     prompt_text_for_agent2 = agent2_processor.apply_chat_template(
#         messages_for_agent2,
#         tokenize=False,
#         add_generation_prompt=True
#     )
#     inputs_agent2 = agent2_processor(
#         text=[prompt_text_for_agent2],
#         images=[agent2_image_A_pil, agent2_image_B_pil],
#         return_tensors="pt", padding="longest", truncation=True, max_length=1024 # Max length for processor
#     ).to(device_for_eval)

#     # --- Debug: Decode the full input to Agent 2 after processor.apply_chat_template ---
#     processed_prompt_text_for_agent2_decoded = agent2_tokenizer.decode(inputs_agent2["input_ids"][0], skip_special_tokens=False)
#     # --- End Debug ---

#     with torch.no_grad():
#         gen_inputs_agent2 = {"input_ids": inputs_agent2["input_ids"], "attention_mask": inputs_agent2.get("attention_mask")}
#         if "pixel_values" in inputs_agent2 and inputs_agent2["pixel_values"] is not None:
#             gen_inputs_agent2["pixel_values"] = inputs_agent2["pixel_values"]
#         # else: # This else branch would cause a premature return if pixel_values were missing, which isn't what we want for debugging generation
#             # return False # Should not return here if the goal is to debug generation

#         if 'image_grid_thw' in inputs_agent2: # Qwen specific
#              gen_inputs_agent2["image_grid_thw"] = inputs_agent2['image_grid_thw']

#         # --- Start New Debug Prints ---

#         # Create a new GenerationConfig object for modification
#         current_agent2_gen_config = copy.deepcopy(agent2_generation_kwargs) # agent2_generation_kwargs is from constructor

#         # Ensure max_new_tokens is sufficient for a choice, and not overly large if input is already near max model length
#         # The processor above already truncated input to 512. Model's absolute max length might be e.g. 2048 or 4096.
#         # We are setting max_NEW_tokens.
#         # current_agent2_gen_config.max_new_tokens = max(getattr(current_agent2_gen_config, 'max_new_tokens', 10), 10)
#         current_agent2_gen_config.max_new_tokens = 100


#         # --- End New Debug Prints ---

#         agent2_response_ids = agent2_model.generate(**gen_inputs_agent2, generation_config=current_agent2_gen_config)
#     agent2_prompt_len = inputs_agent2["input_ids"].shape[1]
#     # --- Start New Debug Prints for Output ---
#     num_generated_tokens = agent2_response_ids.shape[1] - agent2_prompt_len

#     agent2_generated_part_ids = agent2_response_ids[0][agent2_prompt_len:]
#     agent2_choice_text = agent2_tokenizer.decode(agent2_generated_part_ids, skip_special_tokens=True).strip().lower()
#     agent2_made_correct_choice = False
#     if "image 1" in agent2_choice_text.lower() and "image 2" not in agent2_choice_text.lower():
#         if agent2_correct_choice_is_A: agent2_made_correct_choice = True
#     elif "image 2" in agent2_choice_text.lower() and "image 1" not in agent2_choice_text.lower():
#         if not agent2_correct_choice_is_A: agent2_made_correct_choice = True
#     # print(agent2_choice_text)
#     # print(agent2_correct_choice_is_A)
#     # print(agent2_made_correct_choice)
#     # print('--------------------------------')
#     return 1.0 if agent2_made_correct_choice else 0.0

class CustomGRPOTrainer(GRPOTrainer):
    def __init__(self,
                 model: Union[nn.Module, str] = None,
                 args: GRPOConfig = None,
                 train_dataset: Optional[Dataset] = None,
                 eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
                 processing_class: Optional[
                     Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, ProcessorMixin]
                 ] = None,
                 data_collator: Optional[DataCollator] = None,
                 peft_config: Optional["PeftConfig"] = None,
                 # Custom args
                  # Custom args for CustomKTOTrainer:
                 # is_peft_model is handled by KTOTrainer based on model type and peft_config
                 # custom generation args
                 gen_temperature: float = 0.7, # Single temperature for generation
                 gen_top_k: float = 0.0,
                 gen_top_p: float = 1.0,
                 gen_repetition_penalty: float = 1.0, # Default to 1.0 (no penalty)
                 agent2_components: Dict[str, Any] = None,
                 eval_device_for_agent2: Optional[torch.device] = None,
                 get_logit_reward: bool = False,
                 stochastic_reward: bool = False,
                 **other_grpo_trainer_kwargs):

        # Store custom components first
        self.agent2_components = agent2_components
        self.eval_device_for_agent2 = eval_device_for_agent2
        self.get_logit_reward = get_logit_reward
        self.stochastic_reward = stochastic_reward
        if hasattr(model, 'generation_config'):
            
            model.generation_config.max_new_tokens = 512
            model.generation_config.do_sample = True
            model.generation_config.temperature = gen_temperature
            model.generation_config.top_p = gen_top_p
            model.generation_config.top_k = gen_top_k
        else:
            print("Model does not have a `generation_config` attribute.")
        # Define the reward function for GRPOTrainer.
        # This function will be passed to the super().__init__.
        # It relies on self.agent2_components and self.eval_device_for_agent2.
        def reward_function(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
            rewards = []
            image_A_list = kwargs.get("image_A", [])
            image_B_list = kwargs.get("image_B", [])
            correct_choice_list = kwargs.get("agent2_correct_choice_is_A", [])

            # Check if the model is the special Eureka model
            is_eureka = hasattr(self.model, 'config') and self.model.config._name_or_path == 'FanqingM/MM-Eureka-Qwen-7B'
            is_visionary = hasattr(self.model, 'config') and self.model.config._name_or_path == 'maifoundations/Visionary-R1'
            # print(len(image_A_list), len(image_B_list), len(correct_choice_list), len(completions))
            # print(correct_choice_list)
            # print('========================================')
            for i in range(len(completions)):
                if i < len(image_A_list):
                    reward = get_agent2_reward(
                        agent1_generated_text=completions[i],
                        agent2_image_A_pil=image_A_list[i],
                        agent2_image_B_pil=image_B_list[i],
                        agent2_correct_choice_is_A=correct_choice_list[i],
                        agent2_components=self.agent2_components,
                        device_for_eval=self.eval_device_for_agent2,
                        is_eureka_model=is_eureka,
                        is_visionary = is_visionary,
                        get_logit_reward=self.get_logit_reward,
                        get_stochastic_reward=self.stochastic_reward,
                    )
                    rewards.append(reward)
                else:
                    rewards.append(0.0)
            return rewards

        # Call super().__init__
        super().__init__(
            model=model,
            reward_funcs=[reward_function],
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            data_collator=data_collator,
            peft_config=peft_config,
            **other_grpo_trainer_kwargs,
        )

        # GRPOTrainer's __init__ doesn't accept a data_collator, but we need it for our custom batching.
        # We override it here after the parent class is initialized.
        if data_collator is not None:
            self.data_collator = data_collator

        # Refine agent2 device after accelerator is initialized in super()
        if eval_device_for_agent2 is None:
            self.eval_device_for_agent2 = self.accelerator.device
        
        # Move agent2_model to its designated device
        if self.agent2_components and isinstance(self.agent2_components.get("model"), nn.Module):
            self.agent2_components["model"].to(self.eval_device_for_agent2)

        # Aux loss logic, kept from previous implementation
        self.aux_loss_enabled = getattr(self.model.config, "output_router_logits", False)
        self.aux_loss_coef = getattr(self.model.config, "router_aux_loss_coef", 0.0)
        
        # `input_require_grads` logic, for full fine-tuning without PEFT
        is_model_peft_after_grpo_setup = is_peft_available() and isinstance(self.model, PeftModel)
        if not is_model_peft_after_grpo_setup and not getattr(self.args, "gradient_checkpointing", False):
            if self.accelerator.is_main_process:
                self.accelerator.print("CustomGRPOTrainer: Attempting to enable gradients for all model parameters for full fine-tuning.")
            for param in self.model.parameters():
                param.requires_grad = True

    @profiling_decorator
    def _prepare_inputs(
        self, batch: Union[Tuple[torch.Tensor, Dict[str, Any]], Dict[str, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        mode = "train" if self.model.training else "eval"
        if mode == "train":
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                generation_batch = self._generate_and_score_completions(batch)
                generation_batch = shuffle_tensor_dict(generation_batch)
                self._buffered_inputs = split_tensor_dict(generation_batch, self.args.steps_per_generation)
            
            inputs_for_loss = self._buffered_inputs[self._step % self.args.steps_per_generation]
            self._step += 1
            return inputs_for_loss
        else:
            return self._generate_and_score_completions(batch)

    def _generate_and_score_completions(
        self, batch: Union[Tuple[torch.Tensor, Dict[str, Any]], Dict[str, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        # The batch format from the dataloader is a tuple (query_tensors, extra_info).
        # We handle this custom format here.
        query_tensors, extra_info = batch
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # If query_tensors is a dict (e.g., {'input_ids': tensor}), extract the tensor.
        # This handles cases where the data might be wrapped unexpectedly.
        if isinstance(query_tensors, dict):
            prompt_ids = query_tensors['input_ids'].to(device)
        else:
            prompt_ids = query_tensors.to(device)
        
        tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)
        prompt_text = tokenizer.batch_decode(prompt_ids, skip_special_tokens=True)
        # print(prompt_text)
        # print('--------------------------------')
        # hj()
        generation_inputs = {
            "input_ids": prompt_ids,
            "attention_mask": (prompt_ids != tokenizer.pad_token_id).long().to(device)
        }
        if "pixel_values_for_generate" in extra_info and extra_info["pixel_values_for_generate"] is not None:
            generation_inputs["pixel_values"] = extra_info["pixel_values_for_generate"].to(device)
        if "image_grid_thw" in extra_info and extra_info["image_grid_thw"] is not None:
            generation_inputs["image_grid_thw"] = extra_info["image_grid_thw"].to(device)
        
        with unwrap_model_for_generation(
            self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
        ) as unwrapped_model:
            with (
                FSDP.summon_full_params(self.model_wrapped, recurse=False)
                if self.is_fsdp_enabled
                else nullcontext()
            ):
                prompt_completion_ids = unwrapped_model.generate(
                    **generation_inputs,
                    generation_config=self.generation_config
                )
        
        prompt_length = prompt_ids.size(1)
        prompt_mask = generation_inputs["attention_mask"]
        completion_ids = prompt_completion_ids[:, prompt_length:]

        is_eos = completion_ids == tokenizer.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        if self.args.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()
        
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size

        with torch.no_grad():
            if self.num_iterations > 1 or self.args.steps_per_generation > self.args.gradient_accumulation_steps:
                old_per_token_logps = self._get_per_token_logps(
                    self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size
                )
            else:
                old_per_token_logps = None

        completions_text = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        
        rewards_per_func = torch.zeros(len(prompt_ids), len(self.reward_funcs), device=device)
        for i, reward_func in enumerate(self.reward_funcs):
            reward_kwargs = {
                "image_A": extra_info["agent2_image_A_pil"],
                "image_B": extra_info["agent2_image_B_pil"],
                "agent2_correct_choice_is_A": extra_info["agent2_correct_choice_is_A"]
            }
            output_reward_func = reward_func(prompts=None, completions=completions_text, **reward_kwargs)
            output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
            rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.args.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        process_slice = slice(
            self.accelerator.process_index * len(prompt_ids),
            (self.accelerator.process_index + 1) * len(prompt_ids),
        )
        advantages = advantages[process_slice]
        
        # Local batch is B = prompts on this process. The sampler repeats each
        # prompt num_generations times; TRL only requires the global batch
        # (processes x per-device batch x accumulation steps) to be divisible by
        # num_generations, not B itself. advantages were gathered across
        # processes and sliced back, so they line up with these local rows.
        return {
            "prompt_ids": prompt_ids,              # (B, prompt_len)
            "prompt_mask": prompt_mask,            # (B, prompt_len), 1 = token
            "completion_ids": completion_ids,      # (B, completion_len)
            "completion_mask": completion_mask,    # (B, completion_len), 1 through the first eos
            "advantages": advantages,              # (B,), reward minus the group mean, divided by the group std when scale_rewards (default True)
            "old_per_token_logps": old_per_token_logps,  # (B, completion_len) or None
        }

    def _save_checkpoint(self, model, trial):
        # Call the superclass's method to save the model and other standard files
        super()._save_checkpoint(model, trial)
        checkpoint_folder = os.path.join(self.args.output_dir, f"checkpoint-{self.state.global_step}")
        if self.accelerator.is_main_process:
            # Save processor and tokenizer
            if self.processing_class:
                try:
                    self.processing_class.save_pretrained(checkpoint_folder)
                    self.accelerator.print(f"Agent 1 processor and tokenizer saved to {checkpoint_folder}")
                except Exception as e:
                    self.accelerator.print(f"Error saving Agent 1 processor/tokenizer: {e}")
            else:
                self.accelerator.print("Warning: self.processing_class not found, cannot save tokenizer/processor.")

            # Save LoRA adapters if the model is a PEFT model
            # The `model` argument to _save_checkpoint is self.model_wrapped, which is PolicyAndValueWrapper.
            # The actual policy model is self.model.policy (AutoModelForCausalLMWithValueHead).
            actual_policy_model = self.accelerator.unwrap_model(self.model) 
            peft_model_to_save = None

            # if is_peft_available(): # from transformers.utils import is_peft_available
            from peft import PeftModel
            if isinstance(actual_policy_model, PeftModel):
                peft_model_to_save = actual_policy_model
            elif hasattr(actual_policy_model, 'pretrained_model') and isinstance(actual_policy_model.pretrained_model, PeftModel):
                peft_model_to_save = actual_policy_model.pretrained_model
            
            if peft_model_to_save:
                try:
                    peft_model_to_save.save_pretrained(checkpoint_folder)
                    self.accelerator.print(f"LoRA adapters saved to {checkpoint_folder}")
                except Exception as e:
                    self.accelerator.print(f"Error saving LoRA adapters: {e}")
            elif self.is_peft_model: # is_peft_model is passed to PPOTrainer constructor
                 self.accelerator.print("Warning: Model is marked as PEFT, but could not find PeftModel instance to save adapters.")

    def evaluation_loop(
        self,
        dataloader: DataLoader,
        description: str,
        prediction_loss_only: Optional[bool] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> EvalLoopOutput:
        """
        Custom evaluation loop for CustomGRPOTrainer.
        Generates completions for the eval set and calculates accuracy based on Agent 2's choice.
        """
        model = self.accelerator.unwrap_model(self.model)
        model.eval()

        self.callback_handler.eval_dataloader = dataloader
        total_correct_predictions = 0
        total_predictions = 0
        text_lengths = []
        
        # Check if a generation config is already present, otherwise create one
        if self.generation_config is None:
            tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)
            self.generation_config = GenerationConfig(
                max_new_tokens=self.args.max_completion_length,
                do_sample=True, # Use sampling for generation
                temperature=self.args.temperature,
                top_p=self.args.top_p,
                top_k=self.args.top_k,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for step, batch in enumerate(tqdm(dataloader, desc=description)):
            query_tensors, extra_info_dict = batch
            
            generation_inputs = {"input_ids": query_tensors}
            if "pixel_values_for_generate" in extra_info_dict and extra_info_dict["pixel_values_for_generate"] is not None:
                generation_inputs["pixel_values"] = extra_info_dict["pixel_values_for_generate"]
            if "image_grid_thw" in extra_info_dict and extra_info_dict["image_grid_thw"] is not None:
                generation_inputs["image_grid_thw"] = extra_info_dict["image_grid_thw"]

            if not hasattr(model, "hf_device_map"):
                device = self.accelerator.device
                for k, v in generation_inputs.items():
                    if isinstance(v, torch.Tensor):
                        generation_inputs[k] = v.to(device)

            with torch.no_grad():
                generated_responses_ids_full = model.generate(
                    **generation_inputs,
                    generation_config=self.generation_config
                )

            prompt_len = query_tensors.shape[1]
            generated_responses_ids = generated_responses_ids_full[:, prompt_len:]
            completions_text = self.tokenizer.batch_decode(generated_responses_ids, skip_special_tokens=True)

            is_eureka = hasattr(model, 'config') and model.config._name_or_path == 'FanqingM/MM-Eureka-Qwen-7B'

            for i in range(len(completions_text)):
                text_lengths.append(len(completions_text[i]))
                
                reward = get_agent2_reward(
                    agent1_generated_text=completions_text[i],
                    agent2_image_A_pil=extra_info_dict["agent2_image_A_pil"][i],
                    agent2_image_B_pil=extra_info_dict["agent2_image_B_pil"][i],
                    agent2_correct_choice_is_A=extra_info_dict["agent2_correct_choice_is_A"][i],
                    agent2_components=self.agent2_components,
                    device_for_eval=self.eval_device_for_agent2,
                    is_eureka_model=is_eureka
                )
                
                if reward == 1.0:
                    total_correct_predictions += 1
                total_predictions += 1
            
            if hasattr(self, 'control') and hasattr(self.callback_handler, 'on_prediction_step'):
                self.control = self.callback_handler.on_prediction_step(self.args, self.state, self.control)

        accuracy = (total_correct_predictions / total_predictions) if total_predictions > 0 else 0.0
        
        np_text_lengths = np.array(text_lengths) if text_lengths else np.array([0])
        metrics = {
            f"{metric_key_prefix}_accuracy": accuracy,
            f"{metric_key_prefix}_correct_predictions": total_correct_predictions,
            f"{metric_key_prefix}_total_evaluated_samples": total_predictions,
            f"{metric_key_prefix}_mean_generated_text_length": np.mean(np_text_lengths),
        }

        return EvalLoopOutput(
            predictions=None, 
            label_ids=None,
            metrics=metrics, 
            num_samples=total_predictions
        )