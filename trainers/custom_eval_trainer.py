import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from PIL import Image, ImageFilter, ImageOps, ImageDraw
import random
from transformers import AutoTokenizer, AutoProcessor, BitsAndBytesConfig, AutoConfig, AutoModelForCausalLM, GenerationConfig
from trl import PPOConfig # PPOTrainer will be our custom one
from trl.trainer.ppo_trainer import PPOTrainer # Import base class to subclass
from trl.trainer.kto_trainer import KTOTrainer, KTOConfig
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
from accelerate.utils import gather_object # Import gather_object directly from accelerate
from trl.trainer.utils import (
    print_rich_table, 
    log_table_to_comet_experiment, 
    is_rich_available, 
    truncate_response, 
    batch_generation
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
from trainers.utils import get_agent2_eval_for_kto, get_agent2_reward_grpo
# Helper function (similar to get_agent2_reward_for_ppo from train_ppo.py)
# This will be called inside the trainer.
# def get_agent2_eval_for_kto(
#     agent1_generated_text: str,
#     agent2_image_A_pil: Image.Image,
#     agent2_image_B_pil: Image.Image,
#     agent2_correct_choice_is_A: bool,
#     agent2_components: dict, 
#     device_for_eval: torch.device # Device for agent2 model and inputs
# ) -> bool: # Returns True if Agent 2 was correct, False otherwise
#     agent2_model = agent2_components["model"]
#     agent2_processor = agent2_components["processor"]
#     agent2_tokenizer = agent2_components["tokenizer"]
#     agent2_generation_kwargs = agent2_components["generation_kwargs"]
#     # agent2_generation_kwargs['max_new_tokens'] = 100
#     # agent2_generation_kwargs['do_sample'] = False
#       # eval_device_for_agent2 = agent2_components["eval_device"] # Already passed as device_for_eval
#     if not agent1_generated_text.strip():
#         return False # Treat empty generation as incorrect for simplicity
#     messages_for_agent2 = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image", "image": agent2_image_A_pil}, 
#                 {"type": "image", "image": agent2_image_B_pil},
#                 {
#                     "type": "text",
#                     "text": f"""Given the description of the image below, choose which image the description refers to. Please only choose the answer from the options provided. You have to choose one of the options. \n\n Given the description choose which image this description refers to. \n\n "{agent1_generated_text}". \n Does this description refer to 'Image 1' (First Image) or 'Image 2' (Second Image)? \nASSISTANT:"""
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
#     return agent2_made_correct_choice
# def get_agent2_reward_grpo(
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
#     print('--------------------------------')
#     print(description_for_agent2)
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
#     # processed_prompt_text_for_agent2_decoded = agent2_tokenizer.decode(inputs_agent2["input_ids"][0], skip_special_tokens=False)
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
class CustomEval(KTOTrainer):
    def __init__(self, 
                 model: Union[nn.Module, str] = None,
                 ref_model: Optional[Union[nn.Module, str]] = None,
                 args: KTOConfig = None, 
                 train_dataset: Optional[Dataset] = None,
                 eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
                 # tokenizer is deprecated, use processing_class
                 processing_class: Optional[
                     Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, ProcessorMixin]
                 ] = None,
                 data_collator: Optional[DataCollator] = None,
                 # Custom args for CustomKTOTrainer:
                 agent2_components: Dict[str, Any] = None, 
                 eval_device_for_agent2: Optional[torch.device] = None, # Device for Agent2 components
                 # is_peft_model is handled by KTOTrainer based on model type and peft_config
                 # custom generation args
                 gen_temperature: float = 0.7, # Single temperature for generation
                 gen_top_k: float = 0.0,
                 gen_top_p: float = 1.0,
                 gen_repetition_penalty: float = 1.0, # Default to 1.0 (no penalty)
                 zero_shot: int=0,
                 count_checkpoints: int = 0,
                 response_parsing: str = 'plain',
                 **other_kto_trainer_kwargs): 

        self.local_rollout_forward_batch_size = getattr(args, 'local_rollout_forward_batch_size', args.per_device_train_batch_size)

        # Call super().__init__ first, so KTOTrainer can do its model setup (e.g., PEFT wrapping)
        super().__init__(
            model=model,
            ref_model=ref_model,
            args=args, 
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class, 
            data_collator=data_collator,
            # Pass through other relevant KTOTrainer args from other_kto_trainer_kwargs
            # model_init, callbacks, optimizers, preprocess_logits_for_metrics, peft_config, compute_metrics
            # model_adapter_name, ref_adapter_name, preprocess_dataset (these were named args)
            **other_kto_trainer_kwargs
        )
        if train_dataset is None and zero_shot ==1:
            do_sample = False
        else:
            do_sample = True
        self.response_parsing = response_parsing
        self.count_checkpoints = count_checkpoints
        self.agent2_components = agent2_components
        # Now, apply custom logic after superclass initialization
        self.undesirable_weight = args.undesirable_weight # This was already after super in your version, which is fine.
        # self.aux_loss_enabled and self.aux_loss_coef were assigned before super, 
        # but they depend on model.config. They should be safe if model object doesn't change identity.
        # However, let's re-evaluate them based on self.model which is the processed model by super() an
        self.aux_loss_enabled = getattr(self.model.config, "output_router_logits", False)
        self.aux_loss_coef = getattr(self.model.config, "router_aux_loss_coef", 0.0)

        # Ensure input_require_grads if not PEFT and no gradient_checkpointing from KTOConfig
        # This handles the case of full fine-tuning without PEFT or gradient_checkpointing.
        # We check self.model, which is the model potentially wrapped by PEFT in super().__init__
        is_model_peft_after_kto_setup = is_peft_available() and isinstance(self.model, PeftModel)
        if not is_model_peft_after_kto_setup and not getattr(self.args, "gradient_checkpointing", False):
            if self.accelerator.is_main_process:
                self.accelerator.print("CustomEval: Attempting to enable gradients for all model parameters for full fine-tuning (after super init).")
            for param in self.model.parameters():
                param.requires_grad = True
            # Verification step (optional, for debugging)
            # if self.accelerator.is_main_process:
            #     for name, param in self.model.named_parameters():
            #         if param.requires_grad:
            #             self.accelerator.print(f"Parameter {name} requires_grad: True")
            #         else:
            #             self.accelerator.print(f"WARNING: Parameter {name} requires_grad: False")

        # Determine the device for agent2. If a specific one is provided, use it.
        # Otherwise, try to use the accelerator's device. Fallback to CPU if no CUDA.
        if eval_device_for_agent2:
            self.eval_device_for_agent2 = eval_device_for_agent2
        elif self.accelerator:
            self.eval_device_for_agent2 = self.accelerator.device
        elif torch.cuda.is_available():
            self.eval_device_for_agent2 = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            self.eval_device_for_agent2 = torch.device("cpu")
        
        # Move agent2_model to its designated device if it\'s a torch.nn.Module
        if self.agent2_components and isinstance(self.agent2_components.get("model"), nn.Module):
            self.agent2_components["model"].to(self.eval_device_for_agent2)

        # kto_max_prompt_length from args.max_prompt_length
        # kto_max_completion_length from args.max_completion_length
        # kto_label_pad_token_id from args.label_pad_token_id

        if self.processing_class is None or not hasattr(self.processing_class, 'tokenizer'):
            raise ValueError("CustomEval requires a processing_class with a tokenizer for generation.")
        
        tokenizer_for_gen = self.processing_class.tokenizer
        pad_token_id_for_gen = tokenizer_for_gen.pad_token_id if tokenizer_for_gen.pad_token_id is not None else tokenizer_for_gen.eos_token_id
        eos_token_id_for_gen = tokenizer_for_gen.eos_token_id

        if pad_token_id_for_gen is None:
            # Fallback if EOS is also None, though highly unlikely for LLMs
            pad_token_id_for_gen = 0 
            self.accelerator.print("Warning: pad_token_id is None, using 0 for generation padding.")
        if eos_token_id_for_gen is None:
            self.accelerator.print("Warning: eos_token_id is None for Agent 1 generation.")
        if train_dataset is None:
            self.generation_config = GenerationConfig(
                max_new_tokens=self.args.max_completion_length, # from KTOConfig
                temperature=gen_temperature,
                top_k=gen_top_k,
                top_p=gen_top_p,
                do_sample=do_sample,
                # repetition_penalty=gen_repetition_penalty, # Added repetition_penalty
                pad_token_id=pad_token_id_for_gen,
                eos_token_id=eos_token_id_for_gen,
            )
        else:
            self.generation_config = GenerationConfig(
                max_new_tokens=self.args.max_completion_length, # from KTOConfig
                temperature=gen_temperature,
                top_k=gen_top_k,
                top_p=gen_top_p,
                do_sample=do_sample,
                pad_token_id=pad_token_id_for_gen,
                eos_token_id=eos_token_id_for_gen,
            )
        print(self.generation_config)

    def get_batch_loss_metrics(
        self,
        model, # This is the policy model
        batch: Tuple[torch.Tensor, Dict[str, Any]], # Input from collate.py
        # train_eval="train" # Removed, as this is now internal to KTO\'s log
    ):
        metrics = {}
        
        # 1. Unpack PPO-style batch
        # query_tensors are already on accelerator.device due to KTOTrainer._prepare_inputs
        query_tensors_agent1, extra_info_dict = batch
        
        # Extract pixel_values if they were part of inputs_agent1 in collate_fn and passed in extra_info
        # The `batch_generation` utility expects model, query_input_ids, and optionally pixel_values etc.
        # If your `query_tensors_agent1` already have pixel_values incorporated by the processor,
        # then you might not need to pass them separately.
        # Let\'s assume `query_tensors_agent1` are just input_ids and attn_mask,
        # and pixel_values (if any) are in `extra_info_dict[\'pixel_values_for_generate\']`
        # and `extra_info_dict[\'image_grid_thw\']` for Qwen.
        
        generation_inputs_agent1 = {"input_ids": query_tensors_agent1}
        # Attention mask is usually implicitly handled by model if input_ids are padded,
        # or can be explicitly created if needed by batch_generation or model.generate
        # TRL\'s batch_generation internally creates attention_mask if not provided.

        # Add image-specific inputs if present in extra_info (assuming they are on the correct device)
        # These should have been moved to accelerator.device by _prepare_inputs if they were tensors.
        # However, _prepare_inputs might only handle top-level tensors.
        # We need to ensure these are on the policy model\'s device before generation.
        policy_model_device = next(model.parameters()).device
        
        if "pixel_values_for_generate" in extra_info_dict and extra_info_dict["pixel_values_for_generate"] is not None:
            generation_inputs_agent1["pixel_values"] = extra_info_dict["pixel_values_for_generate"].to(policy_model_device)
        if "image_grid_thw" in extra_info_dict and extra_info_dict["image_grid_thw"] is not None: # Qwen specific
            generation_inputs_agent1["image_grid_thw"] = extra_info_dict["image_grid_thw"].to(policy_model_device)


        # 2. Agent 1 Generation (Policy Model)
        # We need to unwrap the model if it\'s distributed (e.g., FSDP, DeepSpeed)
        # The accelerator is available as self.accelerator
        with torch.no_grad(): # Generation should not require gradients
            with unwrap_model_for_generation(
                model, self.accelerator
            ) as unwrapped_model:
                # Debug: Check model device and input device
                # self.accelerator.print(f"[get_batch_loss_metrics] Unwrapped model is on: {next(unwrapped_model.parameters()).device}")
                # Generate "good" responses
                
                # Prepare kwargs for batch_generation
                queries_for_batch_gen = generation_inputs_agent1['input_ids']
                generate_kwargs_for_batch_gen = {
                    k: v for k, v in generation_inputs_agent1.items() if k != 'input_ids'
                }

                # --- DEBUGGING ---
                # if self.accelerator.is_main_process and query_tensors_agent1.shape[0] > 0: # Do this only on main process and if batch not empty
                #     self.accelerator.print("Attempting direct generation for debugging...")
                #     try:
                #         # These are for the whole micro-batch from the data loader
                #         original_input_ids_microbatch = queries_for_batch_gen 
                #         original_pixel_values_microbatch = generate_kwargs_for_batch_gen.get('pixel_values')
                #         original_image_grid_thw_microbatch = generate_kwargs_for_batch_gen.get('image_grid_thw')

                #         if original_pixel_values_microbatch is None or original_image_grid_thw_microbatch is None:
                #             self.accelerator.print("Debug: pixel_values or image_grid_thw is None, skipping direct generation test.")
                #         else:
                #             num_prompts_in_microbatch = original_input_ids_microbatch.shape[0]
                #             num_total_images_in_microbatch = original_image_grid_thw_microbatch.shape[0]
                            
                #             if num_prompts_in_microbatch == 0 or num_total_images_in_microbatch == 0:
                #                 self.accelerator.print("Debug: Empty microbatch, skipping direct generation test.")
                #             else:
                #                 num_images_per_prompt = num_total_images_in_microbatch // num_prompts_in_microbatch
                                
                #                 total_patches_in_microbatch = original_pixel_values_microbatch.shape[0]
                #                 num_patches_per_image = total_patches_in_microbatch // num_total_images_in_microbatch

                #                 # Prepare inputs for the FIRST prompt in the microbatch
                #                 debug_input_ids = original_input_ids_microbatch[0:1] # Shape (1, seq_len)
                                
                #                 # Slice image_grid_thw for the first prompt (num_images_per_prompt images)
                #                 debug_image_grid_thw = original_image_grid_thw_microbatch[0:num_images_per_prompt] # Shape (num_images_per_prompt, 3)
                                
                #                 # Slice pixel_values for the first prompt (num_images_per_prompt * num_patches_per_image patches)
                #                 patches_for_first_prompt = num_images_per_prompt * num_patches_per_image
                #                 debug_pixel_values = original_pixel_values_microbatch[0:patches_for_first_prompt] # Shape (patches_for_first_prompt, patch_dim)
                                
                #                 debug_generate_inputs = {"input_ids": debug_input_ids.to(policy_model_device)}
                #                 debug_generate_inputs["pixel_values"] = debug_pixel_values.to(policy_model_device)
                #                 debug_generate_inputs["image_grid_thw"] = debug_image_grid_thw.to(policy_model_device)
                            
                #                 self.accelerator.print(f"Debug input_ids shape: {debug_generate_inputs['input_ids'].shape}, device: {debug_generate_inputs['input_ids'].device}")
                #                 self.accelerator.print(f"Debug pixel_values shape: {debug_generate_inputs['pixel_values'].shape}, device: {debug_generate_inputs['pixel_values'].device}")
                #                 self.accelerator.print(f"Debug image_grid_thw shape: {debug_generate_inputs['image_grid_thw'].shape}, device: {debug_generate_inputs['image_grid_thw'].device}")
                #                 self.accelerator.print(f"Calculated N_img_per_prompt: {num_images_per_prompt}, N_patches_per_img: {num_patches_per_image}")

                #                 with torch.no_grad():
                #                     debug_model_to_use = model
                #                     if hasattr(model, 'module'): 
                #                         debug_model_to_use = model.module
                                    
                #                     gen_output = debug_model_to_use.generate(
                #                         **debug_generate_inputs,
                #                         max_new_tokens=self.generation_config.max_new_tokens,
                #                         temperature=self.generation_config.temperature,
                #                         top_k=self.generation_config.top_k,
                #                         top_p=self.generation_config.top_p,
                #                         do_sample=self.generation_config.do_sample,
                #                         pad_token_id=self.processing_class.tokenizer.pad_token_id if self.processing_class and hasattr(self.processing_class, 'tokenizer') and self.processing_class.tokenizer else 0,
                #                         eos_token_id=self.processing_class.tokenizer.eos_token_id if self.processing_class and hasattr(self.processing_class, 'tokenizer') and self.processing_class.tokenizer else None
                #                     )
                #                     self.accelerator.print(f"Debug generation output: {self.processing_class.tokenizer.batch_decode(gen_output, skip_special_tokens=True) if self.processing_class and hasattr(self.processing_class, 'tokenizer') and self.processing_class.tokenizer else 'Cannot decode - no tokenizer'}")
                #     except Exception as e:
                #         self.accelerator.print(f"Error during direct generation debug: {e}")
                #         import traceback
                #         self.accelerator.print(traceback.format_exc())
                # --- END DEBUGGING ---


                generated_responses_ids_full, _ = batch_generation(
                    unwrapped_model, # Pass the core model
                    queries_for_batch_gen, # This should be a tensor of input_ids
                    self.local_rollout_forward_batch_size, # Batch size for forward pass during generation
                    self.processing_class.tokenizer.pad_token_id if self.processing_class and hasattr(self.processing_class, 'tokenizer') and self.processing_class.tokenizer else 0, # pad_token_id
                    self.generation_config, # generation_config
                    **generate_kwargs_for_batch_gen # other modal inputs like pixel_values
                )

        # Decode responses
        # query_tensors_agent1 shape: [batch_size, sequence_length]
        prompt_len_agent1 = query_tensors_agent1.shape[1]
        
        generated_responses_ids = generated_responses_ids_full[:, prompt_len_agent1:]
        
        # Handle potential empty responses after slicing if max_new_tokens was too small or generation stopped early
        if generated_responses_ids.shape[1] == 0: # if no tokens generated for good
            generated_responses_ids = torch.tensor([[self.processing_class.tokenizer.eos_token_id]], device=generated_responses_ids.device).repeat(generated_responses_ids.shape[0],1)

        generated_responses_text = self.processing_class.batch_decode(generated_responses_ids, skip_special_tokens=True)
        
        # 3. Agent 2 Evaluation (to determine labels)
        # This part needs to run on self.eval_device_for_agent2
        # The inputs for agent2 (images) are in extra_info_dict and are PIL images.
        # The agent2_components should be on self.eval_device_for_agent2.
        is_eureka = hasattr(model, 'config') and model.config._name_or_path == 'FanqingM/MM-Eureka-Qwen-7B'
        is_visionary = hasattr(self.model, 'config') and self.model.config._name_or_path == 'maifoundations/Visionary-R1'
        
        batch_size = query_tensors_agent1.shape[0]
        labels_for_responses = []

        for i in range(batch_size):
            # Ensure agent2 components are on the correct device. Model is moved in __init__.
            # Other components (processor, tokenizer) are not modules.
            
            # Evaluate good response
            is_successful = get_agent2_eval_for_kto(
                agent1_generated_text=generated_responses_text[i],
                agent2_image_A_pil=extra_info_dict["agent2_image_A_pil"][i],
                agent2_image_B_pil=extra_info_dict["agent2_image_B_pil"][i],
                agent2_correct_choice_is_A=extra_info_dict["agent2_correct_choice_is_A"][i],
                agent2_components=self.agent2_components,
                device_for_eval=self.eval_device_for_agent2 
            )
            labels_for_responses.append(is_successful)

        # 4. Construct KTO-formatted batch
        # Each original item in ppo_style_batch yields two items for the KTO batch.
        kto_batch_completion_input_ids = []
        kto_batch_completion_attention_mask = []
        kto_batch_completion_labels = []
        kto_batch_label = [] # Boolean labels for KTO
        kto_batch_kl_prompt_input_ids = []
        kto_batch_kl_prompt_attention_mask = []

        # Use self.processing_class.tokenizer and self.processing_class (processor)
        # The prompt_chat_structure should be constructed similarly to how it might be done in a collate function
        # if we were using one that prepares for KTO.
        
        for i in range(batch_size):
            # Common prompt structure for this item (multimodal)
            # The original query_tensors_agent1[i] is already the tokenized prompt including image tokens.
            # So, we just need to concatenate this with the tokenized completion.
            # No, query_tensors_agent1 is from collate, which uses apply_chat_template.
            # So, query_tensors_agent1[i] is the tokenized version of:
            # User: <img1> <img2> "Focus on the first image..." Assistant:
            # This is our "prompt" part.
            
            current_prompt_ids = query_tensors_agent1[i] # This includes multimodal aspects
            # Create attention mask for this current_prompt_ids assuming pad_token_id
            current_prompt_attention_mask = (current_prompt_ids != self.processing_class.tokenizer.pad_token_id).long()
            
            # --- Entry for "good" response ---
            # Tokenize good_responses_text[i]
            # We need prompt + completion. good_responses_ids[i] is already tokenized completion.
            # Concatenate prompt_ids with completion_ids
            # good_responses_ids_full is prompt + completion
            # good_responses_ids is just completion
            
            # completion_input_ids needs to be prompt_ids + completion_ids
            # good_responses_ids_full[i] IS ALREADY (prompt + good_completion).
            comp_ids = generated_responses_ids_full[i]
            # my-change I will check the comp_mask
            comp_mask = (comp_ids != self.processing_class.tokenizer.pad_token_id).long()
            
            labels_good = comp_ids.clone()
            # prompt_len_agent1 was calculated based on query_tensors_agent1, which is the prompt part
            labels_good[:prompt_len_agent1] = self.args.label_pad_token_id

            kto_batch_completion_input_ids.append(comp_ids)
            kto_batch_completion_attention_mask.append(comp_mask)
            kto_batch_completion_labels.append(labels_good)
            kto_batch_label.append(labels_for_responses[i]) # True if good was successful
            kto_batch_kl_prompt_input_ids.append(current_prompt_ids) # Prompt part for KL
            kto_batch_kl_prompt_attention_mask.append(current_prompt_attention_mask)

        # Pad and stack to create the final KTO batch dictionary
        # This part is tricky because KTOTrainer\'s default collator DPODataCollatorWithPadding
        # handles this when preprocess_dataset=True. Here, we need to do it manually.
        # Or, we can rely on KTOTrainer\'s _prepare_inputs to handle dicts of lists of tensors if DataCollator is None.
        # However, KTOTrainer expects its input to compute_loss to be already tensored and on device.
        
        # Manual padding (simplified, assumes KTOTrainer\'s _prepare_inputs might handle device placement if passed lists of tensors)
        # For robustness, let\'s pad here.

        # Max length for completion sequences in this dynamic batch
        max_comp_len_in_kto_batch = max(t.shape[0] for t in kto_batch_completion_input_ids)
        # Max length for KL prompt sequences (should be consistent as they are copies of original prompts)
        max_kl_prompt_len_in_kto_batch = max(t.shape[0] for t in kto_batch_kl_prompt_input_ids)

        final_kto_batch = {}
        pad_token_id = self.processing_class.tokenizer.pad_token_id

        # Pad all completion_input_ids to the same length for the batch
        completion_input_ids_padded = pad_sequence(kto_batch_completion_input_ids, batch_first=True, padding_value=pad_token_id)
        completion_labels_padded = pad_sequence(kto_batch_completion_labels, batch_first=True, padding_value=self.args.label_pad_token_id)
        completion_attention_mask_padded = (completion_input_ids_padded != pad_token_id).long()

        # For KTO, KL_prompt_input_ids is the prompt of the KL pair, 
        # and KL_completion_input_ids are the prompt + completion tokens of the KL pair.
        # KL_completion_labels are the masked_prompt + completion tokens for log prob calculation.

        # P_i (original prompt for current sample)
        kl_prompt_input_ids = query_tensors_agent1.to(policy_model_device) # Already padded
        kl_prompt_attention_mask = (kl_prompt_input_ids != pad_token_id).long()
        
        # The KL completion comes from a permuted sample.
        # completion_input_ids_padded is (P_original + C_original)_padded_to_max_len_in_batch
        # permuted_full_input_ids will be (P_j + C_j)_padded_to_max_len_in_batch for the i-th sample (where j = roll(i))
        permuted_full_input_ids = torch.roll(completion_input_ids_padded, shifts=1, dims=0)
        # permuted_full_labels will be (masked_P_j + C_j)_padded_to_max_len_in_batch
        permuted_full_labels = torch.roll(completion_labels_padded, shifts=1, dims=0)

        prompt_len_for_slice = kl_prompt_input_ids.shape[1] # Length of P_i

        # Extract C_j part (completion from permuted sample)
        # kl_completion_part_input_ids is C_j, padded to match the completion part of permuted_full_input_ids
        kl_completion_part_input_ids = permuted_full_input_ids[:, prompt_len_for_slice:]
        # kl_completion_part_labels is C_j (as labels), padded similarly
        kl_completion_part_labels = permuted_full_labels[:, prompt_len_for_slice:]

        # Construct KL inputs for KTOTrainer:
        # KL_completion_input_ids should be P_i + C_j
        # KL_completion_labels should be masked_P_i + C_j
        kl_prompt_input_ids = kl_prompt_input_ids.to(policy_model_device)
        kl_completion_part_input_ids = kl_completion_part_input_ids.to(policy_model_device)
        final_kl_completion_input_ids = torch.cat((kl_prompt_input_ids, kl_completion_part_input_ids), dim=1)
        final_kl_completion_attention_mask = (final_kl_completion_input_ids != pad_token_id).long()

        masked_kl_prompt_labels = torch.full_like(kl_prompt_input_ids, self.args.label_pad_token_id)
        masked_kl_prompt_labels = masked_kl_prompt_labels.to(policy_model_device)
        kl_completion_part_labels = kl_completion_part_labels.to(policy_model_device)
        final_kl_completion_labels = torch.cat((masked_kl_prompt_labels, kl_completion_part_labels), dim=1)

        final_kto_batch = {
            "completion_input_ids": completion_input_ids_padded,
            "completion_attention_mask": completion_attention_mask_padded,
            "completion_labels": completion_labels_padded,
            "label": torch.tensor(labels_for_responses, dtype=torch.bool).to(policy_model_device),

            "KL_prompt_input_ids": kl_prompt_input_ids,
            "KL_prompt_attention_mask": kl_prompt_attention_mask,

            "KL_completion_input_ids": final_kl_completion_input_ids,
            "KL_completion_attention_mask": final_kl_completion_attention_mask,
            "KL_completion_labels": final_kl_completion_labels,
        }

        # Debug print final_kto_batch keys and shapes

        # Now, call the original KTOTrainer\'s get_batch_loss_metrics with this well-formed batch
        # This bypasses the self.forward and self.kto_loss methods of KTOTrainer,
        # instead, it calls the more fundamental self.forward and self.kto_loss
        # that are defined in the base KTOTrainer class, which expect pre-computed logps or model, batch.
        
        # We need to use super().get_batch_loss_metrics(model, final_kto_batch)
        # as this CustomKTOTrainer method is overriding the one from KTOTrainer.
        
        # The base KTOTrainer.get_batch_loss_metrics calls self.forward (which we have here)
        # and then self.kto_loss.
        # So, we should directly call the KTO loss computation logic from the parent,
        # after computing the necessary log probabilities.
        
        # 5. Log Probability Calculation and KTO Loss
        # This part uses the logic from the original KTOTrainer.get_batch_loss_metrics
        
        # Get logps from policy model (current model)
        policy_outputs = super().forward(model, final_kto_batch) # Calls KTOTrainer.forward
        policy_chosen_logps = policy_outputs[0]
        policy_rejected_logps = policy_outputs[1]
        # policy_chosen_logits = policy_outputs[2] # Not directly used by kto_loss, but for metrics
        # policy_rejected_logits = policy_outputs[3] # Not directly used by kto_loss, but for metrics
        policy_KL_logps = policy_outputs[4]
        
        aux_loss = None
        if self.aux_loss_enabled:
            if len(policy_outputs) > 5: # Check if aux_loss is returned
                aux_loss = policy_outputs[5]
            else: # Try to get it from the model directly if not in forward output (e.g. if super().forward doesn't unpack it)
                # This might happen if KTOTrainer.forward was changed.
                # For safety, re-run model with final_kto_batch to get aux_loss if needed.
                # However, super().forward SHOULD be returning it if aux_loss_enabled.
                 model_outputs_for_aux = model(
                    final_kto_batch["completion_input_ids"],
                    attention_mask=final_kto_batch["completion_attention_mask"],
                    labels=final_kto_batch["completion_labels"], # Ensure labels are passed if model expects them
                    output_router_logits=True # if aux_loss depends on this
                 )
                 if hasattr(model_outputs_for_aux, 'aux_loss'):
                     aux_loss = model_outputs_for_aux.aux_loss


        # Get logps from reference model
        # print(self.precompute_ref_log_probs)
        # hj()
        if self.precompute_ref_log_probs: # This path is unlikely to be hit given online generation
            chosen_idx_kto = [i for i, lab in enumerate(final_kto_batch["label"].tolist()) if lab]
            rejected_idx_kto = [i for i, lab in enumerate(final_kto_batch["label"].tolist()) if not lab]
            
            reference_chosen_logps = final_kto_batch["reference_logps"][chosen_idx_kto]
            reference_rejected_logps = final_kto_batch["reference_logps"][rejected_idx_kto]
            if self.calculate_KL:
                reference_KL_logps = final_kto_batch["reference_KL_logps"]
            else:
                reference_KL_logps = None
        else: # Compute ref logps on the fly
            with torch.no_grad():
                if self.ref_model is None: # Use policy model with PEFT adapters disabled
                    with self.null_ref_context(): 
                        ref_outputs = super().forward(model, final_kto_batch) 
                else:
                    ref_outputs = super().forward(self.ref_model, final_kto_batch)
            
            reference_chosen_logps = ref_outputs[0]
            reference_rejected_logps = ref_outputs[1]
            reference_KL_logps = ref_outputs[4]
        policy_chosen_logps = policy_chosen_logps.to(policy_model_device)
        policy_rejected_logps = policy_rejected_logps.to(policy_model_device)
        policy_KL_logps = policy_KL_logps.to(policy_model_device)
        reference_chosen_logps = reference_chosen_logps.to(policy_model_device)
        reference_rejected_logps = reference_rejected_logps.to(policy_model_device)
        reference_KL_logps = reference_KL_logps.to(policy_model_device)
        losses, chosen_rewards, rejected_rewards, kl_div = self.kto_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            policy_KL_logps,
            reference_chosen_logps,
            reference_rejected_logps,
            reference_KL_logps,
            policy_model_device
        )
        losses = losses.to(policy_model_device)
        chosen_rewards = chosen_rewards.to(policy_model_device)
        rejected_rewards = rejected_rewards.to(policy_model_device)
        # Populate metrics dict (as KTOTrainer.get_batch_loss_metrics does)
        # Sums are used because KTOTrainer.log averages them by count
        num_chosen_in_kto_batch = final_kto_batch["label"].sum()
        num_rejected_in_kto_batch = final_kto_batch["label"].shape[0] - num_chosen_in_kto_batch

        metrics["kl"] = kl_div.item()
        if num_chosen_in_kto_batch > 0:
            metrics["rewards/chosen_sum"] = chosen_rewards.nansum().item()
            metrics["logps/chosen_sum"] = policy_chosen_logps.nansum().item()
            # metrics["logits/chosen_sum"] = policy_chosen_logits.nansum().item() # If available and needed
        if num_rejected_in_kto_batch > 0:
            metrics["rewards/rejected_sum"] = rejected_rewards.nansum().item()
            metrics["logps/rejected_sum"] = policy_rejected_logps.nansum().item()
            # metrics["logits/rejected_sum"] = policy_rejected_logits.nansum().item() # If available and needed
        
        metrics["count/chosen"] = num_chosen_in_kto_batch.item()
        metrics["count/rejected"] = num_rejected_in_kto_batch.item()

        loss_val = losses.nanmean()
        if self.aux_loss_enabled and aux_loss is not None:
            loss_val += self.args.aux_loss_coef * aux_loss
            metrics["loss/aux"] = aux_loss.item()

        # Ensure the final loss is on the device expected by the Trainer
        loss_val = loss_val.to(self.args.device)

        # Return format expected by KTOTrainer.compute_loss
        return loss_val, metrics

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
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # `inputs` here is the original ppo_style_batch: (query_tensors, extra_info_dict)
        # self.get_batch_loss_metrics is now overridden to handle this

        # Debug print removed as it was misleading due to model structure
        # if self.accelerator.is_main_process and hasattr(model, 'get_input_embeddings') and model.get_input_embeddings() is not None:
        #     for name, param in model.get_input_embeddings().named_parameters():
        #         self.accelerator.print(f"[compute_loss DEBUG] Model input_embeddings param '{name}' requires_grad: {param.requires_grad}")
        #         break # Just check one param from embeddings
        # elif self.accelerator.is_main_process:
        #     self.accelerator.print("[compute_loss DEBUG] Model does not have get_input_embeddings or it is None.")

        compute_loss_context_manager = amp.autocast("cuda") if self._peft_has_been_casted_to_bf16 else nullcontext()
        loss, metrics = self.get_batch_loss_metrics(model, inputs)
        
        # As per KTOTrainer.compute_loss, store metrics for logging
        if self.accelerator.is_main_process:
            self.store_metrics(metrics, train_eval="train") # train_eval="train" is hardcoded as compute_loss is for training steps

        if return_outputs:
            return (loss, metrics)
        return loss

    # We need to override training_step to ensure inputs are not further processed by
    # _prepare_inputs in a way that breaks the (tensor, dict) tuple structure
    # before it reaches our compute_loss.
    # However, KTOTrainer.training_step calls self.compute_loss(model, inputs).
    # The `inputs` to `training_step` are already processed by `_prepare_inputs`.
    # `_prepare_inputs` converts a dict from dataloader to a dict of tensors on device.
    # Our `collate.py` returns `(query_tensors, extra_info_dict)`.
    # If `data_collator` is our `collate.py`, then `_prepare_inputs` might
    # not correctly handle this tuple.
    #
    # Let\'s test if the base KTOTrainer.training_step and its _prepare_inputs
    # can handle the tuple output from collate.py.
    # If `_prepare_inputs` expects a dict and gets a tuple, it will fail.
    # The default `data_collator` in `Trainer` is `default_data_collator` if `self.data_collator is None`.
    # If `self.data_collator` IS `collate`, then `_prepare_inputs` gets the output of `collate`.
    # `Trainer._prepare_inputs` is:
    #   `inputs = self._prepare_input(inputs)`
    #   `self._prepare_input(data: Union[torch.Tensor, Any]) -> Union[torch.Tensor, Any]:`
    #      `if isinstance(data, dict): return type(data)({k: self._prepare_input(v) for k, v in data.items()})`
    #      `elif isinstance(data, (tuple, list)): return type(data)(self._prepare_input(v) for v in data)`
    #      `
    # def get_eval_dataloader(self, eval_dataset: Optional[Dataset] = None) -> DataLoader:
    #     """
    #     Overrides the default method to ensure the evaluation batch size is explicitly set to 3.
    #     """
    #     # Force the per_device_eval_batch_size to 3, overriding any other value.
    #     self.args.per_device_eval_batch_size = 3
    #     if self.accelerator.is_main_process:
    #         self.accelerator.print(f"CustomEval: Forcing per_device_eval_batch_size to {self.args.per_device_eval_batch_size}")
    #     return super().get_eval_dataloader(eval_dataset)
    
    def evaluation_loop(
        self,
        dataloader: DataLoader,
        description: str,
        prediction_loss_only: Optional[bool] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> EvalLoopOutput:
        """
        Custom evaluation loop for CustomEval.
        Calculates accuracy based on Agent 1's generation and Agent 2's subsequent choice.
        """
        args = self.args

        # Ensure model is in eval mode
        model = self.model
        model.eval()
        is_eureka = hasattr(model, 'config') and model.config._name_or_path == 'FanqingM/MM-Eureka-Qwen-7B'
        is_visionary = hasattr(model, 'config') and model.config._name_or_path == 'maifoundations/Visionary-R1'
        self.callback_handler.eval_dataloader = dataloader
        total_correct_predictions = 0
        total_predictions = 0
        text_length = []
        observed_num_examples = 0
        all_eval_results = []
        count = 0
        # Main evaluation loop
        for step, batch in enumerate(tqdm(dataloader, desc=description)):
            # if count > 3:
            #     break
            # count += 1
            # query_tensors_agent1, extra_info_dict = self._prepare_inputs(batch) # _prepare_inputs might alter tuple structure
            # KTOTrainer's default collator is not used if preprocess_dataset=False,
            # so `batch` is the direct output of our custom `collate_fn`: (query_tensors, extra_info_dict)
            query_tensors_agent1, extra_info_dict = batch
            print(len(query_tensors_agent1)) 
            # Move inputs to the correct device
            # query_tensors_agent1 is expected to be just input_ids for Agent 1
            # It should be moved to policy_model_device within the generation logic.
            # Other tensors in extra_info_dict also need to be on policy_model_device for generation.
            policy_model_device = next(model.parameters()).device
            
            # Prepare generation inputs for Agent 1 (policy model)
            generation_inputs_agent1 = {"input_ids": query_tensors_agent1.to(policy_model_device)}
            if "pixel_values_for_generate" in extra_info_dict and extra_info_dict["pixel_values_for_generate"] is not None:
                generation_inputs_agent1["pixel_values"] = extra_info_dict["pixel_values_for_generate"].to(policy_model_device)
            if "image_grid_thw" in extra_info_dict and extra_info_dict["image_grid_thw"] is not None: # Qwen specific
                generation_inputs_agent1["image_grid_thw"] = extra_info_dict["image_grid_thw"].to(policy_model_device)

            # Agent 1 Generation
            with torch.no_grad():
                with unwrap_model_for_generation(model, self.accelerator) as unwrapped_policy_model:
                    queries_for_batch_gen = generation_inputs_agent1['input_ids']
                    generate_kwargs_for_batch_gen = {
                        k: v for k, v in generation_inputs_agent1.items() if k != 'input_ids'
                    }
                    print('batch_generation')
                    generated_responses_ids_full, _ = batch_generation(
                        unwrapped_policy_model,
                        queries_for_batch_gen,
                        self.local_rollout_forward_batch_size, # Use existing batch size param
                        self.processing_class.tokenizer.pad_token_id if self.processing_class and hasattr(self.processing_class, 'tokenizer') and self.processing_class.tokenizer else 0,
                        self.generation_config, # Use the trainer's generation config for Agent 1
                        **generate_kwargs_for_batch_gen
                    )
            print('batch_generation done')
            prompt_len_agent1 = query_tensors_agent1.shape[1]
            generated_responses_ids = generated_responses_ids_full[:, prompt_len_agent1:]
            if generated_responses_ids.shape[1] == 0: # Handle empty generation
                generated_responses_ids = torch.tensor([[self.processing_class.tokenizer.eos_token_id]], device=generated_responses_ids.device).repeat(generated_responses_ids.shape[0],1)
            
            generated_responses_text = self.processing_class.batch_decode(generated_responses_ids, skip_special_tokens=True)
            # print(generated_responses_text)
            for i in range(len(generated_responses_text)):
                text_length.append(len(generated_responses_text[i]))
            current_batch_size = query_tensors_agent1.shape[0]
            observed_num_examples += current_batch_size

            # Agent 2 Evaluation
            for i in range(current_batch_size):
                if self.response_parsing == 'plain':
                    is_successful = get_agent2_eval_for_kto(
                        agent1_generated_text=generated_responses_text[i],
                        agent2_image_A_pil=extra_info_dict["agent2_image_A_pil"][i],
                        agent2_image_B_pil=extra_info_dict["agent2_image_B_pil"][i],
                        agent2_correct_choice_is_A=extra_info_dict["agent2_correct_choice_is_A"][i],
                        agent2_components=self.agent2_components,
                        device_for_eval=self.eval_device_for_agent2 
                    )
                    parsed_response = []
                elif self.response_parsing == 'answer_tags':
                    print('grpo')
                    is_successful, parsed_response = get_agent2_reward_grpo(
                        agent1_generated_text=generated_responses_text[i],
                        agent2_image_A_pil=extra_info_dict["agent2_image_A_pil"][i],
                        agent2_image_B_pil=extra_info_dict["agent2_image_B_pil"][i],
                        agent2_correct_choice_is_A=extra_info_dict["agent2_correct_choice_is_A"][i],
                        agent2_components=self.agent2_components,
                        device_for_eval=self.eval_device_for_agent2,
                        is_eureka_model=is_eureka,
                        is_visionary=is_visionary,
                        eval=True
                    )
                    # print(is_successful)
                    # print('--------------------------------')
                    # print(parsed_response)
                    # if reward == 1.0:
                    #     is_successful = True
                    # else:
                    #     is_successful = False
                
                sample_result = {
                    # Known issue: collate_fn stores scene ids under "ids", not "id", so this
                    # check is always False and the saved id is always "sample_<step>_<i>".
                    "id": extra_info_dict["id"][i] if "id" in extra_info_dict else f"sample_{step}_{i}",
                    # "prompt": extra_info_dict["prompt_text_for_agent1"][i],
                    "parsed_response": parsed_response,
                    "response": generated_responses_text[i],
                    "correct_choice": extra_info_dict["agent2_correct_choice_is_A"][i],
                    "is_successful": bool(is_successful)
                }
                all_eval_results.append(sample_result)

                if is_successful:
                    total_correct_predictions += 1
                total_predictions += 1
            
            self.control = self.callback_handler.on_prediction_step(args, self.state, self.control)

        # Calculate final accuracy
        if self.accelerator.is_main_process:
            output_dir = Path(args.output_dir) / f"checkpoint-{self.count_checkpoints}"
            output_eval_file = output_dir / "generated_responses.json"
            output_eval_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_eval_file, "w") as writer:
                # Custom JSON encoder for non-serializable items
                class CustomEncoder(json.JSONEncoder):
                    def default(self, obj):
                        if isinstance(obj, np.integer):
                            return int(obj)
                        if isinstance(obj, np.floating):
                            return float(obj)
                        if isinstance(obj, np.ndarray):
                            return obj.tolist()
                        return super(CustomEncoder, self).default(obj)
                json.dump(all_eval_results, writer, indent=4, cls=CustomEncoder)
            self.accelerator.print(f"Saved generated responses to {output_eval_file}")
        # Calculate final accuracy
        accuracy = (total_correct_predictions / total_predictions) if total_predictions > 0 else 0.0
        text_length = np.array(text_length)
        mean_text_length = np.mean(text_length)
        median_text_length = np.median(text_length)
        min_text_length = np.min(text_length)
        max_text_length = np.max(text_length)
        std_text_length = np.std(text_length)
        print(f"Mean text length: {mean_text_length}, Median text length: {median_text_length}, Min text length: {min_text_length}, Max text length: {max_text_length}, Std text length: {std_text_length}")
        # Gather metrics across all processes (important for distributed evaluation)
        # For simple sum/count, direct accumulation on main process might be okay if not distributed.
        # If distributed, these need to be properly gathered.
        # Let's assume for now gather_object or similar might be needed for robust distributed sum.
        # However, Trainer's default eval loop uses accelerator.gather_for_metrics on losses/logits.
        # For now, this custom loop aggregates directly. If issues arise in distributed, this part needs refinement.
        
        metrics = {
            f"{metric_key_prefix}_accuracy": accuracy,
            f"{metric_key_prefix}_correct_predictions": total_correct_predictions,
            f"{metric_key_prefix}_total_evaluated_samples": total_predictions,
            # The base evaluation_loop often includes a loss, e.g., eval_loss.
            # We are not calculating KTO loss here, so we can report a dummy or skip.
            # For simplicity, let's report accuracy as the main metric.
        }

        # Log metrics
        if args.logging_strategy != "no":
             self.log(metrics) # self.log will add "eval_" prefix if not present based on context
        # self.count_checkpoints += 1
        # Mimic return type of original evaluation_loop
        # num_samples usually refers to dataloader.dataset length, total_predictions here is effectively that.
        return EvalLoopOutput(
            predictions=None, # We are not returning raw predictions/labels in the standard sense
            label_ids=None,
            metrics=metrics, 
            num_samples=total_predictions # Or len(dataloader.dataset) if available and consistent
        )