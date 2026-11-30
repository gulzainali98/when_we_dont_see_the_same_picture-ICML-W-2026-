import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFilter, ImageOps, ImageDraw
import random
from transformers import AutoTokenizer, AutoProcessor, BitsAndBytesConfig, AutoConfig, AutoModelForCausalLM, GenerationConfig
from trl import PPOConfig # PPOTrainer will be our custom one
from trl.trainer.ppo_trainer import PPOTrainer # Import base class to subclass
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
import copy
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
from transformers.utils import is_peft_available # Added import

from models.actor import Actor # Added import for your Actor class

# Imports for evaluation_loop
from tqdm.auto import tqdm
from transformers import GenerationConfig
from transformers.trainer_utils import EvalLoopOutput
from typing import TYPE_CHECKING, Any, Callable, Optional, Union, Dict, Tuple, List # Ensure these are imported

def get_agent2_reward_for_ppo(
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_model_components: dict, # Contains model, processor, tokenizer, gen_kwargs, device
    device_for_reward_tensor: torch.device
):
    agent2_model = agent2_model_components["model"]
    agent2_processor = agent2_model_components["processor"]
    agent2_tokenizer = agent2_model_components["tokenizer"]
    agent2_generation_kwargs = agent2_model_components["generation_kwargs"]
    eval_device_for_agent2 = agent2_model_components["eval_device"]

    if not agent1_generated_text.strip():
        return torch.tensor(-1.0, dtype=torch.float32, device=device_for_reward_tensor)

    # Construct messages for Agent 2 using Qwen's chat template structure
    messages_for_agent2 = [
        {
            "role": "user",
            "content": [
                # First image for Agent 2
                {"type": "image", "image": agent2_image_A_pil}, 
                # Second image for Agent 2
                {"type": "image", "image": agent2_image_B_pil},
                # Text prompt for Agent 2 incorporating Agent 1's description
                {
                    "type": "text",
                    "text": f"""Given the description of the image below, choose which image the description refers to. Please only choose the answer from the options provided. You have to choose one of the options. \n\n Given the description choose which image this description refers to. \n\n "{agent1_generated_text}". \n Does this description refer to 'Image 1' (First Image) or 'Image 2' (Second Image)? \nASSISTANT:"""
                }
            ]
        }
    ]

    # Apply chat template to get the text prompt. tokenize=False because we will pass text and images to processor next.
    # add_generation_prompt=True is important for the model to know it needs to generate a response.
    prompt_text_for_agent2 = agent2_processor.apply_chat_template(
        messages_for_agent2, 
        tokenize=False, 
        add_generation_prompt=True
    )

    inputs_agent2 = agent2_processor(
        text=[prompt_text_for_agent2], # Note: text is now a list containing one processed string
        images=[agent2_image_A_pil, agent2_image_B_pil], # Images are still passed here
        return_tensors="pt", padding="longest", truncation=True, max_length=1024
    ).to(eval_device_for_agent2)

    with torch.no_grad(): 
        gen_inputs_agent2 = {"input_ids": inputs_agent2["input_ids"], "attention_mask": inputs_agent2.get("attention_mask")}
        if "pixel_values" in inputs_agent2 and inputs_agent2["pixel_values"] is not None:
            gen_inputs_agent2["pixel_values"] = inputs_agent2["pixel_values"]
        else:
            return torch.tensor(-1.0, dtype=torch.float32, device=device_for_reward_tensor)
        gen_inputs_agent2["image_grid_thw"] = inputs_agent2['image_grid_thw']
        current_agent2_gen_config = copy.deepcopy(agent2_generation_kwargs) # agent2_generation_kwargs is from constructor

        # Ensure max_new_tokens is sufficient for a choice, and not overly large if input is already near max model length
        # The processor above already truncated input to 512. Model's absolute max length might be e.g. 2048 or 4096.
        # We are setting max_NEW_tokens.
        # current_agent2_gen_config.max_new_tokens = max(getattr(current_agent2_gen_config, 'max_new_tokens', 10), 10)
        # current_agent2_gen_config.max_new_tokens = 100
        # Debug: Print input_ids and decoded text for Agent 2
        # print(f"[Agent 2 Debug] input_ids before generate: {gen_inputs_agent2['input_ids']}")
        # decoded_text_for_agent2 = agent2_tokenizer.decode(gen_inputs_agent2["input_ids"][0], skip_special_tokens=False)
        # print(f"[Agent 2 Debug] Decoded text for Agent 2 before generate: {decoded_text_for_agent2}")
        # End Debug
        agent2_response_ids = agent2_model.generate(**gen_inputs_agent2, **agent2_generation_kwargs)
    
    agent2_prompt_len = inputs_agent2["input_ids"].shape[1]
    agent2_generated_part_ids = agent2_response_ids[0][agent2_prompt_len:]
    agent2_choice_text = agent2_tokenizer.decode(agent2_generated_part_ids, skip_special_tokens=True).strip().lower()
    
    reward_value = 0.0
    agent2_made_correct_choice = False
    if "image 1" in agent2_choice_text and "image 2" not in agent2_choice_text:
        if agent2_correct_choice_is_A: agent2_made_correct_choice = True
    elif "image 2" in agent2_choice_text and "image 1" not in agent2_choice_text:
        if not agent2_correct_choice_is_A: agent2_made_correct_choice = True

    reward_value = 1.0 if agent2_made_correct_choice else -1.0
    return torch.tensor(reward_value, dtype=torch.float32, device=device_for_reward_tensor)

# Helper function (similar to get_agent2_reward_for_ppo from train_ppo.py, adapted from KTO trainer)
# This will be called inside the CustomPPOTrainer.evaluation_loop.
def get_agent2_eval_for_ppo( # Renamed for clarity, but logic is same as get_agent2_eval_for_kto
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_components: dict, 
    device_for_eval: torch.device 
) -> bool: 
    agent2_model = agent2_components["model"]
    agent2_processor = agent2_components["processor"]
    agent2_tokenizer = agent2_components["tokenizer"]
    agent2_generation_kwargs = agent2_components["generation_kwargs"]
    
    if not agent1_generated_text.strip():
        return False 
    messages_for_agent2 = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": agent2_image_A_pil}, 
                {"type": "image", "image": agent2_image_B_pil},
                {
                    "type": "text",
                    "text": f"""Given the description of the image below, choose which image the description refers to. Please only choose the answer from the options provided. You have to choose one of the options. \n\n Given the description choose which image this description refers to. \n\n "{agent1_generated_text}". \n Does this description refer to 'Image 1' (First Image) or 'Image 2' (Second Image)? \nASSISTANT:"""
                }
            ]
        }
    ]
    prompt_text_for_agent2 = agent2_processor.apply_chat_template(
        messages_for_agent2, 
        tokenize=False, 
        add_generation_prompt=True
    )
    inputs_agent2 = agent2_processor(
        text=[prompt_text_for_agent2],
        images=[agent2_image_A_pil, agent2_image_B_pil],
        return_tensors="pt", padding="longest", truncation=True, max_length=1024 
    ).to(device_for_eval)

    with torch.no_grad():
        gen_inputs_agent2 = {"input_ids": inputs_agent2["input_ids"], "attention_mask": inputs_agent2.get("attention_mask")}
        if "pixel_values" in inputs_agent2 and inputs_agent2["pixel_values"] is not None:
            gen_inputs_agent2["pixel_values"] = inputs_agent2["pixel_values"]
        
        if 'image_grid_thw' in inputs_agent2: 
             gen_inputs_agent2["image_grid_thw"] = inputs_agent2['image_grid_thw']
        
        current_agent2_gen_config = copy.deepcopy(agent2_generation_kwargs) 
        current_agent2_gen_config['max_new_tokens'] = 50 # Ensure enough for a choice
        current_agent2_gen_config['temperature'] = 0.01
        current_agent2_gen_config['top_k'] = 0.0
        current_agent2_gen_config['top_p'] = 1.0
        current_agent2_gen_config['do_sample'] = False

        agent2_response_ids = agent2_model.generate(**gen_inputs_agent2, generation_config=GenerationConfig(**current_agent2_gen_config))
    print('current_agent2_gen_config')
    print(current_agent2_gen_config)
    print('==============')
    agent2_prompt_len = inputs_agent2["input_ids"].shape[1]
    agent2_generated_part_ids = agent2_response_ids[0][agent2_prompt_len:]
    agent2_choice_text = agent2_tokenizer.decode(agent2_generated_part_ids, skip_special_tokens=True).strip().lower()
    agent2_made_correct_choice = False
    if "image 1" in agent2_choice_text.lower() and "image 2" not in agent2_choice_text.lower():
        if agent2_correct_choice_is_A: agent2_made_correct_choice = True
    elif "image 2" in agent2_choice_text.lower() and "image 1" not in agent2_choice_text.lower():
        if not agent2_correct_choice_is_A: agent2_made_correct_choice = True
    return agent2_made_correct_choice

class CustomPPOTrainer(PPOTrainer):
    def __init__(self, 
                 args: PPOConfig = None, # This is the PPOConfig instance from evaluate_ppo.py
                 model = None,
                 ref_model = None,
                 reward_model = None, 
                 processing_class = None, 
                 train_dataset = None,
                 eval_dataset = None,
                 data_collator = None,
                 # Custom args
                 agent2_components: dict = None, 
                 eval_device_for_agent2: torch.device = None, 
                 gen_top_k: float = 0.0, 
                 gen_top_p: float = 1.0, 
                 **other_ppo_kwargs): 

        current_reward_model = reward_model

        # Assuming the super call to PPOTrainer is correct for your TRL version
        # (e.g., using 'args=args' if PPOTrainer expects its config via 'args')
        # The critical line in your file is line 211 which is:
        # super().__init__(args=args, ...)
        super().__init__(
            args=args, # PPOTrainer expects PPOConfig as 'args'
            model=model,
            ref_model=ref_model,
            reward_model=current_reward_model, # Pass reward_model to base
            processing_class=processing_class, # Added back: PPOTrainer expects this
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            **other_ppo_kwargs
        )

        # Explicitly set processing_class and tokenizer for CustomPPOTrainer methods
        self.processing_class = processing_class
        if processing_class and hasattr(processing_class, 'tokenizer'):
            self.tokenizer = processing_class.tokenizer
        elif not hasattr(self, 'tokenizer') or self.tokenizer is None:
            # If TRL's PPOTrainer is expected to initialize self.tokenizer from 'args' or 'model'
            # (e.g. via processing_class) and it hasn't, or if processing_class was None.
            if self.accelerator.is_main_process:
                print("CustomPPOTrainer WARNING: self.tokenizer could not be set from processing_class. Ensure it's set by base or not needed.")

        self.agent2_components = agent2_components
        self.eval_device_for_agent2 = eval_device_for_agent2
        self.gen_top_k = gen_top_k 
        self.gen_top_p = gen_top_p

        # --- WORKAROUND for base Trainer attributes not being set --- 
        if not hasattr(self, 'args') or self.args is None:
            if args is not None: 
                self.args = args 
                if self.accelerator.is_main_process:
                    print(f"CustomPPOTrainer INFO: Manually set self.args for base Trainer to type: {type(self.args)}")
            elif self.accelerator.is_main_process:
                print("CustomPPOTrainer WARNING: PPOConfig (passed as 'args' to __init__) is None. Base Trainer attributes may be missing.")

        if hasattr(self, 'args') and self.args is not None:
            if not hasattr(self, 'use_apex'):
                self.use_apex = getattr(self.args, 'use_apex', False)
                if self.accelerator.is_main_process:
                    print(f"CustomPPOTrainer INFO: Manually set self.use_apex to {self.use_apex}")
            
            # MemoryTracker will be initialized by the base Trainer if self.args.skip_memory_metrics is available.
            # We ensured skip_memory_metrics=True in PPOConfig in evaluate_ppo.py.
            # No need to manually create self._memory_tracker here if self.args is correctly propagated.
            # If _memory_tracker error persists, it means self.args is still not seen by base Trainer's __init__.

            if not hasattr(self, 'is_fsdp_enabled'):
                self.is_fsdp_enabled = (getattr(self.args, 'fsdp', "") != "") or (getattr(self.args, 'fsdp_config', None) is not None)
                if self.accelerator.is_main_process:
                     print(f"CustomPPOTrainer INFO: Manually set self.is_fsdp_enabled to {self.is_fsdp_enabled}")
            
            if not hasattr(self, 'is_deepspeed_enabled'):
                self.is_deepspeed_enabled = getattr(self.args, 'deepspeed', None) is not None
                if self.accelerator.is_main_process:
                     print(f"CustomPPOTrainer INFO: Manually set self.is_deepspeed_enabled to {self.is_deepspeed_enabled}")
        
        elif self.accelerator.is_main_process:
            print("CustomPPOTrainer WARNING: self.args (PPOConfig) is not set. Cannot manually initialize some base Trainer attributes.")
        # --- END WORKAROUND ---

    def _get_task_scores(
        self,
        query_inputs: torch.Tensor,
        generated_responses: torch.Tensor, # This is postprocessed_response_segment
        processed_query_responses: torch.Tensor, 
        original_batch_data: tuple, 
        current_batch_segment_indices: torch.Tensor, 
        context_length: int,
        device: torch.device # Device for the output scores tensor (usually accelerator.device)
    ) -> torch.Tensor:
        
        all_extra_info_from_collate = original_batch_data[1]
        batch_scores = []

        # Add a check for eval_dataset availability before proceeding with generation
        if self.eval_dataset is None and self.args.num_sample_generations > 0:
            # It seems this check should be in __init__ or before calling generate_completions
            # For now, if generate_completions is called by mistake without eval_dataset, 
            # we can't do much here other than potentially skip or warn.
            # The main fix is to provide eval_dataset or set num_sample_generations = 0.
            # This method _get_task_scores is for reward calculation, not sample generation.
            pass # No direct action here, error is in dataloader for generate_completions

        for i in range(generated_responses.shape[0]): # Iterate over items in the current segment
            original_idx_in_full_batch = current_batch_segment_indices[i].item()
            
            # Decode Agent 1's generated text for this item
            # generated_responses[i] is already the response part, potentially truncated
            agent1_generated_text = self.processing_class.decode(generated_responses[i], skip_special_tokens=True)
            
            # Get Agent 2 data for this item using the original_idx_in_full_batch
            agent2_img_A = all_extra_info_from_collate["agent2_image_A_pil"][original_idx_in_full_batch]
            agent2_img_B = all_extra_info_from_collate["agent2_image_B_pil"][original_idx_in_full_batch]
            agent2_is_A_correct = all_extra_info_from_collate["agent2_correct_choice_is_A"][original_idx_in_full_batch]
            
            # Calculate reward using the helper function
            score_val = get_agent2_reward_for_ppo(
                agent1_generated_text=agent1_generated_text,
                agent2_image_A_pil=agent2_img_A,
                agent2_image_B_pil=agent2_img_B,
                agent2_correct_choice_is_A=agent2_is_A_correct,
                agent2_model_components=self.agent2_components, # Pass dict of A2 components
                device_for_reward_tensor=device # Output tensor should be on this device
            )
            batch_scores.append(score_val)
        
        return torch.stack(batch_scores).to(device)
    # --- Add the overridden generate_completions method here ---
    def generate_completions(self, sampling: bool = False):
        args = self.args
        processing_class = self.processing_class
        
        # Necessary imports are now assumed to be at the top of train_ppo.py
        # from collections import defaultdict 
        # import pandas as pd 
        # from trl.trainer.utils import (
        #     gather_object, print_rich_table, log_table_to_comet_experiment, 
        #     is_rich_available, truncate_response, batch_generation
        # )
        # from trl.models.utils import unwrap_model_for_generation 

        # Ensure GenerationConfig is imported (it's already at the top of train_ppo.py)
        # from transformers import GenerationConfig 

        generation_config = GenerationConfig(
            max_new_tokens=self.args.response_length,
            temperature=(0.01 + 1e-7), 
            top_k=0.0,
            top_p=1.0,
            do_sample=True,
        )

        table = defaultdict(list)
        for batch_idx, batch_data in enumerate(self.eval_dataloader):
            queries = batch_data[0].to(self.accelerator.device) 
            extra_info = batch_data[1] 

            with torch.no_grad():
                with unwrap_model_for_generation(
                    self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_policy_model:
                    context_length = queries.shape[1]
                    query_responses, _ = batch_generation( 
                        unwrapped_policy_model.policy, 
                        queries,
                        queries.shape[0], 
                        processing_class.tokenizer.pad_token_id,
                        generation_config,
                    )
                
                responses_agent1 = query_responses[:, context_length:]
                postprocessed_responses_agent1 = responses_agent1.clone() 
                if self.stop_token_id is not None:
                    postprocessed_responses_agent1 = truncate_response(
                        self.stop_token_id, processing_class.tokenizer.pad_token_id, postprocessed_responses_agent1
                    )

                decoded_queries = processing_class.batch_decode(queries, skip_special_tokens=True)
                decoded_model_responses = processing_class.batch_decode(postprocessed_responses_agent1, skip_special_tokens=True)
                
                current_micro_batch_scores = []
                for i in range(queries.shape[0]): 
                    agent1_generated_text = decoded_model_responses[i]
                    agent2_img_A = extra_info["agent2_image_A_pil"][i]
                    agent2_img_B = extra_info["agent2_image_B_pil"][i]
                    agent2_is_A_correct = extra_info["agent2_correct_choice_is_A"][i]
                    
                    score_val_tensor = get_agent2_reward_for_ppo(
                        agent1_generated_text=agent1_generated_text,
                        agent2_image_A_pil=agent2_img_A,
                        agent2_image_B_pil=agent2_img_B,
                        agent2_correct_choice_is_A=agent2_is_A_correct,
                        agent2_model_components=self.agent2_components,
                        device_for_reward_tensor=self.accelerator.device 
                    )
                    current_micro_batch_scores.append(score_val_tensor.item()) 

                table["query"].extend(gather_object(decoded_queries))
                table["model response"].extend(gather_object(decoded_model_responses))
                table["score"].extend(gather_object(current_micro_batch_scores))

            if sampling: 
                break 
        
        df = pd.DataFrame(table)

        if self.accelerator.is_main_process:
            if is_rich_available(): 
                print_rich_table(df.iloc[0 : 0 + 5]) 
            
            if "wandb" in self.args.report_to:
                import wandb 
                if wandb.run is not None:
                    wandb.log({"completions": wandb.Table(dataframe=df)})

            if "comet_ml" in self.args.report_to:
                log_table_to_comet_experiment(
                    name="completions.csv", 
                    table=df,
                )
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
            actual_policy_model = self.accelerator.unwrap_model(self.model.policy) 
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
        Custom evaluation loop for CustomPPOTrainer.
        Calculates accuracy based on Agent 1's generation and Agent 2's subsequent choice.
        """
        # args = self.args # PPOTrainer uses self.args which is PPOConfig
        # Ensure self.args is the PPOConfig object.
        # The workaround in __init__ aims to set self.args correctly.
        config_obj = self.args 
        if config_obj is None and hasattr(self, 'args') and self.args is not None:
            # Fallback if self.args is not set but self.args (from PPOTrainer) is
            config_obj = self.args
            if self.accelerator.is_main_process:
                print("evaluation_loop: Using self.args as PPOConfig was not found in self.args directly.")
        elif config_obj is None and self.accelerator.is_main_process:
            print("evaluation_loop WARNING: PPOConfig not found in self.args or self.args. GenerationConfig might be incomplete.")
            # Default to some safe values if config_obj is still None, though this indicates a deeper init problem
            config_obj = PPOConfig(response_length=50, temperature=0.7) # Dummy config

        model = self._wrap_model(self.model, training=False, dataloader=dataloader) # _wrap_model expects self.args to be set
        model.eval()

        # GenerationConfig for Agent 1
        # Use self.args (which should be the PPOConfig) for PPO specific generation params
        agent1_gen_config_params = {
            "max_new_tokens": getattr(config_obj, 'response_length', 512),
            # "temperature": getattr(config_obj, 'temperature', 0.7),
            "temperature": getattr(config_obj, 'temperature', 0.4),
            "top_k": self.gen_top_k, # From CustomPPOTrainer.__init__
            "top_p": self.gen_top_p,  # From CustomPPOTrainer.__init__
            # "do_sample": getattr(config_obj, 'do_sample', True), 
            "do_sample": getattr(config_obj, 'do_sample', False), 
            "pad_token_id": self.processing_class.tokenizer.pad_token_id if self.processing_class and hasattr(self.processing_class, 'tokenizer') and self.processing_class.tokenizer else 0,
            "eos_token_id": self.processing_class.tokenizer.eos_token_id if self.processing_class and hasattr(self.processing_class, 'tokenizer') and self.processing_class.tokenizer else None,
        }
        
        # Filter out None values, especially for eos_token_id
        agent1_gen_config_params = {k: v for k, v in agent1_gen_config_params.items() if v is not None}
        agent1_gen_config = GenerationConfig(**agent1_gen_config_params)

        self.callback_handler.eval_dataloader = dataloader
        total_correct_predictions = 0
        total_predictions = 0
        text_lengths = [] # Corrected variable name
        observed_num_examples = 0
        
        policy_model = self.accelerator.unwrap_model(self.model).policy # Get the bare policy model

        for step, batch in enumerate(tqdm(dataloader, desc=description)):
            # `batch` is the direct output of our custom `collate_fn`: (query_tensors, extra_info_dict)
            # _prepare_inputs is usually called by the Trainer's main eval loop before this.
            # Here, we ensure data is on the correct device.
            # query_tensors, extra_info_dict = self._prepare_inputs(batch) - If _prepare_inputs is not robust to tuple
            
            query_tensors, extra_info_dict = batch
            policy_model_device = next(policy_model.parameters()).device # self.accelerator.device
            
            # Prepare generation inputs for Agent 1 (policy model)
            # query_tensors from collate_fn is assumed to be tokenized input_ids
            generation_inputs_agent1 = {"input_ids": query_tensors.to(policy_model_device)}
            
            # Add multimodal inputs if present in extra_info_dict
            if "pixel_values_for_generate" in extra_info_dict and extra_info_dict["pixel_values_for_generate"] is not None:
                generation_inputs_agent1["pixel_values"] = extra_info_dict["pixel_values_for_generate"].to(policy_model_device)
            if "image_grid_thw" in extra_info_dict and extra_info_dict["image_grid_thw"] is not None: # Qwen specific
                generation_inputs_agent1["image_grid_thw"] = extra_info_dict["image_grid_thw"].to(policy_model_device)

            # Agent 1 Generation
            with torch.no_grad():
                # unwrap_model_for_generation expects the model passed to PPOTrainer (self.model)
                # but we need to generate with the policy part.
                # So, we use the already unwrapped policy_model.
                queries_for_batch_gen = generation_inputs_agent1['input_ids']
                generate_kwargs_for_batch_gen = {
                    k: v for k, v in generation_inputs_agent1.items() if k != 'input_ids'
                }
                print('agent1_gen_config_params')
                print(agent1_gen_config_params)
                print('==============')
                        
                generated_responses_ids_full, _ = batch_generation(
                    policy_model, # Use the unwrapped policy model
                    queries_for_batch_gen,
                    self.args.local_rollout_forward_batch_size if hasattr(self.args, 'local_rollout_forward_batch_size') else self.args.batch_size,
                    self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
                    agent1_gen_config, 
                    **generate_kwargs_for_batch_gen
                )

            prompt_len_agent1 = query_tensors.shape[1]
            generated_responses_ids = generated_responses_ids_full[:, prompt_len_agent1:]
            if generated_responses_ids.shape[1] == 0: 
                generated_responses_ids = torch.tensor([[self.tokenizer.eos_token_id]], device=generated_responses_ids.device).repeat(generated_responses_ids.shape[0],1)
            
            generated_responses_text = self.tokenizer.batch_decode(generated_responses_ids, skip_special_tokens=True)
            
            for i in range(len(generated_responses_text)):
                text_lengths.append(len(generated_responses_text[i])) # text_lengths instead of text_length
            current_batch_size = query_tensors.shape[0]
            observed_num_examples += current_batch_size

            # Agent 2 Evaluation
            for i in range(current_batch_size):
                is_successful = get_agent2_eval_for_ppo( # Use the renamed helper
                    agent1_generated_text=generated_responses_text[i].replace('addCriterion', '').split('\n')[0].strip(),
                    agent2_image_A_pil=extra_info_dict["agent2_image_A_pil"][i],
                    agent2_image_B_pil=extra_info_dict["agent2_image_B_pil"][i],
                    agent2_correct_choice_is_A=extra_info_dict["agent2_correct_choice_is_A"][i],
                    agent2_components=self.agent2_components, # from PPO trainer's __init__
                    device_for_eval=self.eval_device_for_agent2 # from PPO trainer's __init__
                )
                print(generated_responses_text[i].replace('addCriterion', '').split('\n')[0].strip())
                print(is_successful)
                print('==============')
                if is_successful:
                    total_correct_predictions += 1
                total_predictions += 1
            
            if hasattr(self, 'control') and hasattr(self.callback_handler, 'on_prediction_step'): # Standard Trainer callback
                self.control = self.callback_handler.on_prediction_step(self.args, self.state, self.control)

        accuracy = (total_correct_predictions / total_predictions) if total_predictions > 0 else 0.0
        
        # Calculate text length statistics
        np_text_lengths = np.array(text_lengths) if text_lengths else np.array([0]) # ensure not empty
        mean_text_length = np.mean(np_text_lengths)
        median_text_length = np.median(np_text_lengths)
        min_text_length = np.min(np_text_lengths) if np_text_lengths.size > 0 else 0
        max_text_length = np.max(np_text_lengths) if np_text_lengths.size > 0 else 0
        std_text_length = np.std(np_text_lengths)

        metrics = {
            f"{metric_key_prefix}_accuracy": accuracy,
            f"{metric_key_prefix}_correct_predictions": total_correct_predictions,
            f"{metric_key_prefix}_total_evaluated_samples": total_predictions,
            f"{metric_key_prefix}_mean_generated_text_length": mean_text_length,
            f"{metric_key_prefix}_median_generated_text_length": median_text_length,
            f"{metric_key_prefix}_min_generated_text_length": min_text_length,
            f"{metric_key_prefix}_max_generated_text_length": max_text_length,
            f"{metric_key_prefix}_std_generated_text_length": std_text_length,
        }

        # Log metrics (The Trainer's main eval loop will handle logging)
        # self.log(metrics) # This is handled by the caller of evaluation_loop

        return EvalLoopOutput(
            predictions=None, 
            label_ids=None,
            metrics=metrics, 
            num_samples=total_predictions 
        )

    def evaluate(
        self,
        eval_dataset: Optional[Dataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
        prediction_loss_only: Optional[bool] = None,
    ) -> Dict[str, float]:
        """
        Run evaluation and returns metrics.
        Override to bypass _memory_tracker.
        """
        eval_dataloader = self.get_eval_dataloader()
        
        # In PPOTrainer, TrainingArguments are stored in self.args
        # This is crucial for self.log and self.callback_handler
        current_config = self.args

        model = self._wrap_model(self.model, training=False, dataloader=eval_dataloader)

        # Determine prediction_loss_only based on args if not provided
        effective_prediction_loss_only = prediction_loss_only
        if effective_prediction_loss_only is None and current_config is not None:
            effective_prediction_loss_only = getattr(current_config, 'prediction_loss_only', False)

        # Call the existing evaluation_loop in CustomPPOTrainer
        output = self.evaluation_loop(
            eval_dataloader,
            description="Evaluation", # Or make this a parameter
            prediction_loss_only=effective_prediction_loss_only,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        # Log metrics
        if current_config is not None and getattr(current_config, 'logging_strategy', 'no') != "no":
            self.log(output.metrics)
        else:
            # Fallback print if logging is not configured or config is missing
            print(f"Evaluation Metrics: {output.metrics}")

        # Handle callbacks
        if current_config is not None:
            self.control = self.callback_handler.on_evaluate(current_config, self.state, self.control, output.metrics)
        
        return output.metrics