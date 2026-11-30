import torch
from torch.utils.data import Dataset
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
from trainers.custom_ppo_trainer import CustomPPOTrainer

# Ensure wandb is offline if not configured
# os.environ["WANDB_MODE"] = "offline"

# --- Configuration ---
# AGENT1_MODEL_NAME = "llava-hf/llava-1.6-mistral-7b-hf" 
# DATASET_ROOT_PATH = "/p/project1/taco-vlm/khan19/personalized-chatbot/data/CLEVR_v1.0/" # UPDATE THIS PATH
# DISTORTION_TYPE = "central_scotoma" # e.g., "grayscale", "blur", "central_scotoma"
# DIFFICULTY_LEVEL = 1 # As used in your image_reference_game.py

# ppo_config = PPOConfig(
#     model_name=AGENT1_MODEL_NAME,
#     learning_rate=1.41e-5,
#     batch_size=2,
#     mini_batch_size=1,
#     gradient_accumulation_steps=2,
#     log_with=None, 
#     kl_penalty="kl",
#     target_kl=0.1,
#     ppo_epochs=4,
#     seed=0,
#     remove_unused_columns=False
# )

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)



# DISTORTION_FUNCTIONS = {
#     "grayscale": simulate_grayscale,
#     "blur": simulate_blur,
#     "central_scotoma": simulate_central_scotoma,
#     # Add other functions here
#     "none": lambda x, difficulty_level: x, # No distortion
# }

# --- Helper: Original get_agent2_response_and_reward (to be called by ClevrPPOTrainer) ---
# This function will be used by the ClevrPPOTrainer's _get_task_scores method
# It remains largely the same but will be called with arguments provided by the trainer method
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
        return_tensors="pt", padding="longest", truncation=True, max_length=512
    ).to(eval_device_for_agent2)

    with torch.no_grad(): 
        gen_inputs_agent2 = {"input_ids": inputs_agent2["input_ids"], "attention_mask": inputs_agent2.get("attention_mask")}
        if "pixel_values" in inputs_agent2 and inputs_agent2["pixel_values"] is not None:
            gen_inputs_agent2["pixel_values"] = inputs_agent2["pixel_values"]
        else:
            return torch.tensor(-1.0, dtype=torch.float32, device=device_for_reward_tensor)
        gen_inputs_agent2["image_grid_thw"] = inputs_agent2['image_grid_thw']
        
        # Debug: Print input_ids and decoded text for Agent 2
        # print(f"[Agent 2 Debug] input_ids before generate: {gen_inputs_agent2['input_ids']}")
        decoded_text_for_agent2 = agent2_tokenizer.decode(gen_inputs_agent2["input_ids"][0], skip_special_tokens=False)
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

# --- Custom PPOTrainer subclass ---
# class ClevrPPOTrainer(PPOTrainer):
#     def __init__(self, *args, agent2_components: dict, eval_device_for_agent2: torch.device, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.agent2_components = agent2_components
#         self.eval_device_for_agent2 = eval_device_for_agent2 # Device for Agent2 model and reward tensor

#     def _get_task_scores(
#         self,
#         query_inputs: torch.Tensor,
#         generated_responses: torch.Tensor, # This is postprocessed_response_segment
#         processed_query_responses: torch.Tensor, 
#         original_batch_data: tuple, 
#         current_batch_segment_indices: torch.Tensor, 
#         context_length: int,
#         device: torch.device # Device for the output scores tensor (usually accelerator.device)
#     ) -> torch.Tensor:
        
#         all_extra_info_from_collate = original_batch_data[1]
#         batch_scores = []

#         # Add a check for eval_dataset availability before proceeding with generation
#         if self.eval_dataset is None and self.args.num_sample_generations > 0:
#             # It seems this check should be in __init__ or before calling generate_completions
#             # For now, if generate_completions is called by mistake without eval_dataset, 
#             # we can't do much here other than potentially skip or warn.
#             # The main fix is to provide eval_dataset or set num_sample_generations = 0.
#             # This method _get_task_scores is for reward calculation, not sample generation.
#             pass # No direct action here, error is in dataloader for generate_completions

#         for i in range(generated_responses.shape[0]): # Iterate over items in the current segment
#             original_idx_in_full_batch = current_batch_segment_indices[i].item()
            
#             # Decode Agent 1's generated text for this item
#             # generated_responses[i] is already the response part, potentially truncated
#             agent1_generated_text = self.processing_class.decode(generated_responses[i], skip_special_tokens=True)
            
#             # Get Agent 2 data for this item using the original_idx_in_full_batch
#             agent2_img_A = all_extra_info_from_collate["agent2_image_A_pil"][original_idx_in_full_batch]
#             agent2_img_B = all_extra_info_from_collate["agent2_image_B_pil"][original_idx_in_full_batch]
#             agent2_is_A_correct = all_extra_info_from_collate["agent2_correct_choice_is_A"][original_idx_in_full_batch]
            
#             # Calculate reward using the helper function
#             score_val = get_agent2_reward_for_ppo(
#                 agent1_generated_text=agent1_generated_text,
#                 agent2_image_A_pil=agent2_img_A,
#                 agent2_image_B_pil=agent2_img_B,
#                 agent2_correct_choice_is_A=agent2_is_A_correct,
#                 agent2_model_components=self.agent2_components, # Pass dict of A2 components
#                 device_for_reward_tensor=device # Output tensor should be on this device
#             )
#             batch_scores.append(score_val)
        
#         return torch.stack(batch_scores).to(device)

#     # --- Add the overridden generate_completions method here ---
#     def generate_completions(self, sampling: bool = False):
#         args = self.args
#         processing_class = self.processing_class
        
#         # Necessary imports are now assumed to be at the top of train_ppo.py
#         # from collections import defaultdict 
#         # import pandas as pd 
#         # from trl.trainer.utils import (
#         #     gather_object, print_rich_table, log_table_to_comet_experiment, 
#         #     is_rich_available, truncate_response, batch_generation
#         # )
#         # from trl.models.utils import unwrap_model_for_generation 

#         # Ensure GenerationConfig is imported (it's already at the top of train_ppo.py)
#         # from transformers import GenerationConfig 

#         generation_config = GenerationConfig(
#             max_new_tokens=self.args.response_length,
#             temperature=(0.01 + 1e-7), 
#             top_k=0.0,
#             top_p=1.0,
#             do_sample=True,
#         )

#         table = defaultdict(list)
#         for batch_idx, batch_data in enumerate(self.eval_dataloader):
#             queries = batch_data[0].to(self.accelerator.device) 
#             extra_info = batch_data[1] 

#             with torch.no_grad():
#                 with unwrap_model_for_generation(
#                     self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
#                 ) as unwrapped_policy_model:
#                     context_length = queries.shape[1]
#                     query_responses, _ = batch_generation( 
#                         unwrapped_policy_model.policy, 
#                         queries,
#                         queries.shape[0], 
#                         processing_class.tokenizer.pad_token_id,
#                         generation_config,
#                     )
                
#                 responses_agent1 = query_responses[:, context_length:]
#                 postprocessed_responses_agent1 = responses_agent1.clone() 
#                 if self.stop_token_id is not None:
#                     postprocessed_responses_agent1 = truncate_response(
#                         self.stop_token_id, processing_class.tokenizer.pad_token_id, postprocessed_responses_agent1
#                     )

#                 decoded_queries = processing_class.batch_decode(queries, skip_special_tokens=True)
#                 decoded_model_responses = processing_class.batch_decode(postprocessed_responses_agent1, skip_special_tokens=True)
                
#                 current_micro_batch_scores = []
#                 for i in range(queries.shape[0]): 
#                     agent1_generated_text = decoded_model_responses[i]
#                     agent2_img_A = extra_info["agent2_image_A_pil"][i]
#                     agent2_img_B = extra_info["agent2_image_B_pil"][i]
#                     agent2_is_A_correct = extra_info["agent2_correct_choice_is_A"][i]
                    
#                     score_val_tensor = get_agent2_reward_for_ppo(
#                         agent1_generated_text=agent1_generated_text,
#                         agent2_image_A_pil=agent2_img_A,
#                         agent2_image_B_pil=agent2_img_B,
#                         agent2_correct_choice_is_A=agent2_is_A_correct,
#                         agent2_model_components=self.agent2_components,
#                         device_for_reward_tensor=self.accelerator.device 
#                     )
#                     current_micro_batch_scores.append(score_val_tensor.item()) 

#                 table["query"].extend(gather_object(decoded_queries))
#                 table["model response"].extend(gather_object(decoded_model_responses))
#                 table["score"].extend(gather_object(current_micro_batch_scores))

#             if sampling: 
#                 break 
        
#         df = pd.DataFrame(table)

#         if self.accelerator.is_main_process:
#             if is_rich_available(): 
#                 print_rich_table(df.iloc[0 : 0 + 5]) 
            
#             if "wandb" in self.args.report_to:
#                 import wandb 
#                 if wandb.run is not None:
#                     wandb.log({"completions": wandb.Table(dataframe=df)})

#             if "comet_ml" in self.args.report_to:
#                 log_table_to_comet_experiment(
#                     name="completions.csv", 
#                     table=df,
#                 )

#     def _save_checkpoint(self, model, trial):
#         # Call the superclass's method to save the model and other standard files
#         super()._save_checkpoint(model, trial)
#         checkpoint_folder = os.path.join(self.args.output_dir, f"checkpoint-{self.state.global_step}")
#         if self.accelerator.is_main_process:
#             # Save processor and tokenizer
#             if self.processing_class:
#                 try:
#                     self.processing_class.save_pretrained(checkpoint_folder)
#                     self.accelerator.print(f"Agent 1 processor and tokenizer saved to {checkpoint_folder}")
#                 except Exception as e:
#                     self.accelerator.print(f"Error saving Agent 1 processor/tokenizer: {e}")
#             else:
#                 self.accelerator.print("Warning: self.processing_class not found, cannot save tokenizer/processor.")

#             # Save LoRA adapters if the model is a PEFT model
#             # The `model` argument to _save_checkpoint is self.model_wrapped, which is PolicyAndValueWrapper.
#             # The actual policy model is self.model.policy (AutoModelForCausalLMWithValueHead).
#             actual_policy_model = self.accelerator.unwrap_model(self.model.policy) 
#             peft_model_to_save = None

#             # if is_peft_available(): # from transformers.utils import is_peft_available
#             from peft import PeftModel
#             if isinstance(actual_policy_model, PeftModel):
#                 peft_model_to_save = actual_policy_model
#             elif hasattr(actual_policy_model, 'pretrained_model') and isinstance(actual_policy_model.pretrained_model, PeftModel):
#                 peft_model_to_save = actual_policy_model.pretrained_model
            
#             if peft_model_to_save:
#                 try:
#                     peft_model_to_save.save_pretrained(checkpoint_folder)
#                     self.accelerator.print(f"LoRA adapters saved to {checkpoint_folder}")
#                 except Exception as e:
#                     self.accelerator.print(f"Error saving LoRA adapters: {e}")
#             elif self.is_peft_model: # is_peft_model is passed to PPOTrainer constructor
#                  self.accelerator.print("Warning: Model is marked as PEFT, but could not find PeftModel instance to save adapters.")
def main(args):
    # --- Configuration from args ---
    AGENT1_MODEL_NAME = args.agent1_model_name
    DATASET_ROOT_PATH = args.dataset_root_path
    DISTORTION_TYPE = args.distortion_type
    DIFFICULTY_LEVEL = args.difficulty_level

    # Determine gradient_accumulation_steps based on args.rollout_batch_size
    if args.rollout_batch_size > 3:
        # Batch size > 3, so enable accumulation.
        # Use user-defined steps if > 1, otherwise default to 2.
        user_grad_accum_steps = getattr(args, 'gradient_accumulation_steps', None)
        if user_grad_accum_steps is not None and user_grad_accum_steps > 1:
            effective_grad_accum_steps = user_grad_accum_steps
        else:
            effective_grad_accum_steps = 2 # Default to 2 for accumulation
    else: # rollout_batch_size <= 3
        effective_grad_accum_steps = 1 # No accumulation
    effective_grad_accum_steps= args.gradient_accumulation_steps # User override
    if args.agent1_mapping == 1:
        device_map = "balanced_low_0"
    else:
        device_map = "auto"
    # print(args.rollout_batch_size // args.micro_train_batch_size if args.micro_train_batch_size > 0 and args.rollout_batch_size % args.micro_train_batch_size == 0 else 1)
    # print(args.rollout_batch_size,args.micro_train_batch_size)
    # print(args.micro_train_batch_size)
    # hj()
    # parser.add_argument("--rollout_batch_size", type=int, default=512)
    # parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    # parser.add_argument("--gradient_accumulation_steps", type=int, default=128)
    print('logging to', args.report_to)
    ppo_config_params = {
        "learning_rate": args.actor_learning_rate, 
        "batch_size": args.rollout_batch_size, # Standard PPO rollout batch size
        "mini_batch_size": args.micro_train_batch_size, # PPO SGD mini-batch size
        "gradient_accumulation_steps": effective_grad_accum_steps, # Use the determined value
        "per_device_train_batch_size": args.per_device_train_batch_size, # Pass per_device_train_batch_size to PPOConfig
        # 'num_mini_batches': args.gradient_accumulation_steps,
        "kl_coef": args.init_kl_coef, # This is the initial KL coefficient
        "num_ppo_epochs": args.max_epochs, # Corrected to ppo_epochs
        "seed": args.seed,
        "gamma": args.gamma,
        "lam": args.lambd, 
        "cliprange": args.eps_clip,    
        "cliprange_value": args.value_clip, 
        "whiten_rewards": args.normalize_reward, 
        "max_grad_norm": args.max_norm,
        "vf_coef": getattr(args, 'ptx_coef', 0.05),
        "kl_estimator": 'k1',
        'report_to':args.report_to, 
        "response_length": args.generate_max_len, 
        "temperature": args.temperature, 
        # num_mini_batches will be derived by PPOConfig from batch_size and mini_batch_size
        # "num_mini_batches": args.rollout_batch_size // args.micro_train_batch_size if args.micro_train_batch_size > 0 and args.rollout_batch_size % args.micro_train_batch_size == 0 else 1,
        "total_episodes": None, # PPOTrainer calculates its own internal 'total_episodes'
        # "exp_name": "clevr_ppo_experiment",
        "local_rollout_forward_batch_size": args.per_device_train_batch_size, # Added to reduce OOM during generation
        "num_sample_generations": args.num_sample_generations,
        "save_steps": args.save_steps, # Add save_steps from args
        "output_dir": args.save_path # Add output_dir for checkpoints
    }

    # Add target_kl if kl_penalty is 'kl' and adaptive control is not used/available
    # if 'kl_penalty' not in ppo_config_params or ppo_config_params.get('kl_penalty') == 'kl':
    #     if not hasattr(args, 'adap_kl_ctrl') or not args.adap_kl_ctrl: # If adaptive KL is not a concept here
    #         ppo_config_params['target_kl'] = getattr(args, 'target_kl', 0.1) # A common default for target_kl
    
    # if hasattr(args, 'ppo_config_log_with'): ppo_config_params["log_with"] = args.ppo_config_log_with

    # args.ppo_config_log_with = args.ppo_config_log_with

    # Seed everything for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ppo_config = PPOConfig(**ppo_config_params)
    # --- Model Loading ---
    print(f"Loading base model for Agent 1 ({AGENT1_MODEL_NAME}) using Actor class...")
    actor_kwargs = {
        "use_flash_attention_2": args.flash_attn,
        "bf16": args.bf16,
        "load_in_4bit": args.load_in_4bit,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.target_modules if args.lora_rank > 0 else None,
        "packing_samples": args.packing_samples if hasattr(args, 'packing_samples') else False,
        'device_map': 'balanced_low_0'
    }
    
    # DeepSpeed configuration (simplified example)
    # ds_config for Actor class if stage 3 is used
    # The Actor class internally creates HfDeepSpeedConfig if ds_config is passed and stage is 3
    if args.zero_stage == 3 and hasattr(args, 'local_rank') and args.local_rank != -1 : # Assuming local_rank indicates DS usage
        # A more complete ds_config would be loaded from a file or a more detailed dict
        actor_kwargs["ds_config"] = {
            "zero_optimization": {"stage": args.zero_stage} 
            # Add other necessary DeepSpeed parameters from args if your Actor/setup needs them
        }
        # Actor handles its own device_map with DeepSpeed Stage 3.
    # elif not args.load_in_4bit : # If not DS stage 3 and not 4bit, set device_map for single/multi GPU without DS Stage 3
    #      actor_kwargs["device_map"] = {"":torch.cuda.current_device()} if torch.cuda.is_available() else "auto"


    actor_instance = Actor(AGENT1_MODEL_NAME, **actor_kwargs)
    base_hf_model = actor_instance.model # This is the HuggingFace model (PreTrainedModel or PeftModel)

    print(f"Base model loaded. Now wrapping with Value Head for PPO.")
    # Wrap the base_hf_model with AutoModelForCausalLMWithValueHead
    # This adds a value head to the already configured base_hf_model
    agent1_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        base_hf_model, # Pass the instantiated Hugging Face model
        trust_remote_code=True, # As per original logic
        device_map = actor_kwargs['device_map'],
        # The config (including LoRA if applied by Actor) is part of base_hf_model
        # Quantization is handled by Actor for the base model. Value head is typically not quantized.
    )
    print(f"Agent 1 ({AGENT1_MODEL_NAME}) including Value Head loaded successfully.")

    # Load processor and tokenizer
    # These are generally tied to the original model name, not the class used for loading
    agent1_processor = AutoProcessor.from_pretrained(AGENT1_MODEL_NAME, trust_remote_code=True)
    agent1_tokenizer = agent1_processor.tokenizer
    
    # Ensure tokenizer pad token and model config (for both base and PPO model) are consistent
    if agent1_tokenizer.pad_token is None:
        agent1_tokenizer.pad_token = agent1_tokenizer.eos_token
    
    if agent1_model.config.pad_token_id is None and agent1_tokenizer.pad_token_id is not None:
        agent1_model.config.pad_token_id = agent1_tokenizer.pad_token_id
    # Also ensure the original base model's config has pad_token_id if PPO trainer might access it through agent1_model.pretrained_model
    if base_hf_model.config.pad_token_id is None and agent1_tokenizer.pad_token_id is not None:
        base_hf_model.config.pad_token_id = agent1_tokenizer.pad_token_id


    # --- Load Agent 2 (Fixed Evaluation Model) ---
    print(f"Loading Agent 2 model: {args.agent2_model_name}...")
    # Agent 2 is not trained with PPO, so no Value Head needed from TRL.
    # We can use Actor class if it supports loading without Peft/ValueHead or load directly.
    # For simplicity, let's use the Actor class if it can return a plain model, or direct HF loading.
    # Assuming Actor class can take similar args for loading.
    # If Agent 2 uses LoRA, the Actor class would handle it.
    agent2_actor_kwargs = {
        "use_flash_attention_2": args.flash_attn, # Assuming Agent 2 might also benefit
        "bf16": args.agent2_bf16,
        "load_in_4bit": args.agent2_load_in_4bit,
        # Add LoRA for Agent 2 if args are provided and lora_rank > 0 for agent2
        # "lora_rank": args.agent2_lora_rank, ...
    }
    # Device map for Agent 2 - can be different from Agent 1
    # To avoid OOM, if both are large models, consider putting Agent 2 on a different GPU if available or CPU (slower).
    # For now, try to load on current_device or auto.
    # If deepspeed is used for agent1, agent2 might not be part of that. Manual device placement needed.
    # GPU layout: the listener (Agent 2) goes on the current CUDA device (normally
    # cuda:0); the speaker (Agent 1) uses actor_kwargs["device_map"] ("balanced_low_0"),
    # which splits it across the visible GPUs and keeps GPU 0 as free as possible.
    if not args.agent2_load_in_4bit: # if not 4bit, specify device map
        agent2_actor_kwargs["device_map"] = {"":torch.cuda.current_device()} if torch.cuda.is_available() else "auto"
    
    # If Agent 2 should be identical to Agent 1's base (e.g. same pretrained, no separate LoRA for A2)
    # you could potentially reuse base_hf_model, but loading separately gives more flexibility.
    try:
        # Using Actor to load Agent2, it returns the underlying model.
        agent2_actor_instance = Actor(args.agent2_model_name, **agent2_actor_kwargs)
        agent2_model = agent2_actor_instance.model 
    except Exception as e:
        print(f"Could not load Agent 2 using Actor class: {e}. Trying with AutoModelForCausalLM.")
        # Fallback or alternative: Load Agent 2 directly using AutoModelForCausalLM
        quantization_config_agent2 = BitsAndBytesConfig(
            load_in_4bit=args.agent2_load_in_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.agent2_bf16 else torch.float32,
            bnb_4bit_use_double_quant=True,
        ) if args.agent2_load_in_4bit else None

        agent2_model = AutoModelForCausalLM.from_pretrained(
            args.agent2_model_name,
            torch_dtype=torch.bfloat16 if args.agent2_bf16 and not args.agent2_load_in_4bit else None,
            quantization_config=quantization_config_agent2,
            device_map=agent2_actor_kwargs.get("device_map", "auto"), # Use pre-determined device_map or auto
            trust_remote_code=True
        )
    agent2_model.eval() # Set Agent 2 to evaluation mode

    agent2_processor = AutoProcessor.from_pretrained(args.agent2_model_name, trust_remote_code=True)
    agent2_tokenizer = agent2_processor.tokenizer
    if agent2_tokenizer.pad_token is None: agent2_tokenizer.pad_token = agent2_tokenizer.eos_token
    if agent2_model.config.pad_token_id is None and agent2_tokenizer.pad_token_id is not None: agent2_model.config.pad_token_id = agent2_tokenizer.pad_token_id
    
    # Debug: Print image token details for Agent 2's tokenizer
    if hasattr(agent2_tokenizer, 'image_token'):
        print(f"[Agent 2 Tokenizer Debug] image_token string: {agent2_tokenizer.image_token}")
        if agent2_tokenizer.image_token in agent2_tokenizer.get_vocab():
            print(f"[Agent 2 Tokenizer Debug] image_token ID: {agent2_tokenizer.convert_tokens_to_ids(agent2_tokenizer.image_token)}")
        else:
            print(f"[Agent 2 Tokenizer Debug] image_token '{agent2_tokenizer.image_token}' not in vocab.")
    elif hasattr(agent2_processor, 'image_token'): # Sometimes it's on the processor
        print(f"[Agent 2 Processor Debug] image_token string: {agent2_processor.image_token}")
        # Processors might not have convert_tokens_to_ids directly, tokenizer should be used
        if agent2_processor.image_token in agent2_tokenizer.get_vocab():
             print(f"[Agent 2 Processor Debug] image_token ID: {agent2_tokenizer.convert_tokens_to_ids(agent2_processor.image_token)}")
        else:
            print(f"[Agent 2 Processor Debug] image_token '{agent2_processor.image_token}' not in tokenizer vocab.")
    else:
        print("[Agent 2 Tokenizer Debug] Neither tokenizer nor processor has an 'image_token' attribute easily accessible.")
        # You might need to inspect agent2_tokenizer.special_tokens_map or vocab for image-related tokens
        # For Qwen, it might be something like '<img>' or a specific ID like 151646 for some versions.
        # Try to find it: 
        found_image_token_id = None
        possible_image_tokens = ['<image>', '<img>'] # Add other candidates if known
        for token_str in possible_image_tokens:
            if token_str in agent2_tokenizer.get_vocab():
                found_image_token_id = agent2_tokenizer.convert_tokens_to_ids(token_str)
                print(f"[Agent 2 Tokenizer Debug] Found '{token_str}' in vocab with ID: {found_image_token_id}")
                break
        if not found_image_token_id:
            print("[Agent 2 Tokenizer Debug] Could not find common image token strings in vocab.")
    # End Debug

    print(f"Agent 2 ({args.agent2_model_name}) loaded successfully.")

    agent2_generation_kwargs = {
        "max_new_tokens": args.agent2_generate_max_len,
        "temperature": args.agent2_temperature,
        "top_p": args.agent2_top_p,
        "top_k": args.agent2_top_k,
        "do_sample": False, # Typically True for more diverse responses from Agent 2
        "pad_token_id": agent2_tokenizer.pad_token_id,
        "eos_token_id": agent2_tokenizer.eos_token_id,
    }
    if agent2_generation_kwargs["eos_token_id"] is None:
        print(f"Warning: EOS token for Agent 2 not set in tokenizer. Model: {args.agent2_model_name}")


    # --- Instantiate Datasets ---
    print(f"Initializing base dataset from: {DATASET_ROOT_PATH}")
    try:
        base_train_dataset = SceneImageDataset(root=DATASET_ROOT_PATH, split="train")
    except Exception as e:
        print(f"Error initializing base dataset: {e}. Ensure DATASET_ROOT_PATH is correct and dataset is valid.")
        exit()
        
    # Use a smaller subset for faster iteration during development/debugging
    if hasattr(args, 'max_samples') and args.max_samples < len(base_train_dataset):
         # Ensure base_train_dataset.data is a pandas DataFrame for .sample()
         if hasattr(base_train_dataset, 'data') and hasattr(base_train_dataset.data, 'sample'):
             base_train_dataset.data = base_train_dataset.data.sample(n=int(args.max_samples), random_state=args.seed).reset_index(drop=True)
             print(f"Sampled base_train_dataset to {args.max_samples} samples.")
         else:
             print(f"Warning: Could not sample base_train_dataset. Does it have a 'data' attribute that is a DataFrame?")


    train_dataset = AdaptiveCommunicationDataset(
        base_dataset=base_train_dataset,
        distortion_type=DISTORTION_TYPE,
        difficulty_level=DIFFICULTY_LEVEL
    )
    print(f"Initialized AdaptiveCommunicationDataset with {len(train_dataset)} samples.")

    # --- Create Evaluation Dataset (if num_sample_generations > 0 or eval_steps is set) ---
    eval_dataset_for_ppo = None
    if args.num_sample_generations > 0: # Or other conditions that trigger evaluation
        print(f"Initializing evaluation dataset from: {DATASET_ROOT_PATH}, val split, max_samples={args.max_eval_samples}")
        try:
            # Using "train" split for eval for simplicity, consider "val" if available and different
            base_eval_dataset = SceneImageDataset(root=DATASET_ROOT_PATH, split="val") 
        except Exception as e:
            print(f"Error initializing base dataset for evaluation: {e}. Evaluation might be skipped.")
            base_eval_dataset = None

        if base_eval_dataset and hasattr(args, 'max_eval_samples') and args.max_eval_samples < len(base_eval_dataset):
            if hasattr(base_eval_dataset, 'data') and hasattr(base_eval_dataset.data, 'sample'):
                base_eval_dataset.data = base_eval_dataset.data.sample(n=int(args.max_eval_samples), random_state=args.seed).reset_index(drop=True)
                print(f"Sampled base_eval_dataset to {args.max_eval_samples} samples.")
            else:
                print(f"Warning: Could not sample base_eval_dataset.")
        
        if base_eval_dataset:
            eval_dataset_for_ppo = AdaptiveCommunicationDataset(
                base_dataset=base_eval_dataset,
                distortion_type=DISTORTION_TYPE, # Can be same or different for eval
                difficulty_level=DIFFICULTY_LEVEL
            )
            print(f"Initialized evaluation dataset with {len(eval_dataset_for_ppo)} samples.")
        else:
            print("Warning: Evaluation dataset could not be created. Sample generation might fail or be skipped.")

    # Create a partial function for the collate_fn to pass processor and tokenizer
    custom_collate_fn = functools.partial(collate_fn, agent1_processor=agent1_processor, agent1_tokenizer=agent1_tokenizer)

    # Instantiate ClevrPPOTrainer
    # Note: The base PPOTrainer expects `reward_model` in its init. 
    # We are passing agent2_model here, but our custom _get_task_scores won't use ppo_trainer.reward_model.
    # It might be cleaner for base PPOTrainer to allow reward_model=None if a custom score function is used.
    # For now, satisfying the signature.
    ppo_trainer = CustomPPOTrainer(
        args=ppo_config,
        model=agent1_model, # This is the AutoModelForCausalLMWithValueHead for Agent 1
        ref_model=None, # PPOTrainer will create a reference if needed
        reward_model=agent2_model, # Passed to base, but ClevrPPOTrainer._get_task_scores uses its own logic
        processing_class=agent1_processor, # Pass processor for tokenizer/decode in base
        train_dataset=train_dataset, 
        eval_dataset=eval_dataset_for_ppo, # Pass the created eval_dataset
        data_collator=custom_collate_fn,
        is_peft_model= args.is_peft_model,
        agent2_components={
            "model": agent2_model,
            "processor": agent2_processor,
            "tokenizer": agent2_tokenizer,
            "generation_kwargs": agent2_generation_kwargs,
            "eval_device": torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
        }, # Custom arg for our subclass
        eval_device_for_agent2=torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu"), # Custom arg for our subclass
        get_logit_reward=args.get_logit_reward
        # custom_reward_handler_args was added to base __init__, but we store directly in subclass
    )

    # --- Start Training ---
    # print(f"\nStarting PPO training using ClevrPPOTrainer for {ppo_config.num_ppo_epochs} epochs (total updates: {ppo_config.num_total_batches})...")
    ppo_trainer.train() # This now calls the full PPO loop from the (modified) base PPOTrainer
    # The old custom loop below this point should be removed.

    # --- Save the final model (handled by PPOTrainer callbacks or on_train_end if configured) ---
    # If explicit final save is still needed outside of trainer's logic:
    # final_save_path = Path(args.save_path) / f"{AGENT1_MODEL_NAME.split('/')[-1]}_adapted_agent_final"
    # final_save_path.mkdir(parents=True, exist_ok=True)
    # ppo_trainer.save_model(str(final_save_path))
    # agent1_tokenizer.save_pretrained(str(final_save_path))
    # if hasattr(agent1_processor, 'save_pretrained'):
    #     agent1_processor.save_pretrained(str(final_save_path))
    # print(f"Final model and tokenizer/processor saved to {final_save_path}")

    print("Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Add a new argument for max_eval_samples
    parser.add_argument("--max_eval_samples", type=int, default=100, help="Max number of samples for evaluation dataset")
    parser.add_argument("--num_sample_generations", type=int, default=10, help="Number of sample generations during PPO training") # Add if not present
    # 
    # Ray and vLLM
    parser.add_argument("--ref_num_nodes", type=int, default=1, help="number of nodes for reference")
    parser.add_argument("--ref_num_gpus_per_node", type=int, default=8, help="number of gpus per node for reference")
    parser.add_argument("--reward_num_nodes", type=int, default=1, help="number of nodes for reward model")
    parser.add_argument(
        "--reward_num_gpus_per_node", type=int, default=8, help="number of gpus per node for reward model"
    )
    parser.add_argument(
        "--colocate_actor_ref",
        action="store_true",
        default=False,
        help="whether to colocate reference and actor model, if true, they will share same gpus.",
    )
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--run_name", type=str, default="ppo")

    parser.add_argument("--actor_num_nodes", type=int, default=1, help="number of nodes for actor")
    parser.add_argument("--is_peft_model", type=bool, default=True, help="whether to use peft model")
    parser.add_argument("--actor_num_gpus_per_node", type=int, default=8, help="number of gpus per node for actor")
    parser.add_argument("--critic_num_nodes", type=int, default=1, help="number of nodes for critic")
    parser.add_argument("--critic_num_gpus_per_node", type=int, default=8, help="number of gpus per node for critic")
    parser.add_argument(
        "--colocate_critic_reward",
        action="store_true",
        default=False,
        help="whether to colocate critic and reward model, if true, they will share same gpus.",
    )
    parser.add_argument(
        "--colocate_all_models",
        action="store_true",
        default=False,
        help="whether to colocate all models (including vLLM engines), if true, they will share same gpus.",
    )

    # optional vLLM for text generation
    parser.add_argument(
        "--vllm_num_engines", type=int, default=None, help="number of vLLM Engines, set to 0 to disable vLLM"
    )
    parser.add_argument(
        "--vllm_tensor_parallel_size",
        type=int,
        default=1,
        help="tensor parallel size of vLLM Engine for multi-GPU inference",
    )
    parser.add_argument("--vllm_sync_backend", type=str, default="nccl", help="DeepSpeed -> vLLM weight sync backend")
    parser.add_argument("--vllm_sync_with_ray", action="store_true", default=False)
    parser.add_argument("--enable_prefix_caching", action="store_true", default=False)
    parser.add_argument("--enforce_eager", action="store_true", default=False, help="Disable CUDA graph in vLLM")
    parser.add_argument(
        "--vllm_enable_sleep",
        action="store_true",
        default=False,
        help="Enable sleep mode for vLLM when using --colocate_all_models",
    )
    parser.add_argument(
        "--vllm_gpu_memory_utilization",
        type=float,
        default=0.9,
        help="vLLM gpu_memory_utilization",
    )

    # Checkpoints
    parser.add_argument("--eval_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=2)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--ckpt_path", type=str, default="./ckpt/checkpoints_ppo_ray")
    parser.add_argument("--save_hf_ckpt", action="store_true", default=False)
    parser.add_argument("--disable_ds_ckpt", action="store_true", default=False)
    parser.add_argument("--max_ckpt_num", type=int, default=3)
    parser.add_argument("--max_ckpt_mem", type=int, default=1e8)
    parser.add_argument("--load_checkpoint", action="store_true", default=False)

    # DeepSpeed
    parser.add_argument("--local_rank", type=int, default=-1, help="local_rank for deepspeed")
    parser.add_argument("--zero_stage", type=int, default=2, help="DeepSpeed ZeRO stage")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=False, help="Enable bfloat16")
    ## Make EMA as an optional feature
    parser.add_argument("--enable_ema", action="store_true", help="Enable EMA checkpoint for the model.")
    parser.add_argument("--zpg", type=int, default=1, help="ZeRO++ max partition size")
    parser.add_argument("--adam_offload", action="store_true", default=False, help="Offload Adam Optimizer")
    parser.add_argument("--actor_init_on_gpu", action="store_true", default=False)
    parser.add_argument("--flash_attn", action="store_true", default=False, help="Enable FlashAttention2")
    parser.add_argument("--grad_accum_dtype", type=str, default=None, help="Adam grad accum data type")
    parser.add_argument("--overlap_comm", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing_use_reentrant", action="store_true", default=False)
    parser.add_argument("--disable_fast_tokenizer", action="store_true", default=False)
    parser.add_argument(
        "--deepspeed_enable_sleep",
        action="store_true",
        default=False,
        help="Enable sleep mode for deepspeed when using --colocate_all_models",
    )

    # packing samples using Flash Attention2
    parser.add_argument("--packing_samples", action="store_true", default=False)

    # LoRA
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--target_modules", type=str, nargs="*", default="all-linear")
    parser.add_argument("--lora_dropout", type=float, default=0)

    # PPO
    # parser.add_argument("--save_path", type=str, default="/lustre/groups/eml/datasets/ppo-3/")
    parser.add_argument("--save_path", type=str, default="/lustre/groups/eml/datasets/ppo-4/")

    parser.add_argument("--num_episodes", type=int, default=1)

    # ROLLOUT_BATCH_SIZE=512
# STEP_BATCH_SZIE=256
# ROLLOUT_PER_DEVICE_BATCH_SIZE=64
# REWARD_MODEL_PER_DEVICE_BATCH_SIZE=16
# STEP_PER_DEVICE_BATCH_SIZE=16
# NOPTEPOCHS=2

    parser.add_argument("--rollout_batch_size", type=int, default=512)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=128)

    parser.add_argument("--micro_rollout_batch_size", type=int, default=8)
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--prompt_max_len", type=int, default=1024, help="Max tokens for each prompt")
    parser.add_argument("--generate_max_len", type=int, default=1024, help="Max tokens to generate in PPO")
    parser.add_argument("--max_len", type=int, default=None, help="deprecated max_len")
    parser.add_argument("--max_samples", type=int, default=1e8, help="Max number of samples")
    parser.add_argument("--max_norm", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--l2", type=float, default=0.0, help="weight decay loss")
    parser.add_argument("--ptx_coef", type=float, default=0.05, help="PPO-ptx loss coef (maps to vf_coef in PPOConfig)")
    parser.add_argument("--eps_clip", type=float, default=0.2, help="PPO clip range (maps to cliprange in PPOConfig)")
    parser.add_argument("--value_clip", type=float, default=0.2, help="PPO value clip range (maps to cliprange_value in PPOConfig)")
    parser.add_argument("--init_kl_coef", type=float, default=0.01, help="KL penalty in PPO (maps to kl_coef in PPOConfig)")
    parser.add_argument("--normalize_reward", action="store_true", default=False, help="Enable Reward Normazation (maps to whiten_rewards in PPOConfig)")
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freezing_actor_steps", type=int, default=-1, help="Used for critic initialization")
    parser.add_argument(
        "--n_samples_per_prompt", type=int, default=1, help="number of responses for each prompt in generation"
    )
    parser.add_argument("--save_value_network", action="store_true", default=False, help="Save critic model")
    parser.add_argument("--actor_learning_rate", type=float, default=1e-6)
    parser.add_argument("--critic_learning_rate", type=float, default=9e-6)
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lambd", type=float, default=0.95, help="PPO GAE lambd")
    parser.add_argument("--gamma", type=float, default=1, help="PPO GAE gamma")
    parser.add_argument("--micro_train_batch_size", type=int, default=3, help="batch size per GPU")
    parser.add_argument("--train_batch_size", type=int, default=128, help="Global training batch size")
    parser.add_argument("--kl_estimator", type=str, choices=["k1", "k2", "k3"], help="In GRPO, k3 is utilized as the loss function, while k2, when used as the loss, is nearly equivalent to k1.")
    parser.add_argument("--dataset_root_path", type=str, required=True, help="Path to dataset root (CLEVR or CUB)")
    parser.add_argument("--distortion_type", type=str, default="central_scotoma", help="Type of image distortion")
    parser.add_argument("--difficulty_level", type=int, default=1, help="Distortion difficulty level")
    parser.add_argument("--agent1_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 1 model name (Hugging Face)")
    parser.add_argument("--aux_loss_coef", type=float, default=0, help="MoE balancing loss")
    parser.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.95), help="Betas for Adam optimizer")
    parser.add_argument("--reward_clip_range", type=float, nargs=2, default=(-10, 10), help="Reward clip range")
    parser.add_argument(
        "--freeze_prefix",
        type=str,
        nargs="+",
        default=None,
        help="List of parameter name prefixes to freeze during training",
    )
    parser.add_argument("--drop_maxlen", action="store_true", default=False)
    parser.add_argument("--max_pixels", type=int, default=640 * 28 * 28, help="Max pixels for image")
    parser.add_argument("--min_pixels", type=int, default=4 * 28 * 28, help="Min pixels for image")
    # Reinforce
    parser.add_argument(
        "--advantage_estimator",
        type=str,
        choices=["gae", "reinforce", "rloo", "reinforce_baseline", "group_norm"],
        default="gae",
        help="Choose advantage estimation method: gae, reinforce, rloo, reinforce_baseline, group_norm",
    )
    parser.add_argument("--use_kl_loss", action="store_true", default=False, help="whether to use KL loss from GRPO")

    # Context Parallel
    parser.add_argument("--ring_attn_size", type=int, default=1, help="Ring attention group size")
    parser.add_argument(
        "--ring_head_stride",
        type=int,
        default=1,
        help="the number of heads to do ring attention each time. "
        "It should be a divisor of the number of heads. "
        "A larger value may results in faster training but will consume more memory.",
    )

    #  Models
    parser.add_argument("--pretrain", type=str, default=None, help="HF model name or path")
    parser.add_argument("--reward_pretrain", type=str, default=None, help="HF model name or path")
    parser.add_argument("--remote_rm_url", type=str, default=None, help="remote RM API (HTTP)")
    parser.add_argument("--critic_pretrain", type=str, default=None, help="HF model name or path")
    parser.add_argument("--value_head_prefix", type=str, default="score")
    parser.add_argument("--ref_reward_offload", action="store_true", default=False)

    # Custom dataset
    parser.add_argument("--prompt_data", type=str, default=None, help="HF dataset name or path")
    parser.add_argument(
        "--prompt_data_probs",
        type=str,
        default="1.0",
        help="sampling probs for datasets",
    )
    parser.add_argument("--prompt_split", type=str, default="train")
    parser.add_argument("--pretrain_data", type=str, default=None, help="HF dataset name or path")
    parser.add_argument(
        "--pretrain_data_probs",
        type=str,
        default="1.0",
        help="sampling probs for datasets",
    )
    parser.add_argument("--pretrain_split", type=str, default="train")

    parser.add_argument("--input_key", type=str, default="input", help="JSON dataset key")
    parser.add_argument("--label_key", type=str, default="answer", help="JSON dataset key")
    parser.add_argument("--input_template", type=str, default=None)
    parser.add_argument(
        "--apply_chat_template", action="store_true", default=False, help="Use HF tokenizer chat template"
    )

    # wandb parameters
    parser.add_argument("--use_wandb", type=str, default=None)
    parser.add_argument("--wandb_org", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="openrlhf_train_ppo")
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default="ppo_%s" % datetime.now().strftime("%m%dT%H:%M"),
    )

    # TensorBoard parameters
    parser.add_argument("--use_tensorboard", type=str, default=None, help="TensorBoard logging path")

    # performance tuning
    parser.add_argument("--perf", action="store_true", default=False)

    # ModelScope parameters
    parser.add_argument("--use_ms", action="store_true", default=False)

    # Filter parameters
    parser.add_argument("--enable_accuracy_filter", action="store_true", default=False)
    parser.add_argument("--freezing_filter_steps", type=int, default=-1)
    parser.add_argument("--accuracy_lower_bound", type=float, default=0.1, help="Lower bound for accuracy")
    parser.add_argument("--accuracy_upper_bound", type=float, default=0.9, help="Upper bound for accuracy")

    # Experimental parameters
    parser.add_argument("--use_dapo", action="store_true", default=False)
    parser.add_argument("--use_adora", action="store_true", default=False)
    parser.add_argument("--adora_lamda", type=float, default=0.1)
    parser.add_argument("--agent1_mapping", type=int, default=1)
    

    # --- Arguments for Agent 2 ---
    parser.add_argument("--agent2_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 2 model name (Hugging Face)")
    parser.add_argument("--agent2_load_in_4bit", action="store_true", default=False, help="Enable 4-bit quantization for Agent 2")
    parser.add_argument("--agent2_bf16", action="store_true", default=True, help="Use bfloat16 for Agent 2 (if not 4-bit)")
    # Add LoRA arguments for Agent 2 if you plan to use a LoRA-adapted Agent 2
    # parser.add_argument("--agent2_lora_rank", type=int, default=0, help="LoRA rank for Agent 2 (0 to disable LoRA)")
    # parser.add_argument("--agent2_lora_alpha", type=int, default=16)
    # parser.add_argument("--agent2_target_modules", type=str, nargs="*", default="all-linear")
    # parser.add_argument("--agent2_lora_dropout", type=float, default=0)
    parser.add_argument("--agent2_generate_max_len", type=int, default=100, help="Max new tokens for Agent 2 generation")
    parser.add_argument("--agent2_temperature", type=float, default=1, help="Temperature for Agent 2 generation")
    parser.add_argument("--agent2_top_p", type=float, default=1.0, help="Top-p for Agent 2 generation")
    parser.add_argument("--agent2_top_k", type=float, default=50, help="Top-k for Agent 2 generation")
    # Warning: type=bool turns any non-empty string into True, so "--get_logit_reward False"
    # still enables it. Leave the option out to use the listener's text answer.
    parser.add_argument("--get_logit_reward", type=bool, default=False)

    # parser.add_argument("--save_steps", type=int, default=-1, help="Save model every n steps") # Already exists above

    args = parser.parse_args()

    # Configure logging integrations based on args.report_to
    if args.report_to == "wandb":
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if args.wandb_org:
            os.environ["WANDB_ENTITY"] = args.wandb_org
        if args.wandb_run_name:
            os.environ["WANDB_NAME"] = args.wandb_run_name
        
        # Ensure WANDB_MODE is not 'disabled' if report_to is 'wandb'.
        # If it was set to 'disabled' by default or a previous conflicting setting,
        # remove it to allow wandb to operate in its default mode (online/offline based on config).
        if os.environ.get("WANDB_MODE") == "disabled":
            del os.environ["WANDB_MODE"]
        # You can explicitly set os.environ["WANDB_MODE"] = "online" or "offline" here if preferred
        # For example: os.environ["WANDB_MODE"] = "online"

    elif args.report_to == "tensorboard":
        # If using tensorboard, and they are mutually exclusive, disable wandb.
        os.environ["WANDB_MODE"] = "disabled"
    else:
        # If report_to is 'none' or any other value, disable wandb.
        os.environ["WANDB_MODE"] = "disabled"

    # The PPOConfig object will correctly receive 'report_to': args.report_to
    # via the ppo_config_params dictionary, so PPOConfig's integration setting is fine.

    # Add num_sample_generations to PPOConfig if not already present as an explicit arg for it
    if not hasattr(args, 'num_sample_generations'):
        args.num_sample_generations = 10 # Default value if generate_completions is desired and no specific arg is set

    # Seed everything for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    main(args)