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
from tqdm.auto import tqdm
import re

# This function is used to get the response from the reward model

def get_reward_model_response_logit(
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_model_components: dict, # Contains model, processor, tokenizer, gen_kwargs, device
    device_for_reward_tensor: torch.device,
    threshold: float = 0.9 # You can adjust this threshold as needed
):
    # Logit-based listener answer (used when get_logit_reward is on). Takes the
    # listener's first-token logits for the two answer letters, softmaxes them, and
    # counts the listener as correct only if the probability of the right image is
    # >= threshold (0.9; no caller passes a different value). Returns the same kind
    # of answer string as the text version ("image 1" / "image 2"), so callers can
    # treat both alike, or tensor(-1.0) if the description is empty or the
    # processor returns no pixel_values.
    agent2_model = agent2_model_components["model"]
    agent2_processor = agent2_model_components["processor"]
    agent2_tokenizer = agent2_model_components["tokenizer"]
    agent2_generation_kwargs = agent2_model_components["generation_kwargs"]
    eval_device_for_agent2 = agent2_model_components["eval_device"]

    if not agent1_generated_text.strip():
        return torch.tensor(-1.0, dtype=torch.float32, device=device_for_reward_tensor)
    agent1_generated_text = filter_generated_text(agent1_generated_text)
    # Strict multiple-choice prompt
    prompt_text = (
        f"Given the description below, choose which image the description refers to. "
        f"Answer with only 'a' or 'b'. (a) image 1 (b) image 2. Your answer:\n"
        f"\"{agent1_generated_text}\"\n"
    )
    messages_for_agent2 = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": agent2_image_A_pil},
                {"type": "image", "image": agent2_image_B_pil},
                {"type": "text", "text": prompt_text}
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
    ).to(eval_device_for_agent2)

    # Get token ids for 'a' and 'b'
    a_token_id = agent2_tokenizer("a", add_special_tokens=False)["input_ids"][0]
    b_token_id = agent2_tokenizer("b", add_special_tokens=False)["input_ids"][0]

    with torch.no_grad():
        gen_inputs_agent2 = {"input_ids": inputs_agent2["input_ids"], "attention_mask": inputs_agent2.get("attention_mask")}
        if "pixel_values" in inputs_agent2 and inputs_agent2["pixel_values"] is not None:
            gen_inputs_agent2["pixel_values"] = inputs_agent2["pixel_values"]
        if 'image_grid_thw' in inputs_agent2:
            gen_inputs_agent2["image_grid_thw"] = inputs_agent2['image_grid_thw']
        # Force generation of only 1 token
        current_agent2_gen_config = copy.deepcopy(agent2_generation_kwargs)
        current_agent2_gen_config.max_new_tokens = 1
        # Enable output_scores and return_dict_in_generate
        output = agent2_model.generate(
            **gen_inputs_agent2,
            generation_config=current_agent2_gen_config,
            return_dict_in_generate=True,
            output_scores=True
        )
        # Get the logits for the first generated token
        # output.scores is a list of length 1 (since max_new_tokens=1)
        logits = output.scores[0][0]  # shape: (vocab_size,)
        # Get logits for 'a' and 'b'
        a_logit = logits[a_token_id].item()
        b_logit = logits[b_token_id].item()
        # Compute softmax probabilities
        logits_ab = torch.tensor([a_logit, b_logit], device=logits.device)
        probs = torch.softmax(logits_ab, dim=0)
        a_prob = probs[0].item()
        b_prob = probs[1].item()
        # Determine which is ground truth
        correct_prob = a_prob if agent2_correct_choice_is_A else b_prob
        incorrect_prob = b_prob if agent2_correct_choice_is_A else a_prob
        # Choose answer based on threshold
        # print(f"generated_text: {agent1_generated_text}")
        # print(f"correct_prob: {correct_prob}, incorrect_prob: {incorrect_prob}")
        # print('========================================')
        if correct_prob >= threshold:
            chosen = 'image 1' if agent2_correct_choice_is_A else 'image 2'
        else:
            chosen = 'image 2' if agent2_correct_choice_is_A else 'image 1'
        return chosen


def get_reward_model_response_text(
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_model_components: dict, # Contains model, processor, tokenizer, gen_kwargs, device
    device_for_reward_tensor: torch.device,
    get_stochastic_reward: bool = False
):
    """Ask the listener (Agent 2) which image a description refers to.

    The description is cleaned with filter_generated_text and shown to the
    listener together with its two distorted images. Returns the listener's
    answer as lowercase text (callers look for "image 1" / "image 2"), or
    tensor(-1.0) if the description is empty or the processor returns no
    pixel_values. Greedy vs. sampled answers are decided by
    agent2_model_components["generation_kwargs"], which the entry point builds
    from --stochastic_reward; the get_stochastic_reward argument is not used here.
    Called by get_agent2_reward_for_ppo, get_agent2_eval_for_kto and
    get_agent2_reward_grpo.
    """
    agent2_model = agent2_model_components["model"]
    agent2_processor = agent2_model_components["processor"]
    agent2_tokenizer = agent2_model_components["tokenizer"]
    agent2_generation_kwargs = agent2_model_components["generation_kwargs"]
    eval_device_for_agent2 = agent2_model_components["eval_device"]

    if not agent1_generated_text.strip():
        return torch.tensor(-1.0, dtype=torch.float32, device=device_for_reward_tensor)
    agent1_generated_text = filter_generated_text(agent1_generated_text)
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
        # this was commented out after the refactor
        # agent2_response_ids = agent2_model.generate(**gen_inputs_agent2, **agent2_generation_kwargs)
        # agent2_response_ids = agent2_model.generate(
        #     **gen_inputs_agent2,
        #     generation_config=agent2_generation_kwargs,
        #     return_dict_in_generate=True,
        #     output_scores=True
        # )
        agent2_response_ids = agent2_model.generate(**gen_inputs_agent2, generation_config=current_agent2_gen_config)

    
    agent2_prompt_len = inputs_agent2["input_ids"].shape[1]
    agent2_generated_part_ids = agent2_response_ids[0][agent2_prompt_len:]
    # agent2_generated_part_ids = agent2_response_ids[0]
    agent2_choice_text = agent2_tokenizer.decode(agent2_generated_part_ids, skip_special_tokens=True).strip().lower()
    return agent2_choice_text

def get_agent2_reward_for_ppo(
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_model_components: dict, # Contains model, processor, tokenizer, gen_kwargs, device
    device_for_reward_tensor: torch.device,
    get_logit_reward: bool = False,
    get_stochastic_reward: bool = False
):
    # agent2_choice_text= get_reward_model_response_text(agent1_generated_text, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_model_components, device_for_reward_tensor)
    if get_logit_reward:
        agent2_choice_text= get_reward_model_response_logit(agent1_generated_text, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_model_components, device_for_reward_tensor)
    else:
        agent2_choice_text= get_reward_model_response_text(agent1_generated_text, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_model_components, device_for_reward_tensor, get_stochastic_reward)
    # agent2_choice_text_2 = get_reward_model_response(agent1_generated_text, agent2_image_B_pil,agent2_image_A_pil, agent2_correct_choice_is_A, agent2_model_components, device_for_reward_tensor)
    # # adding this new functonality
    # if not (("image 1" in agent2_choice_text and "image 2" not in agent2_choice_text_2) or ("image 2" in agent2_choice_text and "image 1" not in agent2_choice_text_2)):
    #     return torch.tensor(-1.0, dtype=torch.float32, device=device_for_reward_tensor)
    
    reward_value = 0.0
    agent2_made_correct_choice = False
    if "image 1" in agent2_choice_text and "image 2" not in agent2_choice_text:
        if agent2_correct_choice_is_A: agent2_made_correct_choice = True
    elif "image 2" in agent2_choice_text and "image 1" not in agent2_choice_text:
        if not agent2_correct_choice_is_A: agent2_made_correct_choice = True

    reward_value = 1.0 if agent2_made_correct_choice else -1.0
    return torch.tensor(reward_value, dtype=torch.float32, device=device_for_reward_tensor)



def get_agent2_eval_for_kto_old(
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_components: dict, 
    device_for_eval: torch.device, # Device for agent2 model and inputs
    get_logit_reward: bool = False,
) -> bool: # Returns True if Agent 2 was correct, False otherwise
    agent2_model = agent2_components["model"]
    agent2_processor = agent2_components["processor"]
    agent2_tokenizer = agent2_components["tokenizer"]
    agent2_generation_kwargs = agent2_components["generation_kwargs"]
    # agent2_generation_kwargs['max_new_tokens'] = 100
    # agent2_generation_kwargs['do_sample'] = False
      # eval_device_for_agent2 = agent2_components["eval_device"] # Already passed as device_for_eval
    if not agent1_generated_text.strip():
        return False # Treat empty generation as incorrect for simplicity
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
                    # "text": f"""Please solve the mutliple choice question. Please do not describe the image or reasoning. Only choose from the options given below. \n\n Given the description, choose which image this description refers to. \n Answer with only "a" or "b". Choose from the options provided.\n\n (a) image 1 (First Image) (b) image 2 (Second Image)"""
# 
    prompt_text_for_agent2 = agent2_processor.apply_chat_template(
        messages_for_agent2, 
        tokenize=False, 
        add_generation_prompt=True
    )
    inputs_agent2 = agent2_processor(
        text=[prompt_text_for_agent2],
        images=[agent2_image_A_pil, agent2_image_B_pil],
        return_tensors="pt", padding="longest", truncation=True, max_length=1024 # Max length for processor
    ).to(device_for_eval)

    # --- Debug: Decode the full input to Agent 2 after processor.apply_chat_template ---
    processed_prompt_text_for_agent2_decoded = agent2_tokenizer.decode(inputs_agent2["input_ids"][0], skip_special_tokens=False)
    # --- End Debug ---

    with torch.no_grad():
        gen_inputs_agent2 = {"input_ids": inputs_agent2["input_ids"], "attention_mask": inputs_agent2.get("attention_mask")}
        if "pixel_values" in inputs_agent2 and inputs_agent2["pixel_values"] is not None:
            gen_inputs_agent2["pixel_values"] = inputs_agent2["pixel_values"]
        # else: # This else branch would cause a premature return if pixel_values were missing, which isn't what we want for debugging generation
            # return False # Should not return here if the goal is to debug generation

        if 'image_grid_thw' in inputs_agent2: # Qwen specific
             gen_inputs_agent2["image_grid_thw"] = inputs_agent2['image_grid_thw']
        
        # --- Start New Debug Prints ---
        
        # Create a new GenerationConfig object for modification
        current_agent2_gen_config = copy.deepcopy(agent2_generation_kwargs) # agent2_generation_kwargs is from constructor

        # Ensure max_new_tokens is sufficient for a choice, and not overly large if input is already near max model length
        # The processor above already truncated input to 512. Model's absolute max length might be e.g. 2048 or 4096.
        # We are setting max_NEW_tokens.
        # current_agent2_gen_config.max_new_tokens = max(getattr(current_agent2_gen_config, 'max_new_tokens', 10), 10)
        current_agent2_gen_config.max_new_tokens = 100

        
        # --- End New Debug Prints ---
        
        agent2_response_ids = agent2_model.generate(**gen_inputs_agent2, generation_config=current_agent2_gen_config)
    agent2_prompt_len = inputs_agent2["input_ids"].shape[1]
    # --- Start New Debug Prints for Output ---
    num_generated_tokens = agent2_response_ids.shape[1] - agent2_prompt_len
    
    agent2_generated_part_ids = agent2_response_ids[0][agent2_prompt_len:]
    agent2_choice_text = agent2_tokenizer.decode(agent2_generated_part_ids, skip_special_tokens=True).strip().lower()
    # print(agent2_choice_text)
    agent2_made_correct_choice = False
    if "image 1" in agent2_choice_text.lower() and "image 2" not in agent2_choice_text.lower():
        if agent2_correct_choice_is_A: agent2_made_correct_choice = True
    elif "image 2" in agent2_choice_text.lower() and "image 1" not in agent2_choice_text.lower():
        if not agent2_correct_choice_is_A: agent2_made_correct_choice = True
    # print(agent2_choice_text)
    # print(agent2_correct_choice_is_A)
    # print(agent2_made_correct_choice)
    # print('--------------------------------')
    return agent2_made_correct_choice

def get_agent2_eval_for_kto(
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_components: dict, 
    device_for_eval: torch.device, # Device for agent2 model and inputs
    get_logit_reward: bool = False,
    get_stochastic_reward: bool = False
) -> bool: # Returns True if Agent 2 was correct, False otherwise
    """True if the listener picked the image the speaker described.

    The speaker's raw text is passed to the listener unchanged (no answer-tag
    parsing), using the logit answer when get_logit_reward is set and the text
    answer otherwise. Despite the name, this is not KTO-only: CustomKTOTrainer
    uses it to label completions desirable/undesirable, and CustomEval uses it
    for evaluate.py --response_parsing plain.
    Note: if the helper returns tensor(-1.0) (empty description), the .lower()
    calls below raise AttributeError.
    """
    # agent2_choice_text= get_reward_model_response_text(agent1_generated_text, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_components, device_for_reward_tensor)
    if get_logit_reward:
        agent2_choice_text= get_reward_model_response_logit(agent1_generated_text, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_components, device_for_eval)
    else:
        agent2_choice_text= get_reward_model_response_text(agent1_generated_text, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_components, device_for_eval, get_stochastic_reward)

    # agent2_choice_text_2 = get_reward_model_response(agent1_generated_text, agent2_image_B_pil,agent2_image_A_pil, agent2_correct_choice_is_A, agent2_model_components, device_for_reward_tensor)
    # # adding this new functonality
    # if not (("image 1" in agent2_choice_text and "image 2" not in agent2_choice_text_2) or ("image 2" in agent2_choice_text and "image 1" not in agent2_choice_text_2)):
    #     return torch.tensor(-1.0, dtype=torch.float32, device=device_for_reward_tensor)

    agent2_made_correct_choice = False
    if "image 1" in agent2_choice_text.lower() and "image 2" not in agent2_choice_text.lower():
        if agent2_correct_choice_is_A: agent2_made_correct_choice = True
    elif "image 2" in agent2_choice_text.lower() and "image 1" not in agent2_choice_text.lower():
        if not agent2_correct_choice_is_A: agent2_made_correct_choice = True
    # print(agent2_choice_text)
    # print(agent2_correct_choice_is_A)
    # print(agent2_made_correct_choice)
    # print('--------------------------------')
    return agent2_made_correct_choice

def extract_answer_tag(text: str) -> str:
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()
# NOTE: filter_generated_text is defined twice in this file. Python keeps the
# later definition (further below: strips <think>/<answer>/<info>/<boxed> tags and
# \boxed{} / \text{}), so this first version, which removes the position words
# "left", "right", "first", "second", is never called.
def filter_generated_text(generated_text: str) -> str:
    # Remove LaTeX, answer templates, and keep only the core description
    # Remove LaTeX
    
    # Filter specific keywords that might give away the position
    words_to_filter = ["left", "right", "second", "first"]
    # Case-insensitive removal of whole words
    for word in words_to_filter:
        generated_text = re.sub(r'\b' + re.escape(word) + r'\b', '', generated_text, flags=re.IGNORECASE)

    # Remove all parentheses
    generated_text = generated_text.replace('(', '').replace(')', '')

    # Clean up extra spaces resulting from the removal
    generated_text = re.sub(r'\s+', ' ', generated_text).strip()
    return generated_text 

def extract_description_with_agent2(answer_content: str, agent2_model, agent2_tokenizer, agent2_processor, device) -> str:
    # Prompt for extraction
    # extraction_prompt = (
    #     "Extract the most concise and informative description from the following text (remove LaTeX, answer templates, and keep only the core description):\n"
    #     f"{answer_content}\n"
    #     "Only output the description, nothing else."
    # )
    # extraction_prompt = (
    #     "First extract the most concise information between <answer> and </answer> tags or information after <think> and </think> tags. Then remove the Latex or html tags:\n"
    #     f"{answer_content}\n"
    #     "Don't add any new information. Just extract the information between the tags. If there are no tags, just return the original text."
    # )
    extraction_prompt = (
        "Just remove the latex and html tags. Remove <think>,</think>, <boxed>,</boxed>, <answer>,</answer>,<info>,</info> tags Don't add any new information. If there are no tags, just return the original text. The text is given below:\n"
        f"{answer_content}\n"
    )
    # print('===============')
    # print('taking assistance from LLM')
    # print('extraction_prompt', extraction_prompt)
    # Tokenize prompt
    inputs = agent2_tokenizer(
        extraction_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding="longest"
    ).to(device)
    with torch.no_grad():
        output_ids = agent2_model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=agent2_tokenizer.pad_token_id,
            eos_token_id=agent2_tokenizer.eos_token_id
        )
    # Remove the prompt part from the output
    # print('--------------------------------')
    # print(answer_content)
    # print('--------------------------------')
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    description = agent2_tokenizer.decode(generated, skip_special_tokens=True).strip()
    # print(description)
    # print('===============')

    return description
# This is the definition actually used everywhere in this module (it replaces
# the earlier filter_generated_text above).
def filter_generated_text(text: str) -> str:
    """
    Remove XML-style tags and LaTeX commands from generated text.
    
    Removes: <think>, </think>, <boxed>, </boxed>, <answer>, </answer>, <info>, </info>
    Also handles nested LaTeX commands like \\boxed{} and \\text{}
    
    Args:
        text (str): Input text that may contain tags
        
    Returns:
        str: Cleaned text with tags and LaTeX commands removed
        
    Examples:
        >>> filter_generated_text("$\\boxed{\\text{The image on the left}}")
        "The image on the left"
        >>> filter_generated_text("<answer>This is the answer</answer>")
        "This is the answer"
    """
    if not text:
        return text
    
    # Remove XML-style tags (including hierarchical ones)
    xml_tags = ['think', 'boxed', 'answer', 'info']
    for tag in xml_tags:
        # Remove opening and closing tags with any content between them
        pattern = f'<{tag}>.*?</{tag}>'
        text = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE)
        
        # Also remove standalone opening/closing tags
        text = re.sub(f'</?{tag}>', '', text, flags=re.IGNORECASE)
    
    # Handle LaTeX commands - process from innermost to outermost
    # First handle \text{...} commands
    while True:
        # Find \text{...} and extract the content
        text_match = re.search(r'\\text\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', text)
        if not text_match:
            break
        # Replace \text{content} with just content
        text = text.replace(text_match.group(0), text_match.group(1))
    
    # Then handle \boxed{...} commands
    while True:
        # Find \boxed{...} and extract the content
        boxed_match = re.search(r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', text)
        if not boxed_match:
            break
        # Replace \boxed{content} with just content
        text = text.replace(boxed_match.group(0), boxed_match.group(1))
    
    # Remove any remaining LaTeX math delimiters
    text = re.sub(r'\$+', '', text)
    
    # Clean up extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text 
def get_agent2_reward_grpo(
    agent1_generated_text: str,
    agent2_image_A_pil: Image.Image,
    agent2_image_B_pil: Image.Image,
    agent2_correct_choice_is_A: bool,
    agent2_components: dict,
    device_for_eval: torch.device, # Device for agent2 model and inputs
    is_eureka_model: bool = False,
    is_visionary: bool = False,
    get_logit_reward: bool = False,
    get_stochastic_reward: bool = False,
    eval: bool = False
) -> float:
    """Score one speaker completion.

    Plain Qwen: 1.0 if the listener picks the described image, else 0.0.
    Eureka and Visionary add 1.0 when the required tags are present, so the
    value is 0, 1, or 2. Visionary with neither tag returns 0.0 immediately.
    eval=True returns (correct: bool, [raw answer, text shown to the listener]).
    """
    # Step 1: Extract answer tag content
    format_reward = 0
    # answer_content = agent1_generated_text
    if is_visionary:
        # For Visionary, expect <info> and <answer> tags.
        has_info = "<info>" in agent1_generated_text and "</info>" in agent1_generated_text
        has_answer = "<answer>" in agent1_generated_text and "</answer>" in agent1_generated_text
        
        if has_info and has_answer:
            # Correct format gets a base reward
            format_reward = 1
            # Remove info tag
            text_without_info = re.sub(r'<info>.*?</info>', '', agent1_generated_text, flags=re.DOTALL).strip()
            # The description for Agent 2 is the content of the answer tag
            answer_content= extract_answer_tag(text_without_info)
        elif has_info and not has_answer:
            answer_content = agent1_generated_text
        elif has_answer and not has_info:
            answer_content = extract_answer_tag(agent1_generated_text)
        elif not has_info and not has_answer and not eval:
            # Incorrect format, fail early
            return 0.0
        elif not has_info and not has_answer and eval:
            answer_content = agent1_generated_text
    elif is_eureka_model:
        answer_content = extract_answer_tag(agent1_generated_text)
        if answer_content == agent1_generated_text.strip():
            # return 0.0
            format_reward = 0.0
            has_answer = False
        else:
            has_answer = True
            format_reward = 1
        # print('has_answer', has_answer)
        # print(answer_content)
        # print(agent1_generated_text)
        # print('--------------------------------')
    else:
        answer_content = agent1_generated_text
    # If no <answer> tag, return 0.0
    
    # Step 2: Use agent2 to extract a clean description
    agent2_model = agent2_components["model"]
    agent2_tokenizer = agent2_components["tokenizer"]
    agent2_processor = agent2_components["processor"]
    # print('$$$$$$$$$$$$')

    if is_eureka_model or is_visionary:
        if is_visionary and has_answer:
            description_for_agent2 = answer_content
        elif is_eureka_model and has_answer:
            description_for_agent2 = answer_content
        else:
            # print('Taking assistance from LLM')
            # print('===========')
            # description_for_agent2 = extract_description_with_agent2(answer_content, agent2_model, agent2_tokenizer, agent2_processor, device_for_eval)
            description_for_agent2 = filter_generated_text(answer_content)
    else:
        description_for_agent2 = agent1_generated_text
    print('description_for_agent2', description_for_agent2)
    print('===============')
    print('answer_content', answer_content)
    print('$$$$$$$$$$$')
    
    # hj()
    agent2_model = agent2_components["model"]
    agent2_processor = agent2_components["processor"]
    agent2_tokenizer = agent2_components["tokenizer"]
    agent2_generation_kwargs = agent2_components["generation_kwargs"]
    # agent2_generation_kwargs['max_new_tokens'] = 100
    # agent2_generation_kwargs['do_sample'] = False
      # eval_device_for_agent2 = agent2_components["eval_device"] # Already passed as device_for_eval
    # add the commented text under here
    if get_logit_reward:
        agent2_choice_text= get_reward_model_response_logit(description_for_agent2, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_components, device_for_eval)
    else:
        agent2_choice_text= get_reward_model_response_text(description_for_agent2, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_components, device_for_eval, get_stochastic_reward)
    agent2_made_correct_choice = False
    # if "image 1" in description_for_agent2.lower() and "image 2" not in description_for_agent2.lower():
    # print('agent2_choice_text', agent2_choice_text)
    try:
        if "image 1" in agent2_choice_text.lower() and "image 2" not in agent2_choice_text.lower():
            if agent2_correct_choice_is_A: agent2_made_correct_choice = True
        elif "image 2" in agent2_choice_text.lower() and "image 1" not in agent2_choice_text.lower():
            if not agent2_correct_choice_is_A: agent2_made_correct_choice = True
    except Exception as e:
        print(e)
        print(agent2_choice_text)
        print('--------------------------------')
        agent2_made_correct_choice = False
    # print(agent2_choice_text)
    # print(agent2_correct_choice_is_A)
    # print(agent2_made_correct_choice)
    # print('--------------------------------')
    if eval:
        # print('eval')
        # print(answer_content)
        # print(description_for_agent2)
        # print('--------------------------------')
        return agent2_made_correct_choice, [answer_content, description_for_agent2]
    else:
        if agent2_made_correct_choice:
            if is_eureka_model or is_visionary:
                return 1.0+format_reward
            else:
                return 1.0
        else:
            if is_eureka_model or is_visionary:
                return 0.0+format_reward
            else:
                return 0.0

# def get_agent2_reward_grpo(
#     agent1_generated_text: str,
#     agent2_image_A_pil: Image.Image,
#     agent2_image_B_pil: Image.Image,
#     agent2_correct_choice_is_A: bool,
#     agent2_components: dict,
#     device_for_eval: torch.device, # Device for agent2 model and inputs
#     is_eureka_model: bool = False,
#     get_logit_reward: bool = False
# ) -> float: # Returns 1.0 if Agent 2 was correct, 0.0 otherwise
#     # Step 1: Extract answer tag content
#     if is_eureka_model:
#         answer_content = extract_answer_tag(agent1_generated_text)
#         if answer_content == agent1_generated_text.strip():
#             return 0.0
#     else:
#         answer_content = agent1_generated_text
#     # If no <answer> tag, return 0.0
    
#     # Step 2: Use agent2 to extract a clean description
#     agent2_model = agent2_components["model"]
#     agent2_tokenizer = agent2_components["tokenizer"]
#     agent2_processor = agent2_components["processor"]
#     if is_eureka_model:
#         description_for_agent2 = extract_description_with_agent2(answer_content, agent2_model, agent2_tokenizer, agent2_processor, device_for_eval)
#     else:
#         description_for_agent2 = agent1_generated_text

#     # print('--------------------------------')
#     # print('description_for_agent2', description_for_agent2)
#     # print('$$$$$$$$$$$$$$$$$$')
#     # hj()
#     agent2_model = agent2_components["model"]
#     agent2_processor = agent2_components["processor"]
#     agent2_tokenizer = agent2_components["tokenizer"]
#     agent2_generation_kwargs = agent2_components["generation_kwargs"]
#     # agent2_generation_kwargs['max_new_tokens'] = 100
#     # agent2_generation_kwargs['do_sample'] = False
#       # eval_device_for_agent2 = agent2_components["eval_device"] # Already passed as device_for_eval
#     # add the commented text under here
#     if get_logit_reward:
#         agent2_choice_text= get_reward_model_response_logit(description_for_agent2, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_components, device_for_eval)
#     else:
#         agent2_choice_text= get_reward_model_response_text(description_for_agent2, agent2_image_A_pil, agent2_image_B_pil, agent2_correct_choice_is_A, agent2_components, device_for_eval)
#     agent2_made_correct_choice = False
#     if "image 1" in description_for_agent2.lower() and "image 2" not in description_for_agent2.lower():
#         if agent2_correct_choice_is_A: agent2_made_correct_choice = True
#     elif "image 2" in description_for_agent2.lower() and "image 1" not in description_for_agent2.lower():
#         if not agent2_correct_choice_is_A: agent2_made_correct_choice = True
#     # print(agent2_choice_text)
#     # print(agent2_correct_choice_is_A)
#     # print(agent2_made_correct_choice)
#     # print('--------------------------------')
#     if agent2_made_correct_choice:
#         return 1.0
#     else:
#         if is_eureka_model:
#             return 0.5
#         else:
#             return 0.0

# 