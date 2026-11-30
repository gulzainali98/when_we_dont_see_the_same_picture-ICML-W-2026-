import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFilter, ImageOps, ImageDraw
import random
from transformers import AutoTokenizer, AutoProcessor, BitsAndBytesConfig
# from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead # Commented out as not directly used in collate
from torchvision.transforms.functional import to_pil_image # For converting back if needed
import numpy as np
import os
import json
from pathlib import Path # For scene_image_dataset.py
import argparse
from datetime import datetime # For wandb_run_name default

def collate_fn(batch, agent1_processor, agent1_tokenizer):
        """Turn episode dicts into the batch the speaker generates from.

        Returns (query_tensors, extra_info).

        query_tensors: LongTensor (B, S). Token ids of the chat prompt, padded
        to the longest prompt in the batch. S is capped at 1024 when a system
        prompt is set (Eureka, Visionary-R1) and 512 otherwise.

        extra_info:
          pixel_values_for_generate: FloatTensor (num_patches, 1176). Qwen2.5-VL
            packs both images of every sample into one patch list.
            1176 = 3 * 2 * 14 * 14. num_patches is the sum of t*h*w over
            image_grid_thw, so it changes with image size.
          image_grid_thw: LongTensor (2*B, 3). One (t, h, w) row per image, in
            the same order as the patches: sample 0 image 1, sample 0 image 2, ...
          agent2_image_A_pil / agent2_image_B_pil: length-B lists of PIL images.
          agent2_correct_choice_is_A: length-B list of bools.
          ids: length-B list of scene ids.
        """
        # Filter out None items and items not containing the required keys
        # Also ensure item is a dictionary
        # print(f"Batch before filtering: {len(batch)} items") # For debugging
        filtered_batch = []
        for item in batch:
            if (item is not None and 
                isinstance(item, dict) and
                "agent1_image_1_pil" in item and # Agent 1's target image
                "agent1_image_2_pil" in item and # Agent 1's distractor image
                "prompt_text_for_agent1" in item and
                item["agent1_image_1_pil"] is not None and # Ensure images are not None
                item["agent1_image_2_pil"] is not None):
                filtered_batch.append(item)
            # else:
                # if item is None: print(f"Skipping None item in collate_fn")
                # elif not isinstance(item, dict): print(f"Skipping non-dict item: {type(item)}")
                # else: print(f"Skipping item with missing keys in collate_fn: {item.keys()}") # For debugging
        batch = filtered_batch
        # print(f"Batch after filtering: {len(batch)} items") # For debugging
        
        if not batch:
            # Return structure expected by the training loop for an empty batch.
            return torch.empty(0), { 
                "ids": [], 
                "pixel_values_for_generate": torch.empty(0), # Must match expected type
                "agent2_image_A_pil": [], 
                "agent2_image_B_pil": [], 
                "agent2_correct_choice_is_A": [],
                "target_object_attributes": [], 
                # Removed keys not present in AdaptiveCommunicationDataset output:
                # "distorted_images_pil": [], 
                # "all_objects_in_scene": [], 
            }

        # Texts for Agent 1 are already full prompts from AdaptiveCommunicationDataset
        # prompts_for_agent1 = [item["prompt_text_for_agent1"] for item in batch]
        
        # Images for Agent 1: each prompt corresponds to two images
        # The processor needs text and a flat list of images. 
        # If each prompt has two <image> tokens, and we have N prompts,
        # we pass N prompts and 2*N images. The processor should map them correctly.

        processed_texts_for_agent1 = []
        images_for_agent1_processor = [] # Will still be a flat list of images
        is_eureka = False
        for item in batch:
            messages_for_item_agent1 = []
            if hasattr(agent1_processor, 'custom_system_message') and agent1_processor.custom_system_message:
                messages_for_item_agent1.append(
                    {"role": "system", "content": agent1_processor.custom_system_message}
                )
                # Despite the name, this is set for any custom system prompt
                # (MM-Eureka and Visionary-R1 alike). It raises the prompt length
                # limit below from 512 to 1024 tokens.
                is_eureka = True

            # Construct messages for this specific item for Agent 1
            # The prompt structure from AdaptiveCommunicationDataset needs to be deconstructed and rebuilt here.
            # Original prompt: f"USER: <image> <image>\nFocus on the first image (Image 1)...ASSISTANT:"
            
            text_part1 = "USER: " # Placeholder for first image is handled by processor via apply_chat_template
            # Second placeholder for second image
            text_part2 = (
                "Focus on the first image (left image). Your goal is to describe this image "
                "in a way that clearly distinguishes it from the second image. "
                "Your partner will see distorted versions of both Image 1 and Image 2, "
                "and must identify which one you described based on your message. "
                "Highlight unique features of Image 1 as a whole that differentiate it from second image (right image).\n"
                "Do not mention right image in your description at all. Just talk about first image (left image).\n"
                "ASSISTANT:"
            )
# reminder. this was not .append this was simple array '[]'. my-change. In case it causes any problems. 
            messages_for_item_agent1.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": item["agent1_image_1_pil"]}, # Agent 1's Image 1
                        {"type": "image", "image": item["agent1_image_2_pil"]}, # Agent 1's Image 2
                        {"type": "text", "text": text_part2} # The rest of the prompt text
                        # Note: The original prompt had "USER: <image> <image>\n{text_part2}". 
                        # We let apply_chat_template handle the image token insertion and initial USER role.
                        # If the template itself doesn't add "USER:", and it's needed, the text part might need adjustment.
                        # For Qwen, apply_chat_template typically formats the whole turn.
                    ]
                }
            )
            # If ASSISTANT part is a separate turn, it might need another dict here.
            # But usually for generation, the last text implies the start of assistant generation.
            
            # The text from prompt_text_for_agent1 in the dataset item is effectively being replaced by this structured approach.
            current_processed_text = agent1_processor.apply_chat_template(
                messages_for_item_agent1, 
                tokenize=False, 
                add_generation_prompt=True # Important for the model to generate
                
            )
            
            processed_texts_for_agent1.append(current_processed_text)
            
            # Collect images for the processor; these correspond to the image tokens that apply_chat_template inserted
            images_for_agent1_processor.append(item["agent1_image_1_pil"])
            images_for_agent1_processor.append(item["agent1_image_2_pil"])

        if agent1_tokenizer.pad_token is None:
            agent1_tokenizer.pad_token = agent1_tokenizer.eos_token
        # print(f"[collate_fn Debug] len images_for_agent1_processor: {len(images_for_agent1_processor)}")
        max_length = 1024 if is_eureka else 512
        inputs_agent1 = agent1_processor(
            text=processed_texts_for_agent1, # List of processed prompt strings
            images=images_for_agent1_processor, # Flat list of PIL images (2 per prompt string)
            return_tensors="pt", 
            padding="longest", 
            truncation=True,
            max_length=max_length # Increased max_length for two images + longer prompt
        )
        
        # Debug: Print shapes from processor output
        # if agent1_processor.accelerator.is_main_process: # Assuming processor has access to accelerator or use a global flag
        # if inputs_agent1.get("pixel_values") is not None:
        #     print(f"[collate_fn Debug] inputs_agent1['pixel_values'].shape: {inputs_agent1.get('pixel_values').shape}")
        # else:
        #     print(f"[collate_fn Debug] inputs_agent1['pixel_values'] is None")
        # if 'image_grid_thw' in inputs_agent1 and inputs_agent1['image_grid_thw'] is not None:
        #     print(f"[collate_fn Debug] inputs_agent1['image_grid_thw'].shape: {inputs_agent1['image_grid_thw'].shape}")
        # else:
        #     print(f"[collate_fn Debug] inputs_agent1['image_grid_thw'] is None or not present")
        # print(f"[collate_fn Debug] inputs_agent1['input_ids'].shape: {inputs_agent1['input_ids'].shape}")

        query_tensors = inputs_agent1["input_ids"] # These are the input_ids for Agent 1
        pixel_values_for_generate = inputs_agent1.get("pixel_values") # These are the processed images for Agent 1
        extra_info = {
            "ids": [item["id"] for item in batch],
            "pixel_values_for_generate": pixel_values_for_generate, # Passed for Agent 1 generation
            'image_grid_thw': inputs_agent1['image_grid_thw'],
            # Data for Agent 2's task
            "agent2_image_A_pil": [item["agent2_image_A_pil"] for item in batch], 
            "agent2_image_B_pil": [item["agent2_image_B_pil"] for item in batch],
            "agent2_correct_choice_is_A": [item["agent2_correct_choice_is_A"] for item in batch],
            
            # Other miscellaneous data
            "target_object_attributes": [item["target_object_attributes"] for item in batch],
            # "agent1_image_1_pil_list": [item["agent1_image_1_pil"] for item in batch], # For potential debugging
            # "agent1_image_2_pil_list": [item["agent1_image_2_pil"] for item in batch], # For potential debugging
        }
        return query_tensors, extra_info