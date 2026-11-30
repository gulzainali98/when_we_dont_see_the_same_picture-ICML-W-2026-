import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFilter, ImageOps, ImageDraw
import random
from transformers import AutoTokenizer, AutoProcessor, BitsAndBytesConfig
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
from torchvision.transforms.functional import to_pil_image # For converting back if needed
import numpy as np
import os
import json
from pathlib import Path # For scene_image_dataset.py
import argparse
from datetime import datetime # For wandb_run_name default
import cv2



def extract_rgb_alpha(pil_image: Image.Image):
    arr = np.array(pil_image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[..., :3]
        alpha = arr[..., 3:]
    else:
        rgb = arr
        alpha = None
    return rgb, alpha

def reattach_alpha(processed_rgb: np.ndarray, alpha) -> Image.Image:
    if alpha is not None:
        result = np.concatenate([processed_rgb, alpha], axis=-1)
        return Image.fromarray(result, "RGBA")
    else:
        return Image.fromarray(processed_rgb, "RGB")

def simulate_grayscale(pil_image: Image.Image, difficulty_level=1) -> Image.Image:
    return ImageOps.grayscale(pil_image).convert("RGB")

def simulate_blur(pil_image: Image.Image, difficulty_level=1) -> Image.Image:
    # Example: blur radius increases with difficulty
    radii = [1, 2, 3, 5] # difficulty 0, 1, 2, 3
    radius = radii[min(difficulty_level, len(radii)-1)]
    return pil_image.filter(ImageFilter.GaussianBlur(radius=radius))

def simulate_central_scotoma(pil_image: Image.Image, radius: int = 50,difficulty_level  = 1) -> Image.Image:
# def simulate_central_scotoma(pil_image: Image.Image, radius: int = 100) -> Image.Image:

    """
    Simulate a central scotoma (blind spot) by drawing a dark circle in the center.
    Processes only the RGB channels and reattaches alpha if present.
    """
    # print(radius)
    # choices = [1,60,100,120]
    # Scotoma radius in pixels, indexed by difficulty_level: 0 -> 1 px (practically
    # no impairment), 1 -> 100 px. Only levels 0 and 1 are valid here; 2 or higher
    # raises IndexError. (Blur above supports levels 0-3.)
    choices = [1,100]

    # radius = radius * difficulty_level
    radius = choices[difficulty_level]
    # print(radius)
    # print('===========')
    # hj()
    rgb, alpha = extract_rgb_alpha(pil_image)
    mask = np.ones(rgb.shape, dtype=np.uint8) * 255
    rows, cols = rgb.shape[:2]
    center = (cols // 2, rows // 2)
    cv2.circle(mask, center, radius, (0, 0, 0), -1)
    scotoma = cv2.bitwise_and(rgb, mask)
    return reattach_alpha(scotoma, alpha)
# Add other distortion functions (low_contrast, tunnel_vision, color blindness) from your file
# if you intend to use them, adapting the difficulty_level parameter as needed.

DISTORTION_FUNCTIONS = {
    "grayscale": simulate_grayscale,
    "blur": simulate_blur,
    "central_scotoma": simulate_central_scotoma,
    # Add other functions here
    "none": lambda x, difficulty_level: x, # No distortion
}

def get_distortion_function(distortion_type_name: str):
    if distortion_type_name is None or distortion_type_name.lower() == "none":
        return lambda x, difficulty_level: x
    return DISTORTION_FUNCTIONS.get(distortion_type_name.lower(), lambda x, difficulty_level: x)

class AdaptiveCommunicationDataset(Dataset):
    def __init__(self, base_dataset, distortion_type: str, difficulty_level: int, deterministic_sampling: bool = False):
        self.base_dataset = base_dataset
        self.distortion_fn = get_distortion_function(distortion_type)
        self.difficulty_level = difficulty_level
        self.deterministic_sampling = deterministic_sampling
        self.dataset_len = len(self.base_dataset)
        if self.dataset_len < 2:
            raise ValueError("Base dataset must contain at least two samples to select a distinct distractor.")

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, idx):
        if self.deterministic_sampling:
            generator = random.Random(idx)
        else:
            generator = random

        # 1. Load two distinct base samples (scene1 and scene2)
        scene1_sample_data = self.base_dataset[idx]
        if scene1_sample_data is None or not scene1_sample_data.get("image_pil") or not scene1_sample_data.get("objects"):
            # print(f"Warning: Initial sample {idx} is invalid. Skipping.")
            return None 
        scene1_image_pil = scene1_sample_data["image_pil"].copy()
        scene1_objects = scene1_sample_data["objects"]
        scene1_id = scene1_sample_data["id"]

        distractor_idx = generator.randint(0, self.dataset_len - 1)
        while distractor_idx == idx:
            distractor_idx = generator.randint(0, self.dataset_len - 1)
        
        scene2_sample_data = self.base_dataset[distractor_idx]
        # Basic retry logic for finding a valid second scene
        retry_count = 0
        while (scene2_sample_data is None or not scene2_sample_data.get("image_pil") or not scene2_sample_data.get("objects")) and retry_count < 5:
            # print(f"Warning: Distractor sample {distractor_idx} invalid, retrying...")
            distractor_idx = generator.randint(0, self.dataset_len - 1)
            while distractor_idx == idx: distractor_idx = generator.randint(0, self.dataset_len - 1)
            scene2_sample_data = self.base_dataset[distractor_idx]
            retry_count += 1
        
        if scene2_sample_data is None or not scene2_sample_data.get("image_pil") or not scene2_sample_data.get("objects"):
            # print(f"Warning: Could not find a valid second scene after retries. Skipping sample {idx}.")
            return None
            
        scene2_image_pil = scene2_sample_data["image_pil"].copy()
        scene2_objects = scene2_sample_data["objects"]
        scene2_id = scene2_sample_data["id"]

        # 2. Randomly decide which scene's image Agent 1 will describe as its "Image 1"
        random_number = generator.random()
        agent1_describes_scene1_as_target = random_number < 0.5

        if agent1_describes_scene1_as_target:
            agent1_primary_target_pil = scene1_image_pil    # This is what A1 will be asked to describe as its "Image 1"
            agent1_secondary_distractor_pil = scene2_image_pil # This will be A1's "Image 2"
            objects_for_A1_target_description = scene1_objects
            target_scene_id_for_item = scene1_id
        else:
            agent1_primary_target_pil = scene2_image_pil    # A1 describes scene2's image as its "Image 1"
            agent1_secondary_distractor_pil = scene1_image_pil # scene1's image is A1's "Image 2"
            objects_for_A1_target_description = scene2_objects
            target_scene_id_for_item = scene2_id

        # Agent 1 always sees its primary target as "Image 1" and its secondary distractor as "Image 2"
        agent1_image_1_pil = agent1_primary_target_pil # This is the image A1 is prompted to describe
        agent1_image_2_pil = agent1_secondary_distractor_pil # This is the distractor A1 sees

        # Get attributes of an object from Agent 1's primary target image (its Image 1)
        # target_object_desc_str_A1, target_object_dict_A1 = self._get_target_object_description(objects_for_A1_target_description)
        # if not target_object_dict_A1: # if _get_target_object_description returned empty (e.g. no objects)
        #     # print(f"Warning: No target object found for A1 to describe in scene {target_scene_id_for_item}. Skipping.")
        #     return None 

        # 3. Prepare images for Agent 2
        # Agent 2 gets distorted versions of what Agent 1 saw as its Image 1 and Image 2.
        # The "correct" choice for Agent 2 is the image corresponding to agent1_image_1_pil (A1's target).
        
        distorted_A1_image1_for_A2 = self.distortion_fn(agent1_image_1_pil.copy(), self.difficulty_level)
        distorted_A1_image2_for_A2 = self.distortion_fn(agent1_image_2_pil.copy(), self.difficulty_level)

        # Randomly assign these to Agent 2's A and B slots
        # agent2_correct_choice_is_A is True if agent2_image_A_pil is the distorted version of agent1_image_1_pil
        if random_number < 0.5:
            agent2_image_A_pil = distorted_A1_image1_for_A2    # A is the distorted version of what A1 described
            agent2_image_B_pil = distorted_A1_image2_for_A2    # B is the distorted version of A1's distractor
            agent2_correct_choice_is_A = True
        else:
            agent2_image_A_pil = distorted_A1_image2_for_A2    # A is the distorted version of A1's distractor
            agent2_image_B_pil = distorted_A1_image1_for_A2    # B is the distorted version of what A1 described
            agent2_correct_choice_is_A = False

        # One episode, still all PIL images. Collate is what turns image 1 and
        # image 2 into tokens. Collate rebuilds the text the model actually sees,
        # so the prompt string below is not used as model input, but keep the
        # key: collate_fn drops any sample without "prompt_text_for_agent1".
        prompt_text_for_agent1 = (
            f"USER: <image> <image>\n"  # Agent 1's Image 1 (target), Agent 1's Image 2 (distractor)
            f"Focus on the first image (Image 1). Your goal is to describe this image (Image 1) in a way that clearly distinguishes it from the second image (Image 2). "
            f"Your partner will see distorted versions of both Image 1 and Image 2, and must identify which one you described based on your message. Do not mention Image 2 in your description at all. Just talk about Image 1."
            f"Highlight unique features of Image 1 as a whole that differentiate it from Image 2.\n"
            f"ASSISTANT:"
        )
        
        return {
            "id": target_scene_id_for_item,
            "agent1_image_1_pil": agent1_image_1_pil,  # clean target, shown on the left
            "agent1_image_2_pil": agent1_image_2_pil,  # clean distractor
            "prompt_text_for_agent1": prompt_text_for_agent1,
            # Listener sees the same two scenes after distortion, order shuffled.
            "agent2_image_A_pil": agent2_image_A_pil,
            "agent2_image_B_pil": agent2_image_B_pil,
            "agent2_correct_choice_is_A": agent2_correct_choice_is_A,  # True if A is the target
            "target_object_attributes": {},
        }
