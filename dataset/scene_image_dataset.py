import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFilter, ImageOps, ImageDraw
import random
from transformers import AutoTokenizer, AutoProcessor, BitsAndBytesConfig, AutoConfig, AutoModelForCausalLM
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
from torchvision.transforms.functional import to_pil_image # For converting back if needed
import pandas as pd
import numpy as np
import os
import json
from pathlib import Path # For scene_image_dataset.py
import argparse
from datetime import datetime # For wandb_run_name default

from models.actor import Actor # Added import for your Actor class
class SceneImageDataset(Dataset):
    def __init__(
        self,
        root: str, # Made root a required argument
        split: str = "train", # Changed train: bool to split: str
        max_objects: int = None,
        # num_classes: int = 28, # Not directly used in this simplified version
        # attributes: list = ["color", "shape", "material", "size"], # Defined in __getitem__
        # output_template: str = "The image contains {raw_output}.", # Not used here
        transform = None,
    ):
        self.transform = transform
        self.root = root
        self.split = split
        self.max_objects = max_objects

        scenes_path = Path(self.root, "scenes", f"CLEVR_{self.split}_scenes.json")
        if not scenes_path.exists():
            raise FileNotFoundError(f"Scene file not found at {scenes_path}")
            
        with open(scenes_path, "r") as f:
            scenes: list = json.load(f)["scenes"]

        self.data = pd.DataFrame(scenes)
        if self.max_objects is not None:
            self.data = self.data[self.data["objects"].apply(len) <= self.max_objects]
        
        # Add a simple 'id' if not present, or use image_index
        if 'id' not in self.data.columns:
            self.data['id'] = self.data['image_index']


    def __getitem__(self, index: int):
        scene_info = self.data.iloc[index].to_dict() # Convert row to dict
        filepath = Path("images", self.split, scene_info["image_filename"])
        path = Path(self.root, filepath)
        
        try:
            image = Image.open(path).convert("RGB") # Ensure RGB
        except FileNotFoundError:
            print(f"ERROR: Image not found at {path}. Skipping.")
            # Return a placeholder or raise error. For now, returning None to be handled by collate_fn.
            return None 
            
        if self.transform is not None:
            image = self.transform(image)
            
        # One scene. No tensors yet. `objects` is the CLEVR list: each entry has
        # color, shape, size, material, and 3D coords. Missing images return None
        # and are dropped in collate.
        return {
            "id": scene_info["id"],
            "image_pil": image,  # PIL RGB
            "objects": scene_info["objects"],
            "image_filename": scene_info["image_filename"],
        }

    def __len__(self) -> int:
        return len(self.data)
