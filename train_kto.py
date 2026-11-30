from datasets import load_dataset, Dataset
from trl import KTOConfig
from transformers import AutoProcessor, AutoTokenizer, GenerationConfig
import argparse
import torch
import random
from pathlib import Path
import functools

from models.actor import Actor
from dataset.scene_image_dataset import SceneImageDataset
from dataset.communicate import get_distortion_function, extract_rgb_alpha, reattach_alpha, simulate_grayscale, simulate_blur, simulate_central_scotoma, AdaptiveCommunicationDataset
from dataset.collate import collate_fn  # Renamed to avoid conflict
import argparse
from PIL import Image
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from trainers.custom_kto_trainer import CustomKTOTrainer
from typing import TYPE_CHECKING, Any, Callable, Optional, Union
from peft import LoraConfig, TaskType, get_peft_model

# GPU layout (single process): the listener (Agent 2) is loaded onto DEVICE (cuda:0),
# and the speaker (Agent 1) is split across the visible GPUs with
# device_map="balanced_low_0", which keeps GPU 0 as free as possible for the listener.
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def parse_args():
    parser = argparse.ArgumentParser(description="Run KTO training with custom dataset generation.")
    # Agent and Model Configuration
    parser.add_argument("--agent1_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 1 model name (Hugging Face)")
    parser.add_argument("--agent2_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 2 model name (Hugging Face)")
    parser.add_argument("--agent1_load_in_4bit", action="store_true", default=False, help="Enable 4-bit quantization for Agent 1")
    parser.add_argument("--agent1_bf16", action="store_true", default=True, help="Use bfloat16 for Agent 1 (if not 4-bit)")
    parser.add_argument("--agent2_load_in_4bit", action="store_true", default=False, help="Enable 4-bit quantization for Agent 2")
    parser.add_argument("--agent2_bf16", action="store_true", default=True, help="Use bfloat16 for Agent 2 (if not 4-bit)")
    parser.add_argument("--flash_attn", action="store_true", default=False, help="Enable FlashAttention2 for models")
    parser.add_argument("--lora_rank", type=int, default=32, help="LoRA rank for Agent 1 (0 to disable LoRA)")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha for Agent 1")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout for Agent 1")
    parser.add_argument("--target_modules", type=str, nargs="*", default=["q_proj", "v_proj"], help="Target modules for LoRA adaptation in Agent 1")
    parser.add_argument("--is_peft_model", type=bool, default=True, help="Whether Agent 1 is a PEFT model (passed to trainer)")

    # Dataset and Preprocessing
    parser.add_argument("--dataset_root_path", type=str, required=True, help="Path to dataset root (CLEVR or CUB)")
    parser.add_argument("--distortion_type", type=str, default="central_scotoma", help="Type of image distortion for dataset generation")
    parser.add_argument("--difficulty_level", type=int, default=1, help="Distortion difficulty level for dataset generation")
    parser.add_argument("--max_samples_train", type=int, default=100, help="Max number of samples for the training dataset from the base dataset")
    parser.add_argument("--max_samples_eval", type=int, default=20, help="Max number of samples for the evaluation dataset from the base dataset")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for dataset processing (dataloader and KTO mapping)")
    # These are not used by the current AdaptiveCommunicationDataset if it only yields base scenarios
    # parser.add_argument("--comms_num_train_epochs", type=int, default=1, help="Number of communication games to run per base scene for dataset generation (train)")
    # parser.add_argument("--comms_num_eval_epochs", type=int, default=1, help="Number of communication games to run per base scene for dataset generation (eval)")

    # Generation Parameters for CustomKTOTrainer (Agent 1 online generation)
    parser.add_argument("--gen_temperature", type=float, default=0.7, help="Temperature for Agent 1 online generation in CustomKTOTrainer")
    parser.add_argument("--gen_top_k", type=float, default=0.0, help="Top-k for Agent 1 online generation")
    parser.add_argument("--gen_top_p", type=float, default=1.0, help="Top-p for Agent 1 online generation")
    
    # Generation Parameters for Agent 2 (used by CustomKTOTrainer for evaluation)
    parser.add_argument("--agent2_max_new_tokens", type=int, default=10, help="Max new tokens for Agent 2 choice generation")
    parser.add_argument("--agent2_temperature", type=float, default=1.0, help="Temperature for Agent 2 choice generation")

    # KTOConfig specific arguments
    parser.add_argument("--kto_learning_rate", type=float, default=1e-5)
    parser.add_argument("--kto_per_device_train_batch_size", type=int, default=3)
    parser.add_argument("--kto_per_device_eval_batch_size", type=int, default=3)
    parser.add_argument("--kto_gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--kto_num_train_epochs", type=float, default=1.0)
    parser.add_argument("--kto_warmup_steps", type=int, default=10)
    parser.add_argument("--kto_beta", type=float, default=0.1)
    parser.add_argument("--kto_desirable_weight", type=float, default=1.0)
    parser.add_argument("--kto_undesirable_weight", type=float, default=1.0)
    parser.add_argument("--kto_max_prompt_length", type=int, default=256, help="Max length of the prompt part for KTO. CustomKTOTrainer will use this.")
    parser.add_argument("--kto_max_completion_length", type=int, default=512, help="Max new tokens for Agent 1 online generation. CustomKTOTrainer uses this for its generation_config.")
    parser.add_argument("--kto_max_length", type=int, default=512, help="Overall max sequence length for KTO samples (prompt + completion). CustomKTOTrainer may use this if padding to a global max.")
    parser.add_argument("--kto_label_pad_token_id", type=int, default=-100)
    parser.add_argument("--kto_loss_type", type=str, default="kto", choices=["kto", "apo_zero_unpaired"])

    # General Training Arguments
    parser.add_argument("--output_dir", type=str, default="/lustre/groups/eml/datasets/kto_3_7b/")
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_unused_columns", type=bool, default=False) # Important for custom collate
    parser.add_argument("--disable_dropout_in_model", type=bool, default=True)
    parser.add_argument("--precompute_ref_log_probs", type=bool, default=False) # Should be False for online generation
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--fp16", action="store_true", default=False)
    # Warning: type=bool turns any non-empty string into True, so "--get_logit_reward False"
    # still enables it. Leave the option out to use the listener's text answer.
    parser.add_argument("--get_logit_reward", type=bool, default=False)
    parser.add_argument("--stochastic_reward",  action="store_true", default=False)
    # parser.add_argument("--preprocess_dataset", type=bool, default=False, help="Enable KTOTrainer internal dataset preprocessing. If False, collate_fn must provide fully processed data.")
    # preprocess_dataset will be hardcoded to False for CustomKTOTrainer with online generation

    return parser.parse_args()

# This kto_multimodal_collate_fn is NO LONGER USED if CustomKTOTrainer does online generation.
# The data_collator passed to CustomKTOTrainer will be collate_fn from dataset/collate.py.
# def kto_multimodal_collate_fn(examples, processor, args, device):
#     ...

def main(args):
    # Seed for reproducibility
    AGENT1_MODEL_NAME = args.agent1_model_name
    DATASET_ROOT_PATH = args.dataset_root_path
    DISTORTION_TYPE = args.distortion_type
    DIFFICULTY_LEVEL = args.difficulty_level
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Loading Agent 1 model: {args.agent1_model_name}")
    actor_kwargs_agent1 = {
        "use_flash_attention_2": args.flash_attn,
        "bf16": args.agent1_bf16,
        "load_in_4bit": args.agent1_load_in_4bit,
        "lora_rank": 0,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.target_modules if args.lora_rank > 0 else None,
        'device_map': 'balanced_low_0'
    }
    agent1_model_container = Actor(args.agent1_model_name, **actor_kwargs_agent1)
    agent1_model = agent1_model_container.model # This is the policy model for KTO
    agent1_processor = AutoProcessor.from_pretrained(args.agent1_model_name, trust_remote_code=True)
    agent1_tokenizer = agent1_processor.tokenizer
    if agent1_tokenizer.pad_token is None:
        agent1_tokenizer.pad_token = agent1_tokenizer.eos_token
    if agent1_model.config.pad_token_id is None:
        agent1_model.config.pad_token_id = agent1_tokenizer.pad_token_id
    print(f"Agent 1 model ({args.agent1_model_name}) loaded.")

    print(f"Loading Agent 2 model: {args.agent2_model_name} for online evaluation...")
    actor_kwargs_agent2 = {
        "use_flash_attention_2": args.flash_attn,
        "bf16": args.agent2_bf16,
        "load_in_4bit": args.agent2_load_in_4bit,
        "device_map": {"" : DEVICE} # Load Agent 2 onto the determined DEVICE
    }
    agent2_actor_instance = Actor(args.agent2_model_name, **actor_kwargs_agent2)
    agent2_model = agent2_actor_instance.model
    agent2_processor = AutoProcessor.from_pretrained(args.agent2_model_name, trust_remote_code=True)
    agent2_tokenizer = agent2_processor.tokenizer
    if agent2_tokenizer.pad_token is None: 
        agent2_tokenizer.pad_token = agent2_tokenizer.eos_token
    if agent2_model.config.pad_token_id is None:
         agent2_model.config.pad_token_id = agent2_tokenizer.pad_token_id
    agent2_model.eval()
    print(f"Agent 2 model ({args.agent2_model_name}) loaded on {DEVICE}.")

    # Agent 2 Generation Config (used within CustomKTOTrainer)
    if args.stochastic_reward:
        agent2_gen_config = GenerationConfig(
            max_new_tokens=args.agent2_max_new_tokens, 
            temperature=args.agent2_temperature, 
            do_sample=True,
            pad_token_id=agent2_tokenizer.pad_token_id, 
            eos_token_id=agent2_tokenizer.eos_token_id
        )
    else:
        agent2_gen_config = GenerationConfig(
            max_new_tokens=args.agent2_max_new_tokens, 
            # temperature=args.agent2_temperature, 
            do_sample=False,
            pad_token_id=agent2_tokenizer.pad_token_id, 
            eos_token_id=agent2_tokenizer.eos_token_id
        )
    peft_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=args.lora_rank,
                    lora_alpha=args.lora_alpha,
                    target_modules=args.target_modules,
                    lora_dropout=args.lora_dropout,
                    bias="none",
                )
    print(f"Initializing base dataset from: {args.dataset_root_path}")
    base_train_dataset = SceneImageDataset(root=args.dataset_root_path, split="train")
    # if args.max_samples_train < len(base_train_dataset):
    if False:
        if hasattr(base_train_dataset, 'data') and hasattr(base_train_dataset.data, 'sample'):
            base_train_dataset.data = base_train_dataset.data.sample(n=args.max_samples_train, random_state=args.seed).reset_index(drop=True)
            print(f"Sampled base_train_dataset to {args.max_samples_train} samples.")
        else:
            print(f"Warning: Could not sample base_train_dataset. Full dataset ({len(base_train_dataset)}) will be used.")

    base_eval_dataset = SceneImageDataset(root=args.dataset_root_path, split="val")
    if args.max_samples_eval < len(base_eval_dataset):
        if hasattr(base_eval_dataset, 'data') and hasattr(base_eval_dataset.data, 'sample'):
            base_eval_dataset.data = base_eval_dataset.data.sample(n=args.max_samples_eval, random_state=args.seed).reset_index(drop=True)
            print(f"Sampled base_eval_dataset to {args.max_samples_eval} samples.")
        else:
            print(f"Warning: Could not sample base_eval_dataset. Full dataset ({len(base_eval_dataset)}) will be used.")


    print("Initializing AdaptiveCommunicationDataset (yields single prompt scenarios)...")
    # This dataset yields individual items for Agent 1 to generate a response for.
    # It does NOT pre-generate chosen/rejected pairs.
    kto_train_dataset_generator = AdaptiveCommunicationDataset(
        base_dataset=base_train_dataset,
        distortion_type=args.distortion_type, # Use args for consistency
        difficulty_level=args.difficulty_level # Use args for consistency
    )
    kto_train_dataset = kto_train_dataset_generator # Trainer will iterate over this
    print(f"KTO training dataset generator initialized with {len(kto_train_dataset)} base samples.")

    kto_eval_dataset_generator  = AdaptiveCommunicationDataset(
        base_dataset=base_eval_dataset,
        distortion_type=args.distortion_type,
        difficulty_level=args.difficulty_level
    )
    kto_eval_dataset = kto_eval_dataset_generator
    custom_collate_fn = functools.partial(collate_fn, agent1_processor=agent1_processor, agent1_tokenizer=agent1_tokenizer)

    print(f"Generated {len(kto_eval_dataset) if kto_eval_dataset else 0} samples for KTO evaluation dataset.")
    training_args_kto = KTOConfig(
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        per_device_train_batch_size=args.kto_per_device_train_batch_size,
        per_device_eval_batch_size=args.kto_per_device_eval_batch_size,        
        gradient_accumulation_steps=args.kto_gradient_accumulation_steps,
        learning_rate=args.kto_learning_rate,
        num_train_epochs=args.kto_num_train_epochs,
        report_to=args.report_to, 
        remove_unused_columns=args.remove_unused_columns, # Must be False with custom collate
        beta=args.kto_beta,
        desirable_weight=args.kto_desirable_weight,
        undesirable_weight=args.kto_undesirable_weight,
        max_prompt_length=args.kto_max_prompt_length, 
        max_completion_length=args.kto_max_completion_length, # For CustomKTOTrainer generation
        max_length=args.kto_max_length, # For KTO batch padding (if CustomKTOTrainer pads globally)
        label_pad_token_id=args.kto_label_pad_token_id,
        loss_type=args.kto_loss_type,
        warmup_steps=args.kto_warmup_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps if kto_eval_dataset else None, # Only eval if dataset exists
        # evaluation_strategy="steps" if kto_eval_dataset and args.eval_steps > 0 else "no", # Handled by KTOConfig/Trainer
        dataloader_num_workers=args.dataset_num_workers,
        disable_dropout=args.disable_dropout_in_model,
        precompute_ref_log_probs=False, # Must be False for online generation
        seed=args.seed,
        fp16=args.fp16,
        bf16=args.agent1_bf16 and not args.fp16, 
        dataset_num_proc=args.dataset_num_workers, 
        # preprocess_dataset=False # Crucial: we do online processing
    )

    trainer = CustomKTOTrainer(
        model=agent1_model, 
        ref_model=None, 
        args=training_args_kto, 
        train_dataset=kto_train_dataset,
        eval_dataset=kto_eval_dataset, # Pass kto_eval_dataset (can be None)
        processing_class=agent1_processor, # Pass processor, KTOTrainer uses it if preprocess_dataset=True
        # data_collator=collate_fn_for_trainer if not args.preprocess_dataset else None, # Pass our collator only if not using KTOTrainer's internal one
        data_collator=custom_collate_fn, # Pass our collator only if not using KTOTrainer's internal one
        # is_peft_model=args.is_peft_model,
        preprocess_dataset=False,
        agent2_components={ 
            "model": agent2_model, "processor": agent2_processor,
            "tokenizer": agent2_tokenizer, "generation_kwargs": agent2_gen_config, 
            "eval_device": DEVICE 
        },
        eval_device_for_agent2=DEVICE, # Pass the device for Agent 2 components
        # Pass new generation parameters for CustomKTOTrainer
        gen_temperature=args.gen_temperature,
        gen_top_k=args.gen_top_k,
        gen_top_p=args.gen_top_p,
        peft_config=peft_config,
        get_logit_reward=args.get_logit_reward,
        # kto_max_prompt_length is in training_args_kto.max_prompt_length
        # kto_max_completion_length is in training_args_kto.max_completion_length
        # kto_label_pad_token_id is in training_args_kto.label_pad_token_id
    )

    print("Starting KTO training with online generation and evaluation...")
    trainer.train()

    print("KTO training finished.")
    final_save_path = Path(args.output_dir) / "final_checkpoint"
    trainer.save_model(str(final_save_path))
    print(f"Final KTO model saved to {final_save_path}")
    if agent1_processor:
        agent1_processor.save_pretrained(str(final_save_path))
        print(f"Processor saved to {final_save_path}")

if __name__ == "__main__":
    args = parse_args()
    main(args)