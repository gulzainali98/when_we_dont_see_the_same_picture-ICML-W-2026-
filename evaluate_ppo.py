import torch
from torch.utils.data import DataLoader
from trl import PPOConfig # Changed from KTOConfig
from trl.models import AutoModelForCausalLMWithValueHead # Added for PPO
from transformers import AutoProcessor, AutoTokenizer, GenerationConfig
import argparse
import random
from pathlib import Path
import functools
import json

from models.actor import Actor
from dataset.scene_image_dataset import SceneImageDataset
from dataset.communicate import AdaptiveCommunicationDataset
from dataset.collate import collate_fn
from peft import PeftModel # Keep for loading adapter
from trainers.custom_ppo_trainer_eval import CustomPPOTrainer # Changed from CustomKTOTrainer
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def parse_args():
    parser = argparse.ArgumentParser(description="Run PPO evaluation with custom dataset generation.")
    # Agent and Model Configuration
    parser.add_argument("--agent1_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 1 model name (Hugging Face)")
    parser.add_argument("--agent2_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 2 model name (Hugging Face)")
    parser.add_argument("--adapter_path", type=str, default='/lustre/groups/eml/datasets/ppo-4/checkpoint-200/', help="Path to the trained LoRA adapter checkpoint for Agent 1") # Example PPO checkpoint
    parser.add_argument("--agent1_load_in_4bit", action="store_true", default=False, help="Enable 4-bit quantization for Agent 1")
    parser.add_argument("--agent1_bf16", action="store_true", default=True, help="Use bfloat16 for Agent 1 (if not 4-bit)")
    parser.add_argument("--agent2_load_in_4bit", action="store_true", default=False, help="Enable 4-bit quantization for Agent 2")
    parser.add_argument("--agent2_bf16", action="store_true", default=True, help="Use bfloat16 for Agent 2 (if not 4-bit)")
    parser.add_argument("--flash_attn", action="store_true", default=False, help="Enable FlashAttention2 for models")
    # LoRA args are for loading adapter if adapter_path is given, not for new LoRA during eval
    parser.add_argument("--lora_rank", type=int, default=0) # Not used for creating new LoRA in eval
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", type=str, nargs="*", default=["q_proj", "v_proj"])

    # Dataset and Preprocessing
    parser.add_argument("--dataset_root_path", type=str, required=True, help="Path to dataset root (CLEVR or CUB)")
    parser.add_argument("--distortion_type", type=str, default="central_scotoma", help="Type of image distortion for dataset generation")
    parser.add_argument("--difficulty_level", type=int, default=1, help="Distortion difficulty level for dataset generation")
    parser.add_argument("--max_samples_eval", type=int, default=100, help="Max number of samples for the evaluation dataset from the base dataset")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for dataset processing")

    # Generation Parameters for PPO (Agent 1 online generation during eval)
    # These are usually part of PPOConfig or GenerationConfig used by PPOTrainer
    parser.add_argument("--response_length", type=int, default=512, help="Max new tokens for Agent 1 generation (PPOConfig.response_length)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for Agent 1 generation (PPOConfig.temperature)")
    parser.add_argument("--top_k", type=float, default=0.0, help="Top-k for Agent 1 generation (PPOConfig.top_k)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Top-p for Agent 1 generation (PPOConfig.top_p)")
    # repetition_penalty is not a direct PPOConfig arg, but can be in GenerationConfig if trainer uses it

    # Generation Parameters for Agent 2 (used by CustomPPOTrainer for metric evaluation)
    parser.add_argument("--agent2_max_new_tokens", type=int, default=10, help="Max new tokens for Agent 2 choice generation")
    parser.add_argument("--agent2_temperature", type=float, default=1.0, help="Temperature for Agent 2 choice generation")

    # PPOConfig specific arguments (subset relevant for evaluation setup)
    parser.add_argument("--ppo_learning_rate", type=float, default=1.41e-5) # Example, not used in pure eval
    parser.add_argument("--ppo_batch_size", type=int, default=3, help="PPO rollout batch size (dataloader batch size for eval)")
    parser.add_argument("--ppo_per_device_eval_batch_size", type=int, default=3, help="Per device eval batch size for PPO trainer")
    parser.add_argument("--ppo_kl_coef", type=float, default=0.1) # Example, not used in pure eval
    # No training-specific PPO args like epochs, gradient_accumulation_steps etc.

    # General Evaluation Arguments
    parser.add_argument("--output_dir", type=str, default="/lustre/groups/eml/datasets/ppo_eval_results/")
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_unused_columns", type=bool, default=False) # Should be False for custom collate
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Custom run name for W&B")
    parser.add_argument("--is_peft_model", type=bool, default=True, help="whether to use peft model")
    return parser.parse_args()

def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Loading Agent 1 base model: {args.agent1_model_name}")
    actor_kwargs_agent1 = {
        "use_flash_attention_2": False, # args.flash_attn, (set to False from prev. debugging, restore if needed)
        "bf16": False, # args.agent1_bf16, (set to False from prev. debugging, restore if needed)
        "load_in_4bit": args.agent1_load_in_4bit,
        "lora_rank": 0, # Base model first, adapter applied later
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.target_modules,
        'device_map': 'balanced_low_0' 
    }
    agent1_base_model_container = Actor(args.agent1_model_name, **actor_kwargs_agent1)
    agent1_base_model = agent1_base_model_container.model

    if args.adapter_path:
        print(f"Loading LoRA adapter for Agent 1 from: {args.adapter_path}")
        if isinstance(agent1_base_model, PeftModel):
            print("Warning: agent1_base_model from Actor class was already a PeftModel. Merging and unloading before loading specified adapter.")
            agent1_base_model = agent1_base_model.merge_and_unload()
        agent1_base_model = PeftModel.from_pretrained(agent1_base_model, args.adapter_path, is_trainable=False)
        print("LoRA adapter loaded. Model is now a PeftModel.")
    
    # Wrap with ValueHead for PPO
    print("Wrapping Agent 1 model with ValueHead for PPO evaluation.")
    agent1_model_for_ppo = AutoModelForCausalLMWithValueHead.from_pretrained(agent1_base_model, trust_remote_code=True, device_map=actor_kwargs_agent1['device_map'])
    # agent1_model_for_ppo.to(DEVICE) # Ensure model is on device if device_map didn't handle it

    processor_load_path = args.agent1_model_name
    if args.adapter_path and (Path(args.adapter_path) / "preprocessor_config.json").exists():
        try:
            print(f"Attempting to load Agent 1 processor from adapter path: {args.adapter_path}")
            agent1_processor = AutoProcessor.from_pretrained(args.adapter_path, trust_remote_code=True)
            processor_load_path = args.adapter_path
        except Exception as e:
            print(f"Failed to load Agent 1 processor from adapter path {args.adapter_path} due to {e}. Falling back to base model name.")
            agent1_processor = AutoProcessor.from_pretrained(args.agent1_model_name, trust_remote_code=True)
    else:
        agent1_processor = AutoProcessor.from_pretrained(args.agent1_model_name, trust_remote_code=True)
    
    print(f"Agent 1 processor loaded from: {processor_load_path}")
    agent1_tokenizer = agent1_processor.tokenizer
    if agent1_tokenizer.pad_token is None: agent1_tokenizer.pad_token = agent1_tokenizer.eos_token
    if agent1_model_for_ppo.config.pad_token_id is None: agent1_model_for_ppo.config.pad_token_id = agent1_tokenizer.pad_token_id
    if agent1_base_model.config.pad_token_id is None: agent1_base_model.config.pad_token_id = agent1_tokenizer.pad_token_id
    print(f"Agent 1 PPO model ({args.agent1_model_name} with adapter) loaded.")

    print(f"Loading Agent 2 model: {args.agent2_model_name} for online evaluation...")
    actor_kwargs_agent2 = {
        "use_flash_attention_2": args.flash_attn,
        "bf16": args.agent2_bf16,
        "load_in_4bit": args.agent2_load_in_4bit,
        "device_map": {"" : DEVICE} # Place Agent 2 on specified DEVICE
    }
    agent2_actor_instance = Actor(args.agent2_model_name, **actor_kwargs_agent2)
    agent2_model = agent2_actor_instance.model
    agent2_processor = AutoProcessor.from_pretrained(args.agent2_model_name, trust_remote_code=True)
    agent2_tokenizer = agent2_processor.tokenizer
    if agent2_tokenizer.pad_token is None: agent2_tokenizer.pad_token = agent2_tokenizer.eos_token
    if agent2_model.config.pad_token_id is None: agent2_model.config.pad_token_id = agent2_tokenizer.pad_token_id
    agent2_model.eval()
    print(f"Agent 2 model ({args.agent2_model_name}) loaded on {DEVICE}.")

    agent2_gen_config_dict = {
        "max_new_tokens": args.agent2_max_new_tokens, 
        "temperature": args.agent2_temperature,
        "do_sample": False, # Agent 2 choice should be deterministic for eval
        "pad_token_id": agent2_tokenizer.pad_token_id, 
        "eos_token_id": agent2_tokenizer.eos_token_id
    }

    print(f"Initializing base dataset from: {args.dataset_root_path}")
    base_eval_dataset = SceneImageDataset(root=args.dataset_root_path, split="val")
    if args.max_samples_eval > 0 and args.max_samples_eval < len(base_eval_dataset):
        if hasattr(base_eval_dataset, 'data') and hasattr(base_eval_dataset.data, 'sample'):
            base_eval_dataset.data = base_eval_dataset.data.sample(n=args.max_samples_eval, random_state=args.seed).reset_index(drop=True)
        else:
            try:
                all_indices = list(range(len(base_eval_dataset)))
                sampled_indices = random.sample(all_indices, args.max_samples_eval)
                base_eval_dataset = base_eval_dataset.select(sampled_indices)
            except AttributeError:
                 if hasattr(base_eval_dataset, '__getitem__'):
                     base_eval_dataset = torch.utils.data.Subset(base_eval_dataset, range(min(args.max_samples_eval, len(base_eval_dataset))))
    print(f"Sampled base_eval_dataset to {len(base_eval_dataset)} samples.")

    print("Initializing AdaptiveCommunicationDataset for PPO evaluation...")
    ppo_eval_dataset = AdaptiveCommunicationDataset(
        base_dataset=base_eval_dataset,
        distortion_type=args.distortion_type,
        difficulty_level=args.difficulty_level
    )
    custom_collate_fn = functools.partial(collate_fn, agent1_processor=agent1_processor, agent1_tokenizer=agent1_tokenizer)
    print(f"Initialized PPO evaluation dataset with {len(ppo_eval_dataset)} samples.")
    
    # PPOConfig for the trainer (minimal for evaluation)
    ppo_trainer_config = PPOConfig(
        learning_rate=args.ppo_learning_rate, # Not used for eval but required
        batch_size=args.ppo_batch_size, # Dataloader batch size for eval
        mini_batch_size=args.ppo_batch_size, # Can be same as batch_size for eval
        num_ppo_epochs=0, # No training epochs
        kl_coef=args.ppo_kl_coef, # Not used for eval
        report_to=args.report_to,
        seed=args.seed,
        remove_unused_columns=args.remove_unused_columns,
        response_length=args.response_length, # For Agent 1 generation in eval loop
        temperature=args.temperature,
        local_rollout_forward_batch_size=args.ppo_per_device_eval_batch_size, # Match eval batch size
        per_device_train_batch_size=args.ppo_per_device_eval_batch_size, # Placeholder
        per_device_eval_batch_size=args.ppo_per_device_eval_batch_size, # Used by Trainer.evaluate
        num_sample_generations=0, # No sample generation during this eval script
        output_dir=args.output_dir, # For any potential logs from Trainer base
        logging_steps=args.logging_steps,
        run_name=args.wandb_run_name,
        skip_memory_metrics=True
    )

    trainer = CustomPPOTrainer(
        args=ppo_trainer_config, 
        model=agent1_model_for_ppo, # PPO model with value head
        ref_model=None, # PPOTrainer can create its own ref if needed (not for this eval loop)
        reward_model=None, # Not used by custom eval loop, agent2_components used instead
        processing_class=agent1_processor, # Changed from tokenizer to processing_class
        train_dataset=ppo_eval_dataset, # Pass eval_dataset as train_dataset for PPO init
        eval_dataset=ppo_eval_dataset, 
        data_collator=custom_collate_fn, 
        agent2_components={ 
            "model": agent2_model, "processor": agent2_processor,
            "tokenizer": agent2_tokenizer, "generation_kwargs": agent2_gen_config_dict, 
        },
        eval_device_for_agent2=DEVICE,
        gen_top_k=args.top_k,
        gen_top_p=args.top_p
    )

    print("Starting PPO model evaluation...")
    if ppo_eval_dataset and len(ppo_eval_dataset) > 0:
        eval_results = trainer.evaluate() # This will call CustomPPOTrainer.evaluation_loop
        print(f"Evaluation finished. Results: {eval_results}")
        
        output_eval_file = Path(args.output_dir) / "ppo_eval_results.json"
        output_eval_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_eval_file, "w") as writer:
            json.dump(eval_results, writer, indent=4)
        print(f"PPO evaluation results saved to {output_eval_file}")
    else:
        print("No evaluation dataset provided or dataset is empty. Skipping PPO evaluation.")
    
    print("PPO evaluation script finished.")

if __name__ == "__main__":
    args = parse_args()
    main(args) 