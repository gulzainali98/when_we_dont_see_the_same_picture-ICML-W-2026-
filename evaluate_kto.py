from datasets import load_dataset, Dataset
from trl import KTOConfig
from transformers import AutoProcessor, AutoTokenizer, GenerationConfig
import argparse
import torch
import random
from pathlib import Path
import functools
import json

from models.actor import Actor
from dataset.scene_image_dataset import SceneImageDataset
from dataset.communicate import get_distortion_function, extract_rgb_alpha, reattach_alpha, simulate_grayscale, simulate_blur, simulate_central_scotoma, AdaptiveCommunicationDataset
from dataset.collate import collate_fn  # Renamed to avoid conflict
import argparse
from PIL import Image
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from torch.utils.data import DataLoader
from trainers.custom_kto_trainer import CustomKTOTrainer
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def parse_args():
    parser = argparse.ArgumentParser(description="Run KTO evaluation with custom dataset generation.")
    # Agent and Model Configuration
    parser.add_argument("--agent1_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 1 model name (Hugging Face)")
    parser.add_argument("--agent2_model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Agent 2 model name (Hugging Face)")
    # parser.add_argument("--adapter_path", type=str, default='/lustre/groups/eml/datasets/kto/checkpoint-1900/', help="Path to the trained LoRA adapter checkpoint for Agent 1")
    # parser.add_argument("--adapter_path", type=str, default='/lustre/groups/eml/datasets/kto_3_7b/checkpoint-900/', help="Path to the trained LoRA adapter checkpoint for Agent 1")
    parser.add_argument("--adapter_path", type=str, default='/lustre/groups/eml/projects/gzain/grpo_2_7b/checkpoint-1600/', help="Path to the trained LoRA adapter checkpoint for Agent 1") # Example PPO checkpoint
    parser.add_argument("--agent1_load_in_4bit", action="store_true", default=False, help="Enable 4-bit quantization for Agent 1")
    parser.add_argument("--agent1_bf16", action="store_true", default=True, help="Use bfloat16 for Agent 1 (if not 4-bit)")
    parser.add_argument("--agent2_load_in_4bit", action="store_true", default=False, help="Enable 4-bit quantization for Agent 2")
    parser.add_argument("--agent2_bf16", action="store_true", default=True, help="Use bfloat16 for Agent 2 (if not 4-bit)")
    parser.add_argument("--flash_attn", action="store_true", default=False, help="Enable FlashAttention2 for models")
    parser.add_argument("--lora_rank", type=int, default=32, help="LoRA rank for Agent 1 (if creating new LoRA, not from adapter_path)")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha for Agent 1")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout for Agent 1")
    parser.add_argument("--target_modules", type=str, nargs="*", default=["q_proj", "v_proj"], help="Target modules for LoRA adaptation in Agent 1")

    # Dataset and Preprocessing
    parser.add_argument("--dataset_root_path", type=str, required=True, help="Path to dataset root (CLEVR or CUB)")
    parser.add_argument("--distortion_type", type=str, default="central_scotoma", help="Type of image distortion for dataset generation")
    parser.add_argument("--difficulty_level", type=int, default=1, help="Distortion difficulty level for dataset generation")
    parser.add_argument("--max_samples_eval", type=int, default=100, help="Max number of samples for the evaluation dataset from the base dataset")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for dataset processing (dataloader and KTO mapping)")

    # Generation Parameters for CustomKTOTrainer (Agent 1 online generation during eval)
    parser.add_argument("--gen_temperature", type=float, default=0.7, help="Temperature for Agent 1 online generation in CustomKTOTrainer")
    parser.add_argument("--gen_top_k", type=float, default=0.0, help="Top-k for Agent 1 online generation")
    parser.add_argument("--gen_top_p", type=float, default=1.0, help="Top-p for Agent 1 online generation")
    parser.add_argument("--gen_repetition_penalty", type=float, default=1.1, help="Repetition penalty for Agent 1 online generation (e.g., 1.1 or 1.2)")
    
    # Generation Parameters for Agent 2 (used by CustomKTOTrainer for metric evaluation)
    parser.add_argument("--agent2_max_new_tokens", type=int, default=10, help="Max new tokens for Agent 2 choice generation")
    parser.add_argument("--agent2_temperature", type=float, default=1.0, help="Temperature for Agent 2 choice generation")

    # KTOConfig specific arguments (some training ones removed/adjusted)
    parser.add_argument("--kto_per_device_train_batch_size", type=int, default=3)
    parser.add_argument("--kto_per_device_eval_batch_size", type=int, default=3)
    parser.add_argument("--kto_beta", type=float, default=0.1)
    parser.add_argument("--kto_desirable_weight", type=float, default=1.0)
    parser.add_argument("--kto_undesirable_weight", type=float, default=1.0)
    parser.add_argument("--kto_max_prompt_length", type=int, default=256, help="Max length of the prompt part for KTO. CustomKTOTrainer will use this.")
    parser.add_argument("--kto_max_completion_length", type=int, default=512, help="Max new tokens for Agent 1 online generation. CustomKTOTrainer uses this for its generation_config.")
    parser.add_argument("--kto_max_length", type=int, default=512, help="Overall max sequence length for KTO samples (prompt + completion). CustomKTOTrainer may use this if padding to a global max.")
    parser.add_argument("--kto_label_pad_token_id", type=int, default=-100)
    parser.add_argument("--kto_loss_type", type=str, default="kto", choices=["kto", "apo_zero_unpaired"])

    # General Training/Evaluation Arguments
    parser.add_argument("--output_dir", type=str, default="/lustre/groups/eml/datasets/kto_eval_results/")
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_unused_columns", type=bool, default=False)
    parser.add_argument("--zero_shot", type=int, default=0)

    parser.add_argument("--disable_dropout_in_model", type=bool, default=True)
    parser.add_argument("--precompute_ref_log_probs", type=bool, default=False)
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--fp16", action="store_true", default=False)
    return parser.parse_args()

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

    print(f"Loading Agent 1 base model: {args.agent1_model_name}")
   
    load_pretrained_adapter = bool(args.adapter_path)
    # uncomment this if you want to load the model from the adapter path
    # actor_kwargs_agent1 = {
    #     "use_flash_attention_2": args.flash_attn,
    #     "bf16": args.agent1_bf16,
    #     "load_in_4bit": args.agent1_load_in_4bit,
    #     "lora_rank": 0,
    #     "lora_alpha": args.lora_alpha,
    #     "lora_dropout": args.lora_dropout,
    #     "target_modules": args.target_modules,
    #     'device_map': 'balanced_low_0'
    # }
    # uncomment this if you want to load the model from the base model name
    actor_kwargs_agent1 = {
        "use_flash_attention_2": False,
        "bf16": False,
        "load_in_4bit": args.agent1_load_in_4bit,
        "lora_rank": 0,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.target_modules,
        'device_map': 'balanced_low_0'
    }
    agent1_model_container = Actor(args.agent1_model_name, **actor_kwargs_agent1)
    agent1_model = agent1_model_container.model 

    peft_config_for_trainer = None

    if load_pretrained_adapter:
        print(f"Loading LoRA adapter for Agent 1 from: {args.adapter_path}")
        if isinstance(agent1_model, PeftModel):
            print("Warning: agent1_model from Actor class was already a PeftModel. Merging and unloading before loading specified adapter.")
            agent1_model = agent1_model.merge_and_unload()
        if args.zero_shot == 0:
            agent1_model = PeftModel.from_pretrained(agent1_model, args.adapter_path, is_trainable=False)
        else:
            print('We are doing zero shot evaluation')
        print("LoRA adapter loaded. Model is now a PeftModel.")
    elif args.lora_rank > 0:
        if not isinstance(agent1_model, PeftModel):
            print(f"args.lora_rank > 0 and no adapter_path. Configuring KTO Trainer with peft_config for new LoRA layers.")
            peft_config_for_trainer = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                target_modules=args.target_modules,
                lora_dropout=args.lora_dropout,
                bias="none",
            )
        else:
            print(f"args.lora_rank > 0. Actor already provided a PeftModel. No explicit peft_config for KTO Trainer.")
            
    # Load processor and tokenizer
    # Try loading from adapter path first if it exists, as it might contain specific settings
    # uncomment this if you want to load the processor from the adapter path
    processor_load_path = args.agent1_model_name
    if load_pretrained_adapter and args.adapter_path:
        try:
            # Check if processor files exist in adapter_path
            if (Path(args.adapter_path) / "preprocessor_config.json").exists():
                print(f"Attempting to load Agent 1 processor from adapter path: {args.adapter_path}")
                agent1_processor = AutoProcessor.from_pretrained(args.adapter_path, trust_remote_code=True)
                processor_load_path = args.adapter_path # Update path to indicate successful load
            else:
                print(f"Preprocessor files not found in adapter path {args.adapter_path}. Loading from base model name: {args.agent1_model_name}")
                agent1_processor = AutoProcessor.from_pretrained(args.agent1_model_name, trust_remote_code=True)
        except Exception as e:
            print(f"Failed to load Agent 1 processor from adapter path {args.adapter_path} due to {e}. Falling back to base model name: {args.agent1_model_name}")
            agent1_processor = AutoProcessor.from_pretrained(args.agent1_model_name, trust_remote_code=True)
    else:
        agent1_processor = AutoProcessor.from_pretrained(args.agent1_model_name, trust_remote_code=True)
    # uncomment this if you want to load the processor from the base model name
    print(f"Agent 1 processor loaded from: {processor_load_path}")
    agent1_tokenizer = agent1_processor.tokenizer
    # my-change delete below if soemthing happens
    # Handle system message for Eureka model
    agent1_processor.custom_system_message = None
    if args.agent1_model_name == 'FanqingM/MM-Eureka-Qwen-7B':
        agent1_processor.custom_system_message = """Solve the question. The user asks a question, and you solve it. You first \
think about the reasoning process in the mind and then provide the user with the \
answer. The answer is in latex format and wrapped in $...$. The final answer must \
be wrapped using the \\boxed{} command. Th answer should be enclosed within \
<answer></answer>tags, i.e., Since $1+1=2$, so the answer is $2$. <answer>The \
answer is $\\boxed{2}$ </answer>, which means the final answer assistant's output \
should start with <answer>and end with </answer>."""
# my-change delete above if soemthing happens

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
        "device_map": {"" : DEVICE}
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
    agent2_gen_config = GenerationConfig(
        max_new_tokens=args.agent2_max_new_tokens, 
        do_sample=False,
        pad_token_id=agent2_tokenizer.pad_token_id, 
        eos_token_id=agent2_tokenizer.eos_token_id
    )

    print(f"Initializing base dataset from: {args.dataset_root_path}")
    base_eval_dataset = SceneImageDataset(root=args.dataset_root_path, split="val")
    if args.max_samples_eval > 0 and args.max_samples_eval < len(base_eval_dataset):
        if hasattr(base_eval_dataset, 'data') and hasattr(base_eval_dataset.data, 'sample'):
            base_eval_dataset_df = base_eval_dataset.data
            base_eval_dataset.data = base_eval_dataset_df.sample(n=args.max_samples_eval, random_state=args.seed).reset_index(drop=True)
            print(f"Sampled base_eval_dataset to {args.max_samples_eval} samples.")
        else:
            try:
                all_indices = list(range(len(base_eval_dataset)))
                sampled_indices = random.sample(all_indices, args.max_samples_eval)
                base_eval_dataset = base_eval_dataset.select(sampled_indices)
                print(f"Subselected base_eval_dataset to {args.max_samples_eval} samples using .select().")
            except AttributeError:
                 print(f"Warning: Could not sample base_eval_dataset. Full dataset ({len(base_eval_dataset)}) will be used or a subset if slicing is possible.")
                 if hasattr(base_eval_dataset, '__getitem__'):
                     base_eval_dataset = torch.utils.data.Subset(base_eval_dataset, range(min(args.max_samples_eval, len(base_eval_dataset))))
                     print(f"Sliced base_eval_dataset to {len(base_eval_dataset)} samples.")
    elif args.max_samples_eval <= 0:
        print(f"max_samples_eval is {args.max_samples_eval}, evaluation dataset will be empty or full depending on interpretation.")

    print("Initializing AdaptiveCommunicationDataset (yields single prompt scenarios for evaluation)...")
    kto_eval_dataset_generator  = AdaptiveCommunicationDataset(
        base_dataset=base_eval_dataset,
        distortion_type=args.distortion_type,
        difficulty_level=args.difficulty_level
    )
    kto_eval_dataset = kto_eval_dataset_generator
    custom_collate_fn = functools.partial(collate_fn, agent1_processor=agent1_processor, agent1_tokenizer=agent1_tokenizer)

    print(f"Initialized KTO evaluation dataset with {len(kto_eval_dataset) if kto_eval_dataset else 0} base samples.")
    
    training_args_kto = KTOConfig(
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        per_device_train_batch_size=args.kto_per_device_train_batch_size,
        per_device_eval_batch_size=args.kto_per_device_eval_batch_size,        
        num_train_epochs=0,
        report_to=args.report_to, 
        remove_unused_columns=args.remove_unused_columns, 
        beta=args.kto_beta,
        desirable_weight=args.kto_desirable_weight,
        undesirable_weight=args.kto_undesirable_weight,
        max_prompt_length=args.kto_max_prompt_length, 
        max_completion_length=args.kto_max_completion_length, 
        max_length=args.kto_max_length, 
        label_pad_token_id=args.kto_label_pad_token_id,
        loss_type=args.kto_loss_type,
        eval_steps=args.eval_steps, 
        dataloader_num_workers=args.dataset_num_workers,
        disable_dropout=args.disable_dropout_in_model,
        precompute_ref_log_probs=args.precompute_ref_log_probs,
        seed=args.seed,
        fp16=args.fp16,
        bf16=args.agent1_bf16 and not args.fp16, 
        dataset_num_proc=args.dataset_num_workers, 
    )

    trainer = CustomKTOTrainer(
        model=agent1_model,
        ref_model=None,
        args=training_args_kto, 
        train_dataset=None,
        eval_dataset=kto_eval_dataset, 
        processing_class=agent1_processor, 
        data_collator=custom_collate_fn, 
        preprocess_dataset=False,
        zero_shot = args.zero_shot,
        agent2_components={ 
            "model": agent2_model, "processor": agent2_processor,
            "tokenizer": agent2_tokenizer, "generation_kwargs": agent2_gen_config, 
            "eval_device": DEVICE 
        },
        eval_device_for_agent2=DEVICE, 
        gen_temperature=args.gen_temperature,
        gen_top_k=args.gen_top_k,
        gen_top_p=args.gen_top_p,
        gen_repetition_penalty=args.gen_repetition_penalty,
        # peft_config=peft_config_for_trainer,
    )

    print("Starting KTO evaluation...")
    if kto_eval_dataset and (hasattr(kto_eval_dataset, '__len__') and len(kto_eval_dataset) > 0 or not hasattr(kto_eval_dataset, '__len__')):
        eval_results = trainer.evaluate()
        print(f"Evaluation finished. Results: {eval_results}")
        
        output_eval_file = Path(args.output_dir) / "eval_results.json"
        output_eval_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_eval_file, "w") as writer:
            json.dump(eval_results, writer, indent=4)
        print(f"Evaluation results saved to {output_eval_file}")
    else:
        print("No evaluation dataset provided or dataset is empty. Skipping evaluation.")
    
    print("Evaluation script finished.")

if __name__ == "__main__":
    args = parse_args()
    main(args)