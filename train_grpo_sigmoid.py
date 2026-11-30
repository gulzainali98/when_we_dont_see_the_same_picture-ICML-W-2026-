from datasets import load_dataset, Dataset
from trl import GRPOConfig, GRPOTrainer
from transformers import AutoProcessor, AutoTokenizer, GenerationConfig
import argparse
import torch
import random
from pathlib import Path
import functools
from trl.trainer.grpo_config_sigmoid import GRPOConfigSigmoid as GRPOConfig


from models.actor import Actor
from dataset.scene_image_dataset import SceneImageDataset
from dataset.communicate import get_distortion_function, extract_rgb_alpha, reattach_alpha, simulate_grayscale, simulate_blur, simulate_central_scotoma, AdaptiveCommunicationDataset
from dataset.collate import collate_fn
import argparse
from PIL import Image
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from trainers.custom_grpo_trainer_sigmoid import CustomGRPOTrainerSigmoid as CustomGRPOTrainer
from typing import TYPE_CHECKING, Any, Callable, Optional, Union
from peft import LoraConfig, TaskType, get_peft_model

# GPU layout (single process): the listener (Agent 2) is loaded onto DEVICE (cuda:0),
# and the speaker (Agent 1) is split across the visible GPUs with
# device_map="balanced_low_0", which keeps GPU 0 as free as possible for the listener.
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def parse_args():
    parser = argparse.ArgumentParser(description="Run GRPO training with custom dataset generation.")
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

    # Dataset and Preprocessing
    parser.add_argument("--dataset_root_path", type=str, required=True, help="Path to dataset root (CLEVR or CUB)")
    parser.add_argument("--distortion_type", type=str, default="central_scotoma", help="Type of image distortion for dataset generation")
    parser.add_argument("--difficulty_level", type=int, default=1, help="Distortion difficulty level for dataset generation")
    parser.add_argument("--max_samples_train", type=int, default=100, help="Max number of samples for the training dataset from the base dataset")
    parser.add_argument("--max_samples_eval", type=int, default=20, help="Max number of samples for the evaluation dataset from the base dataset")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for dataset processing")
    parser.add_argument("--deterministic_dataset", action="store_true", default=True, help="Use deterministic dataset generation for GRPO.")

    # Generation Parameters for CustomGRPOTrainer (Agent 1 online generation)
    parser.add_argument("--gen_temperature", type=float, default=1.0, help="Temperature for Agent 1 online generation in CustomGRPOTrainer")
    parser.add_argument("--gen_top_k", type=float, default=0.0, help="Top-k for Agent 1 online generation")
    parser.add_argument("--gen_top_p", type=float, default=1.0, help="Top-p for Agent 1 online generation")
    
    # Generation Parameters for Agent 2 (used by CustomGRPOTrainer for evaluation)
    parser.add_argument("--agent2_max_new_tokens", type=int, default=10, help="Max new tokens for Agent 2 choice generation")
    parser.add_argument("--agent2_temperature", type=float, default=1.0, help="Temperature for Agent 2 choice generation")

    # GRPOConfig specific arguments
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.04, help="KL coefficient for GRPO.")
    parser.add_argument("--loss_type", type=str, default="bnpo", choices=["grpo", "bnpo", "dr_grpo"], help="GRPO loss type.")
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_completion_length", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=None, help="Overall max sequence length. Overrides max_prompt_length + max_completion_length.")
    parser.add_argument("--label_pad_token_id", type=int, default=-100)

    # General Training Arguments
    parser.add_argument("--output_dir", type=str, default="/lustre/groups/eml/projects/gzain/grpo_3_7b/")
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_unused_columns", type=bool, default=False)
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--num_generations", type=int, default=4)
    # Warning: type=bool turns any non-empty string into True, so "--get_logit_reward False"
    # still enables it. Leave the option out to use the listener's text answer.
    parser.add_argument("--get_logit_reward", type=bool, default=False)
    parser.add_argument("--stochastic_reward",  action="store_true", default=False)
    parser.add_argument("--sigmoid_loss_type", type=str, default="bounded", choices=["bounded", "unbounded"])
    parser.add_argument("--sigmoid_temperature", type=float, default=1.0)

    return parser.parse_args()
# 
def main(args):
    # Seed for reproducibility
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print('Printing args')
    print(args)
    print('===============================================')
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
    agent1_model = agent1_model_container.model 
    agent1_model.train()
    agent1_processor = AutoProcessor.from_pretrained(args.agent1_model_name, trust_remote_code=True)
    agent1_tokenizer = agent1_processor.tokenizer

    agent1_processor.custom_system_message = None
    if args.agent1_model_name == 'FanqingM/MM-Eureka-Qwen-7B':
        agent1_processor.custom_system_message = """Solve the question. The user asks a question, and you solve it. You first \
think about the reasoning process in the mind and then provide the user with the \
answer. The answer is in latex format and wrapped in $...$. The final answer must \
be wrapped using the \\boxed{} command. Th answer should be enclosed within \
<answer></answer>tags, i.e., Since $1+1=2$, so the answer is $2$. <answer>The \
answer is $\\boxed{2}$ </answer>, which means the final answer assistant's output \
should start with <answer>and end with </answer>."""
    elif args.agent1_model_name == 'maifoundations/Visionary-R1':
        agent1_processor.custom_system_message = """You are tasked with analyzing an image to generate an exhaustive and detailed description. Your goal is to extract and describe all possible information from the image, including but not limited to objects, numbers, text, and the relationships between these elements. The description should be as fine and detailed as possible, capturing every nuance. After generating the detailed description, you need to analyze it and provide step-by-step detailed reasoning for the given question based on the information. Finally, provide a single word or phrase answer to the question. The description, reasoning process and answer are enclosed within <info> </info>, <think> </think> and <answer> </answer> tags, respectively, i.e., <info> image description here </info> <think> reasoning process here </think> <answer> answer here </answer>."""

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
    print(f"Training with temperature: {args.gen_temperature}")
    # Agent 2 Generation Config (used within CustomGRPOTrainer)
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
    base_eval_dataset = SceneImageDataset(root=args.dataset_root_path, split="val")
    if args.max_samples_eval and args.max_samples_eval < len(base_eval_dataset):
        indices = list(range(len(base_eval_dataset)))
        random.shuffle(indices)
        sampled_indices = indices[:args.max_samples_eval]
        base_eval_dataset = torch.utils.data.Subset(base_eval_dataset, sampled_indices)
        print(f"Sampled base_eval_dataset to {args.max_samples_eval} samples.")

    print("Initializing and processing dataset for GRPO...")
    
    # Same AdaptiveCommunicationDataset as the other scripts. deterministic_sampling
    # seeds the distractor choice and A/B order with the sample index: GRPO's sampler
    # loads each index num_generations times, and every completion in a group must be
    # scored on the same image pair for the group-relative advantage to make sense.
    def create_grpo_dataset(base_dataset, distortion_type, difficulty_level, use_deterministic):
        comm_dataset = AdaptiveCommunicationDataset(
            base_dataset=base_dataset,
            distortion_type=distortion_type,
            difficulty_level=difficulty_level,
            deterministic_sampling=use_deterministic
        )
        return comm_dataset
    train_dataset = create_grpo_dataset(base_train_dataset, args.distortion_type, args.difficulty_level, args.deterministic_dataset)
    eval_dataset = create_grpo_dataset(base_eval_dataset, args.distortion_type, args.difficulty_level, args.deterministic_dataset)

    print(f"GRPO train dataset created with {len(train_dataset)} samples.")
    print(f"GRPO eval dataset created with {len(eval_dataset)} samples.")
    
    custom_collate_fn = functools.partial(collate_fn, agent1_processor=agent1_processor, agent1_tokenizer=agent1_tokenizer)

    training_args_grpo = GRPOConfig(
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,        
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        report_to=args.report_to, 
        remove_unused_columns=args.remove_unused_columns,
        beta=args.beta,
        loss_type=args.loss_type,
        max_prompt_length=args.max_prompt_length, 
        max_completion_length=args.max_completion_length,
        # max_length=args.max_length,
        # label_pad_token_id=args.label_pad_token_id,
        warmup_steps=args.warmup_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps if eval_dataset else None,
        # evaluation_strategy="steps" if eval_dataset and args.eval_steps > 0 else "no",
        dataloader_num_workers=args.dataset_num_workers,
        seed=args.seed,
        fp16=args.fp16,
        bf16=args.agent1_bf16 and not args.fp16,
        # GRPO specific generation args
        temperature=args.gen_temperature,
        top_k=args.gen_top_k,
        top_p=args.gen_top_p,
        num_generations=args.num_generations,
        sigmoid_loss_type=args.sigmoid_loss_type,
        sigmoid_temperature=args.sigmoid_temperature,
    )

    trainer = CustomGRPOTrainer(
        model=agent1_model, 
        args=training_args_grpo, 
        train_dataset=train_dataset,
        eval_dataset=eval_dataset, 
        gen_top_k=args.gen_top_k,
        gen_top_p=args.gen_top_p,
        gen_temperature=args.gen_temperature,
        processing_class=agent1_processor,
        data_collator=custom_collate_fn,
        agent2_components={ 
            "model": agent2_model, "processor": agent2_processor,
            "tokenizer": agent2_tokenizer, "generation_kwargs": agent2_gen_config, 
            "eval_device": DEVICE 
        },
        eval_device_for_agent2=DEVICE,
        peft_config=peft_config,
        get_logit_reward=args.get_logit_reward,
        stochastic_reward=args.stochastic_reward,
        # sigmoid_loss_type=args.sigmoid_loss_type,
        # sigmoid_temperature=args.sigmoid_temperature,
    )
 
    print("Starting GRPO training with online generation and evaluation...")
    trainer.train()
 
    print("GRPO training finished.")
    final_save_path = Path(args.output_dir) / "final_checkpoint"
    trainer.save_model(str(final_save_path))
    print(f"Final GRPO model saved to {final_save_path}")
    if agent1_processor:
        agent1_processor.save_pretrained(str(final_save_path))
        print(f"Processor saved to {final_save_path}")

if __name__ == "__main__":
    args = parse_args()
    main(args)