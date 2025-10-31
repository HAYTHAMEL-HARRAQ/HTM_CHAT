"""
HTM - Training Module
Handles LLM fine-tuning with LoRA and other optimization techniques
"""

import os
import logging
from typing import Dict, Optional
from pathlib import Path
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import DatasetDict
import wandb

logger = logging.getLogger(__name__)

class HTMTrainer:
    """High-Throughput Model Trainer with LoRA optimization"""
    
    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-7b-hf",
        output_dir: str = "./models/checkpoints",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize HTM Trainer
        
        Args:
            model_name: HuggingFace model identifier
            output_dir: Directory for checkpoints
            device: Device to use (cuda/cpu)
        """
        self.model_name = model_name
        self.output_dir = output_dir
        self.device = device
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initializing HTMTrainer with model: {model_name}")
        logger.info(f"Using device: {device}")
    
    def load_model_and_tokenizer(self):
        """Load model and tokenizer"""
        logger.info(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with 8-bit quantization for memory efficiency
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            load_in_8bit=True,
            device_map="auto",
            trust_remote_code=True
        )
        
        logger.info("Model and tokenizer loaded successfully")
        return self.model, self.tokenizer
    
    def setup_lora(self, lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05):
        """Setup LoRA (Low-Rank Adaptation) for efficient fine-tuning"""
        logger.info("Setting up LoRA configuration")
        
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        logger.info("LoRA setup complete")
        return self.model
    
    def get_training_arguments(
        self,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        warmup_steps: int = 100,
        weight_decay: float = 0.01,
        gradient_accumulation_steps: int = 4,
        save_strategy: str = "steps",
        save_steps: int = 500,
        eval_strategy: str = "steps",
        eval_steps: int = 500,
        logging_steps: int = 100
    ) -> TrainingArguments:
        """Create training arguments"""
        
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            gradient_accumulation_steps=gradient_accumulation_steps,
            save_strategy=save_strategy,
            save_steps=save_steps,
            evaluation_strategy=eval_strategy,
            eval_steps=eval_steps,
            logging_steps=logging_steps,
            logging_dir='./logs',
            report_to=['tensorboard', 'wandb'],
            fp16=torch.cuda.is_available(),
            optim="paged_adamw_8bit",
            seed=42,
            dataloader_pin_memory=True,
            remove_unused_columns=False
        )
        
        logger.info(f"Training arguments created: {training_args}")
        return training_args
    
    def train(
        self,
        dataset_dict: DatasetDict,
        training_args: TrainingArguments,
        run_name: str = "htm-finetuning"
    ) -> Dict:
        """Execute fine-tuning"""
        
        # Initialize wandb
        wandb.init(project="htm-llm-finetuning", name=run_name)
        
        # Create data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset_dict['train'],
            eval_dataset=dataset_dict['validation'],
            data_collator=data_collator,
            callbacks=[]
        )
        
        logger.info("Starting training...")
        
        # Train
        train_result = trainer.train()
        
        logger.info(f"Training complete. Results: {train_result}")
        
        # Evaluate
        eval_results = trainer.evaluate(dataset_dict['test'])
        logger.info(f"Evaluation results: {eval_results}")
        
        # Save final model
        final_model_dir = os.path.join(self.output_dir, "final_model")
        trainer.save_model(final_model_dir)
        logger.info(f"Final model saved to {final_model_dir}")
        
        wandb.finish()
        
        return {
            'train_result': train_result,
            'eval_results': eval_results,
            'model_path': final_model_dir
        }
    
    def save_model(self, output_path: str):
        """Save fine-tuned model"""
        Path(output_path).mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        
        logger.info(f"Model saved to {output_path}")
    
    def load_finetuned_model(self, model_path: str):
        """Load fine-tuned model"""
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        logger.info(f"Fine-tuned model loaded from {model_path}")
        return self.model, self.tokenizer


def fine_tune_model(
    dataset_dict: DatasetDict,
    model_name: str = "meta-llama/Llama-2-7b-hf",
    output_dir: str = "./models/checkpoints",
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 8,
    run_name: str = "htm-finetuning"
) -> Dict:
    """
    Complete fine-tuning pipeline
    
    Args:
        dataset_dict: DatasetDict with train/val/test splits
        model_name: Model identifier
        output_dir: Output directory for checkpoints
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        lora_r: LoRA rank
        run_name: Experiment name
    
    Returns:
        Dictionary with training results
    """
    
    trainer = HTMTrainer(
        model_name=model_name,
        output_dir=output_dir
    )
    
    # Load model and tokenizer
    trainer.load_model_and_tokenizer()
    
    # Setup LoRA
    trainer.setup_lora(lora_r=lora_r)
    
    # Get training arguments
    training_args = trainer.get_training_arguments(
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate
    )
    
    # Train
    results = trainer.train(
        dataset_dict=dataset_dict,
        training_args=training_args,
        run_name=run_name
    )
    
    return results

