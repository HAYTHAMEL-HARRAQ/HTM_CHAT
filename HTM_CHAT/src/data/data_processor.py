"""
HTM - Data Processing Module
Handles data loading, cleaning, tokenization, and validation
"""

import os
import json
import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import pandas as pd
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm

logger = logging.getLogger(__name__)

class DataProcessor:
    """Process and prepare data for LLM fine-tuning"""
    
    def __init__(self, model_name: str = "meta-llama/Llama-2-7b-hf", max_length: int = 512):
        """
        Initialize data processor
        
        Args:
            model_name: HuggingFace model identifier
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.info(f"Initialized DataProcessor with model: {model_name}")
    
    def load_raw_data(self, data_path: str) -> pd.DataFrame:
        """Load raw data from various formats"""
        path = Path(data_path)
        
        if path.suffix == '.json':
            with open(path, 'r') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        elif path.suffix == '.csv':
            df = pd.read_csv(path)
        elif path.suffix == '.jsonl':
            df = pd.read_json(path, lines=True)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        
        logger.info(f"Loaded {len(df)} samples from {data_path}")
        return df
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Remove special characters but keep basic punctuation
        text = text.replace('\n', ' ').replace('\r', ' ')
        return text.strip()
    
    def validate_data(self, df: pd.DataFrame, required_columns: List[str]) -> Tuple[pd.DataFrame, Dict]:
        """Validate and clean data"""
        stats = {
            'original_samples': len(df),
            'missing_values': {},
            'duplicates_removed': 0,
            'final_samples': 0
        }
        
        # Check required columns
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' not found in data")
            stats['missing_values'][col] = df[col].isna().sum()
        
        # Remove rows with missing values
        df = df.dropna(subset=required_columns)
        
        # Remove duplicates
        initial_len = len(df)
        df = df.drop_duplicates(subset=required_columns)
        stats['duplicates_removed'] = initial_len - len(df)
        
        stats['final_samples'] = len(df)
        
        logger.info(f"Data validation complete: {stats}")
        return df, stats
    
    def create_instruction_dataset(
        self,
        df: pd.DataFrame,
        instruction_col: str,
        input_col: str,
        output_col: str
    ) -> List[Dict]:
        """Create instruction-following dataset"""
        dataset = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Creating instruction dataset"):
            instruction = self.clean_text(str(row[instruction_col]))
            input_text = self.clean_text(str(row[input_col])) if pd.notna(row[input_col]) else ""
            output_text = self.clean_text(str(row[output_col]))
            
            # Create prompt format
            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output_text}"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output_text}"
            
            dataset.append({
                'text': prompt,
                'instruction': instruction,
                'input': input_text,
                'output': output_text
            })
        
        logger.info(f"Created {len(dataset)} instruction samples")
        return dataset
    
    def tokenize_function(self, examples: Dict) -> Dict:
        """Tokenize text samples"""
        tokenized = self.tokenizer(
            examples['text'],
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Set labels for language modeling
        tokenized['labels'] = tokenized['input_ids'].clone()
        
        return tokenized
    
    def create_dataset_splits(
        self,
        dataset_list: List[Dict],
        train_size: float = 0.8,
        val_size: float = 0.1,
        test_size: float = 0.1,
        seed: int = 42
    ) -> DatasetDict:
        """Create train/val/test splits"""
        
        # Create HuggingFace Dataset
        dataset = Dataset.from_dict({
            'text': [d['text'] for d in dataset_list],
            'instruction': [d['instruction'] for d in dataset_list],
            'input': [d['input'] for d in dataset_list],
            'output': [d['output'] for d in dataset_list]
        })
        
        # Tokenize
        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=['text', 'instruction', 'input', 'output']
        )
        
        # Create splits
        train_val_test = tokenized_dataset.train_test_split(
            test_size=test_size,
            seed=seed
        )
        
        train_val = train_val_test['train'].train_test_split(
            test_size=val_size/(train_size),
            seed=seed
        )
        
        dataset_dict = DatasetDict({
            'train': train_val['train'],
            'validation': train_val['test'],
            'test': train_val_test['test']
        })
        
        logger.info(f"Dataset splits created:")
        logger.info(f"  Train: {len(dataset_dict['train'])}")
        logger.info(f"  Validation: {len(dataset_dict['validation'])}")
        logger.info(f"  Test: {len(dataset_dict['test'])}")
        
        return dataset_dict
    
    def get_data_statistics(self, dataset_list: List[Dict]) -> Dict:
        """Calculate dataset statistics"""
        texts = [d['text'] for d in dataset_list]
        token_counts = [len(self.tokenizer.encode(t)) for t in texts]
        
        stats = {
            'num_samples': len(dataset_list),
            'avg_tokens': np.mean(token_counts),
            'max_tokens': np.max(token_counts),
            'min_tokens': np.min(token_counts),
            'total_tokens': np.sum(token_counts),
            'avg_text_length': np.mean([len(t) for t in texts]),
            'max_text_length': np.max([len(t) for t in texts])
        }
        
        logger.info(f"Dataset statistics: {stats}")
        return stats
    
    def save_processed_data(self, dataset_dict: DatasetDict, output_dir: str):
        """Save processed dataset"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        dataset_dict.save_to_disk(str(output_path))
        logger.info(f"Processed dataset saved to {output_dir}")
    
    def load_processed_data(self, data_dir: str) -> DatasetDict:
        """Load processed dataset"""
        dataset_dict = DatasetDict.load_from_disk(data_dir)
        logger.info(f"Loaded processed dataset from {data_dir}")
        return dataset_dict


def process_domain_data(
    raw_data_path: str,
    output_dir: str,
    instruction_col: str = 'instruction',
    input_col: str = 'input',
    output_col: str = 'output',
    model_name: str = "meta-llama/Llama-2-7b-hf",
    max_length: int = 512
) -> DatasetDict:
    """
    Complete data processing pipeline
    
    Args:
        raw_data_path: Path to raw data file
        output_dir: Directory to save processed data
        instruction_col: Column name for instructions
        input_col: Column name for inputs
        output_col: Column name for outputs
        model_name: Model identifier
        max_length: Maximum sequence length
    
    Returns:
        DatasetDict with train/val/test splits
    """
    
    processor = DataProcessor(model_name=model_name, max_length=max_length)
    
    # Load and validate data
    df = processor.load_raw_data(raw_data_path)
    df, validation_stats = processor.validate_data(
        df,
        required_columns=[instruction_col, output_col]
    )
    
    # Create instruction dataset
    dataset_list = processor.create_instruction_dataset(
        df,
        instruction_col=instruction_col,
        input_col=input_col,
        output_col=output_col
    )
    
    # Get statistics
    stats = processor.get_data_statistics(dataset_list)
    
    # Create splits
    dataset_dict = processor.create_dataset_splits(dataset_list)
    
    # Save processed data
    processor.save_processed_data(dataset_dict, output_dir)
    
    return dataset_dict

