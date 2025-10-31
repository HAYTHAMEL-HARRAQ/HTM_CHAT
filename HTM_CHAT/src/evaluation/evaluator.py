"""
HTM - Evaluation Module
Handles model evaluation and metrics calculation
"""

import logging
from typing import Dict, List, Optional
import numpy as np
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu
import nltk

logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class ModelEvaluator:
    """Evaluate fine-tuned models"""
    
    def __init__(self, model_path: str):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to model
        """
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto"
        )
        self.model.eval()
        
        logger.info(f"Evaluator initialized with model: {model_path}")
    
    def calculate_perplexity(self, test_dataset: Dataset) -> float:
        """
        Calculate perplexity on test dataset
        
        Args:
            test_dataset: Test dataset
        
        Returns:
            Perplexity score
        """
        
        total_loss = 0
        total_tokens = 0
        
        for batch in test_dataset:
            inputs = self.tokenizer(
                batch['text'],
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss
            
            total_loss += loss.item() * inputs['input_ids'].shape[0]
            total_tokens += inputs['input_ids'].shape[0]
        
        perplexity = np.exp(total_loss / total_tokens)
        
        logger.info(f"Perplexity: {perplexity:.4f}")
        return perplexity
    
    def evaluate_generation_quality(
        self,
        predictions: List[str],
        references: List[str]
    ) -> Dict:
        """
        Evaluate generation quality using ROUGE and BLEU
        
        Args:
            predictions: Generated texts
            references: Reference texts
        
        Returns:
            Dictionary of metrics
        """
        
        rouge_scorer_obj = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        
        rouge1_scores = []
        rougeL_scores = []
        bleu_scores = []
        
        for pred, ref in zip(predictions, references):
            # ROUGE scores
            scores = rouge_scorer_obj.score(ref, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
            
            # BLEU score
            ref_tokens = nltk.word_tokenize(ref.lower())
            pred_tokens = nltk.word_tokenize(pred.lower())
            bleu = sentence_bleu([ref_tokens], pred_tokens)
            bleu_scores.append(bleu)
        
        metrics = {
            'rouge1': np.mean(rouge1_scores),
            'rougeL': np.mean(rougeL_scores),
            'bleu': np.mean(bleu_scores),
            'avg_pred_length': np.mean([len(p.split()) for p in predictions]),
            'avg_ref_length': np.mean([len(r.split()) for r in references])
        }
        
        logger.info(f"Generation quality metrics: {metrics}")
        return metrics
    
    def evaluate_instruction_following(
        self,
        instructions: List[str],
        predictions: List[str],
        references: List[str]
    ) -> Dict:
        """
        Evaluate instruction-following capability
        
        Args:
            instructions: Task instructions
            predictions: Model predictions
            references: Reference outputs
        
        Returns:
            Dictionary of metrics
        """
        
        metrics = self.evaluate_generation_quality(predictions, references)
        
        # Additional instruction-following metrics
        metrics['num_instructions'] = len(instructions)
        metrics['avg_instruction_length'] = np.mean([len(i.split()) for i in instructions])
        
        logger.info(f"Instruction-following metrics: {metrics}")
        return metrics
    
    def evaluate_on_benchmark(
        self,
        benchmark_dataset: Dataset,
        task_type: str = "instruction_following"
    ) -> Dict:
        """
        Evaluate on benchmark dataset
        
        Args:
            benchmark_dataset: Benchmark dataset
            task_type: Type of task
        
        Returns:
            Dictionary of metrics
        """
        
        predictions = []
        references = []
        
        for example in benchmark_dataset:
            # Generate prediction
            prompt = example.get('prompt', example.get('instruction', ''))
            
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=256,
                    temperature=0.7
                )
            
            prediction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            predictions.append(prediction)
            references.append(example.get('output', example.get('reference', '')))
        
        # Calculate metrics
        metrics = self.evaluate_generation_quality(predictions, references)
        
        return metrics
    
    def get_model_statistics(self) -> Dict:
        """Get model statistics"""
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        stats = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
            'vocab_size': self.model.config.vocab_size,
            'hidden_size': self.model.config.hidden_size,
            'num_hidden_layers': self.model.config.num_hidden_layers,
            'num_attention_heads': self.model.config.num_attention_heads
        }
        
        logger.info(f"Model statistics: {stats}")
        return stats


class EvaluationReport:
    """Generate evaluation reports"""
    
    def __init__(self, evaluator: ModelEvaluator):
        """Initialize report generator"""
        self.evaluator = evaluator
    
    def generate_report(
        self,
        test_dataset: Dataset,
        predictions: List[str],
        references: List[str],
        output_path: str = "evaluation_report.txt"
    ) -> str:
        """
        Generate comprehensive evaluation report
        
        Args:
            test_dataset: Test dataset
            predictions: Model predictions
            references: Reference outputs
            output_path: Path to save report
        
        Returns:
            Report text
        """
        
        report = "=" * 80 + "\n"
        report += "HTM - MODEL EVALUATION REPORT\n"
        report += "=" * 80 + "\n\n"
        
        # Model statistics
        report += "MODEL STATISTICS\n"
        report += "-" * 40 + "\n"
        stats = self.evaluator.get_model_statistics()
        for key, value in stats.items():
            report += f"{key}: {value:,}\n"
        report += "\n"
        
        # Generation quality metrics
        report += "GENERATION QUALITY METRICS\n"
        report += "-" * 40 + "\n"
        metrics = self.evaluator.evaluate_generation_quality(predictions, references)
        for key, value in metrics.items():
            report += f"{key}: {value:.4f}\n"
        report += "\n"
        
        # Sample predictions
        report += "SAMPLE PREDICTIONS\n"
        report += "-" * 40 + "\n"
        for i in range(min(3, len(predictions))):
            report += f"\nSample {i+1}:\n"
            report += f"Reference: {references[i][:200]}...\n"
            report += f"Prediction: {predictions[i][:200]}...\n"
        
        # Save report
        with open(output_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Evaluation report saved to {output_path}")
        return report

