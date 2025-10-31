"""
HTM - Inference Engine
Handles model inference and generation
"""

import logging
import torch
from typing import Dict, List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logger = logging.getLogger(__name__)

class InferenceEngine:
    """Inference engine for fine-tuned HTM models"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to fine-tuned model
            device: Device to use (cuda/cpu)
        """
        self.model_path = model_path
        self.device = device
        
        logger.info(f"Loading model from {model_path}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            trust_remote_code=True
        )
        
        self.model.eval()
        logger.info("Model loaded successfully")
    
    def generate(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        num_return_sequences: int = 1,
        do_sample: bool = True
    ) -> List[str]:
        """
        Generate text from prompt
        
        Args:
            prompt: Input prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            num_return_sequences: Number of sequences to generate
            do_sample: Whether to use sampling
        
        Returns:
            List of generated texts
        """
        
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_return_sequences=num_return_sequences,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode outputs
        generated_texts = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )
        
        return generated_texts
    
    def generate_instruction_response(
        self,
        instruction: str,
        input_text: Optional[str] = None,
        max_length: int = 512,
        temperature: float = 0.7
    ) -> str:
        """
        Generate response for instruction-following task
        
        Args:
            instruction: Task instruction
            input_text: Optional input text
            max_length: Maximum length
            temperature: Sampling temperature
        
        Returns:
            Generated response
        """
        
        # Create prompt
        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
        
        # Generate
        outputs = self.generate(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            num_return_sequences=1
        )
        
        # Extract response
        response = outputs[0]
        
        # Clean up response
        if "### Response:" in response:
            response = response.split("### Response:")[-1].strip()
        
        return response
    
    def batch_generate(
        self,
        prompts: List[str],
        max_length: int = 512,
        temperature: float = 0.7,
        batch_size: int = 4
    ) -> List[str]:
        """
        Generate text for multiple prompts
        
        Args:
            prompts: List of prompts
            max_length: Maximum length
            temperature: Sampling temperature
            batch_size: Batch size for processing
        
        Returns:
            List of generated texts
        """
        
        results = []
        
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i+batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            batch_results = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True
            )
            
            results.extend(batch_results)
        
        return results
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            'model_path': self.model_path,
            'device': self.device,
            'model_type': self.model.config.model_type,
            'vocab_size': self.model.config.vocab_size,
            'hidden_size': self.model.config.hidden_size,
            'num_hidden_layers': self.model.config.num_hidden_layers,
            'num_attention_heads': self.model.config.num_attention_heads
        }


class BatchInferenceProcessor:
    """Process batch inference tasks"""
    
    def __init__(self, inference_engine: InferenceEngine):
        """Initialize batch processor"""
        self.engine = inference_engine
    
    def process_qa_dataset(
        self,
        questions: List[str],
        batch_size: int = 4
    ) -> List[Dict]:
        """
        Process Q&A dataset
        
        Args:
            questions: List of questions
            batch_size: Batch size
        
        Returns:
            List of Q&A pairs
        """
        
        results = []
        
        for i, question in enumerate(questions):
            prompt = f"Question: {question}\nAnswer:"
            response = self.engine.generate(
                prompt=prompt,
                max_length=256,
                temperature=0.7
            )[0]
            
            # Extract answer
            answer = response.split("Answer:")[-1].strip()
            
            results.append({
                'question': question,
                'answer': answer,
                'full_response': response
            })
        
        return results
    
    def process_summarization(
        self,
        texts: List[str],
        max_summary_length: int = 256
    ) -> List[Dict]:
        """
        Summarize texts
        
        Args:
            texts: List of texts to summarize
            max_summary_length: Maximum summary length
        
        Returns:
            List of summaries
        """
        
        results = []
        
        for text in texts:
            prompt = f"Summarize the following text:\n{text}\n\nSummary:"
            summary = self.engine.generate(
                prompt=prompt,
                max_length=max_summary_length,
                temperature=0.5
            )[0]
            
            # Extract summary
            summary = summary.split("Summary:")[-1].strip()
            
            results.append({
                'original_text': text,
                'summary': summary
            })
        
        return results

