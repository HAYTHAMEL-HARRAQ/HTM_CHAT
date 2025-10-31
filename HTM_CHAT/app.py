"""
HTM - Flask API Server
Serves fine-tuned models for inference
"""

import os
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime
import json
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global inference engine
inference_engine = None
model_info = None

def init_inference_engine(model_path: str):
    """Initialize inference engine"""
    global inference_engine, model_info
    
    try:
        from src.inference.inference_engine import InferenceEngine
        
        logger.info(f"Loading model from {model_path}")
        inference_engine = InferenceEngine(model_path=model_path)
        model_info = inference_engine.get_model_info()
        
        logger.info("Inference engine initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize inference engine: {e}")
        return False

# ============================================================================
# HEALTH & INFO ENDPOINTS
# ============================================================================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'HTM - High-Throughput Model Server',
        'model_loaded': inference_engine is not None
    })

@app.route('/api/v1/info', methods=['GET'])
def get_info():
    """Get API and model information"""
    return jsonify({
        'name': 'HTM - High-Throughput Model API',
        'version': '1.0.0',
        'description': 'Fine-tuned LLM inference service',
        'model_info': model_info,
        'endpoints': {
            'generate': 'POST /api/v1/generate',
            'instruction_response': 'POST /api/v1/instruction-response',
            'batch_generate': 'POST /api/v1/batch-generate',
            'model_info': 'GET /api/v1/model-info'
        }
    })

@app.route('/api/v1/model-info', methods=['GET'])
def get_model_info():
    """Get detailed model information"""
    if not inference_engine:
        return jsonify({'error': 'Model not loaded'}), 503
    
    return jsonify(model_info)

# ============================================================================
# GENERATION ENDPOINTS
# ============================================================================

@app.route('/api/v1/generate', methods=['POST'])
def generate():
    """Generate text from prompt"""
    if not inference_engine:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        data = request.get_json()
        
        # Validate input
        if not data or 'prompt' not in data:
            return jsonify({'error': 'Missing required field: prompt'}), 400
        
        prompt = data['prompt']
        max_length = data.get('max_length', 512)
        temperature = data.get('temperature', 0.7)
        top_p = data.get('top_p', 0.9)
        top_k = data.get('top_k', 50)
        num_return_sequences = data.get('num_return_sequences', 1)
        
        # Generate
        outputs = inference_engine.generate(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_return_sequences=num_return_sequences
        )
        
        return jsonify({
            'success': True,
            'prompt': prompt,
            'outputs': outputs,
            'num_outputs': len(outputs),
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/instruction-response', methods=['POST'])
def instruction_response():
    """Generate response for instruction-following task"""
    if not inference_engine:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        data = request.get_json()
        
        # Validate input
        if not data or 'instruction' not in data:
            return jsonify({'error': 'Missing required field: instruction'}), 400
        
        instruction = data['instruction']
        input_text = data.get('input', None)
        max_length = data.get('max_length', 512)
        temperature = data.get('temperature', 0.7)
        
        # Generate response
        response = inference_engine.generate_instruction_response(
            instruction=instruction,
            input_text=input_text,
            max_length=max_length,
            temperature=temperature
        )
        
        return jsonify({
            'success': True,
            'instruction': instruction,
            'input': input_text,
            'response': response,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Instruction response error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/batch-generate', methods=['POST'])
def batch_generate():
    """Generate text for multiple prompts"""
    if not inference_engine:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        data = request.get_json()
        
        # Validate input
        if not data or 'prompts' not in data:
            return jsonify({'error': 'Missing required field: prompts'}), 400
        
        prompts = data['prompts']
        if not isinstance(prompts, list):
            return jsonify({'error': 'prompts must be a list'}), 400
        
        max_length = data.get('max_length', 512)
        temperature = data.get('temperature', 0.7)
        batch_size = data.get('batch_size', 4)
        
        # Generate
        outputs = inference_engine.batch_generate(
            prompts=prompts,
            max_length=max_length,
            temperature=temperature,
            batch_size=batch_size
        )
        
        return jsonify({
            'success': True,
            'num_prompts': len(prompts),
            'outputs': outputs,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Batch generation error: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# TASK-SPECIFIC ENDPOINTS
# ============================================================================

@app.route('/api/v1/qa', methods=['POST'])
def qa_task():
    """Q&A task"""
    if not inference_engine:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({'error': 'Missing required field: question'}), 400
        
        question = data['question']
        
        prompt = f"Question: {question}\nAnswer:"
        response = inference_engine.generate(
            prompt=prompt,
            max_length=256,
            temperature=0.7
        )[0]
        
        # Extract answer
        answer = response.split("Answer:")[-1].strip()
        
        return jsonify({
            'success': True,
            'question': question,
            'answer': answer,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Q&A error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/v1/summarize', methods=['POST'])
def summarize_task():
    """Text summarization task"""
    if not inference_engine:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing required field: text'}), 400
        
        text = data['text']
        max_summary_length = data.get('max_length', 256)
        
        prompt = f"Summarize the following text:\n{text}\n\nSummary:"
        response = inference_engine.generate(
            prompt=prompt,
            max_length=max_summary_length,
            temperature=0.5
        )[0]
        
        # Extract summary
        summary = response.split("Summary:")[-1].strip()
        
        return jsonify({
            'success': True,
            'original_text': text[:200] + "..." if len(text) > 200 else text,
            'summary': summary,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500

# ============================================================================
# STARTUP
# ============================================================================

if __name__ == '__main__':
    # Get model path from environment or use default
    model_path = os.environ.get(
        'HTM_MODEL_PATH',
        './models/final_model'
    )
    
    # Initialize inference engine
    if Path(model_path).exists():
        init_inference_engine(model_path)
    else:
        logger.warning(f"Model path does not exist: {model_path}")
    
    # Start server
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'production') == 'development'
    
    app.run(host='0.0.0.0', port=port, debug=debug)

