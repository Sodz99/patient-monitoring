"""
Quick TS2Vec Embedding Generation for Testing
Uses a small subset of data for faster processing on CPU
"""

import sys
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple
import logging
from datetime import datetime

# Import the original embedding generation module
sys.path.append('scripts')
from embedding_generation import VitalSignsEmbedding, EmbeddingPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QuickEmbeddingPipeline(EmbeddingPipeline):
    """Quick embedding generation using subset of data"""
    
    def __init__(self, embedding_dims: int = 128, max_samples: int = 100):
        super().__init__(embedding_dims)
        self.max_samples = max_samples
        
    def process_cases_to_embeddings(self, cases_file: str, output_file: str) -> Dict:
        """Complete pipeline with limited samples"""
        logger.info(f"Starting QUICK embedding pipeline for {cases_file}")
        logger.info(f"Using only first {self.max_samples} samples for speed")
        
        # Load processed cases
        with open(cases_file, 'r') as f:
            cases = json.load(f)
        
        # Use only first N cases for quick processing
        cases = cases[:self.max_samples]
        
        logger.info(f"Loaded {len(cases)} cases (subset)")
        
        # Preprocess for TS2Vec
        time_series_data, valid_metadata = self.embedding_generator.preprocess_vital_signs(cases)
        
        # Limit data size further if needed
        if len(time_series_data) > self.max_samples:
            time_series_data = time_series_data[:self.max_samples]
            valid_metadata = valid_metadata[:self.max_samples]
        
        # Train model (will be fast with small dataset)
        logger.info("Training TS2Vec model on small subset...")
        self.embedding_generator.train_model(time_series_data)
        
        # Generate embeddings
        embeddings = self.embedding_generator.generate_embeddings(time_series_data)
        
        # Create output structure
        embedded_cases = []
        for i, (embedding, metadata) in enumerate(zip(embeddings, valid_metadata)):
            embedded_case = {
                'case_id': f"case_{i:04d}",
                'embedding': embedding.tolist(),
                'metadata': metadata['clinical_metadata'],
                'vital_signs_stats': metadata['statistical_features'],
                'temporal_trends': metadata['temporal_trends'],
                'window_info': {
                    'start': metadata['window_start'],
                    'end': metadata['window_end'],
                    'subject_id': metadata['subject_id']
                }
            }
            embedded_cases.append(embedded_case)
        
        # Save embeddings and metadata
        output_data = {
            'embedding_info': {
                'dimensions': self.embedding_dims,
                'model_type': 'TS2Vec',
                'creation_date': datetime.now().isoformat(),
                'total_cases': len(embedded_cases),
                'note': 'Quick subset for testing'
            },
            'cases': embedded_cases
        }
        
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Saved {len(embedded_cases)} embedded cases to {output_file}")
        
        # Save model
        model_path = output_file.replace('.json', '_model.pt')
        self.embedding_generator.save_model(model_path)
        
        return output_data

def main():
    """Main embedding generation function"""
    # File paths
    input_file = "datasets/processed_mimic_cases.json"
    output_file = "datasets/embedded_mimic_cases.json"
    
    # Check input file exists
    if not os.path.exists(input_file):
        logger.error(f"Input file not found: {input_file}")
        logger.info("Run data_preprocessing.py first to generate processed cases")
        return
    
    # Run quick embedding pipeline with only 100 samples
    pipeline = QuickEmbeddingPipeline(embedding_dims=128, max_samples=100)
    result = pipeline.process_cases_to_embeddings(input_file, output_file)
    
    # Print summary
    print(f"\n=== Quick Embedding Generation Summary ===")
    print(f"Total embedded cases: {result['embedding_info']['total_cases']}")
    print(f"Embedding dimensions: {result['embedding_info']['dimensions']}")
    print(f"Model type: {result['embedding_info']['model_type']}")
    print(f"Note: This is a SUBSET for quick testing")
    
if __name__ == "__main__":
    main()
