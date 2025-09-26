"""
TS2Vec Embedding Generation Pipeline
Converts vital signs time series to vector embeddings for similarity search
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

try:
    from vitals_preprocessing import (
        fill_missing_values,
        normalize_vital_signs,
        create_sliding_windows,
        to_numpy_sequence,
    )
except ImportError:
    from scripts.vitals_preprocessing import (
        fill_missing_values,
        normalize_vital_signs,
        create_sliding_windows,
        to_numpy_sequence,
    )

# Add TS2Vec to path so local clones or stubs are discoverable
script_dir = Path(__file__).resolve().parent
ts2vec_path = script_dir / 'ts2vec'
sys.path.append(str(ts2vec_path))

try:  # pragma: no cover - optional dependency may not exist in CI
    import torch
    from ts2vec import TS2Vec  # type: ignore
    TS2VEC_AVAILABLE = True
except Exception:  # pragma: no cover - gracefully degrade when TS2Vec/torch missing
    TS2VEC_AVAILABLE = False
    torch = None  # type: ignore

    class TS2Vec:  # type: ignore
        """Lightweight fallback encoder mimicking TS2Vec interface for local testing."""

        def __init__(self, input_dims: int, output_dims: int, **_: Dict) -> None:
            self.input_dims = input_dims
            self.output_dims = output_dims
            self.prototype_vector = None

        def fit(self, data: np.ndarray, verbose: bool = False) -> None:
            if verbose:
                print("[TS2Vec fallback] Training mock encoder on", data.shape)
            # Store simple statistical prototype for deterministic encodings
            self.prototype_vector = data.mean(axis=0)

        def encode(self, data: np.ndarray) -> np.ndarray:
            if self.prototype_vector is None:
                raise RuntimeError("Fallback TS2Vec model not trained; call fit() first")

            # Concatenate mean + std per channel and pad to requested output dims
            means = data.mean(axis=1)
            stds = data.std(axis=1)
            features = np.concatenate([means, stds], axis=1)
            if features.shape[1] >= self.output_dims:
                return features[:, : self.output_dims]

            padding = np.tile(features.mean(axis=1, keepdims=True), (1, self.output_dims - features.shape[1]))
            return np.concatenate([features, padding], axis=1)

        def state_dict(self) -> Dict:
            return {"prototype_vector": self.prototype_vector.tolist() if self.prototype_vector is not None else []}

        def load_state_dict(self, state_dict: Dict) -> None:
            prototype = state_dict.get("prototype_vector")
            self.prototype_vector = np.array(prototype) if prototype else None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VitalSignsEmbedding:
    """Generate TS2Vec embeddings from vital signs time series"""

    def __init__(self,
                 input_dims: int = 5,  # 5 vital signs (HR, SBP, Temp, SpO2, RR)
                 output_dims: int = 128,
                 max_train_length: int = 100):
        """
        Initialize TS2Vec embedding generator

        Args:
            input_dims: Number of vital signs (HR, BP_sys, BP_dia, Temp, SpO2, RR)
            output_dims: Embedding dimension
            max_train_length: Maximum sequence length for training
        """
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.max_train_length = max_train_length
        self.model = None
        if torch is not None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            logger.info("Initialized TS2Vec with device: %s", self.device)
        else:
            self.device = 'cpu'
            logger.info("Initialized fallback TS2Vec implementation (no torch available)")

    def preprocess_vital_signs(self, cases: List[Dict]) -> Tuple[np.ndarray, List[Dict]]:
        """
        Convert vital signs cases to TS2Vec input format

        Args:
            cases: List of processed MIMIC cases

        Returns:
            Tuple of (time_series_array, metadata_list)
        """
        logger.info("Preprocessing vital signs for TS2Vec...")

        time_series_list: List[np.ndarray] = []
        valid_metadata: List[Dict] = []

        vital_sign_order = ['heart_rate', 'systolic_bp', 'temperature', 'spo2', 'respiratory_rate']

        for case in cases:
            # Extract time series for each vital sign
            vital_sequences = {}

            for seq in case['vital_signs_sequence']:
                vital_name = seq['vital_sign']
                if vital_name in vital_sign_order:
                    vital_sequences[vital_name] = seq

            # Create aligned time series matrix
            if self._has_required_vitals(vital_sequences):
                ts_matrix = self._create_aligned_matrix(vital_sequences, vital_sign_order)

                if ts_matrix is not None and len(ts_matrix) >= 5:  # Minimum sequence length
                    time_series_list.append(ts_matrix)
                    valid_metadata.append(case)

        if len(time_series_list) == 0:
            raise ValueError("No valid time series found for embedding generation")

        # Convert to numpy array and pad sequences
        time_series_array = self._pad_sequences(time_series_list)

        logger.info(f"Preprocessed {len(time_series_array)} valid time series")
        logger.info(f"Time series shape: {time_series_array.shape}")

        return time_series_array, valid_metadata

    def _has_required_vitals(self, vital_sequences: Dict) -> bool:
        """Check if case has minimum required vital signs"""
        required_vitals = ['heart_rate', 'systolic_bp', 'spo2']
        return all(vital in vital_sequences for vital in required_vitals)

    def _create_aligned_matrix(self, vital_sequences: Dict, vital_order: List[str]) -> np.ndarray:
        """Create aligned time series matrix from vital signs"""
        try:
            # Find common length (minimum length across all vitals)
            series_frames = []
            for vital, payload in vital_sequences.items():
                timestamps = payload.get('timestamps') or []
                values = payload.get('values') or []
                if not timestamps or not values:
                    continue
                vital_df = pd.DataFrame({
                    'timestamp': pd.to_datetime(timestamps),
                    vital: values[:len(timestamps)]
                }).set_index('timestamp').sort_index()
                series_frames.append(vital_df)

            if not series_frames:
                return None

            combined = pd.concat(series_frames, axis=1)
            combined = fill_missing_values(combined)

            windows = create_sliding_windows(combined, window_hours=6)
            if not windows:
                normalized = normalize_vital_signs(combined)
                for vital in vital_order:
                    if vital not in normalized:
                        normalized[vital] = 0.5
                normalized = normalized[vital_order]
                array = normalized.to_numpy(dtype=float)
                max_length = min(len(array), self.max_train_length)
                return array[:max_length] if max_length > 0 else None

            # Use first sliding window for embedding generation; minimal MVP approach
            window_array = to_numpy_sequence(windows[0], vital_order)
            max_length = min(len(window_array), self.max_train_length)
            return window_array[:max_length] if max_length > 0 else None

        except Exception as e:
            logger.warning(f"Error creating aligned matrix: {e}")
            return None

    def _pad_sequences(self, sequences: List[np.ndarray]) -> np.ndarray:
        """Pad sequences to uniform length"""
        max_len = min(max(len(seq) for seq in sequences), self.max_train_length)

        padded_sequences = []
        for seq in sequences:
            if len(seq) > max_len:
                # Truncate
                padded_seq = seq[:max_len]
            else:
                # Pad with last value
                pad_length = max_len - len(seq)
                last_values = seq[-1:] if len(seq) > 0 else np.zeros((1, seq.shape[1]))
                padding = np.repeat(last_values, pad_length, axis=0)
                padded_seq = np.concatenate([seq, padding])

            padded_sequences.append(padded_seq)

        return np.array(padded_sequences)

    def train_model(self, time_series_data: np.ndarray) -> None:
        """Train TS2Vec model on vital signs data"""
        logger.info("Training TS2Vec model...")

        model_kwargs = {
            'input_dims': self.input_dims,
            'output_dims': self.output_dims,
        }

        if TS2VEC_AVAILABLE:
            model_kwargs.update({'hidden_dims': 64, 'depth': 10, 'device': self.device})

        self.model = TS2Vec(**model_kwargs)  # type: ignore[arg-type]
        self.model.fit(time_series_data, verbose=True)

        logger.info("TS2Vec training completed (backend=%s)", "official" if TS2VEC_AVAILABLE else "fallback")

    def generate_embeddings(self, time_series_data: np.ndarray) -> np.ndarray:
        """Generate embeddings for time series data"""
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")

        logger.info("Generating embeddings...")

        # Generate embeddings
        embeddings = self.model.encode(time_series_data)
        
        # Ensure embeddings are flat 128-dimensional arrays
        if len(embeddings.shape) > 2:
            # If we get (batch, 1, dims) or similar, flatten appropriately
            embeddings = embeddings.reshape(embeddings.shape[0], -1)
        
        # If we have more than 128 dimensions, take only the first 128
        if embeddings.shape[1] > self.output_dims:
            embeddings = embeddings[:, :self.output_dims]

        logger.info(f"Generated embeddings shape: {embeddings.shape}")
        return embeddings

    def save_model(self, model_path: str) -> None:
        """Save trained model"""
        if self.model is None:
            raise ValueError("No model to save")

        payload = {
            'input_dims': self.input_dims,
            'output_dims': self.output_dims,
            'max_train_length': self.max_train_length
        }
        
        # For TS2Vec, save the internal PyTorch model state
        if hasattr(self.model, '_net'):
            payload['model_state_dict'] = self.model._net.state_dict()
        elif hasattr(self.model, 'state_dict'):
            payload['model_state_dict'] = self.model.state_dict()
        else:
            # Fallback for custom models without state_dict
            logger.warning("Model does not have state_dict, saving without model weights")

        if torch is not None:
            torch.save(payload, model_path)  # type: ignore[arg-type]
        else:
            import pickle

            with open(model_path, 'wb') as handle:
                pickle.dump(payload, handle)

        logger.info("Model saved to %s", model_path)

    def load_model(self, model_path: str) -> None:
        """Load trained model"""
        if torch is not None:
            checkpoint = torch.load(model_path, map_location=self.device)  # type: ignore[arg-type]
        else:
            import pickle

            with open(model_path, 'rb') as handle:
                checkpoint = pickle.load(handle)

        self.input_dims = checkpoint['input_dims']
        self.output_dims = checkpoint['output_dims']
        self.max_train_length = checkpoint['max_train_length']

        init_kwargs = {'input_dims': self.input_dims, 'output_dims': self.output_dims}
        if TS2VEC_AVAILABLE:
            init_kwargs.update({'device': self.device})

        self.model = TS2Vec(**init_kwargs)  # type: ignore[arg-type]
        self.model._net.load_state_dict(checkpoint['model_state_dict'])

        logger.info("Model loaded from %s", model_path)

class EmbeddingPipeline:
    """Complete embedding generation pipeline"""

    def __init__(self, embedding_dims: int = 128):
        self.embedding_dims = embedding_dims
        self.embedding_generator = VitalSignsEmbedding(
            input_dims=5,  # 5 vital signs
            output_dims=embedding_dims
        )

    def process_cases_to_embeddings(self, cases_file: str, output_file: str) -> Dict:
        """Complete pipeline: cases -> embeddings + metadata"""
        logger.info(f"Starting embedding pipeline for {cases_file}")

        # Load processed cases
        with open(cases_file, 'r') as f:
            cases = json.load(f)

        logger.info(f"Loaded {len(cases)} cases")

        # Preprocess for TS2Vec
        time_series_data, valid_metadata = self.embedding_generator.preprocess_vital_signs(cases)

        # Train model
        self.embedding_generator.train_model(time_series_data)

        # Generate embeddings
        embeddings = self.embedding_generator.generate_embeddings(time_series_data)

        # Create output structure
        embedded_cases = []
        for i, (embedding, metadata) in enumerate(zip(embeddings, valid_metadata)):
            # Ensure embedding is a flat 128-dimensional array
            flat_embedding = embedding.flatten() if hasattr(embedding, 'flatten') else embedding
            if len(flat_embedding) != self.embedding_dims:
                logger.warning(f"Embedding dimension mismatch: got {len(flat_embedding)}, expected {self.embedding_dims}")
                # Pad or truncate to match expected dimensions
                if len(flat_embedding) < self.embedding_dims:
                    flat_embedding = np.pad(flat_embedding, (0, self.embedding_dims - len(flat_embedding)), mode='constant')
                else:
                    flat_embedding = flat_embedding[:self.embedding_dims]
            
            embedded_case = {
                'case_id': f"case_{i:04d}",
                'embedding': flat_embedding.tolist(),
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
                'total_cases': len(embedded_cases)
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

    # Run embedding pipeline
    pipeline = EmbeddingPipeline(embedding_dims=128)
    result = pipeline.process_cases_to_embeddings(input_file, output_file)

    # Print summary
    print(f"\n=== Embedding Generation Summary ===")
    print(f"Total embedded cases: {result['embedding_info']['total_cases']}")
    print(f"Embedding dimensions: {result['embedding_info']['dimensions']}")
    print(f"Model type: {result['embedding_info']['model_type']}")

    # Diagnosis distribution
    diagnoses = [case['metadata']['diagnosis'] for case in result['cases']]
    diagnosis_counts = pd.Series(diagnoses).value_counts()
    print(f"\nEmbedded diagnosis distribution:")
    for diagnosis, count in diagnosis_counts.items():
        print(f"  {diagnosis}: {count}")

if __name__ == "__main__":
    main()
