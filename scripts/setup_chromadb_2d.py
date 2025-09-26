"""
ChromaDB RAG Knowledge Base Setup with 2D Embedding Support
Creates unified vector database preserving temporal information
"""

import json
import logging
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
import uuid
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChromaDBSetup2D:
    """Setup ChromaDB vector database with temporal embedding support"""

    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(exist_ok=True)

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        self.collection = None
        logger.info(f"Initialized ChromaDB client at {self.persist_directory}")

    def create_collection(self, collection_name: str = "clinical_cases_rag_2d") -> None:
        """Create ChromaDB collection for clinical cases with temporal data"""
        logger.info(f"Creating collection: {collection_name}")

        # Delete existing collection if it exists
        try:
            existing_collection = self.client.get_collection(collection_name)
            self.client.delete_collection(collection_name)
            logger.info("Deleted existing collection")
        except (ValueError, chromadb.errors.NotFoundError):
            pass  # Collection doesn't exist

        # Create new collection
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={
                "description": "Clinical cases with temporal vital signs embeddings for RAG",
                "created_at": datetime.now().isoformat(),
                "embedding_model": "TS2Vec",
                "embedding_type": "temporal_mean_pooled",
                "original_shape": "61x128",
                "data_source": "MIMIC-IV demo dataset"
            }
        )

        logger.info("Collection created successfully")

    def load_embedded_cases(self, embeddings_file: str) -> Dict:
        """Load embedded cases from JSON file"""
        logger.info(f"Loading embedded cases from {embeddings_file}")

        with open(embeddings_file, 'r') as f:
            data = json.load(f)

        cases = data['cases']
        logger.info(f"Loaded {len(cases)} embedded cases")
        
        # Check embedding dimensions
        first_embedding = np.array(cases[0]['embedding'])
        logger.info(f"Original embedding shape: {first_embedding.shape}")
        
        return data

    def prepare_chromadb_data(self, cases: List[Dict]) -> Dict[str, List]:
        """Prepare data for ChromaDB insertion with temporal pooling"""
        logger.info("Preparing data for ChromaDB insertion with temporal aggregation...")

        embeddings = []
        metadatas = []
        documents = []
        ids = []

        for case in cases:
            # Convert 2D embedding to numpy array
            embedding_2d = np.array(case['embedding'])
            
            # Temporal aggregation strategies for search
            # Use mean pooling for similarity search (preserves general patterns)
            search_embedding = embedding_2d.mean(axis=0)  # 128 dimensions
            
            # Could also compute other aggregations for richer representation:
            temporal_stats = {
                'mean': embedding_2d.mean(axis=0).tolist(),
                'std': embedding_2d.std(axis=0).tolist(),
                'max': embedding_2d.max(axis=0).tolist(),
                'min': embedding_2d.min(axis=0).tolist(),
                'last': embedding_2d[-1].tolist(),  # Final state
                'first': embedding_2d[0].tolist(),  # Initial state
            }
            
            # Store search embedding for ChromaDB similarity search
            embeddings.append(search_embedding.tolist())

            # Create comprehensive metadata for RAG
            metadata = {
                # Core identifiers
                'case_id': case['case_id'],
                'patient_id': case['metadata']['patient_id'],
                'subject_id': str(case['window_info']['subject_id']),

                # Clinical information
                'diagnosis': case['metadata']['diagnosis'],
                'outcome': case['metadata']['outcome'],
                'age': case['metadata']['age'],
                'gender': case['metadata']['gender'],

                # Clinical intelligence metadata
                'survival_rate': case['metadata']['survival_rate'],
                'treatment_protocol': case['metadata']['treatment_protocol'],
                'time_to_diagnosis': case['metadata']['time_to_diagnosis'],
                'intervention_success': case['metadata']['intervention_success'],
                'evidence_strength': case['metadata']['evidence_strength'],

                # Temporal information
                'window_start': case['window_info']['start'],
                'window_end': case['window_info']['end'],
                
                # Embedding metadata
                'embedding_shape': list(embedding_2d.shape),
                'temporal_length': embedding_2d.shape[0],
                'embedding_dim': embedding_2d.shape[1],

                # Statistical features for filtering
                'mean_hr': case['vital_signs_stats'].get('heart_rate', {}).get('mean', 0),
                'mean_systolic_bp': case['vital_signs_stats'].get('systolic_bp', {}).get('mean', 0),
                'mean_spo2': case['vital_signs_stats'].get('spo2', {}).get('mean', 0),

                # Trend information
                'hr_trend': case['temporal_trends'].get('heart_rate', {}).get('direction', 'stable'),
                'bp_trend': case['temporal_trends'].get('systolic_bp', {}).get('direction', 'stable'),
                
                # Store reference to full temporal embedding
                # (You could store this in a separate database or file)
                'has_temporal_embedding': True,
                'temporal_stats_available': True
            }

            # Convert boolean to string for ChromaDB compatibility
            metadata['intervention_success'] = str(metadata['intervention_success'])
            metadata['has_temporal_embedding'] = str(metadata['has_temporal_embedding'])
            metadata['temporal_stats_available'] = str(metadata['temporal_stats_available'])

            metadatas.append(metadata)

            # Create document text for better searchability
            document_text = self._create_document_text(case, embedding_2d)
            documents.append(document_text)

            # Generate unique ID
            case_id = case['case_id']
            ids.append(case_id)

        logger.info(f"Prepared {len(embeddings)} cases for ChromaDB")
        logger.info(f"Search embedding dimensions: {len(embeddings[0])} (mean-pooled from {embedding_2d.shape})")

        return {
            'embeddings': embeddings,
            'metadatas': metadatas,
            'documents': documents,
            'ids': ids
        }

    def _create_document_text(self, case: Dict, embedding_2d: np.ndarray) -> str:
        """Create searchable document text for each case with temporal insights"""
        metadata = case['metadata']
        stats = case['vital_signs_stats']
        trends = case['temporal_trends']

        # Create comprehensive text description
        text_parts = []

        # Basic info
        text_parts.append(f"Patient: {metadata['age']} year old {metadata['gender']}")
        text_parts.append(f"Diagnosis: {metadata['diagnosis']}")
        text_parts.append(f"Outcome: {metadata['outcome']}")

        # Clinical metrics
        text_parts.append(f"Survival rate: {metadata['survival_rate']}")
        text_parts.append(f"Treatment: {metadata['treatment_protocol']}")
        text_parts.append(f"Time to diagnosis: {metadata['time_to_diagnosis']}")

        # Vital signs patterns
        if 'heart_rate' in stats:
            hr_stats = stats['heart_rate']
            hr_trend = trends.get('heart_rate', {}).get('direction', 'stable')
            text_parts.append(f"Heart rate: {hr_stats['mean']:.1f} bpm ({hr_trend})")

        if 'systolic_bp' in stats:
            bp_stats = stats['systolic_bp']
            bp_trend = trends.get('systolic_bp', {}).get('direction', 'stable')
            text_parts.append(f"Systolic BP: {bp_stats['mean']:.1f} mmHg ({bp_trend})")

        if 'spo2' in stats:
            spo2_stats = stats['spo2']
            text_parts.append(f"SpO2: {spo2_stats['mean']:.1f}%")

        # Add temporal pattern information
        temporal_variance = embedding_2d.std(axis=0).mean()
        text_parts.append(f"Temporal variability: {'high' if temporal_variance > 0.3 else 'moderate' if temporal_variance > 0.15 else 'low'}")
        
        # Clinical patterns
        if metadata['diagnosis'] == 'sepsis':
            text_parts.append("Pattern: Progressive deterioration with fever, tachycardia, hypotension")
        elif metadata['diagnosis'] == 'cardiogenic_shock':
            text_parts.append("Pattern: Compensatory tachycardia with pump failure hypotension")
        elif metadata['diagnosis'] == 'hemorrhage':
            text_parts.append("Pattern: Volume loss leading to tachycardia and hypotension")

        return ". ".join(text_parts)

    def insert_cases(self, chromadb_data: Dict[str, List]) -> None:
        """Insert cases into ChromaDB collection"""
        if self.collection is None:
            raise ValueError("Collection not created. Call create_collection() first.")

        logger.info("Inserting cases into ChromaDB...")

        # Batch insert
        self.collection.add(
            embeddings=chromadb_data['embeddings'],
            metadatas=chromadb_data['metadatas'],
            documents=chromadb_data['documents'],
            ids=chromadb_data['ids']
        )

        # Verify insertion
        count = self.collection.count()
        logger.info(f"Successfully inserted {count} cases into ChromaDB")

    def test_similarity_search(self) -> None:
        """Test similarity search functionality with temporal awareness"""
        if self.collection is None:
            raise ValueError("Collection not created")

        logger.info("Testing similarity search with temporal embeddings...")

        # Get a random case for testing
        results = self.collection.peek(limit=1)
        if len(results['ids']) == 0:
            logger.warning("No cases found for testing")
            return

        # Use the first embedding for similarity search
        test_embedding = results['embeddings'][0]
        test_metadata = results['metadatas'][0]

        # Perform similarity search
        search_results = self.collection.query(
            query_embeddings=[test_embedding],
            n_results=5,
            include=['metadatas', 'documents', 'distances']
        )

        logger.info("=== Similarity Search Test Results ===")
        logger.info(f"Query case: {test_metadata['case_id']}")
        logger.info(f"  Diagnosis: {test_metadata['diagnosis']}")
        logger.info(f"  Temporal length: {test_metadata['temporal_length']} time steps")
        logger.info("\nSimilar cases:")
        
        for i, (case_id, metadata, document, distance) in enumerate(zip(
            search_results['ids'][0],
            search_results['metadatas'][0],
            search_results['documents'][0],
            search_results['distances'][0]
        )):
            logger.info(f"Rank {i+1}: {case_id} (distance: {distance:.3f})")
            logger.info(f"  Diagnosis: {metadata['diagnosis']}")
            logger.info(f"  Outcome: {metadata['outcome']}")
            logger.info(f"  Treatment: {metadata['treatment_protocol']}")
            logger.info(f"  Temporal length: {metadata['temporal_length']} time steps")

    def create_knowledge_base_summary(self) -> Dict:
        """Create summary of ChromaDB knowledge base"""
        if self.collection is None:
            raise ValueError("Collection not created")

        # Get all metadatas for analysis
        all_data = self.collection.get(include=['metadatas'])
        metadatas = all_data['metadatas']

        # Calculate statistics
        total_cases = len(metadatas)
        diagnoses = [m['diagnosis'] for m in metadatas]
        outcomes = [m['outcome'] for m in metadatas]

        # Count distributions
        from collections import Counter
        diagnosis_counts = Counter(diagnoses)
        outcome_counts = Counter(outcomes)

        # Calculate survival rates by diagnosis
        survival_by_diagnosis = {}
        for diagnosis in set(diagnoses):
            diagnosis_cases = [m for m in metadatas if m['diagnosis'] == diagnosis]
            survived = sum(1 for m in diagnosis_cases if m['outcome'] == 'survived')
            total = len(diagnosis_cases)
            survival_by_diagnosis[diagnosis] = survived / total if total > 0 else 0

        # Calculate temporal statistics
        temporal_lengths = [m['temporal_length'] for m in metadatas]
        avg_temporal_length = sum(temporal_lengths) / len(temporal_lengths) if temporal_lengths else 0

        summary = {
            'total_cases': total_cases,
            'diagnosis_distribution': dict(diagnosis_counts),
            'outcome_distribution': dict(outcome_counts),
            'survival_rates_by_diagnosis': survival_by_diagnosis,
            'embedding_info': {
                'type': 'temporal_mean_pooled',
                'search_dims': 128,
                'original_shape': f"{metadatas[0]['temporal_length']}x{metadatas[0]['embedding_dim']}" if metadatas else "unknown",
                'avg_temporal_length': avg_temporal_length
            },
            'collection_info': self.collection.count(),
            'created_at': datetime.now().isoformat()
        }

        return summary

def main():
    """Main ChromaDB setup function with 2D embedding support"""
    # File paths
    embeddings_file = "datasets/embedded_mimic_cases.json"

    # Check if embeddings file exists
    if not os.path.exists(embeddings_file):
        logger.error(f"Embeddings file not found: {embeddings_file}")
        logger.info("Run embedding_generation.py first to generate embeddings")
        return

    # Initialize ChromaDB setup
    chromadb_setup = ChromaDBSetup2D()

    # Create collection
    chromadb_setup.create_collection()

    # Load embedded cases
    embedded_data = chromadb_setup.load_embedded_cases(embeddings_file)
    cases = embedded_data['cases']

    # Prepare data for ChromaDB with temporal pooling
    chromadb_data = chromadb_setup.prepare_chromadb_data(cases)

    # Insert cases
    chromadb_setup.insert_cases(chromadb_data)

    # Test similarity search
    chromadb_setup.test_similarity_search()

    # Create summary
    summary = chromadb_setup.create_knowledge_base_summary()

    # Save summary
    summary_file = "datasets/chromadb_knowledge_base_summary_2d.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print results
    print(f"\n=== ChromaDB Knowledge Base Setup Complete (2D Embeddings) ===")
    print(f"Total cases: {summary['total_cases']}")
    print(f"Embedding type: {summary['embedding_info']['type']}")
    print(f"Original shape: {summary['embedding_info']['original_shape']}")
    print(f"Search dimensions: {summary['embedding_info']['search_dims']}")
    print(f"Average temporal length: {summary['embedding_info']['avg_temporal_length']:.1f} time steps")
    print(f"\nDiagnosis distribution: {summary['diagnosis_distribution']}")
    print(f"Overall survival rate: {summary['outcome_distribution'].get('survived', 0) / summary['total_cases']:.2%}")

    print(f"\nSurvival rates by diagnosis:")
    for diagnosis, rate in summary['survival_rates_by_diagnosis'].items():
        print(f"  {diagnosis}: {rate:.1%}")

    print(f"\nKnowledge base ready for temporal-aware RAG retrieval!")
    print(f"ChromaDB location: ./chroma_db")

if __name__ == "__main__":
    main()
