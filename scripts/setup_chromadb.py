"""
ChromaDB RAG Knowledge Base Setup
Creates unified vector database for clinical intelligence with rich metadata
"""

import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
import uuid
from datetime import datetime
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChromaDBSetup:
    """Setup ChromaDB vector database for clinical RAG"""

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

    def create_collection(self, collection_name: str = "clinical_cases_rag") -> None:
        """Create ChromaDB collection for clinical cases"""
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
                "description": "Clinical cases with vital signs embeddings and metadata for RAG",
                "created_at": datetime.now().isoformat(),
                "embedding_model": "TS2Vec",
                "data_source": "MIMIC-IV demo dataset"
            }
        )

        logger.info("Collection created successfully")

    def load_embedded_cases(self, embeddings_file: str) -> Dict:
        """Load embedded cases from JSON or NPZ file"""
        logger.info(f"Loading embedded cases from {embeddings_file}")
        
        file_ext = Path(embeddings_file).suffix.lower()
        
        if file_ext == '.json':
            with open(embeddings_file, 'r') as f:
                data = json.load(f)
            cases = data['cases']
        elif file_ext == '.npz':
            # Load from enhanced NPZ file with complete metadata
            logger.info("Loading from enhanced NPZ file with complete metadata...")
            npz_data = np.load(embeddings_file, allow_pickle=True)
            
            # Extract all data from NPZ
            embeddings = npz_data['embeddings']
            case_ids = npz_data['case_ids']
            
            # Clinical metadata
            patient_ids = npz_data['patient_ids']
            diagnoses = npz_data['diagnoses']
            outcomes = npz_data['outcomes']
            ages = npz_data['ages']
            genders = npz_data['genders']
            
            # Clinical intelligence
            survival_rates = npz_data['survival_rates']
            treatment_protocols = npz_data['treatment_protocols']
            time_to_diagnosis = npz_data['time_to_diagnosis']
            intervention_success = npz_data['intervention_success']
            evidence_strength = npz_data['evidence_strength']
            
            # Additional data
            window_info = npz_data['window_info']
            vital_signs_stats = npz_data['vital_signs_stats']
            temporal_trends = npz_data['temporal_trends']
            
            # Reconstruct cases list from NPZ data
            cases = []
            for i in range(len(embeddings)):
                # Handle embedding shape
                embedding = embeddings[i]
                
                # If 2D, take only first 128 values (TS2Vec outputs 1D now)
                if len(embedding.shape) == 2:
                    # Take first row if shape is (1, 128)
                    if embedding.shape[0] == 1:
                        embedding = embedding[0]
                    else:
                        # Old format: flatten and take first 128
                        embedding = embedding.flatten()[:128]
                
                # Ensure exactly 128 dimensions
                if len(embedding) > 128:
                    embedding = embedding[:128]
                elif len(embedding) < 128:
                    embedding = np.pad(embedding, (0, 128 - len(embedding)), mode='constant')
                    
                case = {
                    'case_id': str(case_ids[i]),
                    'embedding': embedding.tolist(),  # Convert to list for ChromaDB
                    'metadata': {
                        'patient_id': str(patient_ids[i]),
                        'diagnosis': str(diagnoses[i]),
                        'outcome': str(outcomes[i]),
                        'age': int(ages[i]),
                        'gender': str(genders[i]),
                        'survival_rate': float(survival_rates[i]),
                        'treatment_protocol': str(treatment_protocols[i]),
                        'time_to_diagnosis': str(time_to_diagnosis[i]),
                        'intervention_success': bool(intervention_success[i]),
                        'evidence_strength': str(evidence_strength[i])
                    },
                    'window_info': window_info[i],
                    'vital_signs_stats': vital_signs_stats[i],
                    'temporal_trends': temporal_trends[i]
                }
                cases.append(case)
            
            data = {'cases': cases}
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")

        logger.info(f"Loaded {len(cases)} embedded cases")
        return data

    def prepare_chromadb_data(self, cases: List[Dict]) -> Dict[str, List]:
        """Prepare data for ChromaDB insertion"""
        logger.info("Preparing data for ChromaDB insertion...")

        embeddings = []
        metadatas = []
        documents = []
        ids = []

        for case in cases:
            # Extract embedding and validate dimensions
            embedding = case['embedding']
            
            # Ensure embedding is 128-dimensional
            if len(embedding) != 128:
                logger.warning(f"Case {case.get('case_id', 'unknown')}: embedding has {len(embedding)} dimensions, expected 128")
                # Pad or truncate to 128 dimensions if needed
                if len(embedding) < 128:
                    embedding = embedding + [0.0] * (128 - len(embedding))
                else:
                    embedding = embedding[:128]
            
            embeddings.append(embedding)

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

                # Statistical features for filtering
                'mean_hr': case['vital_signs_stats'].get('heart_rate', {}).get('mean', 0),
                'mean_systolic_bp': case['vital_signs_stats'].get('systolic_bp', {}).get('mean', 0),
                'mean_spo2': case['vital_signs_stats'].get('spo2', {}).get('mean', 0),

                # Trend information
                'hr_trend': case['temporal_trends'].get('heart_rate', {}).get('direction', 'stable'),
                'bp_trend': case['temporal_trends'].get('systolic_bp', {}).get('direction', 'stable'),
            }

            # Convert boolean to string for ChromaDB compatibility
            metadata['intervention_success'] = str(metadata['intervention_success'])

            metadatas.append(metadata)

            # Create document text for better searchability
            document_text = self._create_document_text(case)
            documents.append(document_text)

            # Generate unique ID
            case_id = case['case_id']
            ids.append(case_id)

        logger.info(f"Prepared {len(embeddings)} cases for ChromaDB")

        return {
            'embeddings': embeddings,
            'metadatas': metadatas,
            'documents': documents,
            'ids': ids
        }

    def _create_document_text(self, case: Dict) -> str:
        """Create searchable document text for each case"""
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

        # Clinical patterns
        if metadata['diagnosis'] == 'sepsis':
            text_parts.append("Pattern: Progressive deterioration with fever, tachycardia, hypotension")
        elif metadata['diagnosis'] == 'cardiogenic_shock':
            text_parts.append("Pattern: Compensatory tachycardia with pump failure hypotension")
        elif metadata['diagnosis'] == 'hemorrhage':
            text_parts.append("Pattern: Volume loss leading to tachycardia and hypotension")

        return ". ".join(text_parts)

    def insert_cases(self, chromadb_data: Dict[str, List]) -> None:
        """Insert cases into ChromaDB collection in batches"""
        if self.collection is None:
            raise ValueError("Collection not created. Call create_collection() first.")

        logger.info("Inserting cases into ChromaDB...")
        
        # ChromaDB has a max batch size limit (around 5461)
        batch_size = 5000
        total_cases = len(chromadb_data['ids'])
        
        for i in range(0, total_cases, batch_size):
            end_idx = min(i + batch_size, total_cases)
            logger.info(f"Inserting batch {i//batch_size + 1}: cases {i} to {end_idx}")
            
            # Batch insert
            self.collection.add(
                embeddings=chromadb_data['embeddings'][i:end_idx],
                metadatas=chromadb_data['metadatas'][i:end_idx],
                documents=chromadb_data['documents'][i:end_idx],
                ids=chromadb_data['ids'][i:end_idx]
            )

        # Verify insertion
        count = self.collection.count()
        logger.info(f"Successfully inserted {count} cases into ChromaDB")

    def test_similarity_search(self) -> None:
        """Test similarity search functionality"""
        if self.collection is None:
            raise ValueError("Collection not created")

        logger.info("Testing similarity search...")

        # Get a random case for testing
        results = self.collection.peek(limit=1)
        if len(results['ids']) == 0:
            logger.warning("No cases found for testing")
            return

        # Use the first embedding for similarity search
        test_embedding = results['embeddings'][0]

        # Perform similarity search
        search_results = self.collection.query(
            query_embeddings=[test_embedding],
            n_results=5,
            include=['metadatas', 'documents', 'distances']
        )

        logger.info("=== Similarity Search Test Results ===")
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

        summary = {
            'total_cases': total_cases,
            'diagnosis_distribution': dict(diagnosis_counts),
            'outcome_distribution': dict(outcome_counts),
            'survival_rates_by_diagnosis': survival_by_diagnosis,
            'collection_info': self.collection.count(),
            'created_at': datetime.now().isoformat()
        }

        return summary

def main():
    """Main ChromaDB setup function"""
    # Check for NPZ file first (faster), then JSON
    npz_file = "datasets/embedded_mimic_cases.npz"
    json_file = "datasets/embedded_mimic_cases.json"
    
    if os.path.exists(npz_file):
        embeddings_file = npz_file
        logger.info("Using optimized NPZ file for faster loading")
    elif os.path.exists(json_file):
        embeddings_file = json_file
        logger.info("Using JSON file")
    else:
        logger.error("No embeddings file found (checked .npz and .json)")
        logger.info("Run embedding_generation.py first to generate embeddings")
        return

    # Initialize ChromaDB setup
    chromadb_setup = ChromaDBSetup()

    # Create collection
    chromadb_setup.create_collection()

    # Load embedded cases
    embedded_data = chromadb_setup.load_embedded_cases(embeddings_file)
    cases = embedded_data['cases']

    # Prepare data for ChromaDB
    chromadb_data = chromadb_setup.prepare_chromadb_data(cases)

    # Insert cases
    chromadb_setup.insert_cases(chromadb_data)

    # Test similarity search
    chromadb_setup.test_similarity_search()

    # Create summary
    summary = chromadb_setup.create_knowledge_base_summary()

    # Save summary
    summary_file = "datasets/chromadb_knowledge_base_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print results
    print(f"\n=== ChromaDB Knowledge Base Setup Complete ===")
    print(f"Total cases: {summary['total_cases']}")
    print(f"Diagnosis distribution: {summary['diagnosis_distribution']}")
    print(f"Overall survival rate: {summary['outcome_distribution'].get('survived', 0) / summary['total_cases']:.2%}")

    print(f"\nSurvival rates by diagnosis:")
    for diagnosis, rate in summary['survival_rates_by_diagnosis'].items():
        print(f"  {diagnosis}: {rate:.1%}")

    print(f"\nKnowledge base ready for RAG retrieval!")
    print(f"ChromaDB location: ./chroma_db")

if __name__ == "__main__":
    main()