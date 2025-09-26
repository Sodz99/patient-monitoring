"""
Convert large JSON embeddings to efficient binary format
Reduces file size by ~10x and speeds up loading by ~100x
"""

import json
import numpy as np
import h5py
from pathlib import Path
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def convert_json_to_hdf5(json_file: str, output_file: str = None):
    """Convert JSON embeddings to HDF5 format for efficient storage and loading"""
    
    if output_file is None:
        output_file = json_file.replace('.json', '.h5')
    
    logger.info(f"Starting conversion of {json_file} to HDF5...")
    start_time = time.time()
    
    # Load JSON (this will be slow for 1.8GB file)
    logger.info("Loading JSON file (this may take a minute)...")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    load_time = time.time() - start_time
    logger.info(f"JSON loaded in {load_time:.1f} seconds")
    
    # Convert to HDF5
    logger.info("Converting to HDF5 format...")
    with h5py.File(output_file, 'w') as hf:
        # Store metadata
        metadata_group = hf.create_group('metadata')
        for key, value in data['embedding_info'].items():
            metadata_group.attrs[key] = value
        
        # Store embeddings efficiently
        cases = data['cases']
        n_cases = len(cases)
        
        # Get dimensions from first case
        first_embedding = np.array(cases[0]['embedding'])
        time_steps, embedding_dim = first_embedding.shape
        
        # Create datasets for efficient storage
        embeddings_dataset = hf.create_dataset(
            'embeddings', 
            shape=(n_cases, time_steps, embedding_dim),
            dtype='float32',  # Use float32 instead of float64 to save space
            compression='gzip',  # Compress data
            compression_opts=4  # Compression level (1-9)
        )
        
        # Store case IDs
        case_ids = [case['case_id'] for case in cases]
        hf.create_dataset('case_ids', data=np.array(case_ids, dtype='S20'))
        
        # Create groups for different metadata types
        clinical_metadata = hf.create_group('clinical_metadata')
        vital_stats = hf.create_group('vital_signs_stats')
        temporal_trends = hf.create_group('temporal_trends')
        window_info = hf.create_group('window_info')
        
        # Process each case
        for i, case in enumerate(cases):
            if i % 1000 == 0:
                logger.info(f"Processing case {i}/{n_cases}")
            
            # Store embedding
            embeddings_dataset[i] = np.array(case['embedding'], dtype=np.float32)
            
            # Store metadata in structured way
            case_meta = case['metadata']
            for key, value in case_meta.items():
                if key not in clinical_metadata:
                    if isinstance(value, str):
                        clinical_metadata.create_dataset(
                            key, (n_cases,), dtype=h5py.string_dtype()
                        )
                    elif isinstance(value, bool):
                        clinical_metadata.create_dataset(key, (n_cases,), dtype=bool)
                    elif isinstance(value, (int, float)):
                        clinical_metadata.create_dataset(key, (n_cases,), dtype='float32')
                
                if key in clinical_metadata:
                    clinical_metadata[key][i] = value
    
    # Check file sizes
    json_size = Path(json_file).stat().st_size / (1024**3)  # GB
    hdf5_size = Path(output_file).stat().st_size / (1024**3)  # GB
    
    total_time = time.time() - start_time
    logger.info(f"\n=== Conversion Complete ===")
    logger.info(f"Original JSON size: {json_size:.2f} GB")
    logger.info(f"New HDF5 size: {hdf5_size:.2f} GB")
    logger.info(f"Size reduction: {(1 - hdf5_size/json_size)*100:.1f}%")
    logger.info(f"Total conversion time: {total_time:.1f} seconds")
    logger.info(f"Output file: {output_file}")
    
    return output_file

def convert_json_to_npz(json_file: str, output_file: str = None):
    """Convert JSON embeddings to NumPy NPZ format with complete metadata"""
    
    if output_file is None:
        output_file = json_file.replace('.json', '.npz')
    
    logger.info(f"Starting conversion of {json_file} to NPZ with full metadata...")
    start_time = time.time()
    
    # Load JSON
    logger.info("Loading JSON file...")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Extract data
    cases = data['cases']
    n_cases = len(cases)
    logger.info(f"Processing {n_cases} cases...")
    
    # Convert embeddings to numpy array
    embeddings = np.array([case['embedding'] for case in cases], dtype=np.float32)
    
    # Extract all metadata arrays
    case_ids = [case['case_id'] for case in cases]
    
    # Clinical metadata
    patient_ids = [case['metadata']['patient_id'] for case in cases]
    diagnoses = [case['metadata']['diagnosis'] for case in cases]
    outcomes = [case['metadata']['outcome'] for case in cases]
    ages = [case['metadata']['age'] for case in cases]
    genders = [case['metadata']['gender'] for case in cases]
    
    # Clinical intelligence metadata
    survival_rates = [case['metadata']['survival_rate'] for case in cases]
    treatment_protocols = [case['metadata']['treatment_protocol'] for case in cases]
    time_to_diagnosis = [case['metadata']['time_to_diagnosis'] for case in cases]
    intervention_success = [case['metadata']['intervention_success'] for case in cases]
    evidence_strength = [case['metadata']['evidence_strength'] for case in cases]
    
    # Window information - store as list of dicts
    window_info = []
    for case in cases:
        window_info.append({
            'subject_id': case['window_info']['subject_id'],
            'start': case['window_info']['start'],
            'end': case['window_info']['end']
        })
    
    # Vital signs stats - store as list of dicts
    vital_signs_stats = []
    for case in cases:
        vital_signs_stats.append(case['vital_signs_stats'])
    
    # Temporal trends - store as list of dicts
    temporal_trends = []
    for case in cases:
        temporal_trends.append(case['temporal_trends'])
    
    # Save as compressed NPZ with all metadata
    logger.info("Saving comprehensive NPZ file...")
    np.savez_compressed(
        output_file,
        # Core data
        embeddings=embeddings,
        case_ids=case_ids,
        
        # Clinical metadata
        patient_ids=patient_ids,
        diagnoses=diagnoses,
        outcomes=outcomes,
        ages=ages,
        genders=genders,
        
        # Clinical intelligence
        survival_rates=survival_rates,
        treatment_protocols=treatment_protocols,
        time_to_diagnosis=time_to_diagnosis,
        intervention_success=intervention_success,
        evidence_strength=evidence_strength,
        
        # Additional data structures
        window_info=window_info,
        vital_signs_stats=vital_signs_stats,
        temporal_trends=temporal_trends,
        
        # Model info
        embedding_info=data['embedding_info']
    )
    
    # Check file sizes
    json_size = Path(json_file).stat().st_size / (1024**3)
    npz_size = Path(output_file).stat().st_size / (1024**3)
    
    total_time = time.time() - start_time
    logger.info(f"\n=== Conversion Complete ===")
    logger.info(f"Original JSON size: {json_size:.2f} GB")
    logger.info(f"New NPZ size: {npz_size:.2f} GB")
    logger.info(f"Size reduction: {(1 - npz_size/json_size)*100:.1f}%")
    logger.info(f"Total time: {total_time:.1f} seconds")
    
    return output_file

def test_loading_speed(json_file: str, binary_file: str):
    """Compare loading speeds between JSON and binary formats"""
    
    logger.info("\n=== Loading Speed Comparison ===")
    
    # Test JSON loading
    logger.info("Testing JSON loading speed...")
    start = time.time()
    with open(json_file, 'r') as f:
        json_data = json.load(f)
    json_time = time.time() - start
    n_cases_json = len(json_data['cases'])
    logger.info(f"JSON: {json_time:.2f} seconds for {n_cases_json} cases")
    
    # Test binary loading (NPZ or HDF5)
    if binary_file.endswith('.npz'):
        logger.info("Testing NPZ loading speed...")
        start = time.time()
        npz_data = np.load(binary_file)
        embeddings = npz_data['embeddings']
        npz_time = time.time() - start
        n_cases_npz = len(embeddings)
        logger.info(f"NPZ: {npz_time:.2f} seconds for {n_cases_npz} cases")
        logger.info(f"Speedup: {json_time/npz_time:.1f}x faster")
    
    elif binary_file.endswith('.h5'):
        logger.info("Testing HDF5 loading speed...")
        start = time.time()
        with h5py.File(binary_file, 'r') as hf:
            embeddings = hf['embeddings'][:]  # Load all at once
        h5_time = time.time() - start
        n_cases_h5 = len(embeddings)
        logger.info(f"HDF5: {h5_time:.2f} seconds for {n_cases_h5} cases")
        logger.info(f"Speedup: {json_time/h5_time:.1f}x faster")

def main():
    """Convert embeddings to efficient format"""
    
    json_file = "datasets/embedded_mimic_cases.json"
    
    # Check if file exists
    if not Path(json_file).exists():
        logger.error(f"File not found: {json_file}")
        return
    
    # Convert to NPZ (simpler, good for numpy users)
    npz_file = convert_json_to_npz(json_file)
    
    # Optionally convert to HDF5 (more features, better for large datasets)
    # hdf5_file = convert_json_to_hdf5(json_file)
    
    # Test loading speeds
    logger.info("\nWaiting 2 seconds before speed test...")
    time.sleep(2)
    test_loading_speed(json_file, npz_file)

if __name__ == "__main__":
    main()
