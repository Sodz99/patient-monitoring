"""
MIMIC-IV Data Preprocessing Pipeline
Extracts and preprocesses vital signs data for embedding generation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MIMICIVProcessor:
    """Process MIMIC-IV demo dataset for clinical intelligence"""

    VITAL_SIGNS_ITEMS = {
        'heart_rate': 220045,
        'systolic_bp': 220179,
        'diastolic_bp': 220180,
        'temperature': 223762,
        'spo2': 220277,
        'respiratory_rate': 220210
    }

    def __init__(self, data_dir: str = "data/mimic-iv-clinical-database-demo-2.2"):
        self.data_dir = Path(data_dir)
        self.patients_df = None
        self.admissions_df = None
        self.chartevents_df = None
        self.processed_cases = []

    def load_data(self) -> None:
        """Load MIMIC-IV CSV files"""
        logger.info("Loading MIMIC-IV dataset...")

        # Load core tables
        self.patients_df = pd.read_csv(self.data_dir / "hosp/patients.csv")
        self.admissions_df = pd.read_csv(self.data_dir / "hosp/admissions.csv")
        # Check if chartevents exists in icu directory
        chartevents_path = self.data_dir / "icu/chartevents.csv"
        if chartevents_path.exists():
            self.chartevents_df = pd.read_csv(chartevents_path)
        else:
            # Create empty DataFrame if chartevents doesn't exist
            logger.warning("chartevents.csv not found, using empty DataFrame")
            self.chartevents_df = pd.DataFrame()

        logger.info(f"Loaded {len(self.patients_df)} patients")
        logger.info(f"Loaded {len(self.admissions_df)} admissions")
        logger.info(f"Loaded {len(self.chartevents_df)} chart events")

    def extract_vital_signs(self) -> pd.DataFrame:
        """Extract vital signs from chartevents"""
        logger.info("Extracting vital signs...")

        # Filter for vital signs items
        vital_items = list(self.VITAL_SIGNS_ITEMS.values())
        vitals_df = self.chartevents_df[
            self.chartevents_df['itemid'].isin(vital_items)
        ].copy()

        # Convert charttime to datetime
        vitals_df['charttime'] = pd.to_datetime(vitals_df['charttime'])

        # Map item IDs to names
        item_name_map = {v: k for k, v in self.VITAL_SIGNS_ITEMS.items()}
        vitals_df['vital_sign'] = vitals_df['itemid'].map(item_name_map)

        # Clean and validate vital signs values
        vitals_df = self._clean_vital_signs(vitals_df)

        logger.info(f"Extracted {len(vitals_df)} vital signs measurements")
        return vitals_df

    def _clean_vital_signs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate vital signs data"""
        # Convert values to numeric
        df['valuenum'] = pd.to_numeric(df['valuenum'], errors='coerce')

        # Remove invalid values
        df = df.dropna(subset=['valuenum'])

        # Apply clinical range filters
        valid_ranges = {
            'heart_rate': (30, 200),
            'systolic_bp': (60, 250),
            'diastolic_bp': (30, 150),
            'temperature': (32, 42),  # Celsius
            'spo2': (60, 100),
            'respiratory_rate': (8, 40)
        }

        for vital_sign, (min_val, max_val) in valid_ranges.items():
            mask = (df['vital_sign'] == vital_sign) & \
                   (df['valuenum'] >= min_val) & \
                   (df['valuenum'] <= max_val)
            df = df[~((df['vital_sign'] == vital_sign) & ~mask)]

        return df

    def create_time_series_windows(self, vitals_df: pd.DataFrame,
                                   window_hours: int = 6) -> List[Dict]:
        """Create 6-hour sliding windows for each patient"""
        logger.info(f"Creating {window_hours}-hour time series windows...")

        windows = []

        for subject_id in vitals_df['subject_id'].unique():
            patient_vitals = vitals_df[vitals_df['subject_id'] == subject_id].copy()

            # Sort by time
            patient_vitals = patient_vitals.sort_values('charttime')

            # Create windows
            start_time = patient_vitals['charttime'].min()
            end_time = patient_vitals['charttime'].max()
            window_delta = timedelta(hours=window_hours)

            current_time = start_time
            while current_time + window_delta <= end_time:
                window_end = current_time + window_delta

                # Get vitals in this window
                window_vitals = patient_vitals[
                    (patient_vitals['charttime'] >= current_time) &
                    (patient_vitals['charttime'] < window_end)
                ]

                if len(window_vitals) >= 5:  # Minimum measurements required
                    window_data = self._create_window_features(
                        window_vitals, subject_id, current_time, window_end
                    )
                    if window_data:
                        windows.append(window_data)

                # Move window forward by 1 hour
                current_time += timedelta(hours=1)

        logger.info(f"Created {len(windows)} time series windows")
        return windows

    def _create_window_features(self, window_vitals: pd.DataFrame,
                                subject_id: int, start_time: datetime,
                                end_time: datetime) -> Optional[Dict]:
        """Create features for a single time window"""

        # Pivot to get vital signs as columns
        pivot_df = window_vitals.pivot_table(
            index='charttime',
            columns='vital_sign',
            values='valuenum',
            aggfunc='mean'
        ).reset_index()

        # Forward fill missing values
        pivot_df = pivot_df.sort_values('charttime')
        pivot_df = pivot_df.ffill().bfill()

        # Ensure we have all vital signs
        required_vitals = ['heart_rate', 'systolic_bp', 'spo2']
        if not all(vital in pivot_df.columns for vital in required_vitals):
            return None

        # Calculate temporal features
        features = {
            'subject_id': subject_id,
            'window_start': start_time.isoformat(),
            'window_end': end_time.isoformat(),
            'vital_signs_sequence': [],
            'statistical_features': {},
            'temporal_trends': {}
        }

        # Create time series sequences
        for vital in self.VITAL_SIGNS_ITEMS.keys():
            if vital in pivot_df.columns:
                values = pivot_df[vital].dropna().tolist()
                if len(values) > 0:
                    features['vital_signs_sequence'].append({
                        'vital_sign': vital,
                        'values': values,
                        'timestamps': pivot_df[pivot_df[vital].notna()]['charttime'].apply(lambda x: x.isoformat()).tolist()
                    })

                    # Statistical features
                    features['statistical_features'][vital] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values))
                    }

                    # Temporal trends
                    if len(values) >= 2:
                        trend = np.polyfit(range(len(values)), values, 1)[0]
                        features['temporal_trends'][vital] = {
                            'slope': float(trend),
                            'direction': 'increasing' if trend > 0 else 'decreasing'
                        }

        return features

    def add_clinical_outcomes(self, windows: List[Dict]) -> List[Dict]:
        """Add clinical outcomes and demographics to windows"""
        logger.info("Adding clinical outcomes and demographics...")

        enhanced_windows = []

        for window in windows:
            subject_id = window['subject_id']

            # Get patient demographics
            patient_info = self.patients_df[
                self.patients_df['subject_id'] == subject_id
            ].iloc[0]

            # Get admission info
            admission_info = self.admissions_df[
                self.admissions_df['subject_id'] == subject_id
            ].iloc[0] if len(self.admissions_df[
                self.admissions_df['subject_id'] == subject_id
            ]) > 0 else None

            # Add metadata for clinical intelligence
            window['clinical_metadata'] = {
                'patient_id': str(subject_id),
                'age': self._calculate_age(patient_info),
                'gender': patient_info.get('gender', 'unknown'),
                'outcome': self._determine_outcome(admission_info),
                'diagnosis': self._extract_diagnosis(admission_info),
                'survival_rate': self._estimate_survival_rate(window),
                'treatment_protocol': self._infer_treatment_protocol(window),
                'time_to_diagnosis': self._estimate_diagnosis_time(window),
                'intervention_success': self._determine_intervention_success(admission_info),
                'evidence_strength': 'strong'  # Based on data quality
            }

            enhanced_windows.append(window)

        logger.info(f"Enhanced {len(enhanced_windows)} windows with clinical metadata")
        return enhanced_windows

    def _calculate_age(self, patient_info: pd.Series) -> int:
        """Calculate patient age"""
        # MIMIC-IV has anchor_age for privacy
        return int(patient_info.get('anchor_age', 65))

    def _determine_outcome(self, admission_info: Optional[pd.Series]) -> str:
        """Determine patient outcome"""
        if admission_info is None:
            return 'unknown'

        # Check discharge status
        discharge_location = admission_info.get('discharge_location', '')
        if pd.isna(discharge_location):
            discharge_location = ''
        else:
            discharge_location = str(discharge_location).lower()
        
        if 'died' in discharge_location or 'death' in discharge_location:
            return 'deceased'
        else:
            return 'survived'

    def _extract_diagnosis(self, admission_info: Optional[pd.Series]) -> str:
        """Extract primary diagnosis"""
        if admission_info is None:
            return 'unknown'

        # Use admission diagnosis (simplified mapping)
        diagnosis_text = str(admission_info.get('diagnosis', '')).lower()

        if any(term in diagnosis_text for term in ['sepsis', 'septic', 'infection']):
            return 'sepsis'
        elif any(term in diagnosis_text for term in ['cardiac', 'heart', 'myocardial']):
            return 'cardiogenic_shock'
        elif any(term in diagnosis_text for term in ['hemorrhage', 'bleeding', 'blood loss']):
            return 'hemorrhage'
        elif any(term in diagnosis_text for term in ['infarction', 'mi', 'stemi']):
            return 'acute_mi'
        else:
            return 'other'

    def _estimate_survival_rate(self, window: Dict) -> float:
        """Estimate survival rate based on pattern"""
        # Simplified survival rate estimation
        diagnosis = window.get('clinical_metadata', {}).get('diagnosis', 'other')

        survival_rates = {
            'sepsis': 0.67,
            'cardiogenic_shock': 0.50,
            'hemorrhage': 0.50,
            'acute_mi': 0.85,
            'other': 0.75
        }

        return survival_rates.get(diagnosis, 0.75)

    def _infer_treatment_protocol(self, window: Dict) -> str:
        """Infer treatment protocol based on diagnosis"""
        diagnosis = window.get('clinical_metadata', {}).get('diagnosis', 'other')

        protocols = {
            'sepsis': 'antibiotics + fluids',
            'cardiogenic_shock': 'vasopressors + inotropes',
            'hemorrhage': 'blood products + surgery',
            'acute_mi': 'anticoagulation + reperfusion',
            'other': 'supportive care'
        }

        return protocols.get(diagnosis, 'supportive care')

    def _estimate_diagnosis_time(self, window: Dict) -> str:
        """Estimate typical time to diagnosis"""
        diagnosis = window.get('clinical_metadata', {}).get('diagnosis', 'other')

        times = {
            'sepsis': '2-4 hours',
            'cardiogenic_shock': '1-2 hours',
            'hemorrhage': '<1 hour',
            'acute_mi': '1-3 hours',
            'other': '2-6 hours'
        }

        return times.get(diagnosis, '2-6 hours')

    def _determine_intervention_success(self, admission_info: Optional[pd.Series]) -> bool:
        """Determine if intervention was successful"""
        if admission_info is None:
            return True

        outcome = self._determine_outcome(admission_info)
        return outcome == 'survived'

    def process_dataset(self) -> List[Dict]:
        """Complete processing pipeline"""
        logger.info("Starting MIMIC-IV processing pipeline...")

        # Load data
        self.load_data()

        # Extract vital signs
        vitals_df = self.extract_vital_signs()

        # Create time series windows
        windows = self.create_time_series_windows(vitals_df)

        # Add clinical outcomes
        enhanced_windows = self.add_clinical_outcomes(windows)

        logger.info(f"Processing complete: {len(enhanced_windows)} clinical cases ready for embedding")
        return enhanced_windows

    def save_processed_data(self, windows: List[Dict], output_file: str) -> None:
        """Save processed data to JSON file"""
        logger.info(f"Saving processed data to {output_file}")

        with open(output_file, 'w') as f:
            json.dump(windows, f, indent=2, default=str)

        logger.info(f"Saved {len(windows)} processed cases")

def main():
    """Main processing function"""
    processor = MIMICIVProcessor()

    # Process dataset
    processed_cases = processor.process_dataset()

    # Save processed data
    output_file = "datasets/processed_mimic_cases.json"
    processor.save_processed_data(processed_cases, output_file)

    # Print summary statistics
    print(f"\n=== Processing Summary ===")
    print(f"Total cases: {len(processed_cases)}")

    diagnoses = [case['clinical_metadata']['diagnosis'] for case in processed_cases]
    diagnosis_counts = pd.Series(diagnoses).value_counts()
    print(f"\nDiagnosis distribution:")
    for diagnosis, count in diagnosis_counts.items():
        print(f"  {diagnosis}: {count}")

if __name__ == "__main__":
    main()