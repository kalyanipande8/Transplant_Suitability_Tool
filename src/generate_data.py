import pandas as pd
import numpy as np

def generate_synthetic_data(n_samples=3500):
    np.random.seed(42)
    
    data = {
        'donor_age': np.random.randint(18, 75, n_samples),
        'donor_bmi': np.random.normal(25, 5, n_samples).round(1),
        'organ_type': np.random.choice(['Kidney', 'Liver', 'Heart', 'Lung'], n_samples),
        'cold_ischemia_time_hours': np.random.uniform(2, 24, n_samples).round(1),
        'hla_mismatch_score': np.random.randint(0, 7, n_samples),
        'donor_creatinine': np.random.uniform(0.5, 3.0, n_samples).round(2),
        'recipient_age': np.random.randint(18, 80, n_samples),
        'recipient_waiting_time_days': np.random.randint(30, 1000, n_samples),
        'previous_transplants': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
    }
    
    df = pd.DataFrame(data)
    
    # Generate target variable 'suitability_score' (0-1) based on features with some noise
    # Lower ischemia time, lower mismatch, healthy BMI/Creatinine -> higher suitability
    
    score = (
        (80 - df['donor_age']) / 80 * 0.2 +
        (1 - abs(df['donor_bmi'] - 22) / 30) * 0.1 +
        (24 - df['cold_ischemia_time_hours']) / 24 * 0.3 +
        (6 - df['hla_mismatch_score']) / 6 * 0.2 +
        (3 - df['donor_creatinine']) / 3 * 0.2
    )
    
    # Add noise
    score += np.random.normal(0, 0.1, n_samples)
    
    # Binary outcome: Suitable (1) or Not Suitable (0)
    df['transplant_suitability'] = (score > 0.6).astype(int)
    
    # Patient outcome (if suitable): 1 = Success, 0 = Failure/Complications
    # Correlated with suitability but not perfectly
    df['patient_outcome'] = np.where(
        df['transplant_suitability'] == 1,
        (score + np.random.normal(0, 0.15, n_samples) > 0.65).astype(int),
        np.nan # No outcome if not suitable/transplanted
    )
    
    return df

if __name__ == "__main__":
    df = generate_synthetic_data()
    output_path = 'data/raw/organ_assessment_records.csv'
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} records and saved to {output_path}")
