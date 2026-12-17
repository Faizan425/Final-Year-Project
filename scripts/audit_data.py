import pandas as pd
import json
import os
import yaml
from pathlib import Path

def load_config():
    with open('configs/experiment.yaml', 'r') as file:
        return yaml.safe_load(file)

def audit_data():
    config = load_config()
    processed_path = config['data']['processed_data_path']
    
    if not os.path.exists(processed_path):
        print(f"Error: Processed data file not found at {processed_path}.")
        print("Please run scripts/preprocess_bwdf_dma3.py first.")
        return

    df = pd.read_csv(processed_path)
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
    df['timestamp_local'] = pd.to_datetime(df['timestamp_local'], utc=True).dt.tz_convert('Europe/Rome')
    
    print("=" * 72)
    print("BWDF DMA 3 Data Audit")
    print("=" * 72)
    
    total_rows = len(df)
    print(f"Total observations (hours): {total_rows:,}")
    print(f"Date range (UTC): {df['timestamp_utc'].min()} -> {df['timestamp_utc'].max()}")
    
    # Missing values check using the original flags
    missing_demand = df['demand_was_missing'].sum()
    print(f"\nMissing Target Data (DMA 3):")
    print(f"- Missing: {missing_demand:,} ({100 * missing_demand / total_rows:.2f}%)")
    
    print(f"\nMissing Weather Data:")
    for col in ['temperature_was_missing', 'rainfall_was_missing', 'humidity_was_missing', 'wind_was_missing']:
        if col in df.columns:
            missing = df[col].sum()
            print(f"- {col.replace('_was_missing', '')}: {missing:,} ({100 * missing / total_rows:.2f}%)")
    
    # Value ranges
    print("\nValue Ranges (Post-Imputation):")
    for col in config['data']['feature_cols']:
        if df[col].dtype in ['float64', 'int64']:
            print(f"- {col}: [{df[col].min():.2f}, {df[col].max():.2f}]")

    # Timezone / DST Check
    dst_hours = df['is_dst'].sum()
    print(f"\nDST Information:")
    print(f"- Hours in DST: {dst_hours:,} ({100 * dst_hours / total_rows:.2f}%)")

    # Check for duplicates
    duplicates = df['timestamp_utc'].duplicated().sum()
    print(f"- Duplicate UTC timestamps: {duplicates}")

    # Splits (explicit chronological dates)
    train_start_t = pd.to_datetime(config['data']['train_start'], utc=True)
    train_end_t = pd.to_datetime(config['data']['train_end'], utc=True)
    val_start_t = pd.to_datetime(config['data']['val_start'], utc=True)
    val_end_t = pd.to_datetime(config['data']['val_end'], utc=True)
    test_start_t = pd.to_datetime(config['data']['test_start'], utc=True)
    test_end_t = pd.to_datetime(config['data']['test_end'], utc=True)

    train_df = df[(df['timestamp_utc'] >= train_start_t) & (df['timestamp_utc'] <= train_end_t)]
    val_df = df[(df['timestamp_utc'] >= val_start_t) & (df['timestamp_utc'] <= val_end_t)]
    test_df = df[(df['timestamp_utc'] >= test_start_t) & (df['timestamp_utc'] <= test_end_t)]

    train_rows = int(len(train_df))
    val_rows = int(len(val_df))
    test_rows = int(len(test_df))

    print("\nChronological Split Details:")
    print(f"- Training   : {train_rows} rows ({train_df['timestamp_utc'].iloc[0]} -> {train_df['timestamp_utc'].iloc[-1]})")
    print(f"- Validation : {val_rows} rows ({val_df['timestamp_utc'].iloc[0]} -> {val_df['timestamp_utc'].iloc[-1]})")
    print(f"- Test       : {test_rows} rows ({test_df['timestamp_utc'].iloc[0]} -> {test_df['timestamp_utc'].iloc[-1]})")
    print("=" * 72)

    # Save summary
    os.makedirs(config['output']['data_dir'], exist_ok=True)
    summary = {
        "total_rows": total_rows,
        "date_range_start": str(df['timestamp_utc'].min()),
        "date_range_end": str(df['timestamp_utc'].max()),
        "missing_demand_pct": float(missing_demand / total_rows),
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows
    }
    with open(os.path.join(config['output']['data_dir'], 'data_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

if __name__ == "__main__":
    audit_data()
