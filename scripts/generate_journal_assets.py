import pandas as pd
import json
import os
import matplotlib.pyplot as plt
import numpy as np

def load_metrics():
    path = 'results/corrected/overall_metrics_summary.csv'
    if not os.path.exists(path):
        print(f"Metrics not found at {path}. Run scripts/run_corrected_audit.py first.")
        return None
    df = pd.read_csv(path)
    # Map Mean columns to standard names for compatibility
    rename_map = {
        'MAE_Mean': 'MAE',
        'RMSE_Mean': 'RMSE',
        'MAPE_Mean': 'MAPE',
        'sMAPE_Mean': 'sMAPE',
        'R2_Mean': 'R2',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df

def generate_tables(df):
    os.makedirs('results/corrected/journal', exist_ok=True)
    os.makedirs('results/corrected/ablations', exist_ok=True)
    
    # Format numbers
    format_dict = {
        'MAE': '{:.3f}', 'RMSE': '{:.3f}', 'MAPE': '{:.2f}%', 'sMAPE': '{:.2f}%', 
        'R2': '{:.3f}', 'Tail_MAE': '{:.3f}', 'Tail_RMSE': '{:.3f}', 
        'Peak_Hit_Rate': '{:.3f}', 'Underprediction_Bias': '{:.3f}'
    }
    
    # 1. Main comparison table
    # Mapping to desired names
    name_map = {
        'Seasonal Naive': 'Seasonal Naive',
        'ARIMA': 'ARIMA',
        'SARIMA': 'SARIMA',
        'LSTM': 'LSTM',
        'GRU': 'GRU',
        'Vanilla_Transformer': 'Vanilla Transformer',
        'iTransformer': 'iTransformer',
        'Transformer_Seasonal_Memory': 'Transformer + Seasonal Memory',
        'Transformer_EVT': 'Transformer + EVT',
        'Transformer_Proposed': 'Transformer + Seasonal Memory + EVT'
    }
    
    df['Model_Display'] = df['Model'].map(name_map).fillna(df['Model'])
    
    cols = ['Model_Display', 'MAE', 'RMSE', 'MAPE', 'sMAPE', 'R2', 'Tail_MAE', 'Tail_RMSE', 'Peak_Hit_Rate']
    table_df = df[[c for c in cols if c in df.columns]].copy()
    
    # Convert MAPE/sMAPE to display string
    if 'MAPE' in table_df.columns:
        table_df['MAPE'] = table_df['MAPE'].apply(lambda x: f"{x:.2f}")
    if 'sMAPE' in table_df.columns:
        table_df['sMAPE'] = table_df['sMAPE'].apply(lambda x: f"{x:.2f}")
        
    for c in ['MAE', 'RMSE', 'R2', 'Tail_MAE', 'Tail_RMSE', 'Peak_Hit_Rate']:
        if c in table_df.columns:
            table_df[c] = table_df[c].apply(lambda x: f"{x:.3f}" if pd.notnull(x) else "N/A")
            
    # Save CSV
    table_df.to_csv('results/corrected/journal/model_comparison_table.csv', index=False)
    
    # Save LaTeX
    with open('results/corrected/journal/model_comparison_table.tex', 'w') as f:
        f.write(table_df.to_latex(index=False, escape=False))

    # 2. Ablations table
    ablation_models = ['Vanilla_Transformer', 'Transformer_Seasonal_Memory', 'Transformer_EVT', 'Transformer_Proposed']
    ablation_df = df[df['Model'].isin(ablation_models)].copy()
    ablation_df['Model_Display'] = ablation_df['Model'].map(name_map)
    ablation_df = ablation_df[[c for c in cols if c in ablation_df.columns]].copy()
    
    for c in ['MAPE', 'sMAPE']:
        if c in ablation_df.columns and ablation_df[c].dtype == 'float64':
            ablation_df[c] = ablation_df[c].apply(lambda x: f"{x:.2f}")
    for c in ['MAE', 'RMSE', 'R2', 'Tail_MAE', 'Tail_RMSE', 'Peak_Hit_Rate']:
        if c in ablation_df.columns and ablation_df[c].dtype == 'float64':
            ablation_df[c] = ablation_df[c].apply(lambda x: f"{x:.3f}" if pd.notnull(x) else "N/A")
            
    ablation_df.to_csv('results/corrected/ablations/ablation_results.csv', index=False)
    with open('results/corrected/ablations/ablation_results.tex', 'w') as f:
        f.write(ablation_df.to_latex(index=False, escape=False))

def generate_plots(df):
    os.makedirs('results/corrected/plots', exist_ok=True)
    
    # 1. RMSE Comparison
    plt.figure(figsize=(10, 6))
    plt.barh(df['Model'], df['RMSE'], color='skyblue')
    plt.xlabel('RMSE (L/s)')
    plt.title('RMSE Comparison Across Models')
    plt.tight_layout()
    plt.savefig('results/corrected/plots/rmse_comparison.png', dpi=300)
    plt.close()
    
    # 2. Tail RMSE Comparison
    if 'Tail_RMSE' in df.columns and df['Tail_RMSE'].notna().any():
        plt.figure(figsize=(10, 6))
        plt.barh(df['Model'], df['Tail_RMSE'], color='salmon')
        plt.xlabel('Tail RMSE (L/s)')
        plt.title('Tail RMSE Comparison')
        plt.tight_layout()
        plt.savefig('results/corrected/plots/tail_error_comparison.png', dpi=300)
        plt.close()

def generate_notes():
    os.makedirs('results/corrected/journal', exist_ok=True)
    notes = """# Paper Update Notes (Corrected Evaluation)

1. **Dataset definition**: Ensure the dataset is explicitly defined as BWDF DMA 3 hourly net inflow, in L/s.
2. **Net Inflow Clarification**: Clarify that the net inflow signal represents water demand operationally and includes both consumption and leakage.
3. **Abstract Update**: Update the abstract if it currently says "historical water consumption" too broadly.
4. **Actual Metrics**: Replace any placeholder/illustrative model metrics with the actual experiment results found in `results/journal/model_comparison_table.csv`.
5. **iTransformer Label**: Change any "iTransformer (Proposed)" label to simply: "iTransformer". It is a baseline.
6. **Forecasting Problem**: Define the implemented forecasting problem explicitly: 7-day historical input -> 24-hour forecast.
7. **Current Implementation**: Ensure the current implementation is described as: Vanilla Transformer baseline + relevance-based historical memory + EVT where statistically appropriate.
8. **Future Scope**: Keep Optimal Transport (OT) and rainwater harvesting as future scope only.
"""
    with open('results/corrected/journal/paper_update_notes.md', 'w') as f:
        f.write(notes)

if __name__ == "__main__":
    df = load_metrics()
    if df is not None:
        generate_tables(df)
        generate_plots(df)
        generate_notes()
        print("Journal assets generated.")
