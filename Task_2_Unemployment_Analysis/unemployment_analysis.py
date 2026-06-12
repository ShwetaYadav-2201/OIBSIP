import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_unemployment_csv(csv_file):
    """Generates a realistic mock dataset for India Unemployment analysis to ensure the project works offline."""
    print(f"\n[INFO] '{csv_file}' not found. Generating sample Indian Unemployment dataset...")
    regions = ['Andhra Pradesh', 'Delhi', 'Maharashtra', 'Tamil Nadu', 'Uttar Pradesh', 'West Bengal', 'Karnataka', 'Kerala']
    dates = pd.date_range(start='2019-05-31', end='2020-06-30', freq='ME')
    data = []
    
    np.random.seed(42)
    for date in dates:
        for region in regions:
            for area in ['Urban', 'Rural']:
                # Simulate high unemployment rate during lockdown (April-May 2020)
                is_lockdown = date.month in [4, 5] and date.year == 2020
                if is_lockdown:
                    rate = np.random.uniform(15.0, 35.0)
                    employed = np.random.randint(5000000, 15000000)
                else:
                    rate = np.random.uniform(5.0, 15.0)
                    employed = np.random.randint(8000000, 20000000)
                
                participation = np.random.uniform(35.0, 48.0)
                
                data.append({
                    'Region': region,
                    'Date': date.strftime('%d-%m-%Y'),
                    'Frequency': ' Monthly',
                    'Estimated Unemployment Rate (%)': round(rate, 2),
                    'Estimated Employed': employed,
                    'Estimated Labour Participation Rate (%)': round(participation, 2),
                    'Area': area
                })
                
    df = pd.DataFrame(data)
    df.to_csv(csv_file, index=False)
    print(f"[SUCCESS] Generated and saved as '{csv_file}'")

def main():
    print("==================================================")
    print("      Task 2: Unemployment Analysis in India      ")
    print("==================================================")
    
    csv_file = 'unemployment_data.csv'
    
    # 1. Load/Generate Dataset
    if not os.path.exists(csv_file):
        generate_unemployment_csv(csv_file)
        
    print(f"\n[STEP 1] Loading dataset from '{csv_file}'...")
    df = pd.read_csv(csv_file)
    print("Dataset loaded successfully!")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Standardize column names (strip spaces)
    df.columns = df.columns.str.strip()
    
    # Convert Date column to datetime
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    
    print("\n--- First 5 rows of the dataset ---")
    print(df.head())
    
    # 2. Basic Stats & Insights
    print("\n[STEP 2] Basic Statistical Summary:")
    print(df.describe())
    
    # Regional Average Unemployment
    avg_unemployment_region = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)
    print("\nAverage Unemployment Rate (%) by Region (Top 5):")
    print(avg_unemployment_region.head())
    
    # 3. Visualization 1: Region-wise Unemployment
    print("\n[STEP 3] Plotting Region-wise Average Unemployment Rate...")
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Estimated Unemployment Rate (%)', y='Region', data=df, errorbar=None, palette='viridis')
    plt.title('Average Unemployment Rate (%) by Region (India 2019-2020)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Estimated Unemployment Rate (%)', fontsize=12)
    plt.ylabel('Region', fontsize=12)
    plt.tight_layout()
    plot_region = 'unemployment_rate_by_region.png'
    plt.savefig(plot_region, dpi=300)
    print(f"[SUCCESS] Saved plot as '{plot_region}'")
    
    # 4. Visualization 2: Unemployment Trend Over Time
    print("\n[STEP 4] Plotting Unemployment Trend over time...")
    plt.figure(figsize=(12, 6))
    sns.lineplot(x='Date', y='Estimated Unemployment Rate (%)', hue='Area', data=df, errorbar=None, linewidth=2.5)
    plt.title('Unemployment Rate Trend (Rural vs Urban)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Estimated Unemployment Rate (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plot_trend = 'unemployment_trend.png'
    plt.savefig(plot_trend, dpi=300)
    print(f"[SUCCESS] Saved plot as '{plot_trend}'")
    
    # 5. Visualization 3: Correlation Matrix Heatmap
    print("\n[STEP 5] Plotting Correlation Heatmap...")
    numeric_cols = ['Estimated Unemployment Rate (%)', 'Estimated Employed', 'Estimated Labour Participation Rate (%)']
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Matrix of Economic Features', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plot_corr = 'correlation_heatmap.png'
    plt.savefig(plot_corr, dpi=300)
    print(f"[SUCCESS] Saved plot as '{plot_corr}'")
    
    print("\n==================================================")
    print("Unemployment analysis completed successfully!")
    print("All output plots are saved in your directory.")
    print("==================================================")

if __name__ == '__main__':
    main()
