#!/usr/bin/env python3
"""
Generate comprehensive baseline report combining all methods
"""

import json
import pandas as pd
from pathlib import Path


def load_all_results():
    """Load results from all baseline experiments"""

    results_dir = Path("/root/private_data/aa_peptide/student/results/phase2")

    all_results = {}

    # Load traditional ML + MLP results
    ml_file = results_dir / "phase2_baseline_results.json"
    if ml_file.exists():
        with open(ml_file) as f:
            ml_results = json.load(f)
            all_results.update(ml_results)

    # Load GNN results
    gnn_file = results_dir / "gnn_baseline_results.json"
    if gnn_file.exists():
        with open(gnn_file) as f:
            gnn_results = json.load(f)
            all_results.update(gnn_results)

    return all_results


def create_comparison_table(results):
    """Create comprehensive comparison table"""

    rows = []

    for model_name, metrics in results.items():
        row = {
            'Model': model_name,
            'Test_RMSE': metrics['test']['rmse'],
            'Test_MAE': metrics['test']['mae'],
            'Test_R2': metrics['test']['r2'],
            'Test_Pearson': metrics['test']['pearson'],
            'Test_Spearman': metrics['test'].get('spearman', None),
            'Train_RMSE': metrics['train']['rmse'],
            'Valid_RMSE': metrics['valid']['rmse'],
            'Training_Time': metrics.get('training_time', None),
            'CV_Mean': metrics.get('cv_mean', None),
            'CV_Std': metrics.get('cv_std', None)
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by Test RMSE
    df = df.sort_values('Test_RMSE')
    df['Rank'] = range(1, len(df) + 1)

    # Reorder columns
    cols = ['Rank', 'Model', 'Test_RMSE', 'Test_MAE', 'Test_R2', 'Test_Pearson',
            'Train_RMSE', 'Valid_RMSE', 'Training_Time', 'CV_Mean', 'CV_Std']
    df = df[cols]

    return df


def generate_markdown_report(df, results):
    """Generate markdown report"""

    report = []

    report.append("# Comprehensive Baseline Evaluation Report")
    report.append("")
    report.append("**Date**: 2025-10-30")
    report.append("**Task**: ncAA Permeability Prediction")
    report.append("")
    report.append("---")
    report.append("")

    # Summary
    report.append("## Summary")
    report.append("")
    report.append(f"Total models evaluated: **{len(df)}**")
    report.append("")

    best_model = df.iloc[0]
    report.append(f"**Best Model**: {best_model['Model']}")
    report.append(f"- Test RMSE: **{best_model['Test_RMSE']:.4f}**")
    report.append(f"- Test R²: **{best_model['Test_R2']:.4f}**")
    report.append(f"- Test Pearson: **{best_model['Test_Pearson']:.4f}**")
    report.append("")
    report.append("---")
    report.append("")

    # Model categories
    report.append("## Model Categories")
    report.append("")

    traditional_ml = ['RandomForest', 'XGBoost', 'LightGBM', 'GradientBoosting',
                      'CatBoost', 'SVR_RBF', 'SVR_Linear']
    deep_learning = ['MLP', 'GIN', 'GCN', 'GAT']
    ensemble = ['Ensemble_Average', 'Stacking']

    trad_df = df[df['Model'].isin(traditional_ml)]
    dl_df = df[df['Model'].isin(deep_learning)]
    ens_df = df[df['Model'].isin(ensemble)]

    if len(trad_df) > 0:
        report.append("### Traditional Machine Learning")
        report.append("")
        report.append(trad_df.to_markdown(index=False))
        report.append("")

    if len(dl_df) > 0:
        report.append("### Deep Learning")
        report.append("")
        report.append(dl_df.to_markdown(index=False))
        report.append("")

    if len(ens_df) > 0:
        report.append("### Ensemble Methods")
        report.append("")
        report.append(ens_df.to_markdown(index=False))
        report.append("")

    report.append("---")
    report.append("")

    # Full ranking
    report.append("## Complete Rankings")
    report.append("")
    report.append(df.to_markdown(index=False))
    report.append("")

    # Key insights
    report.append("---")
    report.append("")
    report.append("## Key Insights")
    report.append("")

    # Best per category
    if len(trad_df) > 0:
        best_trad = trad_df.iloc[0]
        report.append(f"- **Best Traditional ML**: {best_trad['Model']} "
                     f"(RMSE={best_trad['Test_RMSE']:.4f})")

    if len(dl_df) > 0:
        best_dl = dl_df.iloc[0]
        report.append(f"- **Best Deep Learning**: {best_dl['Model']} "
                     f"(RMSE={best_dl['Test_RMSE']:.4f})")

    if len(ens_df) > 0:
        best_ens = ens_df.iloc[0]
        report.append(f"- **Best Ensemble**: {best_ens['Model']} "
                     f"(RMSE={best_ens['Test_RMSE']:.4f})")

    report.append("")

    # RMSE range
    rmse_range = df['Test_RMSE'].max() - df['Test_RMSE'].min()
    report.append(f"- **Performance Range**: RMSE {df['Test_RMSE'].min():.4f} - "
                 f"{df['Test_RMSE'].max():.4f} (spread: {rmse_range:.4f})")

    # Training time
    if 'Training_Time' in df.columns:
        fastest = df[df['Training_Time'].notna()].nsmallest(1, 'Training_Time').iloc[0]
        report.append(f"- **Fastest Training**: {fastest['Model']} "
                     f"({fastest['Training_Time']:.1f}s)")

    report.append("")

    return "\n".join(report)


def main():
    """Main execution"""

    print("Generating comprehensive baseline report...")

    # Load all results
    results = load_all_results()

    if len(results) == 0:
        print("No results found!")
        return

    print(f"Loaded {len(results)} models")

    # Create comparison table
    df = create_comparison_table(results)

    # Save CSV
    output_dir = Path("/root/private_data/aa_peptide/student/results/phase2")
    csv_file = output_dir / "comprehensive_baseline_comparison.csv"
    df.to_csv(csv_file, index=False)
    print(f"Saved CSV: {csv_file}")

    # Generate markdown report
    markdown_report = generate_markdown_report(df, results)

    # Save markdown
    md_file = output_dir / "COMPREHENSIVE_BASELINE_REPORT.md"
    with open(md_file, 'w') as f:
        f.write(markdown_report)
    print(f"Saved report: {md_file}")

    # Print summary
    print("\n" + "="*60)
    print("COMPREHENSIVE BASELINE SUMMARY")
    print("="*60)
    print(f"\nTop 5 Models:")
    print(df[['Rank', 'Model', 'Test_RMSE', 'Test_R2']].head().to_string(index=False))

    print("\n" + "="*60)


if __name__ == "__main__":
    main()
