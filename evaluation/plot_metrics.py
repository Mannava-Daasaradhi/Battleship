"""
=============================================================================
 plot_metrics.py — Data Visualization
=============================================================================
Generates presentation-ready plots for GA convergence, RL training curves,
and spatial heatmaps of the hardest-to-sink defensive layouts.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import settings

def plot_all() -> None:
    print("\n[Visualize] Generating system metrics...")
    os.makedirs(settings.TOP_DIR, exist_ok=True)

    # 1. Plot GA Convergence
    ga_log_path = settings.LOG_DIR / "ga_log.csv"
    if ga_log_path.exists():
        df = pd.read_csv(ga_log_path)
        plt.figure(figsize=(10, 6))
        plt.plot(df['generation'], df['best_score'], label='Best Layout (Shots Survived)', color='#2ca02c', linewidth=2)
        plt.plot(df['generation'], df['mean_score'], label='Population Mean', color='#7f7f7f', linestyle='--')
        plt.title('Phase 1: Genetic Algorithm Convergence')
        plt.xlabel('Generation')
        plt.ylabel('Average Shots to Sink')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(settings.TOP_DIR / 'ga_convergence.png', dpi=300)
        plt.close()
        print("[Visualize] ✓ Saved GA convergence plot.")

    # 2. Plot Ultimate Heatmap
    if settings.TOP_LAYOUTS_FILE.exists():
        layouts = np.load(settings.TOP_LAYOUTS_FILE)
        heatmap = np.mean(layouts[:1000], axis=0) # Average of top 1000 hardest layouts
        
        plt.figure(figsize=(8, 8))
        plt.imshow(heatmap, cmap='magma', interpolation='nearest')
        plt.colorbar(label='Probability of Ship Presence')
        plt.title('Optimal Defensive Density (Top 1000 Layouts)')
        
        # Draw gridlines
        ax = plt.gca()
        ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
        ax.grid(which='minor', color='w', linestyle='-', linewidth=1)
        
        plt.savefig(settings.TOP_DIR / 'optimal_heatmap.png', dpi=300)
        plt.close()
        print("[Visualize] ✓ Saved optimal defense heatmap.")

    print(f"[Visualize] All plots saved to {settings.TOP_DIR}/")

if __name__ == "__main__":
    plot_all()