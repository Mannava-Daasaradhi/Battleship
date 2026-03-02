"""
=============================================================================
 main.py — Hybrid Battleship AI: Ultimate Edition
=============================================================================
Master Command Line Interface for the AI pipeline.
"""

import argparse
import sys
import time

def cmd_setup():
    """Verifies hardware and dependencies."""
    print("\n🚀 Checking Battleship AI Hardware...")
    try:
        import torch
        if torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)} ({vram:.1f} GB VRAM)")
        else:
            print("⚠️  No GPU detected. RL training will fall back to CPU (slow).")
    except ImportError:
        print("❌ PyTorch not installed.")
        
    print("✅ System Ready! Start the pipeline with: python main.py ga\n")

def cmd_ga():
    from training.evolve_layouts_ga import run_ga
    run_ga()

def cmd_train():
    from training.train_reinforcement_learning import train_rl
    train_rl()

def cmd_evaluate():
    from evaluation.evaluate_layouts import evaluate_and_rank
    evaluate_and_rank()

def cmd_visualize():
    from evaluation.plot_metrics import plot_all
    plot_all()

def cmd_all():
    print("\n🔥 Starting Full Pipeline: GA -> RL -> Evaluate -> Visualize")
    start = time.time()
    cmd_ga()
    cmd_train()
    cmd_evaluate()
    cmd_visualize()
    hours = (time.time() - start) / 3600
    print(f"\n🎉 Full Pipeline Completed in {hours:.2f} hours!")

def main():
    parser = argparse.ArgumentParser(description="Hybrid Battleship AI — Ultimate Edition")
    subparsers = parser.add_subparsers(dest='command', help='Pipeline commands')

    subparsers.add_parser('setup', help="Verify hardware and PyTorch installations.")
    subparsers.add_parser('ga', help="Phase 1: Run Genetic Algorithm to breed layouts.")
    subparsers.add_parser('train_rl', help="Phase 2: Train the Dueling DQN neural network.")
    subparsers.add_parser('evaluate', help="Phase 3: Dual-score layouts against PDF and RL bots.")
    subparsers.add_parser('visualize', help="Generate convergence plots and heatmaps.")
    subparsers.add_parser('all', help="Run the entire pipeline from start to finish.")

    args = parser.parse_args()

    commands = {
        'setup': cmd_setup,
        'ga': cmd_ga,
        'train_rl': cmd_train,
        'evaluate': cmd_evaluate,
        'visualize': cmd_visualize,
        'all': cmd_all
    }

    if args.command in commands:
        commands[args.command]()
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()