import numpy as np
import time
import json
from breakout_rl import BreakoutEnv, monte_carlo_control, save_policy_and_trajectories, WIDTH

# --- Experiment Configurations ---
# Define different layouts and brick amounts

LAYOUT_CONFIGS = {
    # Layout 1: Small Rectangle (Low Bricks)
    "layout_small_rect": {
        "description": "Small 2x4 rectangle, 8 bricks total.",
        "config": {"type": "rectangle", "rows": (1, 3), "cols": (5, 9)},
        "episodes": 20000,
        "filename": "policy_small_rect.json"
    },
    
    # Layout 2: Wide Rectangle (Medium Bricks)
    "layout_wide_rect": {
        "description": "Wide 3x8 rectangle, 24 bricks total.",
        "config": {"type": "rectangle", "rows": (1, 4), "cols": (3, WIDTH - 3)},
        "episodes": 40000, # Increased episodes due to larger state space
        "filename": "policy_wide_rect.json"
    },
    
    # Layout 3: Pyramid (Different Shape/Medium Bricks)
    "layout_pyramid": {
        "description": "4-row centered pyramid, 10 bricks total (4+3+2+1).",
        "config": {"type": "pyramid", "rows": 4},
        "episodes": 30000,
        "filename": "policy_pyramid.json"
    }
}

# --- Main Analysis Function ---

def run_analysis():
    runtime_report = {}
    
    print("--- Starting Monte Carlo Control Experiments ---")

    for name, config in LAYOUT_CONFIGS.items():
        print(f"\nRunning experiment: {name} ({config['description']})")
        
        # Initialize environment with specific layout
        env = BreakoutEnv(layout_config=config['config'])
        
        # Determine actual number of bricks (post-init check)
        initial_bricks = len(env.bricks)
        print(f"Initial brick count: {initial_bricks}")
        
        # Run Monte Carlo Control
        policy, trajectories, runtime = monte_carlo_control(
            env, 
            num_episodes=config['episodes'], 
            gamma=0.9, 
            epsilon=0.1
        )
        
        # Save results
        save_policy_and_trajectories(policy, trajectories, config['filename'])
        
        # Record runtime data
        runtime_report[name] = {
            "description": config['description'],
            "bricks": initial_bricks,
            "episodes": config['episodes'],
            "runtime_seconds": runtime,
            "policy_size": len(policy)
        }

    print("\n--- All experiments finished. Generating Runtime Report ---")
    
    # Print and save the report
    report_md = "### Monte Carlo Control Runtime Analysis\n\n"
    report_md += "**Report on how adding more bricks and different brick layouts affect the runtime:**\n\n"
    report_md += "| Layout | Brick Count | Episodes | Policy Size (States Found) | Runtime (s) |\n"
    report_md += "|---|---|---|---|---|\n"
    
    for name, data in runtime_report.items():
        report_md += f"| {name.replace('_', ' ').title()} | {data['bricks']} | {data['episodes']} | {data['policy_size']} | {data['runtime_seconds']:.2f} |\n"
        
    print(report_md)
    
    # Save the report to a file
    with open("runtime_report.md", 'w') as f:
        f.write(report_md)
    print("Runtime report saved to runtime_report.md")

if __name__ == "__main__":
    run_analysis()
