# app.py
import streamlit as st
import json
import random
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt  # Optional if you keep any legacy plotting
from breakout_rl import BreakoutEnv, hash_state, ACTIONS  # Your custom environment

# --- Configuration ---
POLICY_FILES = [
    "policy_small_rect.json",
    "policy_wide_rect.json",
    "policy_pyramid.json"
]

# --- Helper Functions ---

def load_policy_data(filepath):
    if not os.path.exists(filepath):
        st.error(f"Policy file not found: {filepath}. Please run analysis.py first.")
        return None, None, None, "N/A"

    with open(filepath, 'r') as f:
        data = json.load(f)
        
    policy = {k: int(v) for k, v in data['policy'].items()}
    trajectories = data.get('trajectories', [])
    
    layout_info = {
        "small_rect": {"description": "Small 2x4 rectangle, 8 bricks total.", "config": {"type": "rectangle", "rows": (1, 3), "cols": (5, 9)}}, 
        "wide_rect": {"description": "Wide 3x8 rectangle, 24 bricks total.", "config": {"type": "rectangle", "rows": (1, 4), "cols": (3, 12)}}, 
        "pyramid": {"description": "4-row centered pyramid, 10 bricks total (4+3+2+1).", "config": {"type": "pyramid", "rows": 4}}
    }
    
    layout_key = next((key for key in layout_info if key in filepath), None)
    
    if layout_key:
        description = layout_info[layout_key]["description"]
        layout_config = layout_info[layout_key]["config"]
    else:
        description = "Custom Layout"
        layout_config = None

    return policy, trajectories, layout_config, description

def plot_trajectory(trajectory_data, env_width, env_height, episode_info, description):
    """
    Interactive Plotly chart for the ball trajectory.
    """
    df = pd.DataFrame(trajectory_data, columns=['ball_x', 'ball_y', 'paddle_x', 'action'])
    time_steps = np.arange(len(df))

    fig = px.scatter(
        df,
        x='ball_x',
        y='ball_y',
        color=time_steps,
        color_continuous_scale='plasma',
        size=(time_steps / 5) + 10,
        title=f"Learned Trajectory | Episode {episode_info} <br>Layout: {description}",
        labels={
            "ball_x": "X Position",
            "ball_y": f"Y Position (0 is Top, {env_height - 1} is Paddle Row)",
            "color": "Time Step"
        }
    )

    fig.update_yaxes(autorange="reversed")

    # Paddle row line
    fig.add_hline(
        y=env_height - 1,
        line_color="#34D399",
        line_width=3,
        opacity=0.5,
        annotation_text="Paddle Row",
        annotation_position="top left"
    )

    # Start and End annotations
    fig.add_trace(go.Scatter(
        x=[df['ball_x'].iloc[0]], y=[df['ball_y'].iloc[0]],
        mode="text+markers", text=["Start"], textposition="top center",
        marker=dict(color="green", size=12, symbol="circle")
    ))

    fig.add_trace(go.Scatter(
        x=[df['ball_x'].iloc[-1]], y=[df['ball_y'].iloc[-1]],
        mode="text+markers", text=["End"], textposition="bottom center",
        marker=dict(color="red", size=12, symbol="circle")
    ))

    fig.update_layout(
        xaxis=dict(range=[0, env_width - 1], dtick=1),
        yaxis=dict(range=[env_height, -1], dtick=1),
        width=900,
        height=600,
        margin=dict(l=60, r=60, t=80, b=60),
        coloraxis_colorbar=dict(title="Time Step"),
        plot_bgcolor="#0d1117",
        paper_bgcolor="#0d1117",
        font=dict(color="#e0e0e0"),
        hovermode="closest"
    )

    st.plotly_chart(fig, use_container_width=True)


def render_grid_html(env):
    """
    Renders the game grid as HTML/CSS.
    """
    cell_size = 30
    grid_style = f"""
        display: grid;
        grid-template-columns: repeat({env.width}, {cell_size}px);
        grid-template-rows: repeat({env.height}, {cell_size}px);
        border: 2px solid #333;
        background-color: #0d1117;
        margin: 10px auto;
        width: {env.width * cell_size}px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.5);
        border-radius: 8px;
    """
    
    content_map = {
        'B': '<div class="brick"></div>',
        'o': '<div class="ball"></div>',
        '=': '<div class="paddle"></div>',
        ' ': '<div class="empty"></div>',
    }

    grid_cells = []
    for y in range(env.height):
        for x in range(env.width):
            cell_content = ' '
            if (x, y) in env.bricks: cell_content = 'B'
            if y == env.height - 1 and env.paddle_x <= x < env.paddle_x + env.paddle_width:
                cell_content = '='
            if x == env.ball_x and y == env.ball_y and (x, y) not in env.bricks:
                cell_content = 'o'
            grid_cells.append(content_map[cell_content])

    html_content = f"""
    <style>
        .brick {{ background-color: #F87171; border: 1px solid #B91C1C; border-radius: 4px; box-shadow: 0 2px 4px rgba(0,0,0,0.4);}}
        .ball {{ background-color: #60A5FA; border-radius: 50%; width: 80%; height: 80%; margin: 10%; box-shadow: 0 0 8px #3B82F6;}}
        .paddle {{ background-color: #34D399; border-radius: 4px; box-shadow: 0 -2px 5px rgba(0,0,0,0.5);}}
        .empty {{ background-color: transparent; }}
        .game-grid-container {{ {grid_style} }}
    </style>
    <div class="game-grid-container">
        {''.join(grid_cells)}
    </div>
    """
    return html_content


def step_game():
    if st.session_state.done: return

    env = st.session_state.env
    h_state = hash_state(st.session_state.state)
    
    if h_state in st.session_state.policy:
        action = st.session_state.policy[h_state]
        st.session_state.last_action_source = "Policy (Learned)"
    else:
        action = random.choice(ACTIONS)
        st.session_state.last_action_source = "Random (Exploration)"

    action_map = {0: "Move Left", 1: "Stay", 2: "Move Right"}
    st.session_state.last_action_name = action_map.get(action, "Unknown")

    next_state, reward, done = env.step(action)
    
    st.session_state.state = next_state
    st.session_state.done = done
    st.session_state.total_reward += reward
    st.session_state.last_reward = reward


# --- Streamlit App ---

st.set_page_config(layout="wide", page_title="Breakout MC Policy Visualizer")
st.title("🧱 Monte Carlo Policy Simulator & Analysis")
st.markdown("Select a learned policy file (generated by `analysis.py`) to visualize the agent's behavior and the corresponding trajectory figures.")

# Layout: Policy Selector + Game
col1, col2 = st.columns([1, 2])
selected_file = col1.selectbox("Select Policy File", POLICY_FILES)

if selected_file:
    policy, trajectories, layout_config, description = load_policy_data(selected_file)

    if policy:
        # Initialize environment if needed
        if "env" not in st.session_state or st.session_state.current_policy_file != selected_file:
            st.session_state.current_policy_file = selected_file
            st.session_state.env = BreakoutEnv(layout_config=layout_config)
            st.session_state.state = st.session_state.env.reset()
            st.session_state.done = False
            st.session_state.total_reward = 0.0
            st.session_state.policy = policy
            st.session_state.env_layout = layout_config
            st.session_state.description = description
            st.session_state.last_action_source = "N/A"
            st.session_state.last_action_name = "N/A"
            st.session_state.last_reward = 0.0

        env = st.session_state.env

        # Render grid
        col2.markdown(f"### Current Layout: {description}")
        col2.markdown(render_grid_html(env), unsafe_allow_html=True)

        # Buttons
        button_col1, button_col2 = col2.columns(2)
        with button_col1:
            if st.button("Step ▶️", use_container_width=True, key="step_btn"):
                step_game()
                st.rerun()

        with button_col2:
            if st.button("Reset 🔄", use_container_width=True, key="reset_btn"):
                st.session_state.env = BreakoutEnv(layout_config=st.session_state.env_layout)
                st.session_state.state = st.session_state.env.reset()
                st.session_state.done = False
                st.session_state.total_reward = 0.0
                st.session_state.last_reward = 0.0
                st.session_state.last_action_source = "N/A"
                st.session_state.last_action_name = "N/A"
                st.rerun()

        # Metrics
        st.divider()
        st.markdown("### Simulation Metrics")
        col_info1, col_info2, col_info3 = st.columns(3)
        col_info1.metric(label="Total Reward", value=f"{st.session_state.get('total_reward', 0.0):.1f}")
        col_info2.metric(label="Bricks Remaining", value=len(env.bricks))
        col_info3.metric(
            label="Last Action",
            value=st.session_state.get('last_action_name', 'N/A'),
            delta=st.session_state.get('last_action_source', 'N/A')
        )

        if st.session_state.done:
            st.balloons()
            if not env.bricks:
                st.success(f"🎉 WINNER! All bricks cleared! Final Score: {st.session_state.total_reward:.1f}")
            else:
                st.error("💔 GAME OVER! Ball missed the paddle.")

        # Trajectory Visualization
        st.markdown("---")
        st.markdown("### Found Trajectories (Figures)")

        if trajectories:
            last_traj = trajectories[-1]
            st.info(f"Showing the **final learned trajectory** from Episode {last_traj['episode']} (Bricks Cleared: {last_traj['bricks_cleared']}).")
            plot_trajectory(
                last_traj['trajectory'],
                env.width,
                env.height,
                last_traj['episode'],
                description
            )
        else:
            st.warning("No trajectories found. Please ensure you have run the MC training via `analysis.py`.")