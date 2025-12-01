import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation
import os


def plot_training_progress(rewards, episode_lengths, window=100, save_path=None):
    """
    Plot training progress showing rewards and episode lengths.
    
    Args:
        rewards: List of episode rewards
        episode_lengths: List of episode lengths
        window: Window size for moving average
        save_path: Optional path to save the figure
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    episodes = range(1, len(rewards) + 1)
    
    # Plot rewards
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Reward')
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window, len(rewards) + 1), moving_avg, 
                color='red', linewidth=2, label=f'{window}-Episode Moving Average')
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Training Rewards Over Time', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot episode lengths
    ax2.plot(episodes, episode_lengths, alpha=0.3, color='green', label='Episode Length')
    if len(episode_lengths) >= window:
        moving_avg = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        ax2.plot(range(window, len(episode_lengths) + 1), moving_avg,
                color='red', linewidth=2, label=f'{window}-Episode Moving Average')
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Steps to Goal', fontsize=12)
    ax2.set_title('Episode Lengths Over Time', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training progress plot saved to {save_path}")
    
    plt.show()


def plot_q_value_heatmap(agent, env, save_path=None):
    """
    Plot heatmap of Q-values across the grid.
    
    Args:
        agent: Trained Q-learning agent
        env: Warehouse environment
        save_path: Optional path to save the figure
    """
    grid_size = env.grid_size
    value_grid = np.zeros((grid_size, grid_size))
    
    # Calculate value for each position (assuming simple state representation)
    for i in range(grid_size):
        for j in range(grid_size):
            state = (i, j)
            if hasattr(agent, 'get_value'):
                value_grid[i, j] = agent.get_value(state)
            else:
                # For DQN, we'd need to construct the state differently
                value_grid[i, j] = 0
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(value_grid, annot=True, fmt='.1f', cmap='RdYlGn', 
                ax=ax, cbar_kws={'label': 'State Value'})
    
    ax.set_title('Q-Value Heatmap Across Grid', fontsize=14, fontweight='bold')
    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)
    
    # Mark goal position
    if hasattr(env, 'goal_pos'):
        goal_row, goal_col = env.goal_pos
        ax.add_patch(Rectangle((goal_col, goal_row), 1, 1, fill=False, 
                              edgecolor='blue', linewidth=3, label='Goal'))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Q-value heatmap saved to {save_path}")
    
    plt.show()


def render_episode(env, agent, max_steps=200, save_path=None, training=False):
    """
    Render a single episode with the agent.
    
    Args:
        env: Warehouse environment
        agent: Trained agent
        max_steps: Maximum steps per episode
        save_path: Optional path to save animation
        training: Whether to use training mode
        
    Returns:
        Total reward, number of steps
    """
    state, _ = env.reset()
    total_reward = 0
    steps = 0
    
    frames = []
    
    for step in range(max_steps):
        # Get state representation for agent
        if hasattr(env, 'get_state_key'):
            agent_state = env.get_state_key()
        else:
            agent_state = env.get_state_vector()
        
        # Select action
        action = agent.get_action(agent_state, training=training)
        
        # Take step
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        # Render
        if env.render_mode == 'human':
            env.render()
        
        # Store frame for animation
        if save_path:
            frames.append(env.grid.copy())
        
        if terminated or truncated:
            break
        
        state = next_state
    
    print(f"Episode finished: Steps={steps}, Total Reward={total_reward:.2f}")
    
    # Save animation if requested
    if save_path and frames:
        _save_animation(frames, env, save_path)
    
    return total_reward, steps


def _save_animation(frames, env, save_path):
    """Save episode as animated GIF."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    def update(frame_num):
        ax.clear()
        grid = frames[frame_num]
        grid_size = env.grid_size
        
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)
        ax.set_aspect('equal')
        ax.set_title(f'Step {frame_num + 1}/{len(frames)}', fontsize=14, fontweight='bold')
        ax.grid(True, linewidth=0.5, alpha=0.5)
        
        for i in range(grid_size):
            for j in range(grid_size):
                if grid[i, j] == 1:  # Static obstacle
                    rect = Rectangle((j, grid_size - i - 1), 1, 1, 
                                   facecolor='gray', edgecolor='black')
                    ax.add_patch(rect)
                elif grid[i, j] == 2:  # Dynamic obstacle
                    rect = Rectangle((j, grid_size - i - 1), 1, 1, 
                                   facecolor='orange', edgecolor='black')
                    ax.add_patch(rect)
                elif grid[i, j] == 4:  # Goal
                    rect = Rectangle((j, grid_size - i - 1), 1, 1, 
                                   facecolor='green', edgecolor='black')
                    ax.add_patch(rect)
                elif grid[i, j] == 3:  # Agent
                    rect = Rectangle((j, grid_size - i - 1), 1, 1, 
                                   facecolor='blue', edgecolor='black', linewidth=2)
                    ax.add_patch(rect)
    
    anim = FuncAnimation(fig, update, frames=len(frames), interval=200, repeat=True)
    anim.save(save_path, writer='pillow', fps=5)
    plt.close()
    print(f"Animation saved to {save_path}")


def plot_comparison(rl_metrics, baseline_metrics, save_path=None):
    """
    Plot comparison between RL agent and baseline.
    
    Args:
        rl_metrics: Dict with RL agent metrics (avg_steps, success_rate, convergence_time)
        baseline_metrics: Dict with baseline metrics
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics = ['avg_steps', 'success_rate', 'convergence_episodes']
    titles = ['Average Steps to Goal', 'Success Rate (%)', 'Convergence Episodes']
    colors = ['#3498db', '#e74c3c']
    
    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]
        
        rl_value = rl_metrics.get(metric, 0)
        baseline_value = baseline_metrics.get(metric, 0)
        
        bars = ax.bar(['RL Agent', 'DFS Baseline'], 
                     [rl_value, baseline_value],
                     color=colors)
        
        ax.set_ylabel(title, fontsize=12)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Calculate improvement for convergence
        if idx == 2 and baseline_value > 0:
            improvement = ((baseline_value - rl_value) / baseline_value) * 100
            ax.text(0.5, 0.95, f'{improvement:.1f}% faster', 
                   transform=ax.transAxes, ha='center', va='top',
                   fontsize=11, color='green', fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.suptitle('RL Agent vs. DFS Baseline Comparison', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    
    plt.show()
