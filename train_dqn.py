"""
DQN Training Script

Train a Deep Q-Network agent to navigate the warehouse environment.
"""

import numpy as np
import argparse
import os
from environment.warehouse_env import WarehouseEnv
from agents.dqn_agent import DQNAgent
from utils.visualization import plot_training_progress


def train_dqn(episodes=1000, grid_size=10, num_static_obstacles=10,
             num_dynamic_obstacles=3, save_interval=1000, render=False):
    """
    Train DQN agent.
    
    Args:
        episodes: Number of training episodes
        grid_size: Size of the grid
        num_static_obstacles: Number of static obstacles
        num_dynamic_obstacles: Number of dynamic obstacles
        save_interval: Episode interval for saving model
        render: Whether to render during training
    """
    print("=" * 60)
    print("DQN TRAINING")
    print("=" * 60)
    print(f"Episodes: {episodes}")
    print(f"Grid Size: {grid_size}x{grid_size}")
    print(f"Static Obstacles: {num_static_obstacles}")
    print(f"Dynamic Obstacles: {num_dynamic_obstacles}")
    print(f"Learning Rate: 0.001")
    print("=" * 60)
    
    # Create environment
    env = WarehouseEnv(
        grid_size=grid_size,
        num_static_obstacles=num_static_obstacles,
        num_dynamic_obstacles=num_dynamic_obstacles,
        render_mode='human' if render else None
    )
    
    # Calculate state size
    state_size = grid_size * grid_size
    
    # Create agent
    agent = DQNAgent(
        state_size=state_size,
        action_size=env.action_space.n,
        learning_rate=0.001,  # Neural nets need smaller LR than tabular Q-Learning!
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.01,
        buffer_capacity=10000,
        batch_size=64,
        target_update_freq=100
    )
    
    # Training metrics
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Training loop
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        state_vector = env.get_state_vector()
        
        episode_reward = 0
        steps = 0
        
        done = False
        while not done:
            # Select action
            action = agent.get_action(state_vector, training=True)
            
            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            next_state_vector = env.get_state_vector()
            done = terminated or truncated
            
            # Update agent
            agent.update(state_vector, action, reward, next_state_vector, terminated)
            
            episode_reward += reward
            steps += 1
            
            # Render if requested
            if render:
                env.render()
            
            state_vector = next_state_vector
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Record metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        if terminated:  # Goal reached
            success_count += 1
        
        # Print progress
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_length = np.mean(episode_lengths[-50:])
            success_rate = (success_count / episode) * 100
            stats = agent.get_statistics()
            print(f"Episode {episode}/{episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Steps: {avg_length:.1f} | "
                  f"Success: {success_rate:.1f}% | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Avg Loss: {stats['avg_loss']:.4f}")
        
        # Save model periodically
        if episode % save_interval == 0:
            agent.save(f'models/dqn_episode_{episode}.pth')
    
    # Close environment
    env.close()
    
    # Save final model
    agent.save('models/dqn_final.pth')
    
    # Print final statistics
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    stats = agent.get_statistics()
    print(f"Total Updates: {stats['total_updates']}")
    print(f"Final Epsilon: {stats['current_epsilon']:.3f}")
    print(f"Buffer Size: {stats['buffer_size']}")
    print(f"Success Rate: {(success_count / episodes) * 100:.1f}%")
    print(f"Average Reward (last 100): {np.mean(episode_rewards[-100:]):.2f}")
    print(f"Average Steps (last 100): {np.mean(episode_lengths[-100:]):.1f}")
    print("=" * 60)
    
    # Plot training progress
    print("\nGenerating training progress plots...")
    os.makedirs('results', exist_ok=True)
    plot_training_progress(episode_rewards, episode_lengths,
                          window=100, save_path='results/dqn_training_progress.png')
    
    return agent, episode_rewards, episode_lengths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DQN agent')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes')
    parser.add_argument('--grid-size', type=int, default=10, help='Grid size')
    parser.add_argument('--static-obstacles', type=int, default=10, help='Number of static obstacles')
    parser.add_argument('--dynamic-obstacles', type=int, default=3, help='Number of dynamic obstacles')
    parser.add_argument('--save-interval', type=int, default=100, help='Save interval')
    parser.add_argument('--render', action='store_true', help='Render during training')
    
    args = parser.parse_args()
    
    train_dqn(
        episodes=args.episodes,
        grid_size=args.grid_size,
        num_static_obstacles=args.static_obstacles,
        num_dynamic_obstacles=args.dynamic_obstacles,
        save_interval=args.save_interval,
        render=args.render
    )
