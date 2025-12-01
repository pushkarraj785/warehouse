"""
Demo Script

Run live demonstration of trained agent.
"""

import argparse
import time
from environment.warehouse_env import WarehouseEnv
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent
import matplotlib.pyplot as plt


def demo(agent_type='qlearning', model_path=None, grid_size=10,
         num_static_obstacles=10, num_dynamic_obstacles=3, num_episodes=5):
    """
    Demonstrate trained agent.
    
    Args:
        agent_type: Type of agent ('qlearning' or 'dqn')
        model_path: Path to trained model
        grid_size: Size of the grid
        num_static_obstacles: Number of static obstacles
        num_dynamic_obstacles: Number of dynamic obstacles
        num_episodes: Number of episodes to demonstrate
    """
    print("=" * 60)
    print("WAREHOUSE ROBOT DEMONSTRATION")
    print("=" * 60)
    
    # Create environment with rendering
    env = WarehouseEnv(
        grid_size=grid_size,
        num_static_obstacles=num_static_obstacles,
        num_dynamic_obstacles=num_dynamic_obstacles,
        render_mode='human'
    )
    
    # Load agent
    print(f"\nLoading {agent_type.upper()} agent...")
    if agent_type == 'qlearning':
        agent = QLearningAgent(action_space_size=env.action_space.n)
        if model_path is None:
            model_path = 'models/qlearning_final.pkl'
        agent.load(model_path)
    else:  # dqn
        state_size = grid_size * grid_size
        agent = DQNAgent(state_size=state_size, action_size=env.action_space.n)
        if model_path is None:
            model_path = 'models/dqn_final.pth'
        agent.load(model_path)
    
    print(f"Model loaded from {model_path}")
    print("\nStarting demonstration...")
    print("Close the plot window to end the episode.\n")
    
    # Run demonstration episodes
    for episode in range(1, num_episodes + 1):
        print(f"\n--- Episode {episode}/{num_episodes} ---")
        
        state, _ = env.reset()
        
        if agent_type == 'qlearning':
            state_rep = env.get_state_key()
        else:
            state_rep = env.get_state_vector()
        
        episode_reward = 0
        steps = 0
        max_steps = 200
        
        # Initial render
        env.render()
        time.sleep(0.5)
        
        done = False
        while not done and steps < max_steps:
            # Select action (greedy)
            action = agent.get_action(state_rep, training=False)
            
            # Action names for display
            action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'STAY']
            print(f"Step {steps + 1}: Action = {action_names[action]}", end=' ')
            
            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            
            if agent_type == 'qlearning':
                state_rep = env.get_state_key()
            else:
                state_rep = env.get_state_vector()
            
            episode_reward += reward
            steps += 1
            done = terminated or truncated
            
            print(f"| Reward: {reward:+.1f} | Total: {episode_reward:+.1f}")
            
            # Render
            env.render()
            time.sleep(0.1)  # Pause for visualization
            
            if terminated:
                print("✓ GOAL REACHED!")
                break
        
        if not terminated and steps >= max_steps:
            print("✗ Max steps reached")
        
        print(f"Episode Summary: {steps} steps, Total Reward: {episode_reward:.1f}")
        
        # Pause between episodes
        if episode < num_episodes:
            input("\nPress Enter to continue to next episode...")
    
    env.close()
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Demonstrate trained agent')
    parser.add_argument('--agent', type=str, default='qlearning',
                       choices=['qlearning', 'dqn'], help='Agent type')
    parser.add_argument('--model', type=str, default=None, help='Path to trained model')
    parser.add_argument('--grid-size', type=int, default=10, help='Grid size')
    parser.add_argument('--static-obstacles', type=int, default=10, help='Number of static obstacles')
    parser.add_argument('--dynamic-obstacles', type=int, default=3, help='Number of dynamic obstacles')
    parser.add_argument('--episodes', type=int, default=5, help='Number of demonstration episodes')
    
    args = parser.parse_args()
    
    demo(
        agent_type=args.agent,
        model_path=args.model,
        grid_size=args.grid_size,
        num_static_obstacles=args.static_obstacles,
        num_dynamic_obstacles=args.dynamic_obstacles,
        num_episodes=args.episodes
    )
