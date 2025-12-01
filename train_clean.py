"""
Clean Q-Learning Training - Production Ready

Simple, proven approach:
- No reward shaping (removed all complexity)
- Moderate complexity (7 static, 2 dynamic obstacles)
- Higher learning rate for better learning
- Proven discretized state representation
"""

import numpy as np
from environment.warehouse_env import WarehouseEnv
from agents.q_learning_agent import QLearningAgent
from utils.visualization import plot_training_progress
import os

print("=" * 60)
print("Q-LEARNING TRAINING - PRODUCTION MODEL")
print("=" * 60)
print("Configuration:")
print("  • Grid: 10x10")
print("  • Obstacles: 7 static, 2 dynamic")
print("  • Episodes: 2000")
print("  • Learning rate: 0.1 (higher for better learning)")
print("  • NO reward shaping (simple & reliable)")
print("=" * 60)

# Create environment
env = WarehouseEnv(
    grid_size=10,
    num_static_obstacles=7,
    num_dynamic_obstacles=2,
    render_mode=None
)

# Create agent with optimal hyperparameters
agent = QLearningAgent(
    action_space_size=env.action_space.n,
    learning_rate=0.1,      # Higher for faster learning
    discount_factor=0.95,    # Standard value
    epsilon=1.0,             # Start with full exploration
    epsilon_decay=0.995,     # Gradual decay
    min_epsilon=0.01         # Small epsilon for evaluation
)

# Training metrics
episode_rewards = []
episode_lengths = []
success_count = 0

# Create directories
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

# Training loop
episodes = 2000
print("\nStarting training...")
for episode in range(1, episodes + 1):
    state, _ = env.reset()
    state_key = env.get_state_key()
    
    episode_reward = 0
    steps = 0
    
    done = False
    while not done:
        action = agent.get_action(state_key, training=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        next_state_key = env.get_state_key()
        done = terminated or truncated
        
        agent.update(state_key, action, reward, next_state_key, terminated)
        
        episode_reward += reward
        steps += 1
        state_key = next_state_key
    
    agent.decay_epsilon()
    episode_rewards.append(episode_reward)
    episode_lengths.append(steps)
    
    if terminated:
        success_count += 1
    
    # Progress every 100 episodes
    if episode % 100 == 0:
        avg_reward = np.mean(episode_rewards[-100:])
        avg_length = np.mean(episode_lengths[-100:])
        success_rate = (success_count / episode) * 100
        print(f"Ep {episode:4d}/{episodes} | "
              f"Reward: {avg_reward:7.1f} | "
              f"Steps: {avg_length:5.1f} | "
              f"Success: {success_rate:5.1f}% | "
              f"ε: {agent.epsilon:.3f} | "
              f"States: {len(agent.q_table)}")

env.close()

# Save model
agent.save('models/qlearning_final.pkl')

# Print summary
print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
stats = agent.get_statistics()
print(f"Total States Explored: {stats['num_states']}")
print(f"Total Q-table Updates: {stats['total_updates']:,}")
print(f"Final Epsilon: {stats['current_epsilon']:.3f}")
print(f"Overall Success Rate: {(success_count / episodes) * 100:.1f}%")
print(f"Avg Reward (last 100): {np.mean(episode_rewards[-100:]):.1f}")
print(f"Avg Steps (last 100): {np.mean(episode_lengths[-100:]):.1f}")
print("=" * 60)

# Generate training plot
plot_training_progress(
    episode_rewards, 
    episode_lengths,
    window=100, 
    save_path='results/qlearning_final_progress.png'
)

print("\n✅ Model saved: models/qlearning_final.pkl")
print("📊 Plot saved: results/qlearning_final_progress.png")
print("\n🚀 Test with: python demo.py --agent qlearning --episodes 5")
print("📈 Evaluate: python evaluate.py --agent qlearning --episodes 100 --static-obstacles 7 --dynamic-obstacles 2")
