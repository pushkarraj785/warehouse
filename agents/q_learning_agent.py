import numpy as np
import pickle
from collections import defaultdict


class QLearningAgent:
    """
    Q-Learning agent using tabular Q-values.
    
    Implements the Bellman equation:
    Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
    """
    
    def __init__(self, action_space_size, learning_rate=0.01, discount_factor=0.95,
                 epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01):
        """
        Initialize Q-Learning agent.
        
        Args:
            action_space_size: Number of possible actions
            learning_rate: Learning rate (α) - reduced to 0.01 for stability
            discount_factor: Discount factor (γ)
            epsilon: Initial exploration rate
            epsilon_decay: Rate of epsilon decay
            min_epsilon: Minimum epsilon value
        """
        self.action_space_size = action_space_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Q-table: dict of (state, action) -> Q-value
        self.q_table = defaultdict(lambda: np.zeros(action_space_size))
        
        # Statistics
        self.total_updates = 0
        
    def get_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state (hashable)
            training: If True, use epsilon-greedy; if False, use greedy
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(0, self.action_space_size)
        else:
            # Exploit: best action based on Q-values
            q_values = self.q_table[state]
            # Break ties randomly
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return np.random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, done):
        """
        Update Q-values using the Bellman equation.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        current_q = self.q_table[state][action]
        
        if done:
            # No future reward if episode is done
            target_q = reward
        else:
            # Calculate target using Bellman equation
            max_next_q = np.max(self.q_table[next_state])
            target_q = reward + self.discount_factor * max_next_q
        
        # Update Q-value
        self.q_table[state][action] = current_q + self.learning_rate * (target_q - current_q)
        
        self.total_updates += 1
    
    def decay_epsilon(self):
        """Decay epsilon for exploration-exploitation balance."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
    
    def get_q_values(self, state):
        """Get Q-values for a given state."""
        return self.q_table[state]
    
    def get_value(self, state):
        """Get the value of a state (max Q-value)."""
        return np.max(self.q_table[state])
    
    def get_policy(self, state):
        """Get the best action for a state."""
        q_values = self.q_table[state]
        max_q = np.max(q_values)
        best_actions = np.where(q_values == max_q)[0]
        return np.random.choice(best_actions)
    
    def save(self, filepath):
        """Save Q-table to file."""
        data = {
            'q_table': dict(self.q_table),
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'epsilon': self.epsilon,
            'epsilon_decay': self.epsilon_decay,
            'min_epsilon': self.min_epsilon,
            'total_updates': self.total_updates
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Q-table saved to {filepath}")
    
    def load(self, filepath):
        """Load Q-table from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.q_table = defaultdict(lambda: np.zeros(self.action_space_size), data['q_table'])
        self.learning_rate = data['learning_rate']
        self.discount_factor = data['discount_factor']
        self.epsilon = data['epsilon']
        self.epsilon_decay = data['epsilon_decay']
        self.min_epsilon = data['min_epsilon']
        self.total_updates = data['total_updates']
        
        print(f"Q-table loaded from {filepath}")
    
    def get_statistics(self):
        """Get agent statistics."""
        return {
            'num_states': len(self.q_table),
            'total_updates': self.total_updates,
            'current_epsilon': self.epsilon,
            'learning_rate': self.learning_rate
        }
