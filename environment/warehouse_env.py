import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import random


class WarehouseEnv(gym.Env):
    """
    Custom Warehouse Environment for RL pathfinding.
    
    The agent must navigate from a start position to a goal position in a grid world
    while avoiding static and dynamic obstacles.
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}
    
    # Actions
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4
    
    def __init__(self, grid_size=10, num_static_obstacles=10, num_dynamic_obstacles=3, 
                 render_mode=None, random_goal=True):
        super(WarehouseEnv, self).__init__()
        
        self.grid_size = grid_size
        self.num_static_obstacles = num_static_obstacles
        self.num_dynamic_obstacles = num_dynamic_obstacles
        self.random_goal = random_goal
        self.render_mode = render_mode
        
        # Action space: 5 discrete actions (up, down, left, right, stay)
        self.action_space = spaces.Discrete(5)
        
        # Observation space: grid with values representing different entities
        # 0: empty, 1: static obstacle, 2: dynamic obstacle, 3: agent, 4: goal
        self.observation_space = spaces.Box(
            low=0, high=4, shape=(grid_size, grid_size), dtype=np.int32
        )
        
        # Reward parameters
        self.GOAL_REWARD = 100
        self.TIMESTEP_PENALTY = -1
        self.COLLISION_PENALTY = -50
        self.INVALID_MOVE_PENALTY = -10
        self.same_pos = 0
        self.PROGRESS_REWARD = 0  # Reduced from 2.0 - less aggressive
        self.REGRESS_PENALTY = 0  # Reduced from -2.0 - less aggressive
        
        # State variables
        self.agent_pos = None
        self.goal_pos = None
        self.static_obstacles = set()
        self.dynamic_obstacles = []
        self.grid = None
        self.steps = 0
        self.max_steps = grid_size * grid_size * 2
        self.prev_distance = None  # Track distance for reward shaping
        
        # Visualization
        self.fig = None
        self.ax = None
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        self.steps = 0
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        
        # Generate static obstacles
        self.static_obstacles = set()
        while len(self.static_obstacles) < self.num_static_obstacles:
            pos = (random.randint(0, self.grid_size - 1), 
                   random.randint(0, self.grid_size - 1))
            self.static_obstacles.add(pos)
        
        # Place agent at random position (not on obstacle)
        while True:
            self.agent_pos = (random.randint(0, self.grid_size - 1), 
                            random.randint(0, self.grid_size - 1))
            if self.agent_pos not in self.static_obstacles:
                break
        
        # Place goal at random position (not on obstacle or agent)
        if self.random_goal:
            while True:
                self.goal_pos = (random.randint(0, self.grid_size - 1), 
                               random.randint(0, self.grid_size - 1))
                if (self.goal_pos not in self.static_obstacles and 
                    self.goal_pos != self.agent_pos):
                    break
        else:
            # Fixed goal at bottom-right corner if not random
            self.goal_pos = (self.grid_size - 1, self.grid_size - 1)
            if self.goal_pos in self.static_obstacles:
                self.static_obstacles.remove(self.goal_pos)
        
        # Generate dynamic obstacles
        self.dynamic_obstacles = []
        for _ in range(self.num_dynamic_obstacles):
            while True:
                pos = (random.randint(0, self.grid_size - 1), 
                      random.randint(0, self.grid_size - 1))
                if (pos not in self.static_obstacles and 
                    pos != self.agent_pos and 
                    pos != self.goal_pos):
                    direction = random.choice([self.UP, self.DOWN, self.LEFT, self.RIGHT])
                    self.dynamic_obstacles.append({'pos': pos, 'dir': direction})
                    break
        
        self._update_grid()
        
        # Initialize distance for reward shaping
        self.prev_distance = abs(self.goal_pos[0] - self.agent_pos[0]) + abs(self.goal_pos[1] - self.agent_pos[1])
        
        return self.grid.copy(), {}
    
    def _update_grid(self):
        """Update the grid representation with current positions."""
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        
        # Place static obstacles
        for obs in self.static_obstacles:
            self.grid[obs[0], obs[1]] = 1
        
        # Place dynamic obstacles
        for dyn_obs in self.dynamic_obstacles:
            pos = dyn_obs['pos']
            self.grid[pos[0], pos[1]] = 2
        
        # Place goal
        self.grid[self.goal_pos[0], self.goal_pos[1]] = 4
        
        # Place agent (overwrites if on goal)
        self.grid[self.agent_pos[0], self.agent_pos[1]] = 3
    
    def _move_dynamic_obstacles(self):
        """Move dynamic obstacles randomly."""
        for dyn_obs in self.dynamic_obstacles:
            old_pos = dyn_obs['pos']
            
            # Randomly change direction sometimes
            if random.random() < 0.3:
                dyn_obs['dir'] = random.choice([self.UP, self.DOWN, self.LEFT, self.RIGHT])
            
            # Calculate new position
            new_pos = self._get_new_position(old_pos, dyn_obs['dir'])
            
            # Check if new position is valid (not obstacle or out of bounds)
            if self._is_valid_position(new_pos) and new_pos not in self.static_obstacles:
                dyn_obs['pos'] = new_pos
            else:
                # Bounce back - change direction
                dyn_obs['dir'] = random.choice([self.UP, self.DOWN, self.LEFT, self.RIGHT])
    
    def _get_new_position(self, pos, action):
        """Calculate new position based on action."""
        row, col = pos
        
        if action == self.UP:
            row = max(0, row - 1)
        elif action == self.DOWN:
            row = min(self.grid_size - 1, row + 1)
        elif action == self.LEFT:
            col = max(0, col - 1)
        elif action == self.RIGHT:
            col = min(self.grid_size - 1, col + 1)
        # STAY: no change
        
        return (row, col)
    
    def _is_valid_position(self, pos):
        """Check if position is within grid bounds."""
        row, col = pos
        return 0 <= row < self.grid_size and 0 <= col < self.grid_size
    
    def step(self, action):
        self.steps += 1
        
        # Calculate new agent position
        new_pos = self._get_new_position(self.agent_pos, action)
        
        reward = self.TIMESTEP_PENALTY
        terminated = False
        truncated = False
        
        # Check if action leads to same position (invalid move or STAY at boundary)
        if new_pos == self.agent_pos and action != self.STAY:
            reward += self.INVALID_MOVE_PENALTY
        
        # if new_pos == self.agent_pos:
        #     reward += self.same_pos

        # Check collision with static obstacles
        if new_pos in self.static_obstacles:
            reward += self.COLLISION_PENALTY
            # Agent stays in place after collision
            new_pos = self.agent_pos
        else:
            # Check collision with dynamic obstacles
            for dyn_obs in self.dynamic_obstacles:
                if new_pos == dyn_obs['pos']:
                    reward += self.COLLISION_PENALTY
                    # Agent stays in place after collision
                    new_pos = self.agent_pos
                    break
            else:
                # No collision, update agent position
                self.agent_pos = new_pos
        
        # Check if goal reached
        if self.agent_pos == self.goal_pos:
            reward += self.GOAL_REWARD
            terminated = True
        else:
            # Reward shaping: encourage moving toward goal
            current_distance = abs(self.goal_pos[0] - self.agent_pos[0]) + abs(self.goal_pos[1] - self.agent_pos[1])
            if current_distance < self.prev_distance:
                reward += self.PROGRESS_REWARD  # Moving closer to goal
            elif current_distance > self.prev_distance:
                reward += self.REGRESS_PENALTY  # Moving away from goal
            self.prev_distance = current_distance
        
        # Move dynamic obstacles
        self._move_dynamic_obstacles()
        
        # Check if max steps exceeded
        if self.steps >= self.max_steps:
            truncated = True
        
        # Update grid
        self._update_grid()
        
        info = {
            'steps': self.steps,
            'agent_pos': self.agent_pos,
            'goal_pos': self.goal_pos
        }
        
        return self.grid.copy(), reward, terminated, truncated, info
    
    def render(self):
        if self.render_mode == 'human':
            if self.fig is None:
                self.fig, self.ax = plt.subplots(figsize=(8, 8))
                plt.ion()
            
            self.ax.clear()
            self.ax.set_xlim(0, self.grid_size)
            self.ax.set_ylim(0, self.grid_size)
            self.ax.set_aspect('equal')
            self.ax.set_xticks(range(self.grid_size + 1))
            self.ax.set_yticks(range(self.grid_size + 1))
            self.ax.grid(True, linewidth=0.5, alpha=0.5)
            self.ax.set_title(f'Warehouse Robot - Step {self.steps}', fontsize=14, fontweight='bold')
            
            # Draw grid cells
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    # Note: matplotlib uses (x, y) where x is column, y is row
                    # We need to flip for proper visualization
                    if self.grid[i, j] == 1:  # Static obstacle
                        rect = Rectangle((j, self.grid_size - i - 1), 1, 1, 
                                       facecolor='gray', edgecolor='black', linewidth=0.5)
                        self.ax.add_patch(rect)
                    elif self.grid[i, j] == 2:  # Dynamic obstacle
                        rect = Rectangle((j, self.grid_size - i - 1), 1, 1, 
                                       facecolor='orange', edgecolor='black', linewidth=0.5)
                        self.ax.add_patch(rect)
                    elif self.grid[i, j] == 4:  # Goal
                        rect = Rectangle((j, self.grid_size - i - 1), 1, 1, 
                                       facecolor='green', edgecolor='black', linewidth=0.5)
                        self.ax.add_patch(rect)
                    elif self.grid[i, j] == 3:  # Agent
                        rect = Rectangle((j, self.grid_size - i - 1), 1, 1, 
                                       facecolor='blue', edgecolor='black', linewidth=2)
                        self.ax.add_patch(rect)
            
            # Add legend
            legend_elements = [
                Rectangle((0, 0), 1, 1, facecolor='blue', edgecolor='black', label='Agent'),
                Rectangle((0, 0), 1, 1, facecolor='green', edgecolor='black', label='Goal'),
                Rectangle((0, 0), 1, 1, facecolor='gray', edgecolor='black', label='Static Obstacle'),
                Rectangle((0, 0), 1, 1, facecolor='orange', edgecolor='black', label='Dynamic Obstacle')
            ]
            self.ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1))
            
            plt.tight_layout()
            plt.draw()
            plt.pause(0.01)
            
            # Ensure figure is displayed and brought to front
            if hasattr(self.fig.canvas.manager, 'window'):
                try:
                    self.fig.canvas.manager.window.attributes('-topmost', 1)
                    self.fig.canvas.manager.window.attributes('-topmost', 0)
                except:
                    pass
            self.fig.canvas.flush_events()
            
        return None
    
    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
    
    def get_state_key(self):
        """Get a hashable representation of the current state for Q-learning."""
        # Use discretized relative goal direction to reduce state space
        # Instead of exact distances, use directional bins: -1 (up/left), 0 (same), +1 (down/right)
        delta_row = self.goal_pos[0] - self.agent_pos[0]
        delta_col = self.goal_pos[1] - self.agent_pos[1]
        
        # Discretize into direction bins
        dir_row = 1 if delta_row > 0 else (-1 if delta_row < 0 else 0)
        dir_col = 1 if delta_col > 0 else (-1 if delta_col < 0 else 0)
        
        # State: position + discretized goal direction
        return (self.agent_pos, (dir_row, dir_col))
    
    def get_state_vector(self):
        """Get a flattened state vector for DQN."""
        return self.grid.flatten()
