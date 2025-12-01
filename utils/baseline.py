import numpy as np
from collections import deque
import time


class DFSPathfinder:
    """
    Depth-First Search pathfinding baseline.
    
    Simple recursive DFS to find a path from start to goal.
    """
    
    def __init__(self, grid_size):
        self.grid_size = grid_size
        self.visited = set()
        self.path = []
    
    def find_path(self, env):
        """
        Find path using DFS.
        
        Args:
            env: Warehouse environment
            
        Returns:
            path: List of positions from start to goal
            steps: Number of steps taken
        """
        start_time = time.time()
        
        # Reset environment to get start and goal
        state, _ = env.reset()
        start = env.agent_pos
        goal = env.goal_pos
        obstacles = env.static_obstacles
        
        # Reset search state
        self.visited = set()
        self.path = []
        
        # Perform DFS
        found = self._dfs(start, goal, obstacles, [start])
        
        elapsed_time = time.time() - start_time
        
        if found:
            return self.path, len(self.path), elapsed_time
        else:
            return [], 0, elapsed_time
    
    def _dfs(self, current, goal, obstacles, path):
        """Recursive DFS helper."""
        if current == goal:
            self.path = path.copy()
            return True
        
        self.visited.add(current)
        
        # Try all four directions
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
        
        for dr, dc in directions:
            next_pos = (current[0] + dr, current[1] + dc)
            
            # Check if valid position
            if (0 <= next_pos[0] < self.grid_size and 
                0 <= next_pos[1] < self.grid_size and
                next_pos not in obstacles and
                next_pos not in self.visited):
                
                if self._dfs(next_pos, goal, obstacles, path + [next_pos]):
                    return True
        
        return False
    
    def get_metrics(self, env, num_episodes=10):
        """
        Get average metrics over multiple episodes.
        
        Args:
            env: Warehouse environment
            num_episodes: Number of episodes to average
            
        Returns:
            Dict with metrics
        """
        total_steps = 0
        total_time = 0
        successes = 0
        
        for _ in range(num_episodes):
            path, steps, elapsed = self.find_path(env)
            if steps > 0:
                total_steps += steps
                total_time += elapsed
                successes += 1
        
        return {
            'avg_steps': total_steps / max(successes, 1),
            'success_rate': (successes / num_episodes) * 100,
            'avg_time': total_time / max(successes, 1),
            'convergence_episodes': num_episodes  # DFS doesn't learn, so it's constant
        }


class BFSPathfinder:
    """
    Breadth-First Search pathfinding baseline.
    
    BFS guarantees shortest path in unweighted grid.
    """
    
    def __init__(self, grid_size):
        self.grid_size = grid_size
    
    def find_path(self, env):
        """
        Find shortest path using BFS.
        
        Args:
            env: Warehouse environment
            
        Returns:
            path: List of positions from start to goal
            steps: Number of steps taken
        """
        start_time = time.time()
        
        # Reset environment to get start and goal
        state, _ = env.reset()
        start = env.agent_pos
        goal = env.goal_pos
        obstacles = env.static_obstacles
        
        # BFS setup
        queue = deque([(start, [start])])
        visited = {start}
        
        while queue:
            current, path = queue.popleft()
            
            if current == goal:
                elapsed_time = time.time() - start_time
                return path, len(path), elapsed_time
            
            # Try all four directions
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            
            for dr, dc in directions:
                next_pos = (current[0] + dr, current[1] + dc)
                
                # Check if valid position
                if (0 <= next_pos[0] < self.grid_size and 
                    0 <= next_pos[1] < self.grid_size and
                    next_pos not in obstacles and
                    next_pos not in visited):
                    
                    visited.add(next_pos)
                    queue.append((next_pos, path + [next_pos]))
        
        elapsed_time = time.time() - start_time
        return [], 0, elapsed_time
    
    def get_metrics(self, env, num_episodes=10):
        """
        Get average metrics over multiple episodes.
        
        Args:
            env: Warehouse environment
            num_episodes: Number of episodes to average
            
        Returns:
            Dict with metrics
        """
        total_steps = 0
        total_time = 0
        successes = 0
        
        for _ in range(num_episodes):
            path, steps, elapsed = self.find_path(env)
            if steps > 0:
                total_steps += steps
                total_time += elapsed
                successes += 1
        
        return {
            'avg_steps': total_steps / max(successes, 1),
            'success_rate': (successes / num_episodes) * 100,
            'avg_time': total_time / max(successes, 1),
            'convergence_episodes': 0  # BFS doesn't need convergence
        }
