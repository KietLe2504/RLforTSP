import random as rd
import numpy as np
from collections import defaultdict

def read_tsp_input():
    print("Enter number of cities:")
    n = int(input())

    print("Enter the distance matrix row by row (space-separated):")
    distance_matrix = []
    for i in range(n):
        row = list(map(int, input().split()))
        if len(row) != n:
            raise ValueError(f"Row {i+1} must have {n} elements.")
        distance_matrix.append(row)

    return n, distance_matrix


class n_steps_Off_policy:
    def __init__(self, n, cities, distances):
        self.steps = cities
        self.n = n
        self.cost = [row[:] for row in distances]
        self.original_cost = [row[:] for row in distances]
        self.reward = self.transform_to_reward(distances)
        self.min_reward = 0
        self.Q = defaultdict(float)

    def transform_to_reward(self, cost_matrix):
        """Convert cost matrix to reward matrix (higher cost = lower reward)"""
        unique_costs = sorted(set(c for row in cost_matrix for c in row), reverse=True)
        cost_to_index = {cost: idx for idx, cost in enumerate(unique_costs)}
        reward_matrix = [[cost_to_index[c] for c in row] for row in cost_matrix]
        return reward_matrix
    
    def select_action(self, state, actions, epsilon):
        """Epsilon-greedy action selection with importance weights"""
        actions = list(actions)
        if not actions:
            return None
        action=rd.choice(actions)
        for a in actions:
            if self.Q[(state,a)] > self.Q[(state,action)]:
                return action, 0
        return action, len(actions)
    
    def is_greedy_action(self, state, action, actions):
        """Check if action is greedy given current Q-values"""
        best_q = max(self.Q[(state, a)] for a in actions)
        return self.Q[(state, action)] == best_q
    
    def run(self, alpha=1, epsilon=1, gamma=0.9, num_episodes=100):
        """Original n-step off-policy method"""
        for episode in range(num_episodes):
            store = [[0, 0, 0, 0] for i in range(self.n + 1)]
            
            # Initialize S(0)
            t = 0
            state = (0, 0)
            store[t][0] = state
            
            # Choose action and store
            actions = set(range(self.steps))
            actions.discard(state[1])
            action, p = self.select_action(state, actions, epsilon)
            store[t][1] = action
            store[t][3] = p
            T = self.steps

            while True:
                if t < T:
                    reward = self.reward[state[1]][action]
                    store[np.mod(t, self.n + 1)][2] = reward
                    t += 1
                    next_state = (t, action)
                    store[np.mod(t, self.n + 1)][0] = next_state
                    actions.discard(action)
                    
                    if actions:
                        next_action, p = self.select_action(next_state, actions, epsilon)
                    else:
                        next_action = 0
                        p = 1
                    store[np.mod(t, self.n + 1)][1] = next_action
                    store[np.mod(t, self.n + 1)][3] = p
                else:
                    t += 1
                
                pi = t - self.n
                if pi >= 0:
                    # Calculate importance sampling ratio
                    p_product = np.prod([store[np.mod(j, self.n + 1)][3] 
                                       for j in range(pi + 1, min(pi + self.n, T - 1) + 1)])
                    
                    # Calculate n-step return
                    G = sum(np.pow(gamma, j - pi - 1) * store[np.mod(j - 1, self.n + 1)][2] 
                           for j in range(pi + 1, min(pi + self.n, T) + 1))
                    
                    if pi + self.n < T:
                        G += np.pow(gamma, self.n) * self.Q[(store[np.mod(pi + self.n, self.n + 1)][0],
                                                            store[np.mod(pi + self.n, self.n + 1)][1])]
                    
                    # Update Q-value
                    state_action = (store[np.mod(pi, self.n + 1)][0], store[np.mod(pi, self.n + 1)][1])
                    self.Q[state_action] += alpha * p_product * (G - self.Q[state_action])
                
                state = next_state
                action = next_action
                if pi == T - 1:
                    break

    def run_per_decision_methods(self, alpha=1, epsilon=1, gamma=0.9, num_episodes=100):
        """Per-decision importance sampling method"""
        for episode in range(num_episodes):
            store = [[0, 0, 0, 0] for i in range(self.n + 1)]
            
            # Initialize S(0)
            t = 0
            state = (0, 0)
            store[t][0] = state
            
            # Choose action and store
            actions = set(range(self.steps))
            actions.discard(state[1])
            action, p = self.select_action(state, actions, epsilon)
            store[t][1] = action
            store[t][3] = p
            T = self.steps

            while True:
                if t < T:
                    reward = self.reward[state[1]][action]
                    store[np.mod(t, self.n + 1)][2] = reward
                    t += 1
                    next_state = (t, action)
                    store[np.mod(t, self.n + 1)][0] = next_state
                    actions.discard(action)
                    
                    if actions:
                        next_action, p = self.select_action(next_state, actions, epsilon)
                    else:
                        next_action = 0
                        p = 1
                    store[np.mod(t, self.n + 1)][1] = next_action
                    store[np.mod(t, self.n + 1)][3] = p
                else:
                    t += 1
                
                pi = t - self.n
                if pi >= 0:
                    # Fixed: Proper indexing for per-decision method
                    end_idx = min(pi + self.n, T)
                    if end_idx <= T:
                        G = self.Q[(store[np.mod(end_idx, self.n + 1)][0], 
                                   store[np.mod(end_idx, self.n + 1)][1])]
                    else:
                        G = 0
                    
                    # Backward pass for per-decision importance sampling
                    for j in reversed(range(pi + 1, min(pi + self.n, T))):
                        w = store[np.mod(j, self.n + 1)][3]
                        reward_j = store[np.mod(j - 1, self.n + 1)][2]
                        state_action_j = (store[np.mod(j, self.n + 1)][0], store[np.mod(j, self.n + 1)][1])
                        
                        G = w * (reward_j + gamma * G) + (1 - w) * self.Q[state_action_j]
                        self.Q[state_action_j] += alpha * (G - self.Q[state_action_j])
                
                state = next_state
                action = next_action
                if pi == T - 1:
                    break

    def get_optimal_path(self, start_city=0):
        """Extract optimal path from learned Q-values"""
        state = (0, start_city)
        path = [start_city]
        total_cost = 0
        visited = set(path)

        for step in range(1, self.steps):
            actions = [a for a in range(self.steps) if a not in visited]
            if not actions:
                print('The path is not complete')
                return None, None
            
            # Find actions with Q-values (learned actions)
            learned_actions = [a for a in actions if self.Q[(state, a)] != 0]
            
            if learned_actions:
                max_q = max(self.Q[(state, a)] for a in learned_actions)
                best_actions = [a for a in learned_actions if self.Q[(state, a)] == max_q]
                action = rd.choice(best_actions)
            else:
                # Fallback: choose randomly from unvisited cities
                action = rd.choice(actions)
            
            total_cost += self.original_cost[state[1]][action]
            visited.add(action)
            path.append(action)
            state = (step, action)

        # Return to start city
        total_cost += self.original_cost[state[1]][start_city]
        path.append(start_city)

        return path, total_cost

    def print_optimal_path(self, start_city=0):
        """Print the optimal path found"""
        path, total_cost = self.get_optimal_path(start_city)
        if path is not None:
            print("Optimal Path:", " → ".join(map(str, path)))
            print("Total Cost:", total_cost)
        else:
            print("Failed to find complete path")


# Example usage with sample data (uncomment to test)

num_cities, distances = read_tsp_input()
tst = n_steps_Off_policy(2, num_cities, distances)
tst.run_per_decision_methods(alpha=0.5, epsilon=0.1, gamma=0.9, num_episodes=5000)
tst.print_optimal_path()
