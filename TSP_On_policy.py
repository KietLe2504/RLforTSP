import numpy as np
from collections import defaultdict
import random as rd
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
class On_policy_TSP():
    def __init__(self, epsilon, travel_cost, n):
        self.steps = n
        self.cost = [row[:] for row in travel_cost]  # preserve original cost
        self.original_cost = [row[:] for row in travel_cost]  # for episode cost calculation
        self.reward = self.transform_to_reward(travel_cost)
        self.min_reward = min(min(row) for row in self.reward) - 1
        self.ep = epsilon
        self.Q = defaultdict(float)
        self.Returns = defaultdict(list)
        self.policy = [[1/(n-1) if i != j else 0 for i in range(n)] for j in range(n)]

    def transform_to_reward(self, cost_matrix):
        unique_costs = sorted(set(c for row in cost_matrix for c in row))
        cost_to_index = {cost: idx for idx, cost in enumerate(unique_costs)}
        reward_matrix = [[-cost_to_index[c] for c in row] for row in cost_matrix]
        return reward_matrix

    def generate_episodes(self):
        episode = []
        state = 0
        visited = [state]
        cost = 0
        while True:
            action = rd.choices(range(self.steps), weights=self.policy[state])[0]
            new_state = action
            if new_state in visited:
                reward = self.min_reward
                visited = [0]
                new_state = 0
                cost = 0
            elif len(visited) + 1 == self.steps:
                reward = self.reward[state][action] + self.reward[new_state][visited[0]]
                cost += self.original_cost[state][action] + self.original_cost[new_state][visited[0]]
                visited.append(new_state)
                print("Tour:", visited)
                episode.append((state, action, reward))
                break
            else:
                reward = self.reward[state][action]
                cost += self.original_cost[state][action]
                visited.append(new_state)
                episode.append((state, action, reward))
                state = new_state
        return episode, cost

    def update_policy(self, episodes=100, gamma=1):
        for ep in range(episodes):
            episode, cost = self.generate_episodes()
            print(f"Episode {ep} with cost {cost}")
            G = 0
            visited = set()
            for state, action, reward in reversed(episode):
                G = gamma * G + reward
                if (state, action) not in visited:
                    visited.add((state, action))
                    self.Returns[(state, action)].append(G)
                    self.Q[(state, action)] = np.mean(self.Returns[(state, action)])
                    valid_actions = [a for a in range(self.steps) if a != state]
                    q_values = [self.Q[(state, a)] for a in valid_actions]
                    best_action = valid_actions[np.argmax(q_values)]
                    for a in range(self.steps):
                        if a != state:
                            if a == best_action:
                                self.policy[state][a] = 1 - self.ep + self.ep / (self.steps - 1)
                            else:
                                self.policy[state][a] = self.ep / (self.steps - 1)
        return self.policy
num_cities, distances = read_tsp_input()
tsp_agent = On_policy_TSP(0.7, distances, num_cities)
tsp_agent.update_policy(episodes=10, gamma=0.9)