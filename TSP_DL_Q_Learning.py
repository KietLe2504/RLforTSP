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

class TSPDoubleLearning:
    def __init__(self, travel_cost):
        self.steps = len(travel_cost)
        self.original_cost = [row[:] for row in travel_cost]
        self.reward = self._transform_to_reward(travel_cost)
        self.start_states = [(0, i) for i in range(self.steps)]
        self.min_reward = min(min(row) for row in self.reward) - 1
        self.Q1 = defaultdict(float)
        self.Q2 = defaultdict(float)

    def _transform_to_reward(self, cost_matrix):
        unique_costs = sorted(set(c for row in cost_matrix for c in row))
        cost_to_index = {cost: idx for idx, cost in enumerate(unique_costs)}
        return [[-cost_to_index[c] for c in row] for row in cost_matrix]

    def _select_action(self, state, actions, epsilon):
        """Choose action based on epsilon-greedy strategy over combined Q1 and Q2."""
        actions = list(actions)
        if not actions:
            return None
        if np.random.rand() < epsilon:
            return rd.choice(actions)
        q_values = [self.Q1[(state, a)] + self.Q2[(state, a)] for a in actions]
        return actions[np.argmax(q_values)]

    def _max_Q_other(self, using_Q, evaluating_Q, state, actions):
        """Select action using one Q-function and evaluate using the other."""
        best_action = max(actions, key=lambda a: using_Q[(state, a)])
        return evaluating_Q[(state, best_action)]

    def train(self, alpha=0.5, epsilon=0.1, gamma=0.9, episodes=1000):
        """Run Double Q-learning algorithm."""
        for _ in range(episodes):
            index = 0
            state = rd.choice(self.start_states)
            first_city = state[1]
            actions = set(range(self.steps)) - {first_city}

            while index < self.steps:
                index += 1
                action = self._select_action(state, actions, epsilon) if actions else first_city
                reward = self.reward[state[1]][action]
                next_state = (index, action)
                actions.discard(action)

                if actions:
                    if rd.random() < 0.5:
                        max_q = self._max_Q_other(self.Q1, self.Q2, next_state, actions)
                        self.Q1[(state, action)] += alpha * (reward + gamma * max_q - self.Q1[(state, action)])
                    else:
                        max_q = self._max_Q_other(self.Q2, self.Q1, next_state, actions)
                        self.Q2[(state, action)] += alpha * (reward + gamma * max_q - self.Q2[(state, action)])
                else:
                    target = reward
                    if rd.random() < 0.5:
                        self.Q1[(state, action)] += alpha * (target - self.Q1[(state, action)])
                    else:
                        self.Q2[(state, action)] += alpha * (target - self.Q2[(state, action)])

                state = next_state

    def get_optimal_path(self, start_city=0):
        """Trace optimal path using combined Q1 + Q2."""
        state = (0, start_city)
        path = [start_city]
        visited = {start_city}
        total_cost = 0

        for step in range(1, self.steps):
            actions = [a for a in range(self.steps) if a not in visited]
            if not actions:
                print("Incomplete path.")
                return
            q_scores = [self.Q1[(state, a)] + self.Q2[(state, a)] for a in actions]
            best_action = rd.choice([a for a, q in zip(actions, q_scores) if q == max(q_scores)])
            path.append(best_action)
            visited.add(best_action)
            total_cost += self.original_cost[state[1]][best_action]
            state = (step, best_action)

        # Return to start
        total_cost += self.original_cost[path[-1]][start_city]
        path.append(start_city)

        print("Optimal Path:", " → ".join(map(str, path)))
        print("Total Cost:", total_cost)

num_cities, distances = read_tsp_input()
tsp_solver = TSPDoubleLearning(distances)
tsp_solver.train(alpha=0.2, epsilon=0.1, gamma=0.9, episodes=100)
for start in range(num_cities):
    tsp_solver.get_optimal_path(start_city=start)