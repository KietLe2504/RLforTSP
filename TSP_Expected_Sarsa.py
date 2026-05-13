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

class TSP_Expected_Sarsa:
    def __init__(self, travel_cost, n):
        self.steps = n
        self.cost = [row[:] for row in travel_cost]
        self.original_cost = [row[:] for row in travel_cost]
        self.reward = self.transform_to_reward(travel_cost)
        self.min_reward = min(min(row) for row in self.reward) - 1
        self.start_state = [(0, i) for i in range(n)]
        self.Q = defaultdict(float)

    def transform_to_reward(self, cost_matrix):
        unique_costs = sorted(set(c for row in cost_matrix for c in row))
        cost_to_index = {cost: idx for idx, cost in enumerate(unique_costs)}
        reward_matrix = [[-cost_to_index[c] for c in row] for row in cost_matrix]
        return reward_matrix

    def select_action(self, state, actions, epsilon):
        actions = list(actions)
        if not actions:
            return None
        if np.random.rand() < epsilon:
            return rd.choice(actions)  # Explore
        q_values = [self.Q[(state, a)] for a in actions]
        return actions[np.argmax(q_values)]
    def Expected(self,state,actions):
        return np.average([self.Q[(state,a)] for a in actions])

    def Expected_Sarsa(self, alpha=1, epsilon=1, gamma=0.9, num_episodes=100):
        for i in range(num_episodes):
            #print(f"Episode {i + 1}")
            index = 0
            state = rd.choice(self.start_state)
            first_city = state[1]
            actions = set(range(self.steps))
            actions.discard(state[1])
            while index < self.steps :
                index += 1
                
                if actions:
                    action = self.select_action(state, actions, epsilon)
                    reward = self.reward[state[1]][action]
                else:
                    action = first_city
                    reward = self.reward[state[1]][action]
                next_state = (index, action)
                actions.discard(action)
                if actions:
                    expected=self.Expected(next_state,actions)
                else:
                    expected=0
                self.Q[(state, action)] += alpha * (
                    reward + gamma * expected - self.Q[(state, action)]
                )

                state = next_state
        return
    def get_optimal_path(self, start_city=0):
        state = (0, start_city)
        path = [start_city]
        total_cost = 0
        visited = set(path)

        for step in range(1, self.steps):
            actions = [a for a in range(self.steps) if a not in visited and self.Q[(state,a)] != 0]
            if not actions:
                break
            max_q=max(self.Q[(state,a)] for a in actions)
            action=rd.choice([a for a in actions if self.Q[(state,a)]==max_q])
            total_cost += self.original_cost[state[1]][action]
            visited.add(action)
            path.append(action)
            state = (step, action)

        # Return to start city
        total_cost += self.original_cost[state[1]][start_city]
        path.append(start_city)

        print("Optimal Path:", " → ".join(map(str, path)))
        print("Total Cost:", total_cost)
num_cities, distances = read_tsp_input()
tst = TSP_Expected_Sarsa(distances, num_cities)
tst.Expected_Sarsa(alpha=0.2,epsilon=0.1,gamma=0.8,num_episodes=300)
#print(tst._())
for i in range(tst.steps):
    tst.get_optimal_path(start_city=i)