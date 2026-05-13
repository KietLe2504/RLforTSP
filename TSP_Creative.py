import numpy as np
from collections import defaultdict
import random as rd
import math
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
class TSP_Solver():
    def __init__(self,travel_cost,n):
        self.steps = n
        self.cost = [row[:] for row in travel_cost]  # preserve original cost
        self.original_cost = [row[:] for row in travel_cost]  # for episode cost calculation
        self.reward = self.transform_to_reward(travel_cost)
        self.min_reward = min(min(row) for row in self.reward) - 1
    def generate_action(self,lst):
        result = {}
        for i, val in enumerate(lst):
            # Sử dụng slicing để tạo danh sách phần tử còn lại
            result[val] = lst[:i] + lst[i+1:]
        return result
    def transform_to_reward(self, cost_matrix):
        unique_costs = sorted(set(c for row in cost_matrix for c in row))
        cost_to_index = {cost: idx for idx, cost in enumerate(unique_costs)}
        reward_matrix = [[-cost_to_index[c] for c in row] for row in cost_matrix]
        return reward_matrix

    def generate_episodes(self,fixer,shuffler):
        rd.shuffle(shuffler)
        path=fixer+shuffler
        episodes=[]
        for i in range(len(path)-1):
            if i != len(path)-2:
                episodes.append((path[i],path[i+1],self.reward[path[i]][path[i+1]]))
            else:
                episodes.append((path[i],path[i+1],self.reward[path[i]][path[i+1]]+self.reward[path[i+1]][path[0]]))
        return episodes
    def update_policy(self, episodes=5, gamma=1.0):
        max_iter = 20
        optimal_cost = float("inf")
        optimal_path = []
        Q = defaultdict(float)
        C = defaultdict(float)
        optimal_policy = defaultdict(int)

        for _ in range(max_iter):
            prob = self.steps - 1
            start = 0
            path = list(range(self.steps))
            self.travel = []

            while len(path) != 0:
                for _ in range(episodes):
                    episode = self.generate_episodes(self.travel, path)
                    G = 0
                    W = 1
                    for state, action, reward in reversed(episode):
                        G = gamma * G + reward
                        C[(state, action)] += W
                        Q[(state, action)] += W / C[(state, action)] * (G - Q[(state, action)])
                        valid_actions = [a for a in path if C[(state, a)] > 0]

                        best_action = (
                            rd.choice(path)
                            if not valid_actions
                            else valid_actions[np.argmax([Q[(state, a)] for a in valid_actions])]
                        )

                        optimal_policy[state] = best_action
                        if action != best_action:
                            break
                        W += prob

                path.remove(start)
                self.travel.append(start)
                start = optimal_policy[start]
                prob -= 1
                C.clear()

            self.travel.append(0)
            cost = self.calculate_cost()
            if cost < optimal_cost:
                optimal_cost = cost
                optimal_path = self.travel.copy()  # Ensure deep copy

            print(cost, self.travel)

        return f"optimal_path: {optimal_path}, cost: {optimal_cost}"

    def calculate_cost(self):
        cost=0
        for i in range(self.steps):
            cost+=self.original_cost[self.travel[i]][self.travel[i+1]]
        return cost
    


# Example usage
num_cities, distances = read_tsp_input()

test=TSP_Solver(distances,num_cities)
print(test.update_policy(episodes=500,gamma=1))
def compute_path_cost(path_string, cost_matrix):
    # Chuyển string thành danh sách số nguyên
    path = list(map(int, path_string.strip().split()))
    
    # Thêm điểm quay về điểm đầu nếu cần (tùy thuộc vào định nghĩa TSP của bạn)
    path.append(path[0])
    
    # Tính tổng chi phí
    total_cost = sum(cost_matrix[path[i]-1][path[i+1]-1] for i in range(len(path) - 1))
    return total_cost
print(compute_path_cost("1 18 8 15 4 29 2 26 7 27 9 12 11 6 23 19 16 21 28 10 24 20 30 3 22 14 13 17 5 25",test.original_cost))
