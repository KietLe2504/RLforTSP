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

class TSP_Off_policy_MC():
    def __init__(self,travel_cost,n):
        self.steps=n
        self.cost = [row[:] for row in travel_cost]  # preserve original cost
        self.original_cost = [row[:] for row in travel_cost]  # for episode cost calculation
        self.reward = self.transform_to_reward(travel_cost)
        self.min_reward = min(min(row) for row in self.reward) - 1
        self.start_state=[(0,i) for i in range(n)]
        self.Q=defaultdict(float)
        self.C=defaultdict(float)
        self.optimal_policy=defaultdict(int)
        self.probability=[[1/(n-1) if i!=j else 0 for i in range(n)] for j in range(n) ]
    def transform_to_reward(self, cost_matrix):
        unique_costs = sorted(set(c for row in cost_matrix for c in row))
        cost_to_index = {cost: idx for idx, cost in enumerate(unique_costs)}
        reward_matrix = [[-cost_to_index[c] for c in row] for row in cost_matrix]
        return reward_matrix

    def generate_episodes(self): #follow policy that if fail so begin again
        episode=[]
        start_state=rd.choices(self.start_state)[0]
        state=start_state
        visited=[state[1]]
        
        while True:
            index=state[0]
            action=rd.choices(list(range(self.steps)),weights=self.probability[state[1]])[0]
            new_state=(index+1,action)
            if new_state[1] in visited: #penalty
                reward=self.min_reward
                visited=[]
                new_state=rd.choices(self.start_state)[0]
            elif len(visited+[new_state])==self.steps: #finish
                reward=self.reward[state[1]][action]
                #print(visited+[new_state])
                episode.append((state,action,reward))
                episode.append((new_state,visited[0],self.reward[new_state[1]][visited[0]]))
                break
            else:
                reward=self.reward[state[1]][action]
            visited.append(new_state[1])
            episode.append((state,action,reward))
            state=new_state
        return episode
    def generate_episodes_ver_2(self):
        episode=[]
        state=rd.choice(list(range(self.steps)))
        visited=[state]
        while True:
            action=rd.choices(list(range(self.steps)),weights=self.probability[state])[0]
            new_state=action
            if new_state in visited: #penalty
                reward=self.min_reward
            elif len(visited+[new_state])==self.steps: #finish
                reward=self.reward[state][action]
                episode.append((state,action,reward))
                episode.append((new_state,visited[0],self.reward[new_state][visited[0]]))
                #print(visited+[new_state])
                break
            else:
                reward=self.reward[state][action]
                visited.append(new_state)
            episode.append((state,action,reward))
            state=new_state
        return episode
    def generate_episodes_ver_3(self):
        path=list(range(self.steps))
        rd.shuffle(path)
        #path=[0]+path
        episodes=[]
        for i in range(self.steps-1):
            episodes.append(((i,path[i]),path[i+1],self.reward[path[i]][path[i+1]]))
        i+=1
        episodes.append(((i,path[i]),path[0],self.reward[path[i]][path[0]]))
        return episodes
    def generate_episodes_ver_4(self):
        return

    def update_policy(self, episodes=15, gamma=1.0):
        for ep in range(episodes):
            #print(f"Episode {ep}")
            episode = self.generate_episodes_ver_3()
            #print(episode)
            G = 0
            W = 1
            for state, action, reward in reversed(episode):
                G = gamma * G + reward
                self.C[(state, action)] += W
                self.Q[(state, action)] += W / self.C[(state, action)] * (G - self.Q[(state, action)])
                if math.isnan(self.Q[(state, action)]):
                    print(f"NaN detected at state {state}, action {action}, W={W}, C={self.C[(state, action)]}, G={G}")

                # Filter actions that have been tried at least once
                valid_actions = [a for a in range(self.steps) if self.C[(state, a)] > 0]

                if not valid_actions:
                    best_action = rd.choice(range(self.steps))  # fallback if nothing explored yet
                else:
                    q_values = [self.Q[(state, a)] for a in valid_actions]
                    best_index = np.argmax(q_values)
                    best_action = valid_actions[best_index]


                self.optimal_policy[state] = best_action
                if action != best_action:
                    break
                W /= self.probability[state[1]][action]
        return self.optimal_policy
    def update_policy_ver_2(self,episodes=100,gamma=1):
        path=[0]
        while len(path)<self.steps:
            print(path)
            for ep in range(episodes):
                #print(f"Episode {ep}")
                episode = self.generate_episodes_ver_3()
                G = 0
                W = 1
                for state, action, reward in reversed(episode):
                    G = gamma * G + reward
                    self.C[(state, action)] += W
                    self.Q[(state, action)] += W / self.C[(state, action)] * (G - self.Q[(state, action)])
                    if math.isnan(self.Q[(state, action)]):
                        print(f"NaN detected at state {state}, action {action}, W={W}, C={self.C[(state, action)]}, G={G}")

                    # Filter actions that have been tried at least once
                    valid_actions = [a for a in range(self.steps) if self.C[(state, a)] > 0]

                    if not valid_actions:
                        best_action = rd.choice(range(self.steps))  # fallback if nothing explored yet
                    else:
                        q_values = [self.Q[(state, a)] for a in valid_actions]
                        best_index = np.argmax(q_values)
                        best_action = valid_actions[best_index]


                    self.optimal_policy[state] = best_action
                    if action != best_action:
                        break
                    W /= self.probability[state][action]
            act=self.optimal_policy[path[-1]]
            path+=[act]
            self.probability[state]=np.zeros(self.steps)
            self.probability[state][act]=1
        return self.optimal_policy
    def valid_path(self,path):
        if len(set(path))==self.steps and path[0]==path[-1]:
            return True
        return False
    def caculate_path(self,path):
        cost=0
        for i in range(self.steps):
            cost+=self.original_cost[path[i]][path[i+1]]
        return cost
    def show_ways(self):
        states=self.optimal_policy.keys()
        matrix=[["x" for i in range(self.steps)] for j in range(self.steps)]
        for state in states:
            matrix[state[0]][state[1]]=self.optimal_policy[state]
        for i in range(self.steps):
            if matrix[0][i]=="x":
                continue
            path=[i]
            start=i
            for j in range(self.steps):
                if start=="x":
                    break
                if matrix[j][start]!="x":
                    path+=[matrix[j][start]]
                start=matrix[j][start]
            print(path,self.valid_path(path),self.caculate_path(path))    
        return matrix


        

# Example usage
num_cities, distances = read_tsp_input()

test=TSP_Off_policy_MC(distances,num_cities)
test.update_policy(episodes=500,gamma=2)
print(test.show_ways())

