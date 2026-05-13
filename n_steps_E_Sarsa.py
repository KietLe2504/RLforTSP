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


class n_steps_E_Sarsa:
    def __init__(self,n,cities,distances):
        self.steps = cities
        self.n=n
        self.cost = [row[:] for row in distances]
        self.original_cost = [row[:] for row in distances]
        self.reward = self.transform_to_reward(distances)
        self.min_reward = 0
        self.Q=defaultdict(float)

    def transform_to_reward(self, cost_matrix):
        unique_costs = sorted(set(c for row in cost_matrix for c in row), reverse=True)
        cost_to_index = {cost: idx for idx, cost in enumerate(unique_costs)}
        reward_matrix = [[cost_to_index[c] for c in row] for row in cost_matrix]
        return reward_matrix
    
    def select_action(self, state, actions, epsilon):
        actions = list(actions)
        if not actions:
            return None
        if np.random.rand() < epsilon:
            return rd.choice(actions)  # Explore
        q_values = [self.Q[(state, a)] for a in actions]
        return actions[np.argmax(q_values)]
    
    def run(self, alpha=1, epsilon=1, gamma=0.9, num_episodes=100):
        for _ in range(num_episodes):
            #print(f"Episode {_ + 1}")
            store=[[0,0,0] for i in range(self.n+1)]
            #Initialize S(0)
            t=0
            state=(0,0)
            store[t][0]=state
            # Choose action and store
            actions = set(range(self.steps))
            actions.discard(state[1])
            
            T=self.steps

            while True:
                if t<T:
                    if actions:
                        action = self.select_action(state, actions, epsilon)
                    else:
                        action = 0
                    store[np.mod(t,self.n+1)][1]= action
                    reward = self.reward[state[1]][action]
                    store[np.mod(t,self.n+1)][2]=reward
                    t+=1
                    next_state=(t,action)
                    store[np.mod(t,self.n+1)][0]=next_state
                    actions.discard(action)
                else:
                    t+=1
                pi=t-self.n
                if pi >= 0:
                    G=sum(np.pow(gamma,j-pi-1)*store[np.mod(j-1,self.n+1)][2] for j in range(pi+1,min(pi+self.n,T)+1))
                    if pi + self.n < T :
                        if actions:
                            V=np.average([self.Q[(store[np.mod(pi+self.n,self.n+1)][0],a)] for a in actions])
                        else:
                            V=0
                        G+= np.pow(gamma,self.n)*V
                    self.Q[(store[np.mod(pi,self.n+1)][0],store[np.mod(pi,self.n+1)][1])]+=alpha*(G-self.Q[(store[np.mod(pi,self.n+1)][0],store[np.mod(pi,self.n+1)][1])])
                state=next_state
                if pi == T-1:
                    break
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

# 🚀 Run the TSP SARSA
num_cities, distances = read_tsp_input()
tst = n_steps_E_Sarsa(2, num_cities,distances)
tst.run(alpha=0.4,epsilon=0.1,gamma=0.8,num_episodes=20000)
tst.get_optimal_path()

    

        


                        

                    



            


    