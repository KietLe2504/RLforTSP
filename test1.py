from ortools.constraint_solver import pywrapcp, routing_enums_pb2

def solve_tsp(distance_matrix):
    # Create the routing index manager
    manager = pywrapcp.RoutingIndexManager(len(distance_matrix), 1, 0)

    # Create Routing Model
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        # Convert routing indices to distance matrix indices
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)

    # Set cost of travel
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Define search parameters
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC)

    # Solve the problem
    solution = routing.SolveWithParameters(search_parameters)

    # Print results
    if solution:
        print("Optimal Cost:", solution.ObjectiveValue())
        index = routing.Start(0)
        plan_output = "Route:\n"
        route = []
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            route.append(node_index)
            index = solution.Value(routing.NextVar(index))
        route.append(manager.IndexToNode(index))  # add the end node
        print(" → ".join(map(str, route)))
    else:
        print("No solution found!")




# === MAIN ===
if __name__ == "__main__":
    n = int(input("Enter number of cities: "))
    print("Enter the distance matrix (each row in a new line, space-separated):")
    distance_matrix = []
    for _ in range(n):
        row = list(map(int, input().split()))
        distance_matrix.append(row)

    solve_tsp(distance_matrix)
    
