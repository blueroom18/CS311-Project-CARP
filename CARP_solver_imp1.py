import sys
import time
import numpy as np
import heapq

def parse_instance_file(file_path):
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()

        instance_data = {}
        data_part_started = False
        edges_list = []

        for i, line in enumerate(lines):
            line = line.strip()
            if not line: continue

            if ':' in line and not data_part_started:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                instance_data[key] = value
            elif line.upper() in ["NODES", "EDGES", "ARCS", "LIST_OF_EDGES", "REQUIRED_ARCS"]:
                 pass
            elif "VERTICES" in instance_data and "DEPOT" in instance_data and line != "END" and not line.startswith("NAME"): 
                header_keys = ['NAME', 'VERTICES', 'DEPOT', 'REQUIRED EDGES', 'NON-REQUIRED EDGES', 'VEHICLES', 'CAPACITY', 'TOTAL COST OF REQUIRED EDGES']
                is_data_line = True
                try:
                    if line.split() and line.split()[0].isalpha() and ':' in line:
                        is_data_line = False
                except:
                    is_data_line = False

                if data_part_started or (i >= 8 and is_data_line) :
                    data_part_started = True
                    parts = line.split()
                    if len(parts) == 4: # u, v, cost, demand
                        try:
                            node1, node2, cost, demand = map(int, parts)
                            edges_list.append((node1, node2, cost, demand))
                        except ValueError:
                            continue
                    elif len(parts) == 5: # u, v, cost, demand, type/id 
                        try:
                            node1, node2, cost, demand, _ = map(int, parts)
                            edges_list.append((node1, node2, cost, demand))
                        except ValueError:
                            continue

            elif line == "END":
                 break
        
        # Convert strings to integers, in order to avoid type errors
        try:
            instance_data['VERTICES'] = int(instance_data.get('VERTICES', 0))
            instance_data['DEPOT'] = int(instance_data.get('DEPOT', 0))
            instance_data['REQUIRED EDGES'] = int(instance_data.get('REQUIRED EDGES', 0))
            instance_data['NON-REQUIRED EDGES'] = int(instance_data.get('NON-REQUIRED EDGES', 0))
            instance_data['VEHICLES'] = int(instance_data.get('VEHICLES', 0))
            instance_data['CAPACITY'] = int(instance_data.get('CAPACITY', 0))
            instance_data['TOTAL COST OF REQUIRED EDGES'] = float(instance_data.get('TOTAL COST OF REQUIRED EDGES', 0.0))
        except KeyError as e:
            print(f"错误：实例文件中缺少关键信息：{e}")
            return None
        except ValueError as e:
            print(f"错误：无法解析实例文件中的数值：{e}")
            return None

        instance_data['edges'] = edges_list
        if not edges_list and (instance_data['REQUIRED EDGES'] > 0 or instance_data['NON-REQUIRED EDGES'] > 0):
            print("警告：元数据指示存在边，但未解析到任何边。请检查文件格式或解析器逻辑。")

        return instance_data

    except FileNotFoundError:
        print(f"错误：文件未找到：{file_path}")
        return None
    except Exception as e:
        print(f"解析文件时出错：{e}")
        return None

def Dijkstra_prepare(instance_data):
    if not instance_data or 'edges' not in instance_data:
        return set(), {}
    nodes = set()
    graph = {}
    
    if 'VERTICES' in instance_data and instance_data['VERTICES'] > 0:
        for i in range(1, instance_data['VERTICES'] + 1):
            nodes.add(i)
    
    for u, v, cost, _ in instance_data['edges']:
        nodes.add(u)
        nodes.add(v)
        graph.setdefault(u, []).append((v, cost))
        graph.setdefault(v, []).append((u, cost)) # Undirected graph
    
    if 'DEPOT' in instance_data:
        nodes.add(instance_data['DEPOT'])

    return nodes, graph

def Dijkstra(instance_data):
    nodes, graph = Dijkstra_prepare(instance_data)
    if not nodes :
        return {}

    distances_all = {}
    for node1 in nodes:
        distances_all[node1] = {node2: float('inf') for node2 in nodes}

    for start_node in nodes:
        distances = distances_all[start_node]
        distances[start_node] = 0
        priority_queue = [(0, start_node)] # (distance, node)

        while priority_queue: # and processed_count < max_processed_limit:
            dist, current_node = heapq.heappop(priority_queue)

            if dist > distances.get(current_node, float('inf')):
                continue

            for neighbor, weight in graph.get(current_node, []): # use .get to avoid KeyError
                distance_through_current = dist + weight
                if distance_through_current < distances.get(neighbor, float('inf')):
                    distances[neighbor] = distance_through_current
                    heapq.heappush(priority_queue, (distance_through_current, neighbor))
    return distances_all

def get_arc_cost(instance_data, u, v):
    """returns the cost of the arc (u, v) or (v, u)"""
    for u1, v1, cost, _ in instance_data['edges']:
        if (u1 == u and v1 == v) or (u1 == v and v1 == u):
            return cost
    return float('inf')

def get_arc_demand(instance_data, u, v):
    """returns the demand of the arc (u, v) or (v, u)"""
    for u1, v1, _, demand in instance_data['edges']:
        if (u1 == u and v1 == v) or (u1 == v and v1 == u):
            return demand
    return 0


def path_scanning(instance_data, distances_all):
    depot = instance_data['DEPOT']
    capacity = instance_data['CAPACITY']
    free = list(set([tuple(sorted((u, v))) for u, v, _, demand in instance_data['edges'] if demand > 0]))
    num_required = len(free)
    routes = []
    total_cost = 0.0
    served_count = 0
    while free:
        current_route_tasks = []
        current_load = 0
        current_route_cost = 0.0
        current_location = depot
        while True:
            min_dist_to_task = float('inf')
            best_task_arc_key = None  # 存储在 free 列表中的键（排序后的元组）
            best_task_start_node = None # 任务的哪个节点更近（车辆先到达的节点）
            best_task_end_node = None   # 任务的另一个节点（车辆服务后离开的节点）
            travel_cost_to_task = float('inf')
            candidate_tasks = [] # 存储 (距离, 起始节点, 结束节点, 弧在free中的键)
            # 寻找下一个最佳任务
            for arc_key in free: # arc_key 是排序后的元组, e.g., (4, 5)
                n1, n2 = arc_key
                demand = get_arc_demand(instance_data, n1, n2) # 获取需求用哪个顺序都行
                if current_load + demand <= capacity:
                    # 检查从当前位置到两个端点的距离
                    dist1 = distances_all.get(current_location, {}).get(n1, float('inf'))
                    dist2 = distances_all.get(current_location, {}).get(n2, float('inf'))
                    # 如果两个端点都不可达，则跳过这个弧
                    if dist1 == float('inf') and dist2 == float('inf'):
                        continue
                    # 确定哪个端点更近 (beg(u))
                    if dist1 <= dist2:
                        dist_to_start = dist1
                        start_node = n1 # 车辆将先到达 n1
                        end_node = n2   # 然后行驶到 n2
                    else:
                        dist_to_start = dist2
                        start_node = n2 # 车辆将先到达 n2
                        end_node = n1   # 然后行驶到 n1
                    # 如果最近的端点也无法到达，则跳过 (理论上前面检查过了，但双重保险)
                    if dist_to_start == float('inf'):
                         continue
                    # 候选列表存储: 到达成本, 实际起始节点, 实际结束节点, 在free中的键
                    candidate_tasks.append((dist_to_start, start_node, end_node, arc_key))
            # 选择最佳候选任务
            if candidate_tasks:
                # 按距离排序，然后按起始节点索引排序（tie-breaking）
                candidate_tasks.sort(key=lambda x: (x[0], x[1])) # 按行驶成本和入口节点排序
                min_dist_to_task = candidate_tasks[0][0]
                best_task_start_node = candidate_tasks[0][1] # 这是实际的入口节点
                best_task_end_node = candidate_tasks[0][2]   # 这是实际的出口节点
                best_task_arc_key = candidate_tasks[0][3]    # 这是在 free 中对应的键
                travel_cost_to_task = min_dist_to_task
            # 如果找到了可行的任务
            if best_task_arc_key is not None:
                # print(f"  选择任务 {best_task_arc_key} (将作为 ({best_task_start_node},{best_task_end_node}) 服务)，从 {current_location} 到 {best_task_start_node} 距离 {travel_cost_to_task:.2f}")
                # 注意：arc_cost 和 arc_demand 获取时用哪个顺序的节点对都可以
                arc_cost = get_arc_cost(instance_data, best_task_start_node, best_task_end_node)
                arc_demand = get_arc_demand(instance_data, best_task_start_node, best_task_end_node)
                # 更新路线成本：行驶成本 + 服务成本
                current_route_cost += travel_cost_to_task + arc_cost
                # 更新载重
                current_load += arc_demand
                # 更新当前位置到任务的终点 (即车辆服务完任务后所在的位置)
                current_location = best_task_end_node
                # ***** 修改点在这里 *****
                # 将代表实际行驶方向的任务元组添加到路线
                traversed_task = (best_task_start_node, best_task_end_node)
                current_route_tasks.append(traversed_task)
                # ***********************
                # 从 free 列表中移除任务（使用排序后的键）
                free.remove(best_task_arc_key)
                served_count += 1
                # print(f"    服务任务 {traversed_task}。成本增加 {travel_cost_to_task + arc_cost:.2f}。当前负载 {current_load}。新位置 {current_location}。剩余任务 {len(free)}")
            else:
                # print("  无法为此路线找到更多符合容量的任务。")
                break # 内部循环中断，无法添加更多任务
        # 路线完成后，添加返回仓库的成本
        cost_to_depot = distances_all.get(current_location, {}).get(depot, float('inf'))
        if cost_to_depot == float('inf') and current_location != depot :
             print(f"警告：无法从路线终点 {current_location} 返回仓库 {depot}！")
             # 在这种情况下，总成本可能不准确，或者实例有问题
        # 只有当路线服务了至少一个任务时才记录
        if current_route_tasks:
             # 路线总成本包含行驶到第一个任务，任务间行驶，服务任务，以及返回仓库
             current_route_cost += cost_to_depot
             routes.append(current_route_tasks)
             total_cost += current_route_cost
             # print(f"路线完成。返回仓库成本 {cost_to_depot:.2f}。此路线总成本 {current_route_cost:.2f}。累计总成本 {total_cost:.2f}")
        elif not free : # 如果 free 已空但没有任务被加入这条空路线
             pass # 不记录空路线
        # elif current_location != depot: # 处理从仓库出发但无法服务任何任务直接返回的情况
        #      # 这种情况理论上不应该发生，除非没有必需任务或容量为0
        #      cost_to_depot_empty = distances_all.get(current_location, {}).get(depot, 0.0) # 从仓库到仓库是0
        #      current_route_cost += cost_to_depot_empty
        #      total_cost += current_route_cost
        #      # 不将空路线添加到 routes 列表
    if served_count != num_required:
        print(f"警告：算法终止，但仍有 {len(free)} 个必需弧未服务！已服务 {served_count}/{num_required}。可能是由于容量限制或图连通性问题。")
    return routes, total_cost

# --- 修正后的 calculate_route_cost_and_load ---
def calculate_route_cost_and_load(route_tasks, depot, instance_data, distances_all, capacity):
    """
    Path mission [(u1,v1), (u2,v2), ...], (u, v) means (u, v) is an arc
    """
    current_cost = 0.0
    current_load = 0.0
    
    if not route_tasks:
        return 0.0, 0.0

    # Set the initial node as the depot
    last_visited_node = depot 

    for i in range(len(route_tasks)):
        task_u, task_v = route_tasks[i]

        travel_to_task_start_cost = distances_all.get(last_visited_node, {}).get(task_u, float('inf'))
        
        if travel_to_task_start_cost == float('inf') and last_visited_node != task_u:
            return float('inf'), current_load # unable to reach the task
        current_cost += travel_to_task_start_cost
        
        service_cost = get_arc_cost(instance_data, task_u, task_v)
        demand = get_arc_demand(instance_data, task_u, task_v)

        if service_cost == float('inf'):
            return float('inf'), current_load 
        
        current_cost += service_cost
        current_load += demand

        if current_load > capacity:
            return float('inf'), current_load

        last_visited_node = task_v

    travel_to_depot_cost = distances_all.get(last_visited_node, {}).get(depot, float('inf'))
    if travel_to_depot_cost == float('inf') and last_visited_node != depot:
        return float('inf'), current_load
    current_cost += travel_to_depot_cost
    
    return current_cost, current_load

def apply_2opt_optimization(initial_solution_routes, initial_total_cost, instance_data, distances_all, main_start_time, main_termination_duration_seconds, max_iters_no_improvement=5):
    depot = instance_data['DEPOT']
    capacity = instance_data['CAPACITY']

    current_routes = [list(route) for route in initial_solution_routes] 
    current_total_cost = initial_total_cost # the value is from path-scanning
    # print(f"Initial solution cost: {initial_total_cost}")
    if current_total_cost == float('inf'):
        return initial_solution_routes, initial_total_cost

    iters_without_improvement_count = 0
    local_optima_reached = False

    while not local_optima_reached and iters_without_improvement_count < max_iters_no_improvement:
        if (time.time() - main_start_time) >= (main_termination_duration_seconds - 0.5): # remain 0.5s for termination
            break
        
        improvement_found_in_this_pass = False

        # 1. Intra-route 2-opt
        for r_idx in range(len(current_routes)):
            if not current_routes[r_idx]: continue # jump the empty route

            original_route_tasks = list(current_routes[r_idx])
            cost_of_original_route, load_of_original_route = calculate_route_cost_and_load(original_route_tasks, depot, instance_data, distances_all, capacity)

            if cost_of_original_route == float('inf'): continue

            for i in range(len(original_route_tasks)):
                for j in range(i, len(original_route_tasks)): 
                    segment_to_reverse = original_route_tasks[i : j+1]
                    if not segment_to_reverse: continue

                    reversed_segment = [(v_task, u_task) for u_task, v_task in segment_to_reverse[::-1]]
                    candidate_new_route_tasks = original_route_tasks[:i] + reversed_segment + original_route_tasks[j+1:]
                    
                    new_route_cost, new_route_load = calculate_route_cost_and_load(candidate_new_route_tasks, depot, instance_data, distances_all, capacity)

                    # One-route improvement
                    if new_route_load <= capacity and new_route_cost < cost_of_original_route:
                        delta_for_total = new_route_cost - cost_of_original_route
                        current_total_cost += delta_for_total
                        current_routes[r_idx] = candidate_new_route_tasks
                        improvement_found_in_this_pass = True
                        cost_of_original_route = new_route_cost 
                        original_route_tasks = list(candidate_new_route_tasks)

        # 2. Inter-route 2-opt (Tail Swap)
        if not improvement_found_in_this_pass or True:
            for r1_idx in range(len(current_routes)):
                for r2_idx in range(r1_idx + 1, len(current_routes)):
                    route1_orig_tasks = list(current_routes[r1_idx])
                    route2_orig_tasks = list(current_routes[r2_idx])

                    if not route1_orig_tasks and not route2_orig_tasks: continue
                    cost1_orig, load1_orig = calculate_route_cost_and_load(route1_orig_tasks, depot, instance_data, distances_all, capacity)
                    cost2_orig, load2_orig = calculate_route_cost_and_load(route2_orig_tasks, depot, instance_data, distances_all, capacity)

                    if cost1_orig == float('inf') or cost2_orig == float('inf'): continue
                    
                    sum_two_routes_orig_cost = cost1_orig + cost2_orig

                    for c1 in range(len(route1_orig_tasks) + 1): 
                        for c2 in range(len(route2_orig_tasks) + 1):
                            r1_head = route1_orig_tasks[:c1]
                            r1_tail = route1_orig_tasks[c1:]
                            r2_head = route2_orig_tasks[:c2]
                            r2_tail = route2_orig_tasks[c2:]

                            if not r1_tail and not r2_tail: continue

                            new_r1_tasks = r1_head + r2_tail
                            new_r2_tasks = r2_head + r1_tail
                            
                            # avoid duplicates
                            is_same_as_original = (new_r1_tasks == route1_orig_tasks and new_r2_tasks == route2_orig_tasks) or \
                                                  (new_r1_tasks == route2_orig_tasks and new_r2_tasks == route1_orig_tasks)
                            if is_same_as_original: continue
                            
                            # permiss the empty route
                            cost_new_r1, load_new_r1 = calculate_route_cost_and_load(new_r1_tasks, depot, instance_data, distances_all, capacity)
                            cost_new_r2, load_new_r2 = calculate_route_cost_and_load(new_r2_tasks, depot, instance_data, distances_all, capacity)

                            if load_new_r1 <= capacity and load_new_r2 <= capacity :
                                if cost_new_r1 != float('inf') and cost_new_r2 != float('inf'):
                                    if cost_new_r1 + cost_new_r2 < sum_two_routes_orig_cost:
                                        delta_for_total = (cost_new_r1 + cost_new_r2) - sum_two_routes_orig_cost
                                        current_total_cost += delta_for_total
                                        current_routes[r1_idx] = new_r1_tasks
                                        current_routes[r2_idx] = new_r2_tasks
                                        improvement_found_in_this_pass = True
                                        # print(f" Inter-opt: R{r1_idx}({len(new_r1_tasks)}),R{r2_idx}({len(new_r2_tasks)}) cost {sum_two_routes_orig_cost:.2f} -> {cost_new_r1+cost_new_r2:.2f}. Total: {current_total_cost:.2f}")
                                        # Update original costs and tasks for further iterations within this inter-route pass
                                        cost1_orig, load1_orig = cost_new_r1, load_new_r1
                                        cost2_orig, load2_orig = cost_new_r2, load_new_r2
                                        route1_orig_tasks = list(new_r1_tasks)
                                        route2_orig_tasks = list(new_r2_tasks)
                                        sum_two_routes_orig_cost = cost1_orig + cost2_orig
                                        # break # c2 (first improvement for this pair) - for faster run
                        # if improvement_found_in_this_pass: break # c1
                # if improvement_found_in_this_pass: break # r2_idx
            # if improvement_found_in_this_pass: break # r1_idx (first improvement overall for inter)
        
        if improvement_found_in_this_pass:
            iters_without_improvement_count = 0 
        else:
            iters_without_improvement_count += 1
            if iters_without_improvement_count >= max_iters_no_improvement:
                local_optima_reached = True
                # print(f"2-opt: Local optima reached after {max_iters_no_improvement} iterations without improvement.")

    # remove empty routes
    final_optimized_routes = [route for route in current_routes if route]
    
    # recalculate total cost
    final_recalculated_total_cost = 0.0
    valid_final_routes = []
    for route_tasks in final_optimized_routes:
        cost, load = calculate_route_cost_and_load(route_tasks, depot, instance_data, distances_all, capacity)
        if cost != float('inf') and load <= capacity :
            final_recalculated_total_cost += cost
            valid_final_routes.append(route_tasks)
            
    return valid_final_routes, final_recalculated_total_cost


def solve_carp(instance_data, termination_time_seconds, main_script_start_time):
    dijkstra_start_time = time.time()
    distances_all = Dijkstra(instance_data)
    # print(distances_all)
    dijkstra_end_time = time.time()

    if not distances_all and instance_data.get('REQUIRED EDGES',0) > 0 :
        return [], 0.0

    time_after_dijkstra = time.time()
    if time_after_dijkstra - main_script_start_time > termination_time_seconds - 0.5: # 调整时间检查
        return [], 0.0

    ps_start_time = time.time()
    initial_routes, initial_cost = path_scanning(instance_data, distances_all)
    # print(f"initial cost: {initial_cost:.2f}")
    ps_end_time = time.time()
    
    # 如果初始解无效或没有路径，则直接返回
    if initial_cost == float('inf') or not initial_routes:
        # print("Path-Scanning produced no valid initial solution or cost is infinite.")
        return initial_routes, initial_cost

    time_after_ps = time.time()
    if time_after_ps - main_script_start_time > termination_time_seconds - 0.2: # 调整时间检查
        # print("警告：Path-Scanning 后时间不足进行 2-opt。")
        return initial_routes, initial_cost

    opt_start_time = time.time()
    time_remaining_for_2opt = termination_time_seconds - (opt_start_time - main_script_start_time)
    
    iters_for_2opt = 5 
    if time_remaining_for_2opt < 5: 
        iters_for_2opt = 1
    elif time_remaining_for_2opt < 15:
        iters_for_2opt = 2
    elif time_remaining_for_2opt < 30: # 增加一个梯度
        iters_for_2opt = 3
        
    # 先假设优化结果就是初始结果
    optimized_routes_from_2opt, optimized_cost_from_2opt = initial_routes, initial_cost 
    
    # 只有当初始解有效时才尝试优化
    # 并且初始成本不是0（对于没有需求任务的特殊情况，成本可能是0，无需优化）
    if initial_cost != float('inf') and initial_routes : # 确保 initial_routes 非空
        
        temp_optimized_routes, temp_optimized_cost = apply_2opt_optimization(
            initial_routes, 
            initial_cost, 
            instance_data, 
            distances_all,
            main_script_start_time, 
            termination_time_seconds, 
            max_iters_no_improvement=iters_for_2opt 
        )
        
        # *** 关键修正：比较并选择更优的解 ***
        if temp_optimized_cost < initial_cost:
            optimized_routes_from_2opt = temp_optimized_routes
            optimized_cost_from_2opt = temp_optimized_cost
            # print(f"2-Opt improved solution: {initial_cost:.2f} -> {optimized_cost_from_2opt:.2f}")
        # else:
            # print(f"2-Opt did not improve solution ({temp_optimized_cost:.2f}) or was same as initial ({initial_cost:.2f}). Keeping initial.")
            # 保持 optimized_routes_from_2opt 和 optimized_cost_from_2opt 为初始值

    opt_end_time = time.time()
    
    # 调试信息
    # print(f"Dijkstra: {dijkstra_end_time - dijkstra_start_time:.2f}s, "
    #       f"PS: {ps_end_time - ps_start_time:.2f}s (Cost: {initial_cost:.2f}), "
    #       f"2-Opt: {opt_end_time - opt_start_time:.2f}s (Final Cost: {optimized_cost_from_2opt:.2f})")

    return optimized_routes_from_2opt, optimized_cost_from_2opt



def main():
    if len(sys.argv) != 4 and len(sys.argv) != 6:
        print("用法：python <脚本名>.py <CARP 实例文件> -t <终止时间> [-s <随机种子>]")
        sys.exit(1)

    instance_file = sys.argv[1]
    termination_duration = float(sys.argv[3])

    random_seed = None
    if len(sys.argv) == 6 and sys.argv[4] == '-s':
        try:
            random_seed = int(sys.argv[5])
            np.random.seed(random_seed)
        except ValueError:
            print("错误：随机种子必须是整数。")
            sys.exit(1)
    
    script_start_time = time.time()
    instance_data = parse_instance_file(instance_file)
    if instance_data is None:
        sys.exit(1)
    
    solution_routes, solution_cost = solve_carp(instance_data, termination_duration, script_start_time)

    route_strings = []
    if solution_routes: # 确保 solution_routes 不是 None 或空列表
        for route in solution_routes:
             if route: # 确保单个 route 不是空列表
                 task_strings = [f"({task[0]},{task[1]})" for task in route]
                 route_strings.append("0," + ",".join(task_strings) + ",0")
    
    solution_string = "s " + ",".join(route_strings) if route_strings else "s"

    print(solution_string)
    if solution_cost == float('inf'):
        print(f"q {99999999}")
    else:
        print(f"q {int(round(solution_cost))}")

    run_time = time.time() - script_start_time
    print(f"总运行时间: {run_time:.2f} 秒", file=sys.stderr)


if __name__ == "__main__":
    main()
