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
            elif line == "NODES" or line == "EDGES" or line == "ARCS" or line == "LIST_OF_EDGES":
                 pass
            elif i >= 8 and line != "END":
                data_part_started = True
                parts = line.split()
                if len(parts) == 4:
                    try:
                        node1, node2, cost, demand = map(int, parts)
                        edges_list.append((node1, node2, cost, demand))
                    except ValueError:
                        print(f"警告：跳过格式错误的边行：{line}")
                        continue
                elif len(parts) == 5:
                     try:
                        node1, node2, cost, demand, _ = map(int, parts)
                        edges_list.append((node1, node2, cost, demand))
                     except ValueError:
                        print(f"警告：跳过格式错误的边行（5列）：{line}")
                        continue

            elif line == "END":
                 break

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
        return instance_data

    except FileNotFoundError:
        print(f"错误：文件未找到：{file_path}")
        return None
    except Exception as e:
        print(f"解析文件时出错：{e}")
        return None

def Dijkstra_prepare(instance_data):
    if not instance_data or 'edges' not in instance_data:
        print("错误：Dijkstra 算法的实例数据无效。")
        return set(), {}
    nodes = set()
    graph = {}
    if 'VERTICES' in instance_data: 
        for i in range(1, instance_data['VERTICES'] + 1):
            nodes.add(i)

    for u, v, cost, _ in instance_data['edges']:
        nodes.add(u)
        nodes.add(v)
        graph.setdefault(u, []).append((v, cost))
        graph.setdefault(v, []).append((u, cost)) # Undirected graph
    return nodes, graph

def Dijkstra(instance_data):
    nodes, graph = Dijkstra_prepare(instance_data)
    if not nodes or not graph:
        print("错误：Dijkstra 算法的实例数据无效。")
        return {}

    distances_all = {}
    for node in nodes:
        distances_all[node] = {n: float('inf') for n in nodes}

    for start_node in nodes:
        distances = distances_all[start_node]
        distances[start_node] = 0
        priority_queue = [(0, start_node)] # (distance, node)

        processed_nodes = 0 # add counter
        max_processed = len(nodes) * len(nodes) # up limit

        while priority_queue and processed_nodes < max_processed:
            dist, current_node = heapq.heappop(priority_queue)
            processed_nodes += 1

            # if find a shorter path, skip this iteration
            if dist > distances.get(current_node, float('inf')):
                continue

            # check neighbors
            for neighbor, weight in graph.get(current_node, []):
                distance = dist + weight
                if distance < distances.get(neighbor, float('inf')):
                    distances[neighbor] = distance
                    heapq.heappush(priority_queue, (distance, neighbor))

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


def solve_carp(instance_data, termination_time, start_time):
    """
    使用 Path-Scanning 算法解决 CARP 实例。

    Args:
        instance_data (dict): 包含解析实例数据的字典。
        termination_time (float): 允许求解的最长时间（秒）。
        start_time (float): 求解过程开始的时间。

    Returns:
        tuple: 包含以下内容的元组：
            - solution_routes (list): 表示解决方案路线的列表（每个路线是一个任务元组列表）。
            - solution_cost (float): 解决方案的总成本。
    """
    # 首先计算所有节点对的最短路径
    # print("正在计算所有节点对的最短路径...")
    dijkstra_start_time = time.time()
    distances_all = Dijkstra(instance_data)
    # print(distances_all)
    dijkstra_end_time = time.time()
    # print(f"Dijkstra 计算完成，耗时 {dijkstra_end_time - dijkstra_start_time:.2f} 秒。")

    # print("开始运行 Path-Scanning 算法...")
    ps_start_time = time.time()
    solution_routes, solution_cost = path_scanning(instance_data, distances_all)
    ps_end_time = time.time()
    # print(f"Path-Scanning 完成，耗时 {ps_end_time - ps_start_time:.2f} 秒。")

    return solution_routes, solution_cost


def main():
    """
    主函数，处理命令行参数，解决 CARP 实例，并打印解决方案。
    """
    # 解析命令行参数
    if len(sys.argv) != 4 and len(sys.argv) != 6:
        print("用法：python <脚本名>.py <CARP 实例文件> -t <终止时间> [-s <随机种子>]")
        sys.exit(1)

    instance_file = sys.argv[1]
    termination_time = float(sys.argv[3])

    # 处理可选的随机种子 (Path-Scanning 是确定性的，但保留以备将来使用)
    random_seed = None
    if len(sys.argv) == 6 and sys.argv[4] == '-s':
        random_seed = int(sys.argv[5])
        np.random.seed(random_seed)
        # print(f"使用随机种子：{random_seed}")
    # else:
        # np.random.seed() # 如果没有指定种子，则使用默认或不设置

    # 解析实例文件
    # print(f"正在解析实例文件：{instance_file}")
    instance_data = parse_instance_file(instance_file)
    if instance_data is None:
        print("无法解析实例文件。")
        sys.exit(1)
    # print("实例文件解析成功。")
    # print(f"仓库: {instance_data['DEPOT']}, 容量: {instance_data['CAPACITY']}")


    # 记录开始时间
    start_time = time.time()

    # 解决 CARP 实例
    solution_routes, solution_cost = solve_carp(instance_data, termination_time, start_time)

    # 格式化输出
    # 格式：s route1,route2,...,routek
    # 其中 routei = 0,task_i1,task_i2,...,0
    # task_ij = (u,v) 表示服务的第 j 个任务的弧
    route_strings = []
    if solution_routes:
        for route in solution_routes:
             # route 是一个任务元组 [(u1,v1), (u2,v2), ...] 的列表
             task_strings = [f"({task[0]},{task[1]})" for task in route]
             route_strings.append("0," + ",".join(task_strings) + ",0")
        solution_string = "s " + ",".join(route_strings)
    else:
        solution_string = "s" # 如果没有找到路线

    # 打印解决方案行
    print(solution_string)
    # 打印质量行
    print(f"q {int(round(solution_cost))}") # 成本通常要求为整数

    # 计算运行时间
    run_time = time.time() - start_time
    # print(f"总运行时间: {run_time:.2f} 秒") # 调试信息


if __name__ == "__main__":
    main()

# python carp_solver.py CARP_samples/egl-e1-A.dat -t 120 -s 42
# python carp_solver.py CARP_samples/egl-s1-A.dat -t 120
# python carp_solver.py CARP_samples/gdb1.dat -t 120
# python carp_solver.py CARP_samples/gdb10.dat -t 120
# python carp_solver.py CARP_samples/sample.dat -t 120
# python carp_solver.py CARP_samples/test1.dat -t 120
# python carp_solver.py CARP_samples/val1A.dat -t 120
# python carp_solver.py CARP_samples/val4A.dat -t 120
# python carp_solver.py CARP_samples/val7A.dat -t 120

# python carp_solver_imp1.py CARP_samples/egl-e1-A.dat -t 120 -s 42
# python carp_solver_imp1.py CARP_samples/egl-s1-A.dat -t 120
# python carp_solver_imp1.py CARP_samples/gdb1.dat -t 120
# python carp_solver_imp1.py CARP_samples/gdb10.dat -t 120 //////
# python carp_solver_imp1.py CARP_samples/sample.dat -t 120
# python carp_solver_imp1.py CARP_samples/test1.dat -t 120
# python carp_solver_imp1.py CARP_samples/val1A.dat -t 120
# python carp_solver_imp1.py CARP_samples/val4A.dat -t 120
# python carp_solver_imp1.py CARP_samples/val7A.dat -t 120