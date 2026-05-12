import sys
import math
import gurobipy as gp
from gurobipy import GRB


# --------------------------------------------------
# 1. 입력
# --------------------------------------------------
def read_instance():
    data = sys.stdin.read().strip().split()

    if not data:
        raise ValueError("입력이 비어 있습니다.")

    n = int(data[0])
    p = []
    d = []

    idx = 1
    for _ in range(n):
        p_i = int(data[idx])
        d_i = int(data[idx + 1])
        p.append(p_i)
        d.append(d_i)
        idx += 2

    return p, d


# --------------------------------------------------
# 2. 주어진 순서의 성능 계산
# --------------------------------------------------
def evaluate_sequence(order, p, d):
    n = len(p)

    S = [0] * n
    C = [0] * n
    T = [0] * n
    L = [0] * n

    current_time = 0

    for job in order:
        S[job] = current_time
        C[job] = current_time + p[job]
        T[job] = max(0, C[job] - d[job])
        L[job] = C[job] - d[job]

        current_time = C[job]

    result = {
        "order": order[:],
        "S": S,
        "C": C,
        "T": T,
        "L": L,
        "sum_tardiness": sum(T),
        "max_tardiness": max(T),
        "sum_completion": sum(C),
        "max_lateness": max(L),
        "makespan": max(C),
    }

    return result


# --------------------------------------------------
# 3. EDD rule
# --------------------------------------------------
def edd_rule(p, d):
    n = len(p)

    # 납기일이 빠른 순서
    # tie-breaker로 처리시간, job index를 사용
    order = sorted(range(n), key=lambda i: (d[i], p[i], i))

    return evaluate_sequence(order, p, d)


# --------------------------------------------------
# 4. SPT rule
# --------------------------------------------------
def spt_rule(p, d):
    n = len(p)

    # 처리시간이 짧은 순서
    # tie-breaker로 납기일, job index를 사용
    order = sorted(range(n), key=lambda i: (p[i], d[i], i))

    return evaluate_sequence(order, p, d)


# --------------------------------------------------
# 5. Gurobi 모델
# --------------------------------------------------
def solve_gurobi(p, d, time_limit=600, start_order=None):
    n = len(p)

    # 모든 작업을 한 줄로 처리했을 때의 총 시간
    # Big-M 값으로 사용
    H = sum(p)
    M = H

    model = gp.Model("single_machine_total_tardiness_xij")

    # 10분 시간제한
    model.Params.TimeLimit = time_limit

    # 로그를 보고 싶으면 1, 끄고 싶으면 0
    model.Params.OutputFlag = 1

    # --------------------------------------------------
    # 변수
    # --------------------------------------------------

    # x[i,j] = 1이면 작업 j가 작업 i보다 늦게 생산
    x = model.addVars(
        [(i, j) for i in range(n) for j in range(n) if i != j],
        vtype=GRB.BINARY,
        name="x"
    )

    # S[i] = 작업 i의 시작시간
    S = model.addVars(
        n,
        lb=0,
        ub=H,
        vtype=GRB.CONTINUOUS,
        name="S"
    )

    # C[i] = 작업 i의 완료시간
    C = model.addVars(
        n,
        lb=0,
        ub=H,
        vtype=GRB.CONTINUOUS,
        name="C"
    )

    # T[i] = 작업 i의 지각시간
    T = model.addVars(
        n,
        lb=0,
        vtype=GRB.CONTINUOUS,
        name="T"
    )

    # --------------------------------------------------
    # 제약 1: 완료시간
    # C_i = S_i + p_i
    # --------------------------------------------------
    for i in range(n):
        model.addConstr(
            C[i] == S[i] + p[i],
            name=f"completion_{i + 1}"
        )

    # --------------------------------------------------
    # 제약 2: 지각시간
    # T_i >= C_i - d_i
    # --------------------------------------------------
    for i in range(n):
        model.addConstr(
            T[i] >= C[i] - d[i],
            name=f"tardiness_{i + 1}"
        )

    # --------------------------------------------------
    # 제약 3: 두 작업 사이 순서 선택
    # x_ij + x_ji = 1
    # --------------------------------------------------
    for i in range(n):
        for j in range(i + 1, n):
            model.addConstr(
                x[i, j] + x[j, i] == 1,
                name=f"one_order_{i + 1}_{j + 1}"
            )

    # --------------------------------------------------
    # 제약 4: 작업 겹침 방지
    # x_ij = 1이면 j는 i가 끝난 뒤 시작
    # S_j >= C_i
    # --------------------------------------------------
    for i in range(n):
        for j in range(n):
            if i != j:
                model.addConstr(
                    S[j] >= C[i] - M * (1 - x[i, j]),
                    name=f"no_overlap_{i + 1}_before_{j + 1}"
                )

    # --------------------------------------------------
    # 목적함수: 총 지각시간 최소화
    # --------------------------------------------------
    model.setObjective(
        gp.quicksum(T[i] for i in range(n)),
        GRB.MINIMIZE
    )

    # --------------------------------------------------
    # MIP Start
    # --------------------------------------------------
    # EDD 또는 SPT 해를 초기해로 넣어주면
    # Gurobi가 10분 안에 좋은 해를 찾는 데 도움이 됨
    if start_order is not None:
        start_eval = evaluate_sequence(start_order, p, d)
        position = {job: pos for pos, job in enumerate(start_order)}

        for i in range(n):
            S[i].Start = start_eval["S"][i]
            C[i].Start = start_eval["C"][i]
            T[i].Start = start_eval["T"][i]

        for i in range(n):
            for j in range(n):
                if i != j:
                    # i가 j보다 앞에 있으면,
                    # j는 i보다 늦게 생산되므로 x[i,j] = 1
                    if position[i] < position[j]:
                        x[i, j].Start = 1
                    else:
                        x[i, j].Start = 0

    # --------------------------------------------------
    # 최적화 실행
    # --------------------------------------------------
    model.optimize()

    # --------------------------------------------------
    # 결과 정리
    # --------------------------------------------------
    result = {
        "status": model.Status,
        "runtime": model.Runtime,
        "sol_count": model.SolCount,
    }

    if model.SolCount > 0:
        gurobi_order = sorted(range(n), key=lambda i: (S[i].X, i))
        gurobi_eval = evaluate_sequence(gurobi_order, p, d)

        result.update(gurobi_eval)
        result["obj_val"] = model.ObjVal
        result["obj_bound"] = model.ObjBound
        result["mip_gap"] = model.MIPGap

    return result


# --------------------------------------------------
# 6. 출력용 함수
# --------------------------------------------------
def status_to_string(status):
    mapping = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
    }

    return mapping.get(status, str(status))


def percent_gap(value, base):
    if base == 0:
        if value == 0:
            return 0.0
        return math.inf

    return 100.0 * (value - base) / base


def print_order(order):
    # 내부 index는 0부터 시작하지만, 출력은 t1, t2, ... 형태로 출력
    return " ".join(f"t{i + 1}" for i in order)


# --------------------------------------------------
# 7. main
# --------------------------------------------------
def main():
    p, d = read_instance()
    n = len(p)

    print(f"작업 개수: {n}")

    # -----------------------------
    # Rule 해 계산
    # -----------------------------
    edd = edd_rule(p, d)
    spt = spt_rule(p, d)

    # Gurobi 초기해는 EDD와 SPT 중 총 지각시간이 작은 쪽 사용
    if edd["sum_tardiness"] <= spt["sum_tardiness"]:
        start_order = edd["order"]
        start_name = "EDD"
    else:
        start_order = spt["order"]
        start_name = "SPT"

    print(f"\nGurobi MIP Start로 사용할 rule: {start_name}")

    # -----------------------------
    # Gurobi 해 계산
    # -----------------------------
    gurobi_result = solve_gurobi(
        p=p,
        d=d,
        time_limit=600,
        start_order=start_order
    )

    # -----------------------------
    # 비교 출력
    # -----------------------------
    print("\n==============================")
    print("결과 비교")
    print("==============================")

    print(f"Gurobi status: {status_to_string(gurobi_result['status'])}")
    print(f"Gurobi runtime: {gurobi_result['runtime']:.2f} seconds")
    print(f"Gurobi solution count: {gurobi_result['sol_count']}")

    print("\n[Rule 결과]")
    print(f"EDD 총 지각시간: {edd['sum_tardiness']}")
    print(f"SPT 총 지각시간: {spt['sum_tardiness']}")

    if gurobi_result["sol_count"] > 0:
        gurobi_obj = gurobi_result["sum_tardiness"]

        print("\n[Gurobi 결과]")
        print(f"Gurobi 총 지각시간: {gurobi_obj}")
        print(f"Gurobi best bound: {gurobi_result['obj_bound']}")
        print(f"Gurobi MIP gap: {gurobi_result['mip_gap']:.6f}")

        print("\n[Rule 대비 Gurobi 개선율]")
        print(f"EDD 대비: {percent_gap(edd['sum_tardiness'], gurobi_obj):.2f}%")
        print(f"SPT 대비: {percent_gap(spt['sum_tardiness'], gurobi_obj):.2f}%")

        print("\n[상세 비교표]")
        print(
            f"{'Method':<10}"
            f"{'Sum Tardiness':>18}"
            f"{'Max Tardiness':>18}"
            f"{'Sum Completion':>18}"
            f"{'Max Lateness':>18}"
            f"{'Makespan':>12}"
        )

        print(
            f"{'EDD':<10}"
            f"{edd['sum_tardiness']:>18}"
            f"{edd['max_tardiness']:>18}"
            f"{edd['sum_completion']:>18}"
            f"{edd['max_lateness']:>18}"
            f"{edd['makespan']:>12}"
        )

        print(
            f"{'SPT':<10}"
            f"{spt['sum_tardiness']:>18}"
            f"{spt['max_tardiness']:>18}"
            f"{spt['sum_completion']:>18}"
            f"{spt['max_lateness']:>18}"
            f"{spt['makespan']:>12}"
        )

        print(
            f"{'Gurobi':<10}"
            f"{gurobi_result['sum_tardiness']:>18}"
            f"{gurobi_result['max_tardiness']:>18}"
            f"{gurobi_result['sum_completion']:>18}"
            f"{gurobi_result['max_lateness']:>18}"
            f"{gurobi_result['makespan']:>12}"
        )

        print("\n[작업 순서]")
        print("\nEDD 순서:")
        print(print_order(edd["order"]))

        print("\nSPT 순서:")
        print(print_order(spt["order"]))

        print("\nGurobi 순서:")
        print(print_order(gurobi_result["order"]))

    else:
        print("\nGurobi가 시간 내에 feasible solution을 찾지 못했습니다.")
        print("이 경우 EDD 또는 SPT rule 결과를 사용해야 합니다.")

        if edd["sum_tardiness"] <= spt["sum_tardiness"]:
            print("\n추천 rule: EDD")
            print("순서:")
            print(print_order(edd["order"]))
        else:
            print("\n추천 rule: SPT")
            print("순서:")
            print(print_order(spt["order"]))


if __name__ == "__main__":
    main()