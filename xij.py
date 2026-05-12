import gurobipy as gp
from gurobipy import GRB

# -----------------------------
# 데이터
# -----------------------------
# 작업: t1 ~ t10
a = [69, 99, 25, 17, 90, 43, 88, 38, 93, 91]  # Machine A 처리시간
b = [58, 56, 59, 7, 8, 89, 4, 16, 28, 38]     # Machine B 처리시간

n = len(a)

# Big-M 값
# 모든 작업을 가장 오래 걸리는 쪽 기준으로 다 더한 값
# 충분히 큰 시간 상한으로 사용
M = sum(max(a[i], b[i]) for i in range(n))

# -----------------------------
# 모델 생성
# -----------------------------
model = gp.Model("two_machine_job_assignment_with_xij_order")

# 로그를 보고 싶으면 이 줄을 지우면 됨
model.setParam("OutputFlag", 0)

# -----------------------------
# 변수
# -----------------------------

# z[i] = 1이면 작업 i를 Machine A에 배정
# z[i] = 0이면 작업 i를 Machine B에 배정
z = model.addVars(n, vtype=GRB.BINARY, name="z")

# x[i,j] = 1이면 작업 j가 작업 i보다 늦게 생산
x = model.addVars(
    [(i, j) for i in range(n) for j in range(n) if i != j],
    vtype=GRB.BINARY,
    name="x"
)

# r[i,j] = 1이면 작업 i와 j가 같은 머신에 배정
r = model.addVars(
    [(i, j) for i in range(n) for j in range(i + 1, n)],
    vtype=GRB.BINARY,
    name="r"
)

# S[i] = 작업 i의 시작시간
S = model.addVars(n, lb=0, ub=M, vtype=GRB.CONTINUOUS, name="S")

# C[i] = 작업 i의 완료시간
C = model.addVars(n, lb=0, ub=M, vtype=GRB.CONTINUOUS, name="C")

# T = 전체 완료시간
T = model.addVar(lb=0, ub=M, vtype=GRB.CONTINUOUS, name="T")

# -----------------------------
# 제약조건 1: 완료시간 계산
# -----------------------------
for i in range(n):
    # 작업 i의 실제 처리시간
    # z[i] = 1이면 a[i]
    # z[i] = 0이면 b[i]
    processing_time_i = b[i] + (a[i] - b[i]) * z[i]

    model.addConstr(
        C[i] == S[i] + processing_time_i,
        name=f"completion_{i+1}"
    )

# -----------------------------
# 제약조건 2: 전체 완료시간 T
# -----------------------------
for i in range(n):
    model.addConstr(
        T >= C[i],
        name=f"makespan_{i+1}"
    )

# -----------------------------
# 제약조건 3: 같은 머신 여부 r[i,j] 정의
# -----------------------------
for i in range(n):
    for j in range(i + 1, n):

        # r[i,j] = 1 if z[i] == z[j]
        # r[i,j] = 0 if z[i] != z[j]

        model.addConstr(
            r[i, j] >= z[i] + z[j] - 1,
            name=f"same_A_{i+1}_{j+1}"
        )

        model.addConstr(
            r[i, j] >= 1 - z[i] - z[j],
            name=f"same_B_{i+1}_{j+1}"
        )

        model.addConstr(
            r[i, j] <= 1 - z[i] + z[j],
            name=f"diff_AB_{i+1}_{j+1}"
        )

        model.addConstr(
            r[i, j] <= 1 + z[i] - z[j],
            name=f"diff_BA_{i+1}_{j+1}"
        )

# -----------------------------
# 제약조건 4: 같은 머신이면 둘 중 하나가 더 늦게 생산
# -----------------------------
for i in range(n):
    for j in range(i + 1, n):

        # 같은 머신이면 x[i,j] + x[j,i] = 1
        # 다른 머신이면 x[i,j] + x[j,i] = 0
        model.addConstr(
            x[i, j] + x[j, i] == r[i, j],
            name=f"order_choice_{i+1}_{j+1}"
        )

# -----------------------------
# 제약조건 5: 작업 겹침 방지
# -----------------------------
for i in range(n):
    for j in range(i + 1, n):

        # x[i,j] = 1이면 j가 i보다 늦게 생산
        # 따라서 S[j] >= C[i]
        model.addConstr(
            S[j] >= C[i] - M * (1 - x[i, j]),
            name=f"no_overlap_{i+1}_before_{j+1}"
        )

        # x[j,i] = 1이면 i가 j보다 늦게 생산
        # 따라서 S[i] >= C[j]
        model.addConstr(
            S[i] >= C[j] - M * (1 - x[j, i]),
            name=f"no_overlap_{j+1}_before_{i+1}"
        )

# -----------------------------
# 목적함수: 전체 완료시간 최소화
# -----------------------------
model.setObjective(T, GRB.MINIMIZE)

# -----------------------------
# 최적화
# -----------------------------
model.optimize()

# -----------------------------
# 결과 출력
# -----------------------------
if model.status == GRB.OPTIMAL:
    print("최소 완료시간:", int(round(T.X)))

    machine_A_jobs = []
    machine_B_jobs = []

    for i in range(n):
        if z[i].X > 0.5:
            machine_A_jobs.append(i)
        else:
            machine_B_jobs.append(i)

    total_A = sum(a[i] for i in machine_A_jobs)
    total_B = sum(b[i] for i in machine_B_jobs)

    print("\nMachine A 배정 작업:")
    print([f"t{i+1}" for i in machine_A_jobs])
    print("Machine A 총 작업시간:", total_A)

    print("\nMachine B 배정 작업:")
    print([f"t{i+1}" for i in machine_B_jobs])
    print("Machine B 총 작업시간:", total_B)

    print("\nMachine A 작업 순서:")
    for i in sorted(machine_A_jobs, key=lambda k: S[k].X):
        print(
            f"t{i+1}: "
            f"start={S[i].X:.0f}, "
            f"finish={C[i].X:.0f}, "
            f"processing={a[i]}"
        )

    print("\nMachine B 작업 순서:")
    for i in sorted(machine_B_jobs, key=lambda k: S[k].X):
        print(
            f"t{i+1}: "
            f"start={S[i].X:.0f}, "
            f"finish={C[i].X:.0f}, "
            f"processing={b[i]}"
        )

    print("\nx[i,j] = 1인 순서쌍:")
    for i in range(n):
        for j in range(n):
            if i != j and x[i, j].X > 0.5:
                print(f"x[{i+1},{j+1}] = 1  즉, t{j+1}가 t{i+1}보다 늦게 생산")

else:
    print("최적해를 찾지 못했습니다.")