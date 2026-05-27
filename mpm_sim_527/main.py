import yaml
import warp as wp
import time  
from src.solver import MPMSolver


total_start = time.perf_counter()
wp.init()
with open('input/indentation.yaml', 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
print("\n[프로파일링 시작] 전체 파이프라인 가동...")


# ==========================================
# [구간 1] 전처리 및 초기화 (Pre-processing)
# ==========================================
init_start = time.perf_counter()

solver = MPMSolver(cfg)

wp.synchronize()
init_end = time.perf_counter()
init_time = init_end - init_start
print(f"✅ 초기화 및 파티클 생성 완료: {init_time:.4f} 초")

solve_start = time.perf_counter()

for step in range(cfg["steps"]):
    solver.step()


wp.synchronize()
solve_end = time.perf_counter()
solve_time = solve_end - solve_start
print(f"✅ 메인 솔버 해석 완료 ({cfg['steps']} 스텝): {solve_time:.4f} 초")

# ==========================================
# 최종 리포트 출력
# ==========================================
total_end = time.perf_counter()
total_time = total_end - total_start

print("\n" + "="*50)
print(f" [MPM 성능 측정 결과 리포트]")
print(f" - 초기화(파티클 생성 등): {init_time:.4f} 초 ({(init_time/total_time)*100:.1f}%)")
print(f" - 메인 연산(힘, 적분 등): {solve_time:.4f} 초 ({(solve_time/total_time)*100:.1f}%)")
print(f" - 1스텝당 평균 연산 속도: {(solve_time / cfg['steps']) * 1000:.3f} ms/step")
print(f" ------------------------------------------------")
print(f" 🌟 전체 파이프라인 총 소모 시간: {total_time:.4f} 초")
print("="*50)
