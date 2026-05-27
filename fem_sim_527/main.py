import yaml
import numpy as np
import time
import os
import warp as wp

from src.mesh_utils import export_deformed_heightmap_to_npy, generate_high_precision_mesh, load_stl_rigid_body, export_unstructured_vtk
from src.fem_solver import HighPrecisionFEMSolver

def main():
    total_start = time.perf_counter()
    print("[Main] Initializing Ground-Truth Pipeline...")
    with open('indentation.yaml', 'r', encoding='utf-8') as f:  # <--- 인코딩 옵션 추가
        config = yaml.safe_load(f)
    device = config['device']
    wp.init()
    
    out_dir = config['output_dir']
    os.makedirs(out_dir, exist_ok=True)
    

    # ==========================================
    # [구간 1] 전처리 및 초기화 (Pre-processing)
    # ==========================================
    init_start = time.perf_counter()


    # 1. TetGen 연동을 통한 비정형 유한요소 메시 빌드
    # mesh_quality를 1.25로 낮출수록 정교해지나 원소 수가 많아집니다.
    mesh_nodes, mesh_tets, boundary_flags = generate_high_precision_mesh(
        npy_path=config['mask_path'],
        res=config['res'],
        pixel_size=config['pixel_size'],
        thickness=config['mask_thickness'],
        mesh_quality=1.3 
    )
    
    # 2. 강체 Indenter Trimesh 로드 및 Warp 전용 BVH 구조체 바인딩
    ind_verts, ind_faces = load_stl_rigid_body(config['ind_path'])
    indenter_mesh = wp.Mesh(
        points=wp.array(ind_verts, dtype=wp.vec3, device=device),
        indices=wp.array(ind_faces.flatten(), dtype=int, device=device)
    )
    
    # 3. 고정밀 솔버 기동
    solver = HighPrecisionFEMSolver(
        nodes_np=mesh_nodes,
        tets_np=mesh_tets,
        boundary_indices_np=boundary_flags,
        E=float(config['E']),
        nu=float(config['nu']),
        density=float(config['density']),
        gravity_np=np.array(config['gravity'], dtype=np.float32),
        contact_query_radius=float(config['contact_query_radius']),
        device=device
    )
    
    wp.synchronize() # GPU 메모리 할당 및 BVH 트리 생성 대기
    init_end = time.perf_counter()
    init_time = init_end - init_start
    print(f"✅ 초기화 및 메시/BVH 생성 완료: {init_time:.4f} 초")

    dt = float(config['dt'])
    total_steps = config['steps']
    freq = config['export_freq'] if 'export_freq' in config else 50
    indenter_vel = np.array(config['ind_vel'], dtype=np.float32)
    
    # ==========================================
    # [구간 2] 순수 물리 엔진 해석 (Main Solver Loop)
    # ==========================================
    print("[Main] Running GPU Explicit Simulation Loop...")
    solve_start = time.perf_counter()
    
    for step in range(total_steps):
        if step > 0:
            # 강체 Trimesh 변위 업데이트 및 BVH 고속 재배치(refit)
            ind_verts += indenter_vel * dt
            indenter_mesh.points.assign(ind_verts)
            indenter_mesh.refit()
            
        # 단일 스텝 물리 계산 전진
        solver.step(indenter_mesh, indenter_vel, dt)
        
    wp.synchronize() # 수천 번의 커널 연산이 완전히 종료될 때까지 대기
    solve_end = time.perf_counter()
    solve_time = solve_end - solve_start
    print(f"✅ 메인 솔버 해석 완료 ({total_steps} 스텝): {solve_time:.4f} 초")

    # ... (기존 시뮬레이션 시간 전진 루프 완료 후) ...
    print("[Pipeline] Simulation loop finished. Extracting final Ground-Truth .npy...")
    
    # 1. GPU 메모리에 있는 최종 변형 좌표를 CPU 배열로 가져옴
    final_nodes_np = solver.x.numpy()
    
    # 2. 후처리 함수 호출 (원본 파일 경로, 현재 좌표, 초기 좌표, 원본 설정값 전달)
    final_npy_path = os.path.join(out_dir, "final_deformed_mla_512.npy")
    
    export_deformed_heightmap_to_npy(
        filename=final_npy_path,
        current_nodes=final_nodes_np,
        initial_nodes=mesh_nodes, # main.py 초반에 TetGen이 만들었던 초기 mesh_nodes 배열
        thickness=config['mask_thickness'],
        original_res=config['res'],       # [512, 512]
        original_pixel_size=config['pixel_size'] # 2.6e-6
    )
    
    total_end = time.perf_counter()
    total_time = total_end - total_start

    print("\n" + "="*50)
    print(f" [FEM 성능 측정 결과 리포트]")
    print(f" - 1. 초기화(Meshing 등): {init_time:.4f} 초 ({(init_time/total_time)*100:.1f}%)")
    print(f" - 2. 메인 연산(시뮬레이션): {solve_time:.4f} 초 ({(solve_time/total_time)*100:.1f}%)")
    print(f" - 1스텝당 평균 연산 속도: {(solve_time / total_steps) * 1000:.3f} ms/step")
    print(f" ------------------------------------------------")
    print(f" 🌟 전체 파이프라인 총 소모 시간: {total_time:.4f} 초")
    print("="*50)

if __name__ == "__main__":
    main()
