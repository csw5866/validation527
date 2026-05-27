import numpy as np
import pyvista as pv
import tetgen
import os
import struct
from scipy.interpolate import griddata

def generate_high_precision_mesh(npy_path, res, pixel_size, thickness, mesh_quality=1.3, downsample=2):
    """
    [최종 최적화 버전] 
    downsample 인자를 추가하여 512x512 해상도의 메모리 폭발을 방지합니다.
    하단은 Y=0 평면, 상단은 thickness + hmap 구조를 완벽하게 정밀 유지합니다.
    """
    print(f"[Preprocess] Loading .npy Heightmap (Downsample={downsample}) for Flat-Bottom Meshing...")
    if os.path.exists(npy_path):
        hmap = np.load(npy_path).astype(np.float32)
    else:
        print(f"[Warning] {npy_path} 파일이 없어 평평한 임시 형상으로 대체합니다.")
        hmap = np.zeros((res[0], res[1]), dtype=np.float32)
        
    # 1. 고해상도 데이터의 연산 최적화를 위한 다운샘플링 적용
    if downsample > 1:
        hmap = hmap[::downsample, ::downsample]
        # 중요: 샘플링 격자가 넓어진 만큼 단위 픽셀 크기도 물리적으로 확대되어야 치수가 유지됩니다.
        pixel_size = pixel_size * downsample
        
    nx, ny = hmap.shape
    
    # 2. X, Z 평면 격자 구성
    x = np.arange(0, nx) * pixel_size
    z = np.arange(0, ny) * pixel_size
    X, Z = np.meshgrid(x, z, indexing='ij')
    
    # 3. 3D 볼륨 격자 좌표 직접 매핑 (바닥 Y=0 ~ 상단 Y=thickness + hmap)
    nz_layers = 5 
    X_3d = np.repeat(X[:, np.newaxis, :], nz_layers, axis=1)
    Z_3d = np.repeat(Z[:, np.newaxis, :], nz_layers, axis=1)
    Y_3d = np.zeros_like(X_3d)
    
    for j in range(nz_layers):
        fraction = j / (nz_layers - 1)
        # 하단(j=0)은 0, 상단(j=last)은 thickness + hmap으로 완벽한 기하학적 형상 정의
        Y_3d[:, j, :] = fraction * (thickness + hmap)
        
    # PyVista 구조 격자 생성 후 외곽 표면(Water-tight PolyData Shell)만 정밀하게 추출
    volume_grid = pv.StructuredGrid(X_3d, Y_3d, Z_3d)
    closed_surface = volume_grid.extract_surface()
    closed_surface = closed_surface.triangulate() # TetGen 입력을 위해 삼각형화

    closed_surface = closed_surface.clean()
    
    print("[Preprocess] Invoking TetGen Engine for Unstructured Tetrahedralization...")
    # 4. TetGen 인스턴스 생성 및 고품질 비정형 사면체화 수행
    tet = tetgen.TetGen(closed_surface)
    tet.tetrahedralize(order=1, quality=True, switches=f"q{mesh_quality}")
    
    fem_mesh = tet.grid
    nodes = np.array(fem_mesh.points, dtype=np.float32)
    cells = fem_mesh.cells.reshape(-1, 5)
    tets = np.array(cells[:, 1:], dtype=np.int32)
    
    # 5. 고정 바닥 경계 조건 설정 (Y 좌표가 완전히 0인 노드 구속)
    boundary_flags = np.zeros(len(nodes), dtype=np.int32)
    tolerance = 1e-7 
    for idx, pos in enumerate(nodes):
        if abs(pos[1]) < tolerance:
            boundary_flags[idx] = 1 # 1: 완전 고정 기저 경계노드 (No-slip 고정 바닥)
            
    print(f"[Preprocess] Success! Nodes: {len(nodes)}, Tets: {len(tets)} (Effective Res: {nx}x{ny})")
    return nodes, tets, boundary_flags


def load_stl_rigid_body(stl_path, stl_scale=1e-3):
    """ 
    바이너리 기반 .stl 압입자 표면 메시를 파싱합니다.
    stl_scale: STL 파일의 단위가 mm일 경우 1e-3을 곱해 m(미터) 단위로 강제 변환합니다.
    """
    if not os.path.exists(stl_path):
        # 대안용 테스트용 피라미드 Trimesh 구조 빌드 (이미 m 단위이므로 scale 적용 안함)
        verts = np.array([[0.00066, 0.00005, 0.00066], [0.0004, 0.00015, 0.0004], 
                          [0.0008, 0.00015, 0.0004], [0.00066, 0.00015, 0.0008]], dtype=np.float32)
        faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]], dtype=np.int32)
        return verts, faces

    with open(stl_path, 'rb') as f:
        f.read(80) # Header 건너뛰기
        num_triangles = struct.unpack('<I', f.read(4))[0]
        verts_list = []
        faces_list = []
        vert_idx = 0
        
        for _ in range(num_triangles):
            data = f.read(50)
            if len(data) < 50:
                break
            v = struct.unpack('<ffffffffffffH', data)
            
            # [수정됨] 파일에서 읽은 raw 값에 stl_scale(1e-3)을 곱해 mm -> m 변환을 수행합니다.
            verts_list.append([v[3] * stl_scale, v[4] * stl_scale, v[5] * stl_scale])
            verts_list.append([v[6] * stl_scale, v[7] * stl_scale, v[8] * stl_scale])
            verts_list.append([v[9] * stl_scale, v[10] * stl_scale, v[11] * stl_scale])
            
            faces_list.append([vert_idx, vert_idx+1, vert_idx+2])
            vert_idx += 3
            
    return np.array(verts_list, dtype=np.float32), np.array(faces_list, dtype=np.int32)


def export_unstructured_vtk(filename, nodes, tets):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("FEM GroundTruth Solution\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(nodes)} float\n")
        for pos in nodes:
            f.write(f"{pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}\n")
        f.write(f"\nCELLS {len(tets)} {len(tets) * 5}\n")
        for tet in tets:
            f.write(f"4 {tet[0]} {tet[1]} {tet[2]} {tet[3]}\n")
        f.write(f"\nCELL_TYPES {len(tets)}\n")
        for _ in range(len(tets)):
            f.write("10\n")

def export_deformed_heightmap_to_npy(filename, current_nodes, initial_nodes, thickness, original_res, original_pixel_size):
    """
    FEM 시뮬레이션으로 변형된 3D 노드 좌표를 받아, 
    최상단 표면만 추출한 뒤 원본 해상도(예: 512x512)의 .npy 파일로 정밀 보간하여 저장합니다.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # 1. 초기 상태에서 최상단 표면에 위치했던 노드들만 필터링 (가장 높은 Y값을 가졌던 노드들)
    # 초기 기저 두께(thickness)보다 위에 있는 노드들을 표면 노드로 간주합니다.
    # 안전하게 두께의 90% 이상 높이에 있던 노드들을 표면 후보로 잡습니다.
    top_surface_mask = initial_nodes[:, 1] >= (thickness * 0.9)
    
    # 변형된 상태에서의 표면 노드들의 3차원 좌표 추출
    deformed_surface_nodes = current_nodes[top_surface_mask]
    
    # 보간에 사용할 입력 데이터: 변형된 X, Z 좌표 -> 변형된 Y(높이) 값
    points_xz = deformed_surface_nodes[:, [0, 2]] # (N, 2) 크기의 [X, Z] 배열
    values_y = deformed_surface_nodes[:, 1]       # (N,) 크기의 [Y] 배열 (현재 높이)
    
    # 2. 원본 해상도(512x512)에 맞는 깨끗한 정형 격자(Grid) 생성
    nx, ny = original_res
    grid_x = np.arange(0, nx) * original_pixel_size
    grid_z = np.arange(0, ny) * original_pixel_size
    GRID_X, GRID_Z = np.meshgrid(grid_x, grid_z, indexing='ij')
    
    print(f"[Postprocess] Interpolating unstructured FEM nodes into structured {nx}x{ny} grid...")
    
    # 3. SciPy griddata를 이용한 고정밀 공간 보간 수행
    # 'linear' 보간을 기본으로 하되, 외곽 영역에 빈틈이 생기지 않도록 'nearest'를 하이브리드로 적용합니다.
    deformed_hmap = griddata(points_xz, values_y, (GRID_X, GRID_Z), method='linear')
    
    # 혹시 모를 외곽 결측치(NaN)를 주변부 값으로 채움
    nan_mask = np.isnan(deformed_hmap)
    if np.any(nan_mask):
        deformed_hmap_nearest = griddata(points_xz, values_y, (GRID_X, GRID_Z), method='nearest')
        deformed_hmap[nan_mask] = deformed_hmap_nearest[nan_mask]
        
    # 4. 물리적 절대 Y 좌표에서 기저 두께(thickness)를 빼서 순수한 'Sag(굴곡 높이)' 프로파일만 남길 수도 있습니다.
    # 여기서는 최종 변형된 절대 Y 높이 지도를 그대로 저장합니다.
    np.save(filename, deformed_hmap)
    print(f"[Success] Deformed heightmap saved to {filename} (Shape: {deformed_hmap.shape})")
    
    return deformed_hmap