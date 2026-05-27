import warp as wp
import numpy as np

@wp.func
def compute_fixed_corotated_pk1(F: wp.mat33, mu: float, lam: float) -> wp.mat33:
    # 1. 수정됨: Warp 내장 svd3 함수를 이용한 직관적 반환
    U, sigma, V = wp.svd3(F)
    
    detU = wp.determinant(U)
    detV = wp.determinant(V)
    s3 = sigma[2]
    
    U_corrected = U
    if detU * detV < 0.0:
        s3 = -sigma[2]
        # 2. 수정됨: wp.mat33 대신 wp.matrix_from_cols 사용
        U_corrected = wp.matrix_from_cols(
            wp.vec3(U[0,0], U[1,0], U[2,0]),
            wp.vec3(U[0,1], U[1,1], U[2,1]),
            wp.vec3(-U[0,2], -U[1,2], -U[2,2])
        )
        
    tr_sigma_minus_3 = sigma[0] + sigma[1] + s3 - 3.0
    
    p1 = 2.0 * mu * (sigma[0] - 1.0) + lam * tr_sigma_minus_3
    p2 = 2.0 * mu * (sigma[1] - 1.0) + lam * tr_sigma_minus_3
    p3 = 2.0 * mu * (s3 - 1.0) + lam * tr_sigma_minus_3
    
    # 3. 수정됨: wp.mat33 대신 wp.matrix_from_cols 사용
    P_diag = wp.matrix_from_cols(
        wp.vec3(p1, 0.0, 0.0),
        wp.vec3(0.0, p2, 0.0),
        wp.vec3(0.0, 0.0, p3)
    )
    
    return U_corrected * P_diag * wp.transpose(V)


@wp.kernel
def compute_element_forces_kernel(
    x: wp.array(dtype=wp.vec3),
    indices: wp.array(dtype=wp.vec4i),
    Dm_inv: wp.array(dtype=wp.mat33),
    vol: wp.array(dtype=float),
    mu: float,
    lam: float,
    f: wp.array(dtype=wp.vec3)
):
    tid = wp.tid()
    i, j, k, l = indices[tid][0], indices[tid][1], indices[tid][2], indices[tid][3]
    
    # 비정형 메시 기하를 기반으로 Deformation Gradient 도출
    Ds = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i])
    F = Ds * Dm_inv[tid]
    
    P = compute_fixed_corotated_pk1(F, mu, lam)
    H = -vol[tid] * P * wp.transpose(Dm_inv[tid])
    
    f1 = wp.vec3(H[0,0], H[1,0], H[2,0])
    f2 = wp.vec3(H[0,1], H[1,1], H[2,1])
    f3 = wp.vec3(H[0,2], H[1,2], H[2,2])
    f0 = -(f1 + f2 + f3)
    
    wp.atomic_add(f, i, f0)
    wp.atomic_add(f, j, f1)
    wp.atomic_add(f, k, f2)
    wp.atomic_add(f, l, f3)


@wp.kernel
def integrate_and_rigid_mesh_contact_kernel(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    vars_boundary: wp.array(dtype=int),
    indenter_mesh_id: wp.uint64,       # Warp 내장 BVH 가속 핸들 고유 ID
    indenter_vel: wp.vec3,
    contact_query_radius: float,
    dt: float,
    gravity: wp.vec3
):
    tid = wp.tid()
    if vars_boundary[tid] == 1:
        v[tid] = wp.vec3(0.0, 0.0, 0.0)
        f[tid] = wp.vec3(0.0, 0.0, 0.0)
        return
        
    total_f = f[tid] + gravity * mass[tid]
    v_next = v[tid] + (total_f / mass[tid]) * dt
    x_next = x[tid] + v_next * dt
    
    # --- 정밀 Rigid Trimesh 가속 BVH 레이어 탐색 ---
    face_id = int(-1)
    face_u = float(0.0)
    face_v = float(0.0)
    sign = float(0.0)
    
    # 주위 공간을 탐색하여 정밀 내부 침투 판정 (sign < 0 일때 내부 진입)
    if wp.mesh_query_point(indenter_mesh_id, x_next, contact_query_radius, sign, face_id, face_u, face_v):
        if sign < 0.0: 
            # 가장 인접한 Trimesh의 충돌 지점 절대 위치 역산
            closest_p = wp.mesh_eval_position(indenter_mesh_id, face_id, face_u, face_v)
            
            delta = closest_p - x_next
            dist = wp.length(delta)
            if dist > 1e-10:
                n = delta / dist
                x_next = x_next + delta
                v_next = indenter_vel
            
    v[tid] = v_next
    x[tid] = x_next
    f[tid] = wp.vec3(0.0, 0.0, 0.0)


class HighPrecisionFEMSolver:
    def __init__(self, nodes_np, tets_np, boundary_indices_np, E, nu, density, gravity_np, contact_query_radius, device):
        self.device = device
        self.num_nodes = len(nodes_np)
        self.num_tets = len(tets_np)
        self.contact_query_radius = contact_query_radius
        
        self.x = wp.array(nodes_np, dtype=wp.vec3, device=self.device)
        self.v = wp.zeros(self.num_nodes, dtype=wp.vec3, device=self.device)
        self.f = wp.zeros(self.num_nodes, dtype=wp.vec3, device=self.device)
        self.indices = wp.array(tets_np, dtype=wp.vec4i, device=self.device)
        self.boundary = wp.array(boundary_indices_np, dtype=int, device=self.device)
        
        self.mu = E / (2.0 * (1.0 + nu))
        self.lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.density = density
        self.gravity = wp.vec3(*gravity_np)
        
        self.mass = wp.zeros(self.num_nodes, dtype=float, device=self.device)
        self.Dm_inv = wp.zeros(self.num_tets, dtype=wp.mat33, device=self.device)
        self.vol = wp.zeros(self.num_tets, dtype=float, device=self.device)
        
        self._precompute_rest_state(nodes_np, tets_np)

    def _precompute_rest_state(self, nodes, tets):
        Dm_inv_host = np.zeros((self.num_tets, 3, 3), dtype=np.float32)
        vol_host = np.zeros(self.num_tets, dtype=np.float32)
        mass_host = np.zeros(self.num_nodes, dtype=np.float32)
        
        for idx, tet in enumerate(tets):
            x0, x1, x2, x3 = nodes[tet[0]], nodes[tet[1]], nodes[tet[2]], nodes[tet[3]]
            Dm = np.column_stack([x1 - x0, x2 - x0, x3 - x0])
            
            det = np.linalg.det(Dm)
            eps = 1e-18
            if abs(det) < eps:
                print(f"[Warning] Degenerate tet detected at {idx}")
                continue
            if det < 0.0:
                # orientation correction
                tet[2], tet[3] = tet[3], tet[2]

                x0, x1, x2, x3 = nodes[tet[0]], nodes[tet[1]], nodes[tet[2]], nodes[tet[3]]
                Dm = np.column_stack([x1 - x0, x2 - x0, x3 - x0])

                det = np.linalg.det(Dm)
            vol_host[idx] = det / 6.0
            Dm_inv_host[idx] = np.linalg.inv(Dm)
            
            m_element = vol_host[idx] * self.density
            for n_idx in tet:
                mass_host[n_idx] += m_element * 0.25
                
        self.Dm_inv = wp.array(Dm_inv_host, dtype=wp.mat33, device=self.device)
        self.vol = wp.array(vol_host, dtype=float, device=self.device)
        self.mass = wp.array(mass_host, dtype=float, device=self.device)

    def step(self, indenter_wp_mesh, indenter_vel_np, dt):
        wp.launch(
            kernel=compute_element_forces_kernel,
            dim=self.num_tets,
            inputs=[self.x, self.indices, self.Dm_inv, self.vol, self.mu, self.lam, self.f],
            device=self.device
        )
        wp.launch(
            kernel=integrate_and_rigid_mesh_contact_kernel,
            dim=self.num_nodes,
            inputs=[
                self.x, self.v, self.f, self.mass, self.boundary,
                indenter_wp_mesh.id, wp.vec3(*indenter_vel_np), self.contact_query_radius, dt, self.gravity, 
            ],
            device=self.device
        )