import warp as wp
import numpy as np
import os
import cv2
import scipy.ndimage as ndimage
from .kernels import *
from .scene import create_block_gpu
from .data_types import Particle


class MPMSolver:
    def __init__(self, cfg):
        # spacing: 입자 간격 (m), res: 입력 mask_profile 해상도, dx: MPM용 격자 간격 (m), thickness: mask_profile 높이에 추가되는 두께 (MPM에서만 사용, ASM 시 제외)
        # profile_hmax: mask_profile에서 예상되는 최대 높이
        # Nx/Ny/Nz: 입자 해상도, nx/ny/nz: 격자 해상도, Lx/Lz: 시뮬레이션 영역 크기 (m)
        self.device = cfg["device"]
        self.dt = float(cfg["dt"])
        self.pixel_size = float(cfg["pixel_size"])
        self.sampling = int(cfg["sampling"])
        self.dx = self.pixel_size * self.sampling
        self.inv_dx = 1.0 / self.dx
        self.Nx, self.Nz = int(cfg["res"][0]), int(cfg["res"][1])
        self.nx, self.nz = self.Nx // self.sampling + 1, self.Nz // self.sampling + 1
        self.Lx, self.Lz = (self.Nx - 1) * self.pixel_size, (self.Nz - 1) * self.pixel_size
        self.thickness = float(cfg["mask_thickness"])
        
        # y- direction grid, height setting
        self.profile_hmax = float(cfg["profile_hmax"])
        h_tot = self.profile_hmax + self.thickness
        self.ny = int(h_tot * 2.0 * self.inv_dx) + 2
        self.Ly = (self.ny - 1) * self.dx
        self.grid_size = self.nx * self.ny * self.nz
        self.min_b = wp.vec3(0.0, 0.0, 0.0)
        self.max_b = wp.vec3(self.Lx, self.Ly, self.Lz)
        
        E, nu = float(cfg["E"]), float(cfg["nu"])
        mu_val = E / (2.0 * (1.0 + nu))
        lam_val = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        
        self.ind_v = wp.vec3(*cfg["ind_vel"])
        self.gravity = wp.vec3(*cfg["gravity"])
        self.tot_steps = int(cfg["steps"])
        self.step_count = 0
        self.out_dir = cfg["output_dir"]

        self.particles = create_block_gpu(self.Nx, self.Nz, h_tot, self.pixel_size, self.thickness, float(cfg["density"]), cfg["mask_path"], cfg["ind_path"],
                                          self.min_b, self.max_b,
                                          self.device)
        self.np = len(self.particles)
        
        with wp.ScopedDevice(self.device):
            self.grid_v = wp.zeros(self.grid_size, dtype=wp.vec3)
            self.grid_m = wp.zeros(self.grid_size, dtype=float)
            self.mu = wp.array([mu_val], dtype=wp.float32)
            self.lam = wp.array([lam_val], dtype=wp.float32)

    def step(self):
        self.step_count += 1
        with wp.ScopedDevice(self.device):
            wp.launch(clear_grid, dim=self.grid_size, inputs=[self.grid_v, self.grid_m])
            wp.launch(p2g, dim=self.np, inputs=[self.particles, self.grid_v, self.grid_m, self.dx, self.inv_dx, self.dt, self.mu, self.lam, self.nx, self.ny, self.nz])
            wp.launch(grid_update, dim=self.grid_size, inputs=[self.grid_v, self.grid_m, self.gravity, self.dt, self.dx, self.nx, self.ny, self.nz])
            wp.launch(g2p, dim=self.np, inputs=[self.particles, self.grid_v, self.grid_m, self.ind_v, self.dx, self.inv_dx, self.dt, self.nx, self.ny, self.nz])

        if self.step_count == self.tot_steps:
                    # 1. GPU 버퍼 초기화 (엘라스토머는 0, 인덴터는 높은 값으로 초기화)
                    hmap_el_gpu = wp.zeros(shape=(self.Nx, self.Nz), dtype=float, device=self.device)
                    # 2. 커널 실행 (기존 .npy와 같은 해상도로 hmap 재구성)
                    wp.launch(compute_heightmaps_kernel, dim=self.np, inputs=[
                        self.particles, self.Nx, self.Nz, self.Lx, self.Lz, hmap_el_gpu
                    ])
                    # 3. CPU로 복사 
                    el_map = hmap_el_gpu.numpy()
                    os.makedirs(self.out_dir, exist_ok=True)
                    final_npy_path = os.path.join(self.out_dir, "final_deformed_mla_512.npy")
                    np.save(final_npy_path, el_map)
                    print(f"Step {self.step_count} completed, visuals saved.")
