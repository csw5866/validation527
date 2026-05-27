import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
import scipy.ndimage as ndimage

# ==========================================
# 1. 시뮬레이션 및 광학 환경 설정
# ==========================================
# 파일 입출력 설정
NPY_PATH = "final_deformed_mla_512_fem(2000,flat).npy"
SAVE_IMG_PATH = "results/report_visualization.png"
os.makedirs(os.path.dirname(SAVE_IMG_PATH), exist_ok=True)

# 해상도 및 공간 스케일
res = 512
pixel_size = 2.6e-6
Lx = res * pixel_size
Lz = res * pixel_size

# 매질 및 광학 조건
n_el = 1.4
wl0 = 633e-9                # 진공 파장 (633nm)
k0 = 2 * np.pi / wl0        # 진공 파수
wl_el = wl0 / n_el          # 매질(엘라스토머) 내부 유효 파장

lens_pitch = 100e-6     # 약 100um
target_sag = 5e-6       # 5um (높이)
lens_radius = lens_pitch / 2
Radius_of_curvature = (lens_radius**2) / (2 * target_sag)
focal_length = Radius_of_curvature * n_el / (n_el - 1)


# 기하학 및 압입자(Indenter) 정보
ref_height = 50e-6          # Base thickness (50um)
R_ind = 0.4e-3              # 구형 압입자 반경 (0.4mm)
ind_X, ind_Z = 0.665e-3, 0.665e-3  # 압입자 중심 X, Z 좌표
ind_Y0 = 0.458e-3           # 압입자 초기 Y 중심 위치
y_min0 = 58e-6              # 초기 최하단 점 (0.458 - 0.4 = 0.058mm = 58um)

# 시뮬레이션 이동량 (사용자 설정에 맞게 변경)
total_steps = 2000
dt = 5e-8
v_y = 0.5  # 0.5 m/s 속도로 누른다고 가정
dy = total_steps * dt * v_y  # 총 침투 깊이 (Total Penetration)

# ==========================================
# 2. 분석용 데이터 연산
# ==========================================
# 1) 지오메트리 수식 (교차 반경)
# 현재 압입자 중심 Y 좌표
current_ind_Y = ind_Y0 - dy
# Base Plane (Y = ref_height)과의 거리
dist_to_base = current_ind_Y - ref_height
d_penetration = R_ind - dist_to_base
print(f"Penetration Depth: {d_penetration*1e6:.1f} um")

# 피타고라스 정리로 Base Plane에서의 교차 원 반경(r) 계산
r_intersect = 0.0
if dist_to_base**2 < R_ind**2:
    r_intersect = np.sqrt(R_ind**2 - dist_to_base**2)

# 2) .npy 데이터 로드 및 광학 위상차 맵 구성
if not os.path.exists(NPY_PATH):
    print(f"⚠️ [WARNING] '{NPY_PATH}' not found. Generating synthetic heightmap for demonstration.")
    hmap = np.zeros((res, res))
else:
    hmap = np.load(NPY_PATH)

if False:
    smoothing_sigma = 1.5   # 클수록 스무딩 강해짐, sigma는 물리적 척도가 아닌 인접 픽셀 단위로 설정 (예: 1.5는 약 4픽셀 범위에서 스무딩)
    h_profile = hmap - ref_height
    hmap = ref_height + ndimage.gaussian_filter(h_profile, sigma=smoothing_sigma)   # boundary artifact 완화 위해 profile만 스무딩


# 순수 렌즈 프로파일 추출 (전체 높이에서 Base 두께 제외)
profile_h = hmap - ref_height
# 눌림으로 인해 음수가 된 영역(침투 영역)도 그대로 위상에 반영되도록 유지

# 진공 파수(k0)와 굴절률 차이(n_el - 1.0)를 이용한 위상 지연 배열 생성
U_in = np.exp(1j * k0 * (n_el - 1.0) * profile_h)

# ==========================================
# 3. ASM 전파 (Circular Convolution 방지 Padding 적용)
# ==========================================
def propagate_asm_padded(u_in, z, wl, px):
    Ny, Nx = u_in.shape
    # 원본 크기만큼 0으로 패딩 (가로/세로 2배 확장 -> 1024x1024)
    pad_y, pad_x = Ny // 2, Nx // 2
    u_padded = np.pad(u_in, ((pad_y, pad_y), (pad_x, pad_x)), mode='constant')
    
    Ny_p, Nx_p = u_padded.shape
    fx = np.fft.fftfreq(Nx_p, d=px)
    fy = np.fft.fftfreq(Ny_p, d=px)
    FX, FY = np.meshgrid(fx, fy)
    
    arg = 1 - (wl * FX)**2 - (wl * FY)**2
    mask = arg >= 0
    H = np.zeros_like(arg, dtype=complex)
    H[mask] = np.exp(1j * (2*np.pi/wl) * z * np.sqrt(arg[mask]))
    
    U_f = np.fft.fft2(u_padded)
    U_out_padded = np.fft.ifft2(U_f * H)
    
    # 패딩된 바깥 영역을 잘라내고 원래의 중심 영역(512x512)만 반환
    return U_out_padded[pad_y:pad_y+Ny, pad_x:pad_x+Nx]

print(f"[ASM] Propagating to f = {focal_length*1e3:.2f} mm inside Elastomer...")
U_focus = propagate_asm_padded(U_in, focal_length, wl_el, pixel_size)
Intensity = np.abs(U_focus)**2

# ==========================================
# 4. 보고서용 고품질 시각화 (1x3 Layout)
# ==========================================
fig = plt.figure(figsize=(18, 5.5))
plt.rcParams.update({'font.size': 11})

# Extents in mm for cleaner axes
extent_mm = [0, Lx*1e3, 0, Lz*1e3]
x_coords = np.linspace(0, Lx, res)
z_coords = np.linspace(0, Lz, res)
X, Z = np.meshgrid(x_coords, z_coords)

# ---------------------------------------------------------
# [Subplot 1] 2D Heightmap & Indenter Intersection
# ---------------------------------------------------------
ax1 = fig.add_subplot(1, 3, 1)
im1 = ax1.imshow(hmap * 1e6, cmap='turbo', extent=extent_mm, origin='lower')
ax1.set_title("1. Final Deformed Heightmap (2D)\nwith Indenter Intersection", fontweight='bold')
ax1.set_xlabel("X (mm)")
ax1.set_ylabel("Z (mm)")

# 교차 반경(r_intersect)이 존재하면 점선 원으로 시각화
if r_intersect > 0:
    circle = patches.Circle((ind_X*1e3, ind_Z*1e3), r_intersect*1e3, 
                            linewidth=2.5, edgecolor='white', linestyle='--', facecolor='none')
    ax1.add_patch(circle)
    ax1.plot(ind_X*1e3, ind_Z*1e3, 'w+', markersize=10) # 중심점
    ax1.text(0.05, 0.95, f"Intersection Radius: {r_intersect*1e6:.1f} um", 
             transform=ax1.transAxes, color='white', fontweight='bold', va='top')
fig.colorbar(im1, ax=ax1, label='Height (um)', fraction=0.046, pad=0.04)

# ---------------------------------------------------------
# [Subplot 2] 3D Surface with Spherical Indenter
# ---------------------------------------------------------
ax2 = fig.add_subplot(1, 3, 2, projection='3d')
# 빠른 렌더링을 위해 stride 적용 (보고서용으로 충분히 부드러움)
surf = ax2.plot_surface(X*1e3, Z*1e3, hmap*1e6, cmap='turbo', 
                        linewidth=0, antialiased=True, rstride=4, cstride=4, alpha=0.8)

# 압입자(Sphere) 3D 기하학 생성
u = np.linspace(0, 2 * np.pi, 40)
v = np.linspace(0, np.pi, 40)
Xs = ind_X*1e3 + (R_ind*1e3) * np.outer(np.cos(u), np.sin(v))
Zs = ind_Z*1e3 + (R_ind*1e3) * np.outer(np.sin(u), np.sin(v))
Ys = current_ind_Y*1e6 + (R_ind*1e6) * np.outer(np.ones(np.size(u)), np.cos(v))

# 하단부(엘라스토머와 맞닿는 부분)만 그리기 위해 Ys 범위를 잘라냄
Ys_clipped = np.copy(Ys)
Ys_clipped[Ys > current_ind_Y*1e6 + 50] = np.nan # 구의 위쪽 절반 투명화 처리

ax2.plot_surface(Xs, Zs, Ys_clipped, color='white', alpha=0.15, edgecolor='white', linewidth=0.5)

ax2.set_title("2. 3D Topography & Indenter Position", fontweight='bold')
ax2.set_xlabel("X (mm)")
ax2.set_ylabel("Z (mm)")
ax2.set_zlabel("Height (um)")
# 높이 축(Z축) 뷰잉 각도 및 비율 조정
ax2.view_init(elev=25, azim=-45)
ax2.set_zlim([30, max(current_ind_Y*1e6, 60)])

# ---------------------------------------------------------
# [Subplot 3] ASM Intensity Result (Focal Plane)
# ---------------------------------------------------------
ax3 = fig.add_subplot(1, 3, 3)
im3 = ax3.imshow(Intensity, cmap='hot', extent=extent_mm, origin='lower')
ax3.set_title(f"3. Focal Intensity (ASM)\nPropagation Depth = {focal_length*1e3:.2f} mm", fontweight='bold')
ax3.set_xlabel("X (mm)")
ax3.set_ylabel("Z (mm)")

# [추가됨] ASM 결과에도 매우 약하게(alpha=0.3) 압입자 교차 반경 표시
if r_intersect > 0:
    circle3 = patches.Circle((ind_X*1e3, ind_Z*1e3), r_intersect*1e3, 
                            linewidth=1.0, edgecolor='white', linestyle=':', facecolor='none', alpha=0.4)
    ax3.add_patch(circle3)
    ax3.plot(ind_X*1e3, ind_Z*1e3, 'w+', markersize=8, alpha=0.4) # 중심점

fig.colorbar(im3, ax=ax3, label='Intensity (a.u.)', fraction=0.046, pad=0.04)

# 레이아웃 정리 및 저장
plt.tight_layout()
plt.savefig(SAVE_IMG_PATH, dpi=300, bbox_inches='tight')
print(f"✅ Report visualization successfully saved to: {SAVE_IMG_PATH}")

plt.show()