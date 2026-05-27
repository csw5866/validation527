import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ==========================================
# 1. 시스템 파라미터 최적화 (Aliasing 방지)
# ==========================================
res = 512
wavelength = 633e-9      # 633nm (He-Ne Laser)
k = 2 * np.pi / wavelength
n_el = 1.4
wavelength_medium = wavelength / n_el


# [Sampling 조건 설정] 
# 픽셀 사이즈를 2.5um 정도로 설정하여 Aliasing 방지
pixel_size = 2.6e-6 
Lx = res * pixel_size    # 약 1.92mm
Ly = Lx

# MLA 설계 (이전 대형 스케일에서 정밀 스케일로 다운사이징)
lens_pitch = 100e-6     # 약 100um
target_sag = 5e-6       # 5um (높이)

# 곡률 반경 및 초점 거리 계산
lens_radius = lens_pitch / 2
Radius_of_curvature = (lens_radius**2) / (2 * target_sag)
focal_length = Radius_of_curvature * n_el / (n_el - 1)

# 1. 데이터 불러오기
file_path = "mla_heightmap_512.npy"  # 파일 경로를 입력하세요
data = np.load(file_path)

# 2. 좌표 축 설정 (512x512 해상도 기준)
ny, nx = data.shape
x = np.linspace(0, nx, nx)
y = np.linspace(0, ny, ny)
X, Y = np.meshgrid(x, y)

# 3. 시각화 시작
fig = plt.figure(figsize=(14, 6))

# --- 2D Plot ---
ax1 = fig.add_subplot(131)
im = ax1.imshow(data, cmap='viridis', origin='lower')
ax1.set_title("2D Heightmap")
plt.colorbar(im, ax=ax1, label='Height')

# --- 3D Plot ---
ax2 = fig.add_subplot(132, projection='3d')
# rcount, ccount는 렌더링 속도를 위해 샘플링 밀도를 조절합니다 (512 전체는 무거울 수 있음)
surf = ax2.plot_surface(X, Y, data, cmap='viridis', 
                        rcount=256, ccount=256, antialiased=True)
ax2.set_title("3D Surface View")
fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=10)

def propagate_asm(u_in, z, wl, px):
    Ny, Nx = u_in.shape
    
    # 1. Zero Padding (2배 확장)
    # FFT의 Circular Convolution을 Linear Convolution처럼 작동하게 만듭니다.
    pad_y, pad_x = Ny // 2, Nx // 2
    u_padded = np.pad(u_in, ((pad_y, pad_y), (pad_x, pad_x)), mode='constant')
    
    # 확장된 크기에서의 파라미터 재설정
    Ny_p, Nx_p = u_padded.shape
    fx = np.fft.fftfreq(Nx_p, d=px)
    fy = np.fft.fftfreq(Ny_p, d=px)
    FX, FY = np.meshgrid(fx, fy)
    
    # 2. 전달 함수 (Transfer Function) 계산
    arg = 1 - (wl * FX)**2 - (wl * FY)**2
    mask = arg >= 0
    H = np.zeros_like(arg, dtype=complex)
    
    # [심화] Band-limited ASM을 위한 필터링 (선택 사항)
    # 전파 거리 z가 멀어질 때 생기는 에일리어싱을 방지하기 위해 주파수 대역을 제한하기도 합니다.
    H[mask] = np.exp(1j * (2*np.pi/wl) * z * np.sqrt(arg[mask]))
    
    # 3. 전파 수행 (확장된 도메인에서)
    U_f = np.fft.fft2(u_padded)
    U_out_padded = np.fft.ifft2(U_f * H)
    
    # 4. Cropping (중앙의 원래 영역만 추출)
    # 패딩된 영역 덕분에 경계면에서의 Wrap-around 영향이 중앙부까지 침범하지 못합니다.
    U_out = U_out_padded[pad_y:pad_y+Ny, pad_x:pad_x+Nx]
    
    return U_out

U_in = np.exp(1j * k * (n_el - 1) * data)
# 초점 거리(f)만큼 전파
print(f"🔄 Propagating to focus (z = {focal_length*1000:.2f} mm)...")
U_focus = propagate_asm(U_in, focal_length, wavelength_medium, pixel_size)
Intensity = np.abs(U_focus)**2

ax1 = fig.add_subplot(133)
im2 = ax1.imshow(Intensity, cmap='hot', extent=[-Lx/2*1e3, Lx/2*1e3, -Ly/2*1e3, Ly/2*1e3])
ax1.set_title(f"Intensity at z={focal_length*1000:.1f}mm")
plt.colorbar(im2, fraction=0.046, pad=0.04)


plt.tight_layout()
plt.show()