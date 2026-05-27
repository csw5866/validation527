import pyvista as pv
import os

# 에러를 발생시키던 주피터용 설정 코드를 제거했습니다.

vtk_path = "output/gt_elastomer_0039.vtk"

if not os.path.exists(vtk_path):
    print(f"[오류] 파일이 존재하지 않습니다: {vtk_path}")
else:
    print(f"1. {vtk_path} 파일을 로드합니다...")
    mesh = pv.read(vtk_path)
    
    # 데이터가 비어있는지 텍스트로 확인
    print("="*40)
    print("로드된 VTK 메시 상세 정보:")
    print(mesh)
    print("="*40)
    
    # 시각화 창 생성
    plotter = pv.Plotter()
    
    # 메쉬 데이터 장착
    plotter.add_mesh(mesh, show_edges=True, color="lightblue", line_width=1)
    plotter.show_grid()
    plotter.add_axes()
    
    print("2. 3D 팝업 창을 띄웁니다... (창을 닫으면 debug_render.png 가 저장됩니다)")
    
    plotter.view_isometric()
    # 일반 터미널 환경에 맞게 창을 띄우고 스크린샷도 남깁니다.
    plotter.show(screenshot="debug_render.png")