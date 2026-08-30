import os
import glob
import numpy as np
from DataManager import DataManager
from CalcEngine import CalcEngine
from Calculator import Field, VectorField, SpatialField, Integrate, Curl_2D
from Analyzer import FrequencyAnalyzer

import matplotlib.pyplot as plt
import matplotlib.tri as mtri


def main():
    # Numpy 출력 옵션 예쁘게 설정
    np.set_printoptions(precision=6, suppress=True)

    # 1. 파일 경로 설정
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, 'ipmsm.results')
    res_dir = os.path.join(results_dir, 'res')

    json_path = os.path.join(results_dir, 'getdp_context.json')
    msh_path = os.path.join(results_dir, 'ipmsm.msh')

    dm = DataManager()

    # =========================================================
    # [TEST 1 & 2] Context 및 Mesh 데이터 로드
    # =========================================================
    print("=" * 60)
    print(" [TEST 1 & 2] Context(JSON) 및 Mesh 로드")
    print("=" * 60)
    try:
        dm.load_context(json_path)
        dm.load_mesh(msh_path)
    except Exception as e:
        print(f"❌ 기초 데이터 로드 실패: {e}")
        return

    # =========================================================
    # [TEST 3] 시변계 필드 결과 다차원 텐서 구축
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 3] 시변계 필드 결과 다차원 텐서 구축")
    print("=" * 60)

    az_files = sorted(glob.glob(os.path.join(res_dir, 'Az.pos_*')))
    j_files = sorted(glob.glob(os.path.join(res_dir, 'J.pos_*')))

    if not az_files:
        print("⚠️ Az.pos_* 파일들을 찾을 수 없습니다. 경로를 확인해 주세요.")
        return

    dt = dm.time_step
    time_array = [(i + 1) * dt for i in range(len(az_files))]

    try:
        dm.load_transient_results(az_files, time_array, field_name='Az')

        if j_files and len(j_files) == len(az_files):
            dm.load_transient_results(j_files, time_array, field_name='J')

        print("\n🎉 모든 데이터가 성공적으로 메모리에 적재되었습니다! CalcEngine 연산 준비 완료.")
    except Exception as e:
        print(f"❌ 결과 데이터 로드 실패: {e}")
        return

    # =========================================================
    # [TEST 4] 단일 슬롯 쇄교 자속(λ) 계산 (수식 일반화)
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 4] 단일 슬롯 쇄교 자속(λ) 계산 (Calculator API)")
    print("=" * 60)

    engine = CalcEngine(dm)
    test_region = 'SlotL_0'
    test_turns = 50.0

    if test_region in dm.region_map:
        try:
            # 1. 원시 데이터를 Field 객체로 래핑
            Az = Field(engine.extract_field_tensor('Az', test_region), engine)
            area_2d = engine.get_region_area(test_region)

            # 2. 물리 수식 전개: Flux Linkage = N * (Integral(Az) / Area)
            # (Integrate 연산자는 내부에 이미 L_stk * sym을 포함하고 있습니다)
            flux_linkage = (Integrate(Az, test_region) / area_2d) * test_turns

            print(f"  ✅ '{test_region}' 쇄교 자속(λ) 연산 성공!")
            print(f"     -> 첫 5스텝 자속값: {flux_linkage[:5]}")
        except Exception as e:
            print(f"❌ 단일 슬롯 연산 실패: {e}")

    # =========================================================
    # [TEST 5] 상(Phase) 단위 역기전력(EMF) 파형 연산
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 5] 상(Phase) 역기전력(EMF) 파형 연산 (Calculator API)")
    print("=" * 60)

    if hasattr(dm, 'windings_info') and dm.windings_info:
        phase_name = list(dm.windings_info.keys())[0]
        winding = dm.windings_info[phase_name]
        parallel_paths = winding.get("parallel_paths", 1.0)

        phase_flux_linkage = np.zeros(len(time_array))

        try:
            for coil in winding.get("coils", []):
                c_id = coil.get("group_id")
                turns = coil.get("turns", 1.0)

                if c_id is not None and turns != 0:
                    Az = Field(engine.extract_field_tensor('Az', c_id), engine)
                    area_2d = engine.get_region_area(c_id)
                    # 코일별 자속 합산
                    phase_flux_linkage += (Integrate(Az, c_id) / area_2d) * turns

            # 병렬 회로 수 나누기 및 미분(역기전력)
            flux_phase = phase_flux_linkage / parallel_paths
            emf_phase = -np.gradient(flux_phase, dt)

            print(f"  ✅ '{phase_name}' 총 쇄교 자속(λ) 파형 첫 5개: {flux_phase[:5]}")
            print(f"  ✅ '{phase_name}' 역기전력(EMF) 파형 첫 5개: {emf_phase[:5]}")
        except Exception as e:
            print(f"❌ 상(Phase) 연산 실패: {e}")

    # =========================================================
    # [TEST 6] Calculator API를 이용한 토크 계산
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 6] Calculator API를 이용한 토크 계산")
    print("=" * 60)

    torque_region = 100700
    try:
        Az = Field(engine.extract_field_tensor('Az', torque_region), engine)
        B = Curl_2D(Az, torque_region)
        Bx, By = B.get_comp('x'), B.get_comp('y')

        X, Y = SpatialField.X(engine, torque_region), SpatialField.Y(engine, torque_region)
        mu_0 = 4 * np.pi * 1e-7
        R = (X ** 2 + Y ** 2) ** 0.5

        tri_nodes, _ = engine._get_region_triangle_nodes(torque_region)
        r_nodes = np.sqrt(engine.dm.nodes[tri_nodes][:, :, 0] ** 2 + engine.dm.nodes[tri_nodes][:, :, 1] ** 2)
        airgap_thickness = np.max(r_nodes) - np.min(r_nodes)

        Torque_Density = (X * Bx + Y * By) * (X * By - Y * Bx) / (mu_0 * R * airgap_thickness)
        Total_Torque = Integrate(Torque_Density, torque_region)

        print(f"  ✅ 공극 영역({torque_region}) 토크 계산 성공!")
        print(f"     -> 첫 5스텝 토크(N·m): {Total_Torque[:5]}")
        print(f"     -> 평균 부하 토크: {np.mean(Total_Torque):.4f} N·m")
    except Exception as e:
        print(f"❌ 토크 연산 실패: {e}")

    # =========================================================
    # [TEST 7] J 텐서 기반 상전류(Phase Current) 역산
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 7] J 텐서 기반 상전류(Phase Current) 역산 (Calculator API)")
    print("=" * 60)

    if hasattr(dm, 'windings_info') and dm.windings_info:
        phase_name = list(dm.windings_info.keys())[0]
        winding = dm.windings_info[phase_name]
        parallel_paths = winding.get("parallel_paths", 1.0)

        phase_current_accum = np.zeros(len(time_array))
        valid_coil_count = 0

        try:
            for coil in winding.get("coils", []):
                c_id = coil.get("group_id")
                turns = coil.get("turns", 1.0)

                if c_id is not None and turns != 0:
                    J_raw = engine.extract_field_tensor('J', c_id)
                    Jz = Field(J_raw[:, 0, :], engine)  # J는 스칼라로 취급되므로 0번째 성분 사용

                    # 면적분(Integral_2D)을 위해 L_stk와 sym을 나누어 줌
                    L_stk = dm.axial_length
                    sym = dm.symmetry_factor
                    j_integral_2d = Integrate(Jz, c_id) / (L_stk * sym)

                    phase_current_accum += j_integral_2d / turns
                    valid_coil_count += 1

            avg_i_branch = phase_current_accum / valid_coil_count if valid_coil_count > 0 else 0
            i_phase = avg_i_branch * parallel_paths

            i_rms = np.sqrt(np.mean(i_phase ** 2))
            i_max = np.max(np.abs(i_phase))

            print(f"  ✅ '{phase_name}' 총 상전류(I_phase) 계산 성공!")
            print(f"     -> 첫 5스텝 전류값(A): {i_phase[:5]}")
            print(f"     -> 전류 RMS: {i_rms:.3f} A  |  최대 Peak: {i_max:.3f} A")
        except Exception as e:
            print(f"❌ 상전류 연산 실패: {e}")

    # =========================================================
    # [TEST 8] 주파수 도메인(FFT) 및 고조파(THD) 분석
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 8] 주파수 도메인(FFT) 및 고조파(THD) 분석")
    print("=" * 60)

    try:
        # 역기전력(EMF) 파형에 대해 FFT 수행 (TEST 5에서 계산된 emf_phase 활용)
        freqs, mags, phases = FrequencyAnalyzer.run_fft(time_array, emf_phase)

        # 모터의 전기적 기본 주파수 설정 (예: 60Hz 작동 시)
        # 해석 조건에 맞게 base_freq를 설정해 주세요.
        base_freq = 60.0

        # 주파수를 고조파 차수(Order)로 변환
        orders = FrequencyAnalyzer.get_harmonic_orders(freqs, base_freq)

        # 기본파(1차 고조파) 인덱스 탐색 (가장 에너지가 큰 주파수 성분, DC 제외)
        fundamental_idx = np.argmax(mags[1:]) + 1
        fundamental_freq = freqs[fundamental_idx]
        fundamental_mag = mags[fundamental_idx]

        # THD 연산
        thd_value = FrequencyAnalyzer.calculate_thd(mags, fundamental_idx)

        print(f"  ✅ '{phase_name}' 역기전력 FFT 분석 완료!")
        print(f"     -> 기본파 주파수: {fundamental_freq:.2f} Hz (Order: {orders[fundamental_idx]:.2f})")
        print(f"     -> 기본파 크기(Peak): {fundamental_mag:.3f} V")
        print(f"     -> THD (총 고조파 왜곡률): {thd_value:.2f} %")

        # 주요 주파수 성분 TOP 3 출력 (DC 제외)
        top_indices = np.argsort(mags[1:])[::-1][:3] + 1
        print("     -> [상위 3개 주파수 성분]")
        for idx in top_indices:
            print(f"        * {freqs[idx]:.1f} Hz (Order: {orders[idx]:.2f}) : {mags[idx]:.3f} V")

    except Exception as e:
        print(f"❌ FFT 연산 실패: {e}")

    # =========================================================
    # [TEST 9] B-Field (Curl Az) 2D 벡터 필드 및 메쉬 시각화
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 9] B-Field 2D 벡터 필드 및 메쉬 시각화")
    print("=" * 60)

    try:
        # 시각화할 영역 및 시간 스텝 지정 (예: 공극 영역의 첫 번째 스텝)
        vis_region = 100700
        time_step_idx = 0

        # 1. B-Field 도출 (Calculator API 활용)
        Az_vis = Field(engine.extract_field_tensor('Az', vis_region), engine)
        B_vis = Curl_2D(Az_vis, vis_region)
        Bx_vis = B_vis.get_comp('x').data[:, time_step_idx]
        By_vis = B_vis.get_comp('y').data[:, time_step_idx]

        # 2. 메쉬 노드 및 삼각형 연결 정보 추출
        tri_nodes, _ = engine._get_region_triangle_nodes(vis_region)
        nodes = engine.dm.nodes
        x_coords = nodes[:, 0]
        y_coords = nodes[:, 1]

        # 3. 화살표(Vector)가 그려질 각 삼각형 요소의 중심점(Centroid) 계산
        node_coords = nodes[tri_nodes]
        centroids_x = np.mean(node_coords[:, :, 0], axis=1)
        centroids_y = np.mean(node_coords[:, :, 1], axis=1)

        # 4. Matplotlib Triangulation 객체 생성
        triang = mtri.Triangulation(x_coords, y_coords, tri_nodes)

        # 5. 그래프 그리기
        fig, ax = plt.subplots(figsize=(10, 10))

        # 메쉬(삼각형 요소) 라인 그리기
        ax.triplot(triang, color='lightgray', linewidth=0.5, alpha=0.7)

        # 중심점에 벡터(화살표) 그리기
        # 화살표가 너무 길거나 짧으면 scale 파라미터를 조절하세요. (값이 클수록 화살표는 짧아짐)
        q = ax.quiver(centroids_x, centroids_y, Bx_vis, By_vis,
                      color='blue', pivot='middle', scale=5.0, width=0.002)

        ax.set_aspect('equal')
        ax.set_title(f"B-Field Vector Plot (Region: {vis_region}, Step: {time_step_idx})", fontsize=14)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")

        print(f"  ✅ '{vis_region}' 영역의 벡터 필드 시각화 창을 띄웁니다. (창을 닫으면 프로그램이 종료됩니다)")
        plt.show()

    except Exception as e:
        print(f"❌ 시각화 실패: {e}")

    # =========================================================
    # [TEST 10] 전체 영역 자속 밀도 크기(|B|) 컬러 컨투어 시각화
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 10] 전체 영역 자속 밀도 크기(|B|) 컬러 컨투어 시각화")
    print("=" * 60)

    try:
        # 스텝을 바꿔보세요! (예: 0 -> 10스텝으로 변경)
        time_step_idx = 0

        all_tri_nodes = []
        all_B_mag = []

        for region_name, region_id in engine.dm.region_map.items():
            try:
                tri_nodes, _ = engine._get_region_triangle_nodes(region_id)
                if len(tri_nodes) == 0: continue

                Az_contour = Field(engine.extract_field_tensor('Az', region_id), engine)
                B_contour = Curl_2D(Az_contour, region_id)

                Bx_c = B_contour.get_comp('x').data[:, time_step_idx]
                By_c = B_contour.get_comp('y').data[:, time_step_idx]
                B_mag = np.sqrt(Bx_c ** 2 + By_c ** 2)

                all_tri_nodes.append(tri_nodes)
                all_B_mag.append(B_mag)
            except Exception:
                pass

        combined_tri_nodes = np.vstack(all_tri_nodes)
        combined_B_mag = np.concatenate(all_B_mag)

        # 원본 노드가 아닌 시간에 맞춰 회전된 동적 메쉬 사용!
        nodes = engine.get_dynamic_nodes(time_step_idx)
        x_coords = nodes[:, 0]
        y_coords = nodes[:, 1]

        triang = mtri.Triangulation(x_coords, y_coords, combined_tri_nodes)

        fig, ax = plt.subplots(figsize=(10, 10))
        vmax_limit = np.percentile(combined_B_mag, 99)

        tc = ax.tripcolor(triang, facecolors=combined_B_mag, edgecolors='none',
                          cmap='jet', vmin=0, vmax=vmax_limit)

        cbar = fig.colorbar(tc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Magnetic Flux Density |B| (Tesla)', fontsize=12)

        ax.set_aspect('equal')
        ax.set_title(f"|B| Contour Map (All Regions, Step: {time_step_idx})", fontsize=14)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")

        print(f"  ✅ 전체 영역의 컬러 컨투어 창을 띄웁니다.")
        plt.show()

    except Exception as e:
        print(f"❌ 전체 영역 시각화 실패: {e}")

    # =========================================================
    # [TEST 11] 주파수 도메인 철손(Core Loss) 해석 (Bertotti 모델)
    # =========================================================
    print("\n" + "=" * 60)
    print(" [TEST 11] 주파수 도메인 철손(Core Loss) 해석")
    print("=" * 60)

    try:
        dt = dm.time_step
        N = len(time_array)
        total_core_loss = 0.0

        # 주파수 축(Hz) 생성
        freqs = np.fft.rfftfreq(N, d=dt)

        for region_name, region_id in engine.dm.region_map.items():
            mat_name = engine.dm.region_materials.get(region_id)
            if not mat_name: continue

            mat_props = engine.dm.materials_info.get(mat_name, {})
            # 철손 계수가 활성화된 재질(예: 전기강판)만 해석
            if not mat_props.get("has_coreloss"): continue

            kh = mat_props["kh"]
            kc = mat_props["kc"]
            ke = mat_props["ke"]

            # 1. 해당 영역의 B-Field 도출 (Calculator API)
            Az = Field(engine.extract_field_tensor('Az', region_id), engine)
            B = Curl_2D(Az, region_id)
            Bx_data = B.get_comp('x').data  # 형태: (요소 수, 스텝 수)
            By_data = B.get_comp('y').data

            # 2. 메쉬 요소 전체에 대해 한 번에 병렬 FFT 수행 (axis=1 방향)
            fft_Bx = np.fft.rfft(Bx_data, axis=1) / N
            fft_By = np.fft.rfft(By_data, axis=1) / N

            # DC(0Hz) 성분 제외 및 AC 성분 2배 스케일링
            mag_Bx = np.abs(fft_Bx)
            mag_By = np.abs(fft_By)
            if mag_Bx.shape[1] > 1:
                mag_Bx[:, 1:] *= 2.0
                mag_By[:, 1:] *= 2.0

            # 요소별 주파수 성분에 따른 B 벡터의 합성 크기 도출
            B_n = np.sqrt(mag_Bx ** 2 + mag_By ** 2)

            # 3. 요소별 철손 밀도(W/m^3 등) 계산
            loss_density = np.zeros(Bx_data.shape[0])

            for i, f in enumerate(freqs):
                if f == 0: continue  # DC 성분은 철손을 발생시키지 않음

                b = B_n[:, i]
                # Bertotti 모델 수식: Ph + Pc + Pe
                p_h = kh * f * (b ** 2)
                p_c = kc * (f ** 2) * (b ** 2)
                p_e = ke * (f ** 1.5) * (b ** 1.5)

                loss_density += (p_h + p_c + p_e)

            # 4. 체적 적분을 통한 해당 영역 총 철손(W) 산출
            # Integrate 연산 호환을 위해 더미 차원(axis=1)을 추가하여 Field 객체로 래핑
            loss_field = Field(loss_density[:, np.newaxis], engine)
            region_loss = Integrate(loss_field, region_id)[0]

            print(f"  ✅ '{region_name}' (재질: {mat_name}) 철손: {region_loss:.4f} W")
            total_core_loss += region_loss

        print(f"\n  🔥 모터 전체 총 철손(Total Core Loss): {total_core_loss:.4f} W")

    except Exception as e:
        print(f"❌ 철손 해석 실패: {e}")




if __name__ == "__main__":
    main()