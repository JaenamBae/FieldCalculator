import os
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed


# =====================================================================
# 병렬 처리를 위한 독립 워커 함수 (클래스 외부에 위치해야 함)
# =====================================================================
def _parse_pos_worker(args):
    """단일 .pos 파일을 읽어 타겟 필드 데이터를 파싱하여 Numpy 배열로 반환합니다."""
    t_idx, file_path, field_name = args
    if not os.path.exists(file_path):
        return t_idx, None, None, None

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    ids = []
    vals = []
    found_block = None

    i = 0
    num_lines = len(lines)
    while i < num_lines:
        line = lines[i].strip()
        if line in ["$NodeData", "$ElementNodeData", "$ElementData"]:
            current_block = line
            i += 1
            num_str_tags = int(lines[i].split()[0])
            i += 1
            str_tags = [lines[j].strip().replace('"', '') for j in range(i, i + num_str_tags)]
            i += num_str_tags

            num_real_tags = int(lines[i].split()[0])
            i += 1 + num_real_tags

            num_int_tags = int(lines[i].split()[0])
            i += 1
            int_tags = [int(lines[j].split()[0]) for j in range(i, i + num_int_tags)]
            i += num_int_tags

            num_components = int_tags[1]
            num_entries = int_tags[2]

            # 타겟 필드와 일치하는 블록인지 확인
            if len(str_tags) > 0 and str_tags[0] == field_name:
                found_block = current_block
                # 중복 이름(더미 데이터)이 있을 수 있으므로 리스트를 초기화하고 덮어씁니다.
                ids = []
                vals = []
                for _ in range(num_entries):
                    parts = lines[i].split()
                    tag_id = int(parts[0])

                    if current_block == "$ElementNodeData":
                        num_nodes = int(parts[1])
                        if num_components == 1:
                            v_list = [float(x) for x in parts[2: 2 + num_nodes]]
                        elif num_components == 3:
                            v_list = [float(x) for x in parts[4: 2 + num_nodes * 3: 3]]
                        else:
                            v_list = [float(x) for x in parts[2: 2 + num_nodes * num_components: num_components]]

                        while len(v_list) < 3: v_list.append(v_list[0])
                        val_to_store = v_list[:3]
                    else:
                        if num_components == 1:
                            v = float(parts[1])
                        elif num_components == 3:
                            v = float(parts[3])
                        else:
                            v = float(parts[1])
                        val_to_store = [v, v, v]

                    ids.append(tag_id)
                    vals.append(val_to_store)
                    i += 1
                # break 없이 파일 끝까지 탐색(Scan)하여 진짜 데이터를 찾습니다.
            else:
                # 타겟 필드가 아니면 데이터 라인 수만큼 통째로 스킵하여 속도 향상
                i += num_entries
        else:
            i += 1

    if found_block:
        return t_idx, found_block, np.array(ids, dtype=np.int32), np.array(vals, dtype=np.float64)
    return t_idx, None, None, None


# =====================================================================
# DataManager 클래스
# =====================================================================
class DataManager:
    def __init__(self):
        self.region_map = {}
        self.id_to_name = {}
        self.setup_info = {}
        self.windings_info = {}

        self.nodes = None
        self.elements = {}
        self.region_elements = {}

        self.time_steps = None
        self.field_data = {}
        self.elem_field_data = {}

        self.axial_length = 1.0
        self.symmetry_factor = 1.0
        self.time_step = 0.001
        self.max_element_id = 0
        self.moving_band = {}

        # 재질 정보 및 영역-재질 매핑 딕셔너리
        self.materials_info = {}
        self.region_materials = {}

    def load_context(self, json_path: str) -> None:
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Context JSON 파일을 찾을 수 없습니다: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.moving_band = data.get("moving_band", {})

        # 1. 재질(Material) 스펙 파싱
        if "materials" in data:
            for mat in data["materials"]:
                name = mat.get("name")
                if name:
                    self.materials_info[name] = {
                        "kh": float(mat.get("kh", "0")),
                        "kc": float(mat.get("kc", "0")),
                        "ke": float(mat.get("ke", "0")),
                        "has_coreloss": mat.get("has_coreloss_coefficient", False)
                    }

        if "geometry_regions" in data:
            for region in data["geometry_regions"]:
                name = region.get("name")
                group_id_str = region.get("group_id")
                mat_name = region.get("material_name")

                if name and group_id_str:
                    try:
                        group_id = int(group_id_str)
                        self.region_map[name] = group_id
                        self.id_to_name[group_id] = name

                        # 2. 영역 ID와 재질 이름 매핑
                        if mat_name:
                            self.region_materials[group_id] = mat_name

                    except ValueError:
                        pass

        self.setup_info = data.get("setup", {})
        self.axial_length = self.setup_info.get("axial_length", 1.0)
        self.symmetry_factor = self.setup_info.get("symmetry_factor", 1.0)
        self.time_step = self.setup_info.get("time_step", 0.001)

        if "windings" in data:
            for winding in data["windings"]:
                phase_name = winding.get("name")
                coils = winding.get("coils", [])
                parallel_paths = winding.get("parallel_paths", 1.0)

                if phase_name:
                    coil_list = []
                    for coil in coils:
                        grp_id = coil.get("geometry_group_id")
                        if grp_id is not None:
                            try:
                                grp_id = int(grp_id)
                            except ValueError:
                                pass

                        polarity = coil.get("polarity", "Positive")
                        sign = -1.0 if polarity == "Negative" else 1.0

                        coil_list.append({
                            "name": coil.get("name"),
                            "group_id": grp_id,
                            "turns": coil.get("turns", 1.0) * sign
                        })
                    self.windings_info[phase_name] = {
                        "parallel_paths": parallel_paths,
                        "coils": coil_list
                    }

    def load_mesh(self, msh_path: str) -> None:
        import meshio
        if not os.path.exists(msh_path):
            raise FileNotFoundError(f"메쉬 파일을 찾을 수 없습니다: {msh_path}")

        print(f"--- Started loading mesh: {os.path.basename(msh_path)} ---")
        mesh = meshio.read(msh_path)
        self.nodes = mesh.points

        phys_tags_list = mesh.cell_data.get("gmsh:physical", [])
        global_elem_idx = 0

        for cell_block, tags in zip(mesh.cells, phys_tags_list):
            ctype = cell_block.type
            elements = cell_block.data

            if ctype not in self.elements:
                self.elements[ctype] = []
            self.elements[ctype].append(elements)

            for i, tag in enumerate(tags):
                tag = int(tag)
                if tag not in self.region_elements:
                    self.region_elements[tag] = []
                self.region_elements[tag].append(global_elem_idx + i)

            global_elem_idx += len(elements)

        for tag in self.region_elements:
            self.region_elements[tag] = np.array(self.region_elements[tag], dtype=np.int32)

        for ctype in self.elements:
            self.elements[ctype] = np.vstack(self.elements[ctype])

        self.max_element_id = global_elem_idx + 1

        print(f"✅ Mesh loaded: {len(self.nodes)} nodes, {global_elem_idx} elements")

    def load_transient_results(self, result_files: list[str], time_array: list[float], field_name: str = 'Az') -> None:
        """멀티프로세싱(Multi-core)을 활용하여 시계열 결과 파일을 초고속으로 파싱합니다."""
        self.time_steps = np.array(time_array)
        num_time_steps = len(result_files)

        if not hasattr(self, 'field_type'):
            self.field_type = {}
            self.elem_field_data = {}

        print(f"\n--- Started parallel parsing for '{field_name}' transient data ({num_time_steps} steps) ---")

        first_file = result_files[0]
        block_type = None
        with open(first_file, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.strip() in ["$NodeData", "$ElementNodeData", "$ElementData"]:
                    b_type = line.strip()
                    _ = next(f)
                    s_tags_count = int(_)
                    s_tags = [next(f).strip().replace('"', '') for _ in range(s_tags_count)]
                    if s_tags and s_tags[0] == field_name:
                        block_type = b_type
                        break

        if block_type is None:
            print(f"  ⚠️ Field data '{field_name}' not found in the files.")
            return

        self.field_type[field_name] = block_type

        max_id = getattr(self, 'max_element_id', 50000)

        if block_type == "$NodeData":
            self.field_data[field_name] = np.zeros((len(self.nodes), 1, num_time_steps), dtype=np.float64)
        else:
            self.elem_field_data[field_name] = np.zeros((max_id, 3, num_time_steps), dtype=np.float64)

        args_list = [(t, result_files[t], field_name) for t in range(num_time_steps)]

        completed_count = 0
        num_workers = os.cpu_count() or 4
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            for future in as_completed([executor.submit(_parse_pos_worker, arg) for arg in args_list]):
                t_idx, current_block, ids, vals = future.result()
                completed_count += 1

                if current_block is None:
                    continue

                if current_block == "$NodeData":
                    valid_mask = (ids - 1) < len(self.nodes)
                    self.field_data[field_name][ids[valid_mask] - 1, 0, t_idx] = vals[valid_mask, 0]
                else:
                    valid_mask = ids < max_id
                    self.elem_field_data[field_name][ids[valid_mask], :, t_idx] = vals[valid_mask, :]

                if completed_count % 10 == 0 or completed_count == num_time_steps:
                    print(f"  ... {completed_count}/{num_time_steps} files processed")

        max_val = np.max(
            np.abs(self.field_data[field_name] if block_type == "$NodeData" else self.elem_field_data[field_name]))
        print(f"  ✅ Tensor for '{field_name}' built! (Max Abs = {max_val:.6e})")