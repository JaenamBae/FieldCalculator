import numpy as np

class CalcEngine:
    """메쉬 및 텐서 데이터를 추출하고 기하학적 정보를 제공하는 순수 데이터 엔진"""
    def __init__(self, data_manager):
        self.dm = data_manager

    def _get_triangle_areas(self, node_coords):
        p1, p2, p3 = node_coords[:, 0, :], node_coords[:, 1, :], node_coords[:, 2, :]
        return 0.5 * np.abs((p2[:, 0] - p1[:, 0]) * (p3[:, 1] - p1[:, 1]) - (p3[:, 0] - p1[:, 0]) * (p2[:, 1] - p1[:, 1]))

    def _get_region_triangle_nodes(self, region_identifier):
        if isinstance(region_identifier, str):
            if region_identifier.isdigit():
                region_id = int(region_identifier)
            else:
                region_id = self.dm.region_map.get(region_identifier)
                if region_id is None:
                    raise ValueError(f"영역 이름 '{region_identifier}'을 찾을 수 없습니다.")
        else:
            region_id = region_identifier

        global_indices = self.dm.region_elements.get(region_id, [])
        triangle_nodes, elem_ids = [], []
        global_idx = 0

        for ctype, elements in self.dm.elements.items():
            num_elems = len(elements)
            if ctype == 'triangle':
                for i in range(num_elems):
                    glob_id = global_idx + i
                    if glob_id in global_indices:
                        triangle_nodes.append(elements[i])
                        elem_ids.append(glob_id + 1)
            global_idx += num_elems

        return np.array(triangle_nodes), np.array(elem_ids)

    def get_region_area(self, region_identifier) -> float:
        """특정 영역의 2D 단면적을 계산합니다."""
        tri_nodes, _ = self._get_region_triangle_nodes(region_identifier)
        if len(tri_nodes) == 0: return 0.0
        return np.sum(self._get_triangle_areas(self.dm.nodes[tri_nodes]))

    def extract_field_tensor(self, field_name: str, region_identifier) -> np.ndarray:
        """범용 Calculator에서 사용할 수 있도록 필드 텐서를 추출합니다."""
        tri_nodes, elem_ids = self._get_region_triangle_nodes(region_identifier)
        if len(tri_nodes) == 0:
            raise ValueError(f"'{region_identifier}' 영역에 삼각형 요소가 없습니다.")

        field_type = getattr(self.dm, 'field_type', {}).get(field_name)
        if field_type == "$NodeData":
            field_vals = self.dm.field_data[field_name][tri_nodes]
            return np.mean(field_vals, axis=1)[:, 0, :]
        elif field_type in ["$ElementData", "$ElementNodeData"]:
            return self.dm.elem_field_data[field_name][elem_ids, :, :]
        else:
            raise ValueError(f"필드 '{field_name}' 데이터가 메모리에 없습니다.")

    def get_dynamic_nodes(self, time_step_idx: int) -> np.ndarray:
        """시간 스텝에 따라 컨텍스트에 명시된 회전 영역(moving_object_group_ids)만 정확히 회전시킨 동적 노드 좌표를 반환합니다."""
        nodes = self.dm.nodes.copy()

        # 1. JSON에서 Moving Band 정보 파싱
        mb_context = getattr(self.dm, 'moving_band', {})
        if isinstance(mb_context, list) and len(mb_context) > 0:
            mb = mb_context[0]
        elif isinstance(mb_context, dict):
            mb = mb_context
        else:
            return nodes

        if not mb:
            return nodes

        # 2. 회전 각도 및 초기 위치 파싱 (speed는 이미 rad/s 단위)
        omega = float(mb.get("speed", 0.0))
        init_pos_deg = float(mb.get("initial_position", mb.get("initial_angle", 0.0)))
        mb_type = mb.get("type", "Rotary")

        if mb_type != "Rotary":
            return nodes

        t = self.dm.time_steps[time_step_idx]
        # 💡 각속도(rad/s) * 시간(s)에 초기 위치(deg -> rad)를 더함
        theta = np.radians(init_pos_deg) + omega * t

        if theta == 0.0:
            return nodes

        # 3. 컨텍스트에 명시된 회전 객체 ID들(moving_object_group_ids) 수집
        moving_group_ids = mb.get("moving_object_group_ids", [])
        if not moving_group_ids:
            fallback_id = mb.get("group_id", mb.get("geometry_group_id"))
            moving_group_ids = [fallback_id] if fallback_id else []

        # 4. 해당 그룹들에 속한 모든 고유 노드 인덱스 추출
        target_node_indices = set()
        for g_id in moving_group_ids:
            try:
                tri_nodes, _ = self._get_region_triangle_nodes(g_id)
                if len(tri_nodes) > 0:
                    target_node_indices.update(tri_nodes.flatten())
            except Exception:
                pass

        if not target_node_indices:
            return nodes

        rotor_mask = np.zeros(len(nodes), dtype=bool)
        rotor_mask[list(target_node_indices)] = True

        # 5. 2D 공간 회전 변환 (Rotation Matrix 적용)
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        rx = nodes[rotor_mask, 0].copy()
        ry = nodes[rotor_mask, 1].copy()

        nodes[rotor_mask, 0] = rx * cos_t - ry * sin_t
        nodes[rotor_mask, 1] = rx * sin_t + ry * cos_t

        return nodes
