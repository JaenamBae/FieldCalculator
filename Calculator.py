import numpy as np


class Field:
    """모든 물리량의 기본이 되는 최상위 텐서 래퍼(Wrapper) 클래스"""

    def __init__(self, data_or_name, engine=None, region_id='All'):
        # 만약 첫 번째 인자로 문자열(예: 'Az')이 들어오면 엔진에서 자동으로 텐서를 추출합니다!
        if isinstance(data_or_name, str) and engine is not None:
            name = data_or_name
            rid_str = str(region_id).strip("'")
            if rid_str == 'All':
                d_list = []
                for rid in engine.dm.region_map.values():
                    try:
                        d = engine.extract_field_tensor(name, rid)
                        if len(d) > 0: d_list.append(d)
                    except: pass
                if not d_list: raise ValueError(f"Field '{name}' not found")
                self.data = np.concatenate(d_list, axis=0)
            else:
                self.data = engine.extract_field_tensor(name, region_id)
        else:
            self.data = data_or_name

        self.engine = engine  # 메쉬 및 컨텍스트 정보에 접근하기 위한 엔진 참조

    # 파이썬 매직 메서드(Magic Methods)를 이용한 연산자 오버로딩
    def __add__(self, other):
        return Field(self.data + (other.data if isinstance(other, Field) else other), self.engine)

    def __radd__(self, other): return self.__add__(other)

    def __sub__(self, other):
        return Field(self.data - (other.data if isinstance(other, Field) else other), self.engine)

    def __rsub__(self, other):
        return Field((other.data if isinstance(other, Field) else other) - self.data, self.engine)

    def __mul__(self, other):
        return Field(self.data * (other.data if isinstance(other, Field) else other), self.engine)

    def __rmul__(self, other): return self.__mul__(other)

    def __truediv__(self, other):
        return Field(self.data / (other.data if isinstance(other, Field) else other), self.engine)

    def __rtruediv__(self, other):
        return Field((other.data if isinstance(other, Field) else other) / self.data, self.engine)

    def __pow__(self, power):
        return Field(self.data ** power, self.engine)


class VectorField(Field):
    """방향성을 가지는 벡터 필드 (예: B, J, Force)"""

    def cross_2d(self, other: 'VectorField') -> Field:
        """2D 평면에서의 외적 연산: 반환값은 Z축 방향의 스칼라 필드"""
        vx, vy = self.data[:, 0, :], self.data[:, 1, :]
        ox, oy = other.data[:, 0, :], other.data[:, 1, :]
        return Field(vx * oy - vy * ox, self.engine)

    def dot_2d(self, other: 'VectorField') -> Field:
        """2D 평면에서의 내적 연산"""
        vx, vy = self.data[:, 0, :], self.data[:, 1, :]
        ox, oy = other.data[:, 0, :], other.data[:, 1, :]
        return Field(vx * ox + vy * oy, self.engine)

    # 벡터에서 특정 축의 스칼라 성분만 추출
    def get_comp(self, axis: str) -> Field:
        """특정 축의 스칼라 성분(Component)을 추출합니다."""
        if axis == 'x':
            return Field(self.data[:, 0, :], self.engine)
        elif axis == 'y':
            return Field(self.data[:, 1, :], self.engine)
        elif axis == 'z':
            return Field(self.data[:, 2, :], self.engine)
        raise ValueError("axis must be 'x', 'y', or 'z'")


class SpatialField:
    """X, Y 좌표, 반경(R) 등을 수학 공식에 직접 사용할 수 있도록 지원하는 공간 필드"""

    @staticmethod
    def X(engine, region_id) -> Field:
        tri_nodes, _ = engine._get_region_triangle_nodes(region_id)
        xc = np.mean(engine.dm.nodes[tri_nodes][:, :, 0], axis=1)
        return Field(xc[:, np.newaxis], engine)

    @staticmethod
    def Y(engine, region_id) -> Field:
        tri_nodes, _ = engine._get_region_triangle_nodes(region_id)
        yc = np.mean(engine.dm.nodes[tri_nodes][:, :, 1], axis=1)
        return Field(yc[:, np.newaxis], engine)


# =====================================================================
# 범용 공간 미적분 연산자 (Calculus Operators)
# =====================================================================

def _get_nodes_for_region(engine, region_id):
    """영역 ID가 'All'일 경우 전체 영역의 삼각형 노드들을 모아서 반환합니다."""
    if str(region_id).strip("'") == 'All':
        nodes_list = []
        for rid in engine.dm.region_map.values():
            try:
                n, _ = engine._get_region_triangle_nodes(rid)
                if len(n) > 0: nodes_list.append(n)
            except: pass
        if not nodes_list: raise ValueError("No triangle elements found in any region.")
        return np.concatenate(nodes_list)
    else:
        n, _ = engine._get_region_triangle_nodes(region_id)
        return n

def Integrate(field: Field, region_identifier='All') -> np.ndarray:
    """임의의 필드 객체를 지정된 영역에 대해 체적분(Area * Length * Symmetry)합니다."""
    engine = field.engine
    tri_nodes = _get_nodes_for_region(engine, region_identifier)
    node_coords = engine.dm.nodes[tri_nodes]
    areas = engine._get_triangle_areas(node_coords)

    data = field.data
    # 데이터가 (요소 수, 3노드, 스텝 수) 형태라면 요소의 평균값으로 변환
    if data.ndim == 3 and data.shape[1] == 3:
        data = np.mean(data, axis=1)

    # 데이터 (요소 수, 스텝 수) * 면적 (요소 수, 1)
    integrated_vals = data * areas[:, np.newaxis]
    total_sum = np.sum(integrated_vals, axis=0)

    return total_sum * engine.dm.axial_length * engine.dm.symmetry_factor


def Grad_2D(scalar_field: Field, region_identifier='All') -> VectorField:
    """스칼라 필드의 기울기(Gradient) ∇φ = (dφ/dx, dφ/dy)를 계산하여 벡터 필드로 반환합니다."""
    engine = scalar_field.engine
    tri_nodes = _get_nodes_for_region(engine, region_identifier)
    node_coords = engine.dm.nodes[tri_nodes]
    areas = engine._get_triangle_areas(node_coords)

    x1, y1 = node_coords[:, 0, 0], node_coords[:, 0, 1]
    x2, y2 = node_coords[:, 1, 0], node_coords[:, 1, 1]
    x3, y3 = node_coords[:, 2, 0], node_coords[:, 2, 1]

    # 3개 노드의 스칼라 값 추출
    V1, V2, V3 = scalar_field.data[:, 0, :], scalar_field.data[:, 1, :], scalar_field.data[:, 2, :]

    # 1차 삼각형 요소(CST)의 형상 함수(Shape Function) 편미분 적용
    Gx = (V1 * (y2 - y3)[:, np.newaxis] + V2 * (y3 - y1)[:, np.newaxis] + V3 * (y1 - y2)[:, np.newaxis]) / (
            2 * areas[:, np.newaxis])
    Gy = (V1 * (x3 - x2)[:, np.newaxis] + V2 * (x1 - x3)[:, np.newaxis] + V3 * (x2 - x1)[:, np.newaxis]) / (
            2 * areas[:, np.newaxis])

    return VectorField(np.stack((Gx, Gy), axis=1), engine)


def Curl_2D(az_field: Field, region_identifier='All') -> VectorField:
    """2D 스칼라 포텐셜(Az)의 회전(Curl) ∇ × Az = (dAz/dy, -dAz/dx)를 계산합니다."""
    # Gradient를 재사용하여 하드코딩 없이 우아하게 도출
    grad = Grad_2D(az_field, region_identifier)
    gx = grad.get_comp('x')
    gy = grad.get_comp('y')

    # Bx = dAz/dy, By = -dAz/dx
    return VectorField(np.stack((gy.data, -gx.data), axis=1), az_field.engine)


def Div_2D(vx_field: Field, vy_field: Field, region_identifier='All') -> Field:
    """2D 벡터 필드의 발산(Divergence) ∇·V = dVx/dx + dVy/dy 를 계산합니다.
       (입력되는 vx, vy는 노드 데이터(NodeData)를 가진 스칼라 필드여야 합니다.)"""
    # Gradient를 재사용하여 성분별 미분 후 합산
    grad_vx = Grad_2D(vx_field, region_identifier)
    grad_vy = Grad_2D(vy_field, region_identifier)

    div_data = grad_vx.get_comp('x').data + grad_vy.get_comp('y').data
    return Field(div_data, vx_field.engine)