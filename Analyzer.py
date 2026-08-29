import numpy as np


class FrequencyAnalyzer:
    @staticmethod
    def run_fft(time_array: np.ndarray, waveform: np.ndarray):
        """
        시간 영역의 파형 데이터를 입력받아 주파수, 크기(Magnitude), 위상(Phase) 스펙트럼을 반환합니다.
        """
        N = len(time_array)
        dt = time_array[1] - time_array[0]

        # FFT 연산 (실수형 데이터에 최적화된 rfft 사용)
        fft_result = np.fft.rfft(waveform) / N

        # 주파수 축(Hz) 생성
        freqs = np.fft.rfftfreq(N, d=dt)

        # 크기(Magnitude) 도출: DC 성분은 그대로, AC 성분은 2배로 스케일링
        magnitudes = np.abs(fft_result)
        if len(magnitudes) > 1:
            magnitudes[1:] = 2.0 * magnitudes[1:]

        # 위상(Phase) 도출 (Degree 단위)
        phases = np.angle(fft_result, deg=True)

        return freqs, magnitudes, phases

    @staticmethod
    def calculate_thd(magnitudes: np.ndarray, fundamental_idx: int) -> float:
        """
        기본파(Fundamental) 대비 총 고조파 왜곡률(THD)을 계산하여 퍼센트(%)로 반환합니다.
        """
        if len(magnitudes) <= fundamental_idx or magnitudes[fundamental_idx] == 0:
            return 0.0

        fundamental_mag = magnitudes[fundamental_idx]
        # 기본파 이후의 모든 고조파 성분에 대한 RMS 연산
        harmonics_rms = np.sqrt(np.sum(magnitudes[fundamental_idx + 1:] ** 2))

        return (harmonics_rms / fundamental_mag) * 100.0

    @staticmethod
    def get_harmonic_orders(freqs: np.ndarray, base_freq: float) -> np.ndarray:
        """
        주파수(Hz) 배열을 전기각 기본 주파수 기반의 고조파 차수(Order)로 변환합니다.
        분수 고조파(Sub-harmonic) 스펙트럼의 위치를 직관적으로 파악할 때 유용합니다.
        """
        return freqs / base_freq