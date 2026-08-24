from typing import List
from .models import AtomicUnit, Segment

class BaseChunker:
    """Базовая группировка атомарных единиц в сегменты (A22)"""

    def __init__(self, L_max: int, tau: float):
        self.L_max = L_max
        self.tau = tau

    def group(self, units: List[AtomicUnit], distances: List[float]) -> List[Segment]:
        """
        Выполняет базовую группировку с проверкой условий разрыва.
        """
        if not units:
            return []

        current_units = []
        current_tokens = 0
        atomic_segments = []

        for i, unit in enumerate(units):
            # Проверка условий разрыва
            should_split = False

            # 1. Структурный разрыв: заголовок и текущий сегмент не пуст
            if unit.type == "header" and current_units:
                should_split = True

            # 2. Семантический разрыв: δ > τ и current_tokens > L_max/2
            if not should_split and i > 0:
                prev_distance = distances[i - 1] if i - 1 < len(distances) else 0.0
                if prev_distance > self.tau and current_tokens > self.L_max / 2:
                    should_split = True

            # 3. Размерный разрыв: превышение L_max * 1.2
            if not should_split:
                if current_tokens + unit.tokens > self.L_max * 1.2:
                    should_split = True

            # Закрытие сегмента
            if should_split and current_units:
                seg = self._create_segment(current_units)
                atomic_segments.append(seg)
                current_units = []
                current_tokens = 0

            # Добавление единицы
            current_units.append(unit)
            current_tokens += unit.tokens

        # Сохранение последнего сегмента
        if current_units:
            atomic_segments.append(self._create_segment(current_units))

        return atomic_segments

    def _create_segment(self, units: List[AtomicUnit]) -> Segment:
        """Создаёт сегмент из списка атомарных единиц"""
        text = " ".join([u.text for u in units])
        tokens = sum(u.tokens for u in units)

        # Приоритетное определение типа
        if any(u.type == "table_cell" for u in units):
            dominant = "table"
        elif any(u.type == "list_item" for u in units):
            dominant = "list"
        elif any(u.type == "code" for u in units):
            dominant = "code"
        else:
            dominant = "text"

        return Segment(text=text, tokens=tokens, type_dominant=dominant, units=units)