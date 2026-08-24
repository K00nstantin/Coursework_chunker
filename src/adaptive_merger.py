from typing import List
from .models import Segment, AtomicUnit

class AdaptiveMerger:
    """Адаптивное укрупнение сегментов (A23)"""

    def __init__(self, L_min: int, L_max: int):
        self.L_min = L_min
        self.L_max = L_max

    def merge(self, segments: List[Segment]) -> List[Segment]:
        if not segments:
            return []

        enlarged = []
        i = 0

        while i < len(segments):
            seg = segments[i]

            # 1. Списки: объединяем последовательные сегменты-списки
            if seg.type_dominant == "list":
                merged, consumed = self._merge_lists(segments, i)
                if merged:
                    enlarged.append(merged)
                    i += consumed
                    continue

            # 2. Таблицы: защищаем (не объединяем)
            if seg.type_dominant == "table":
                enlarged.append(seg)
                i += 1
                continue

            # 3. Мелкие текстовые сегменты
            if seg.tokens < self.L_min and seg.type_dominant == "text":
                merged, consumed = self._merge_with_neighbor(segments, i)
                if merged:
                    enlarged.append(merged)
                    i += consumed
                    continue

            enlarged.append(seg)
            i += 1

        return enlarged

    def _merge_lists(self, segments: List[Segment], start_idx: int):
        """Объединяет последовательные сегменты-списки."""
        merged_units = []
        total_tokens = 0
        end_idx = start_idx

        for j in range(start_idx, len(segments)):
            if segments[j].type_dominant != "list":
                break
            if total_tokens + segments[j].tokens > self.L_max * 1.2:
                break
            merged_units.extend(segments[j].units)
            total_tokens += segments[j].tokens
            end_idx = j
            if total_tokens >= self.L_min:
                break

        if merged_units:
            segment = self._create_segment_from_units(merged_units)
            consumed = end_idx - start_idx + 1
            return segment, consumed
        return None, 0

    def _merge_with_neighbor(self, segments: List[Segment], idx: int):
        """Сливает мелкий текстовый сегмент с ближайшим текстовым соседом."""
        if idx == 0:
            if idx + 1 < len(segments) and segments[idx + 1].type_dominant == "text":
                merged_units = segments[idx].units + segments[idx + 1].units
                if segments[idx].tokens + segments[idx + 1].tokens <= self.L_max * 1.5:
                    segment = self._create_segment_from_units(merged_units)
                    return segment, 2
        elif idx == len(segments) - 1:
            if idx - 1 >= 0 and segments[idx - 1].type_dominant == "text":
                merged_units = segments[idx - 1].units + segments[idx].units
                if segments[idx - 1].tokens + segments[idx].tokens <= self.L_max * 1.5:
                    segment = self._create_segment_from_units(merged_units)
                    return segment, 2
        else:
            left = segments[idx - 1]
            right = segments[idx + 1]
            if left.type_dominant == "text" and right.type_dominant == "text":
                left_tokens = left.tokens
                right_tokens = right.tokens
                if left_tokens < right_tokens:
                    merged_units = left.units + segments[idx].units
                    if left_tokens + segments[idx].tokens <= self.L_max * 1.5:
                        segment = self._create_segment_from_units(merged_units)
                        return segment, 2
                else:
                    merged_units = segments[idx].units + right.units
                    if segments[idx].tokens + right_tokens <= self.L_max * 1.5:
                        segment = self._create_segment_from_units(merged_units)
                        return segment, 2
        return None, 0

    def _create_segment_from_units(self, units: List[AtomicUnit]) -> Segment:
        """Создаёт сегмент из атомарных единиц"""
        text = " ".join([u.text for u in units])
        tokens = sum(u.tokens for u in units)
        type_counts = {}
        for u in units:
            type_counts[u.type] = type_counts.get(u.type, 0) + 1

        if type_counts.get("table_cell", 0) > 0:
            dominant = "table"
        elif type_counts.get("list_item", 0) > 0:
            dominant = "list"
        elif type_counts.get("code", 0) > 0:
            dominant = "code"
        else:
            dominant = "text"

        return Segment(text=text, tokens=tokens, type_dominant=dominant, units=units)