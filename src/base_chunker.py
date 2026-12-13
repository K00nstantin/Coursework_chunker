from typing import List
from .models import AtomicUnit, Segment

class BaseChunker:

    def __init__(self, L_max: int, tau: float):
        self.L_max = L_max
        self.tau = tau

    def group(self, units: List[AtomicUnit], distances: List[float]) -> List[Segment]:
        if not units:
            return []

        current_units = []
        current_tokens = 0
        atomic_segments = []

        for i, unit in enumerate(units):
            should_split = False

            if unit.type == "header" and current_units:
                should_split = True

            if not should_split and i > 0:
                prev_distance = distances[i - 1] if i - 1 < len(distances) else 0.0
                if prev_distance > self.tau and current_tokens > self.L_max / 2:
                    should_split = True

            if not should_split:
                if current_tokens + unit.tokens > self.L_max * 1.2:
                    should_split = True

            if should_split and current_units:
                seg = self._create_segment(current_units)
                atomic_segments.append(seg)
                current_units = []
                current_tokens = 0

            current_units.append(unit)
            current_tokens += unit.tokens

        if current_units:
            atomic_segments.append(self._create_segment(current_units))

        return atomic_segments

    def _create_segment(self, units: List[AtomicUnit]) -> Segment:
        text = " ".join([u.text for u in units])
        tokens = sum(u.tokens for u in units)

        if any(u.type == "table_cell" for u in units):
            dominant = "table"
        elif any(u.type == "list_item" for u in units):
            dominant = "list"
        elif any(u.type == "code" for u in units):
            dominant = "code"
        else:
            dominant = "text"

        return Segment(text=text, tokens=tokens, type_dominant=dominant, units=units)