from typing import List
from .models import Segment

class OverlapApplier:
    def __init__(self, L_max: int, alpha: float, tokenizer):
        self.L_max = L_max
        self.alpha = alpha
        self.tokenizer = tokenizer

    def apply(self, segments: List[Segment]) -> List[Segment]:
        if len(segments) < 2:
            return segments

        K = int(self.alpha * self.L_max)

        for i in range(1, len(segments)):
            prev_seg = segments[i - 1]
            cur_seg = segments[i]

            # Не добавляем перекрытие, если типы разные (текст+таблица, список+текст и т.д.)
            if prev_seg.type_dominant != cur_seg.type_dominant:
                continue

            prev_text = prev_seg.text
            cur_text = cur_seg.text

            prev_ids = self.tokenizer.encode(prev_text, add_special_tokens=False)
            if len(prev_ids) <= K:
                prefix = prev_text
            else:
                # Берём последние K токенов, но так, чтобы начало было на границе слова
                start = len(prev_ids) - K
                # Получаем список токенов для проверки продолжений
                tokens = self.tokenizer.convert_ids_to_tokens(prev_ids)
                # Сдвигаем start вперёд, пока не встретим токен, не являющийся продолжением (##)
                while start < len(tokens) and tokens[start].startswith("##"):
                    start += 1
                # Если дошли до конца, берём всё-таки исходный start (fallback)
                if start >= len(tokens):
                    start = len(prev_ids) - K

                prefix_ids = prev_ids[start:]
                prefix = self.tokenizer.decode(prefix_ids, skip_special_tokens=True)
                # Убираем лишние символы '#' и лишние пробелы в начале
                prefix = prefix.lstrip('#').strip()

            # Добавляем префикс в начало текущего сегмента
            if prefix:
                cur_seg.text = prefix + " " + cur_text
                cur_seg.tokens = len(self.tokenizer.encode(cur_seg.text, add_special_tokens=False))

        return segments