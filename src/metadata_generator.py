from typing import List, Optional
from sentence_transformers import SentenceTransformer
from .models import Segment, FinalSegment

class MetadataGenerator:
    """Генерация метаданных для итоговых сегментов (A3)"""

    def __init__(self, model: SentenceTransformer, source_document: str = ""):
        self.model = model
        self.source_document = source_document

    def generate(self, segments: List[Segment], compute_embedding: bool = True) -> List[FinalSegment]:
        """
        Формирует итоговый список сегментов с метаданными.
        """
        result = []

        for seg in segments:
            # Определение типа контента
            content_type = seg.type_dominant

            # Иерархический путь (берём из первой единицы)
            hierarchy_path = seg.units[0].hierarchy_path if seg.units else ""

            # Вычисление эмбеддинга (опционально)
            embedding = None
            if compute_embedding and seg.text.strip():
                emb = self.model.encode(seg.text, normalize_embeddings=True)
                embedding = emb.tolist()

            final = FinalSegment(
                source_document=self.source_document,
                text=seg.text,
                token_count=seg.tokens,
                content_type=content_type,
                hierarchy_path=hierarchy_path,
                embedding=embedding
            )
            result.append(final)

        return result