from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from .structural_analyzer import StructuralAnalyzer
from .semantic_distance import SemanticDistanceCalculator
from .base_chunker import BaseChunker
from .adaptive_merger import AdaptiveMerger
from .overlap_applier import OverlapApplier
from .metadata_generator import MetadataGenerator
from .models import FinalSegment

class A2SPipeline:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = SentenceTransformer(config.get("embedding_model", "all-mpnet-base-v2"))
        
        # Токенизатор (объект с encode/decode)
        self.tokenizer_obj = self.model.tokenizer
        # Функция, возвращающая список токенов (для структурного анализа)
        self._tokenize = lambda text: self.tokenizer_obj.encode(text, add_special_tokens=False)

        # Инициализация модулей
        self.structural_analyzer = StructuralAnalyzer(tokenizer_func=self._tokenize)
        self.semantic_calculator = SemanticDistanceCalculator(model=self.model)
        self.base_chunker = BaseChunker(
            L_max=config.get("L_max", 512),
            tau=config.get("tau", 0.7)
        )
        self.adaptive_merger = AdaptiveMerger(
            L_min=config.get("L_min", 307),
            L_max=config.get("L_max", 512)
        )
        self.overlap_applier = OverlapApplier(
            L_max=config.get("L_max", 512),
            alpha=config.get("alpha", 0.1),
            tokenizer=self.tokenizer_obj
        )
        self.metadata_generator = MetadataGenerator(
            model=self.model,
            source_document=config.get("source_document", "")
        )

    def _get_tokenizer(self):
        """Возвращает токенизатор модели"""
        return self.model.tokenizer.tokenize

    def process(self, text: str) -> List[FinalSegment]:
        """
        Основной метод: выполняет полный пайплайн сегментации.
        """
        # A1: структурный анализ
        units = self.structural_analyzer.analyze(text)

        if len(units) < 2:
            # Если единиц мало, возвращаем один сегмент
            return self._fallback_single_segment(text)

        # A21: семантические расстояния
        distances, _ = self.semantic_calculator.compute_distances(units)

        # A22: базовая группировка
        atomic_segments = self.base_chunker.group(units, distances)

        # A23: адаптивное укрупнение
        enlarged_segments = self.adaptive_merger.merge(atomic_segments)

        # A24: наложение перекрытий
        overlapped_segments = self.overlap_applier.apply(enlarged_segments)

        # A3: генерация метаданных
        final_segments = self.metadata_generator.generate(overlapped_segments)

        return final_segments

    def _fallback_single_segment(self, text: str) -> List[FinalSegment]:
        """Запасной вариант для коротких текстов"""
        seg = FinalSegment(
            source_document=self.config.get("source_document", ""),
            text=text,
            token_count=len(self.tokenizer(text)),
            content_type="text",
            hierarchy_path=""
        )
        return [seg]