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
        
        self.tokenizer_obj = self.model.tokenizer
        self._tokenize = lambda text: self.tokenizer_obj.encode(text, add_special_tokens=False)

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
        return self.model.tokenizer.tokenize

    def process(self, text: str) -> List[FinalSegment]:
        units = self.structural_analyzer.analyze(text)

        if len(units) < 2:
            return self._fallback_single_segment(text)

        distances, _ = self.semantic_calculator.compute_distances(units)

        atomic_segments = self.base_chunker.group(units, distances)

        enlarged_segments = self.adaptive_merger.merge(atomic_segments)

        overlapped_segments = self.overlap_applier.apply(enlarged_segments)

        final_segments = self.metadata_generator.generate(overlapped_segments)

        return final_segments

    def _fallback_single_segment(self, text: str) -> List[FinalSegment]:
        """Запасной вариант для коротких текстов"""
        seg = FinalSegment(
            source_document=self.config.get("source_document", ""),
            text=text,
            token_count=len(self._tokenize(text)),
            content_type="text",
            hierarchy_path=""
        )
        return [seg]