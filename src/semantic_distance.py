import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from .models import AtomicUnit

class SemanticDistanceCalculator:
    """Вычисление семантических расстояний между атомарными единицами (A21)"""

    def __init__(self, model: SentenceTransformer):
        self.model = model

    def compute_distances(self, units: List[AtomicUnit]) -> Tuple[List[float], List[List[float]]]:
        """
        Вычисляет косинусные расстояния между соседними единицами.
        Возвращает: (массив δ, массив эмбеддингов)
        """
        if len(units) < 2:
            return [], []

        texts = [u.text for u in units]
        embeddings = self.model.encode(texts, normalize_embeddings=True)

        distances = []
        for i in range(len(embeddings) - 1):
            # Косинусное расстояние = 1 - cos_sim
            cos_sim = np.dot(embeddings[i], embeddings[i + 1])
            distance = 1.0 - cos_sim
            distances.append(float(distance))

        return distances, embeddings.tolist()