import json
from typing import List, Dict, Union
from nltk.tokenize import sent_tokenize


def load_documents(file_path: str) -> List[Dict]:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict):
        if 'documents' in data:
            docs = data['documents']
        elif 'data' in data:
            docs = data['data']
        else:
            raise ValueError("Не удалось найти ключ с документами в JSON")
    else:
        docs = data

    result = []
    for doc in docs:
        raw_text = doc.get('text', '')
        if isinstance(raw_text, list):
            sentences = raw_text
            text = ' '.join(sentences)
        else:
            text = raw_text
            sentences = sent_tokenize(text) if text else []

        # Ищем разметку: может быть segment_length или segmentation/boundaries
        seg_length = doc.get('segment_length', None)
        seg = doc.get('segmentation', doc.get('boundaries', None))
        if seg_length is None and seg is None:
            continue

        if seg_length is not None:
            mask = segment_length_to_mask(sentences, seg_length)
        else:
            mask = segmentation_to_mask(sentences, seg)

        result.append({
            'text': text,
            'sentences': sentences,
            'segmentation': mask,
            'raw_segmentation': seg if seg is not None else seg_length
        })

    return result


def segment_length_to_mask(sentences: List[str], segment_length: List[int]) -> str:
    """Преобразует список длин сегментов в бинарную маску границ."""
    n = len(sentences)
    if n < 2 or not segment_length:
        return ''

    mask = ['0'] * (n - 1)
    current_pos = 0
    # Границы после каждого сегмента, кроме последнего
    for length in segment_length[:-1]:
        current_pos += length
        if current_pos < n:
            mask[current_pos - 1] = '1'
        else:
            break
    return ''.join(mask)


def segmentation_to_mask(sentences: List[str],
                         segmentation: Union[str, List[int], List[List[int]]]) -> str:
    n = len(sentences)
    if n < 2:
        return ''

    if isinstance(segmentation, str):
        if len(segmentation) == n - 1:
            return segmentation
        elif len(segmentation) > n - 1:
            return segmentation[:n - 1]
        else:
            return segmentation + '0' * (n - 1 - len(segmentation))

    if isinstance(segmentation, list) and all(isinstance(x, int) for x in segmentation):
        mask = ['0'] * (n - 1)
        for idx in segmentation:
            if idx > 0 and idx < n:
                mask[idx - 1] = '1'
        return ''.join(mask)

    if isinstance(segmentation, list) and all(isinstance(x, list) for x in segmentation):
        mask = ['0'] * (n - 1)
        for seg_indices in segmentation[:-1]:
            if seg_indices:
                last_idx = seg_indices[-1]
                if last_idx + 1 < n:
                    mask[last_idx] = '1'
        return ''.join(mask)

    print(f"Не удалось распознать формат сегментации: {segmentation}")
    return ''