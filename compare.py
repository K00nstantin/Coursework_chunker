import csv
import os
import sys
import traceback

from data_loader import load_documents
from src.chunker_pipeline import A2SPipeline
from nltk.metrics.segmentation import pk, windowdiff

from langchain_text_splitters import RecursiveCharacterTextSplitter

FILE_LIST = [
    "data/input/ds_Abstracts.json",
    "data/input/ds_Choi.json",
    "data/input/ds_Manifesto.json",
]

CONFIG = {
    "embedding_model": "all-mpnet-base-v2",
    "L_max": 512,
    "L_min": 307,
    "tau": 0.7,
    "alpha": 0.1,
    "source_document": "comparison"
}

CHUNK_SIZE_SYMBOLS = 2000 
CHUNK_OVERLAP = 0
MAX_DOCS_PER_FILE = 50  


def segments_to_mask(text, sentences, segments):
    n = len(sentences)
    if n < 2:
        return ''
    positions = []
    pos = 0
    for sent in sentences:
        start = text.find(sent, pos)
        if start == -1:
            start = pos
        positions.append(start)
        pos = start + len(sent)

    seg_starts = []
    seg_ends = []
    pos = 0
    for seg in segments:
        start = text.find(seg, pos)
        if start == -1:
            start = pos
        seg_starts.append(start)
        seg_ends.append(start + len(seg))
        pos = start + len(seg)

    mask = ['0'] * (n - 1)
    for i in range(n):
        sent_pos = positions[i]
        seg_idx = None
        for j, (s_start, s_end) in enumerate(zip(seg_starts, seg_ends)):
            if s_start <= sent_pos < s_end:
                seg_idx = j
                break
        if seg_idx is None:
            continue
        if i < n - 1:
            next_pos = positions[i + 1]
            s_start, s_end = seg_starts[seg_idx], seg_ends[seg_idx]
            if not (s_start <= next_pos < s_end):
                mask[i] = '1'
    return ''.join(mask)


def compute_metrics(ref_mask, hyp_mask, k):
    if not ref_mask or not hyp_mask:
        return None, None
    length = min(len(ref_mask), len(hyp_mask))
    ref = ref_mask[:length]
    hyp = hyp_mask[:length]
    if length == 0:
        return None, None
    return pk(ref, hyp, k), windowdiff(ref, hyp, k)


def main():
    pipeline = A2SPipeline(CONFIG)
    chunker = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_SYMBOLS,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    results = []

    for file_name in FILE_LIST:
        if not os.path.exists(file_name):
            print(f"Файл {file_name} не найден, пропускаю")
            continue

        docs = load_documents(file_name)
        if MAX_DOCS_PER_FILE > 0:
            docs = docs[:MAX_DOCS_PER_FILE]

        print(f"Обрабатываю {file_name}, документов: {len(docs)}")

        for doc_idx, doc in enumerate(docs):
            text = doc['text']
            sentences = doc['sentences']
            ref_mask = doc['segmentation']

            if not text or not sentences:
                continue

            raw_seg = doc.get('raw_segmentation')
            if isinstance(raw_seg, list) and len(raw_seg) > 0:
                avg_len = sum(raw_seg) / len(raw_seg)
                k = max(1, int(avg_len / 2))
            else:
                k = 5

            try:
                segments = pipeline.process(text)
                your_texts = [seg.text for seg in segments]
                your_mask = segments_to_mask(text, sentences, your_texts)
            except Exception as e:
                print(f"Ошибка вашей программы на документе {doc_idx}: {e}")
                traceback.print_exc()
                your_mask = ''

            try:
                chunk_texts = chunker.split_text(text)
                chunk_mask = segments_to_mask(text, sentences, chunk_texts)
            except Exception as e:
                print(f"Ошибка аналога на документе {doc_idx}: {e}")
                traceback.print_exc()
                chunk_mask = ''

            pk_your, wd_your = compute_metrics(ref_mask, your_mask, k)
            pk_chunk, wd_chunk = compute_metrics(ref_mask, chunk_mask, k)

            results.append({
                'file': file_name,
                'doc_index': doc_idx,
                'k': k,
                'pk_your': pk_your,
                'wd_your': wd_your,
                'pk_chunk': pk_chunk,
                'wd_chunk': wd_chunk
            })

    output_file = 'comparison_results.csv'
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['file', 'doc_index', 'k', 'pk_your', 'wd_your', 'pk_chunk', 'wd_chunk'])
        writer.writeheader()
        writer.writerows(results)

    valid_pk_your = [r['pk_your'] for r in results if r['pk_your'] is not None]
    valid_wd_your = [r['wd_your'] for r in results if r['wd_your'] is not None]
    valid_pk_chunk = [r['pk_chunk'] for r in results if r['pk_chunk'] is not None]
    valid_wd_chunk = [r['wd_chunk'] for r in results if r['wd_chunk'] is not None]

    if valid_pk_your:
        avg_pk_your = sum(valid_pk_your) / len(valid_pk_your)
        avg_wd_your = sum(valid_wd_your) / len(valid_wd_your)
        avg_pk_chunk = sum(valid_pk_chunk) / len(valid_pk_chunk)
        avg_wd_chunk = sum(valid_wd_chunk) / len(valid_wd_chunk)

        print("\n=== СРЕДНИЕ РЕЗУЛЬТАТЫ ===")
        print(f"Ваша программа:  Pk = {avg_pk_your:.4f}, WindowDiff = {avg_wd_your:.4f}")
        print(f"LangChain:       Pk = {avg_pk_chunk:.4f}, WindowDiff = {avg_wd_chunk:.4f}")
        print(f"\nРезультаты сохранены в {output_file}")
    else:
        print("Нет результатов для расчёта средних.")


if __name__ == '__main__':
    main()