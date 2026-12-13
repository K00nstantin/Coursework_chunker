from data_loader import load_documents

docs = load_documents('data/input/ds_Abstracts.json')
print(f"Загружено документов: {len(docs)}")
if docs:
    print("Маска первого документа:", docs[0]['segmentation'][:100])