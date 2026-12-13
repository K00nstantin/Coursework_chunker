import json

with open('ds_Abstracts.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print("Тип данных:", type(data))

if isinstance(data, list):
    print("Количество документов:", len(data))
    for i, doc in enumerate(data[:2]):
        print(f"Документ {i}:")
        print(doc)
        print("---")
elif isinstance(data, dict):
    print("Ключи словаря:", list(data.keys()))
    for key in list(data.keys())[:2]:
        value = data[key]
        print(f"Ключ '{key}':", value[:2] if isinstance(value, list) else value)