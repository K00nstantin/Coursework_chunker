import sys
import yaml
import json
from pathlib import Path
from src.chunker_pipeline import A2SPipeline

def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

from pathlib import Path

def load_document(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == '.txt' or ext == '.md':
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    elif ext == '.pdf':
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            text = '\n'.join(page.extract_text() for page in pdf.pages if page.extract_text())
        return text
    else:
        raise ValueError(f"Unsupported file format: {ext}")
    
def main():
    config_path = "config.yaml"
    config = load_config(config_path)

    input_file = sys.argv[1] if len(sys.argv) > 1 else "data/input/test.txt"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "data/output/chunks.json"

    text = load_document(input_file)
    config["source_document"] = Path(input_file).name

    pipeline = A2SPipeline(config)
    segments = pipeline.process(text)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump([s.model_dump() for s in segments], f, indent=2, ensure_ascii=False)

    print(f"Обработано {len(segments)} сегментов. Результат сохранён в {output_file}")

if __name__ == "__main__":
    main()