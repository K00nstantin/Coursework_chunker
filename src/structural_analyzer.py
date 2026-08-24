import re
from typing import List, Tuple
from .models import AtomicUnit

class StructuralAnalyzer:
    """Структурно-лингвистический анализ документа с поддержкой Markdown"""

    def __init__(self, tokenizer_func):
        self.tokenizer = tokenizer_func

    def analyze(self, text: str) -> List[AtomicUnit]:
        lines = text.split('\n')
        blocks = self._split_blocks(lines)
        annotated = self._classify_blocks(blocks)
        return self._build_hierarchy_and_tokens(annotated)

    def _split_blocks(self, lines: List[str]) -> List[str]:
        """Разбивает текст на блоки (без изменений)."""
        blocks = []
        current = []
        in_code_block = False
        in_table = False
        table_lines = []

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            if stripped.startswith('```'):
                if not in_code_block:
                    in_code_block = True
                    code_block = [line]
                    i += 1
                    while i < len(lines) and not lines[i].strip().startswith('```'):
                        code_block.append(lines[i])
                        i += 1
                    if i < len(lines):
                        code_block.append(lines[i])
                    blocks.append('\n'.join(code_block))
                    in_code_block = False
                    i += 1
                    continue
                else:
                    in_code_block = False
                    i += 1
                    continue

            if in_code_block:
                current.append(line)
                i += 1
                continue

            if not stripped:
                if current:
                    blocks.append('\n'.join(current))
                    current = []
                    in_table = False
                    table_lines = []
                i += 1
                continue

            if '|' in stripped and (stripped.startswith('|') or stripped.endswith('|')):
                if not in_table:
                    if i + 1 < len(lines) and '|' in lines[i+1] and '---' in lines[i+1]:
                        in_table = True
                        table_lines = [line]
                        i += 1
                        continue
                    if '---' in stripped:
                        in_table = True
                        table_lines = [line]
                        i += 1
                        continue
                else:
                    table_lines.append(line)
                    i += 1
                    if i < len(lines) and '|' not in lines[i]:
                        blocks.append('\n'.join(table_lines))
                        in_table = False
                        table_lines = []
                    continue
                current.append(line)
                i += 1
                continue

            if in_table:
                blocks.append('\n'.join(table_lines))
                in_table = False
                table_lines = []
                continue

            # Заголовки Markdown: теперь пробел после # не обязателен
            if re.match(r'^#{1,6}[\s]*', stripped):
                if current:
                    blocks.append('\n'.join(current))
                    current = []
                blocks.append(stripped)
                i += 1
                continue

            if re.match(r'^(\s*[-*+]\s|\s*\d+\.\s)', stripped):
                if current and not re.match(r'^(\s*[-*+]\s|\s*\d+\.\s)', current[-1].strip()):
                    blocks.append('\n'.join(current))
                    current = []
                current.append(line)
                i += 1
                continue

            current.append(line)
            i += 1

        if in_table and table_lines:
            blocks.append('\n'.join(table_lines))
        if current:
            blocks.append('\n'.join(current))

        return blocks

    def _classify_blocks(self, blocks: List[str]) -> List[Tuple[str, str, int]]:
        annotated = []
        for block in blocks:
            stripped = block.strip()
            if not stripped:
                continue

            # Заголовок Markdown: извлекаем текст после '#' (пробелы необязательны)
            header_match = re.match(r'^(#{1,6})[\s]*(.+)', stripped)
            if header_match:
                level = len(header_match.group(1))
                text = header_match.group(2).strip()
                annotated.append((text, "header", level))
                continue

            if '|' in stripped and ('---' in stripped or re.search(r'\|.*\|', stripped)):
                annotated.append((stripped, "table_cell", 0))
                continue

            if re.match(r'^(\s*[-*+]\s|\s*\d+\.\s)', stripped):
                items = [line.strip() for line in block.split('\n') if line.strip()]
                for item in items:
                    annotated.append((item, "list_item", 0))
                continue

            if stripped.startswith('```'):
                code_content = '\n'.join([line for line in block.split('\n') if not line.strip().startswith('```')])
                annotated.append((code_content, "code", 0))
                continue

            annotated.append((stripped, "paragraph", 0))

        return annotated

    def _build_hierarchy_and_tokens(self, annotated: List[Tuple[str, str, int]]) -> List[AtomicUnit]:
        stack = []
        result = []

        for text, typ, level in annotated:
            if typ == "header":
                while stack and stack[-1][1] >= level:
                    stack.pop()
                stack.append((text, level))

            path = " > ".join([h[0] for h in stack]) if stack else ""

            tokens = len(self.tokenizer(text)) if self.tokenizer else len(text.split())

            unit = AtomicUnit(
                text=text,
                type=typ,
                level=level,
                tokens=tokens,
                hierarchy_path=path
            )
            result.append(unit)

        return result