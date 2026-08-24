from typing import List, Optional, Literal
from pydantic import BaseModel
from uuid import uuid4

class AtomicUnit(BaseModel):
    """Атомарная единица документа (этап A1)"""
    text: str
    type: Literal["header", "paragraph", "list_item", "table_cell", "code", "caption"]
    level: int = 0
    tokens: int = 0
    hierarchy_path: str = ""
    parent_table: Optional[str] = None

class Segment(BaseModel):
    """Базовый сегмент (используется на всех этапах)"""
    text: str
    tokens: int = 0
    type_dominant: Literal["text", "list", "table", "code"] = "text"
    units: List[AtomicUnit] = []

class FinalSegment(BaseModel):
    """Итоговый сегмент с метаданными (выход A3)"""
    chunk_id: str = ""
    source_document: str = ""
    text: str
    token_count: int = 0
    content_type: Literal["table", "list", "code", "text"] = "text"
    hierarchy_path: str = ""
    embedding: Optional[List[float]] = None

    def __init__(self, **data):
        super().__init__(**data)
        if not self.chunk_id:
            self.chunk_id = str(uuid4())