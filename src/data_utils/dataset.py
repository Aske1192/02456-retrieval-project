from src.data_utils.document import Document
import torch
class DocumentDataset:
    def __init__(self, documents: list[dict]) -> None:
        self.documents: list[Document] = self.__BuildDocuments(documents)
        self.document_embeddings: torch.Tensor | None = None
    def __BuildDocuments(self, documents):
        
        return [Document(text=text, _id=_id) for entries in documents 
                    for (text, _id) in zip(entries['text'], entries['document_id'])
                ]
        
    def GetDocuments(self) -> list[Document]:
        return self.documents

import torch
from src.data_utils.document import Document


import random


class DPRTrainingDataset(torch.utils.data.Dataset):
    """Query-positive-passage pairs for DPR training. Tokenization happens in the collate function."""

    def __init__(self, rows, max_examples: int | None = None):
        self.rows = []

        for row in rows:
            query = row["question"]
            positive_texts = row["text"]

            # Some datasets provide one passage as a string; others provide a list.
            if isinstance(positive_texts, str):
                positive_texts = [positive_texts]

            # Keep every non-empty positive passage for this query.
            positive_texts = [
                text for text in positive_texts
                if isinstance(text, str) and text.strip()
            ]

            if positive_texts:
                self.rows.append((query, positive_texts))

            # Useful for a sanity check: train on a tiny subset and check the loss goes to ~0.
            if max_examples is not None and len(self.rows) >= max_examples:
                break

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        query, positive_texts = self.rows[index]
        # Many FiQA queries have several relevant passages. Picking a random one each time
        # means the model sees all of them over the epochs instead of only the first.
        return query, random.choice(positive_texts)


class DPRCollator:
    """Tokenizes a batch of (query, passage) pairs.

    Pads only up to the longest text in the batch (padding=True) instead of always to max_len.
    Queries are short, so this makes training much faster.
    """

    def __init__(self, tokenizer, query_max_length: int, passage_max_length: int):
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length
        self.passage_max_length = passage_max_length

    def __call__(self, batch):
        queries, passages = zip(*batch)

        query_tokens = self.tokenizer(
            list(queries),
            max_length=self.query_max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        passage_tokens = self.tokenizer(
            list(passages),
            max_length=self.passage_max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        return (
            query_tokens["input_ids"],
            query_tokens["attention_mask"],
            passage_tokens["input_ids"],
            passage_tokens["attention_mask"],
        )