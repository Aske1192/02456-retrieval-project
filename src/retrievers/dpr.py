import torch
import torch.nn.functional as F
from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.base_retriever import Retriever
from transformers import AutoTokenizer

class DPR(Retriever):
    def __init__(self, cfg,documents: list[dict] = None, index_path: str = None, embeddings: torch.Tensor = None)->None:
        super(DPR,self).__init__(documents, index_path)
        self.cfg = cfg
        self.embeddings = embeddings
        if embeddings is not None:
            self.index.document_embeddings = torch.as_tensor(
                embeddings,
                dtype=torch.float32,
            )
        self.__load_models()

    def __load_models(self):

        model_cfg = self.cfg.model
        # Use the same tokenizer that prepared the training examples.
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg.tokenizer_name)
        self.query_max_len = model_cfg.get('query_max_len', model_cfg.max_len)
        encoder_args = {
            "vocab_size": model_cfg.vocab_size,
            "max_len": model_cfg.max_len,
            "n_layers": model_cfg.n_layers,
            "n_heads": model_cfg.n_heads,
            "emb_dim": model_cfg.emb_dim,
            "feed_forward_dim": model_cfg.feed_forward_dim,
            "pooling_type": model_cfg.pooling_type,
            "norm_first": model_cfg.get('norm_first', False),
        }
        self.query_encoder = TransformerEncoder(**encoder_args)

        # With shared encoders, queries and passages go through the same network.
        # Half as many parameters, which helps when there is little training data.
        if model_cfg.get('share_encoders', False):
            self.document_encoder = self.query_encoder
        else:
            self.document_encoder = TransformerEncoder(**encoder_args)

        # Load weights if specified in the configuration
        query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
        if query_weights_path:
            query_state_dict = torch.load(query_weights_path, map_location=torch.device('cpu'))
            self.query_encoder.load_state_dict(query_state_dict)

        document_weights_path = self.cfg.model.get('document_encoder_weights_path', None)
        if document_weights_path and self.document_encoder is not self.query_encoder:
            document_state_dict = torch.load(document_weights_path, map_location=torch.device('cpu'))
            self.document_encoder.load_state_dict(document_state_dict)

    def Encode(self, texts: list[str], encoder, max_length: int, batch_size: int = 64) -> torch.Tensor:
        """
        Tokenizes and encodes texts in batches. Returns L2-normalized embeddings (n_texts x emb_dim),
        so the dot product between a query and a passage is their cosine similarity - the same
        similarity the model was trained with in DPRLoss.
        """
        device = next(encoder.parameters()).device
        encoder.eval()

        embedding_batches = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                tokens = self.tokenizer(
                    list(texts[start : start + batch_size]),
                    max_length=max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                batch_embeddings = encoder(
                    tokens["input_ids"].to(device),
                    tokens["attention_mask"].to(device),
                )
                embedding_batches.append(F.normalize(batch_embeddings, dim=-1))

        return torch.cat(embedding_batches, dim=0)

    def BuildDocumentEmbeddings(self, batch_size: int = 64):
        """Encode every indexed passage so queries can be scored against them."""
        passage_texts = [document.GetText() for document in self.index.GetDocuments()]
        self.index.document_embeddings = self.Encode(
            passage_texts,
            self.document_encoder,
            max_length=self.cfg.model.max_len,
            batch_size=batch_size,
        ).cpu()

    def CalculateScores(self, queries):

        device = next(self.query_encoder.parameters()).device

        # Lookup passes raw query strings; tensor input is also useful for direct checks.
        if torch.is_tensor(queries):
            query_embeddings = queries.to(device=device, dtype=torch.float32)
        else:
            query_embeddings = self.Encode(list(queries), self.query_encoder, max_length=self.query_max_len)

        if self.index.document_embeddings is None:
            raise ValueError(
                "Passage embeddings are missing. Encode the corpus before retrieval."
            )

        document_embeddings = self.index.document_embeddings.to(device)
        return query_embeddings @ document_embeddings.T

    def Lookup(self, queries: list[str], k: int, batch_size: int = 256) -> list:
        """
        Same output as Retriever.Lookup, but uses torch.topk in batches instead of sorting
        every passage in Python. Much faster, and never holds the full queries x passages matrix.
        """
        documents = self.index.GetDocuments()
        k = min(k, len(documents))
        results = []
        for start in range(0, len(queries), batch_size):
            scores = self.CalculateScores(queries[start : start + batch_size])
            top_indices = torch.topk(scores, k=k, dim=-1).indices.cpu().tolist()
            results.extend([[documents[i] for i in row] for row in top_indices])
        return results
