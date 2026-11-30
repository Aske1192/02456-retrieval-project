import os
import hydra
from hydra.core.hydra_config import HydraConfig
from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.data_utils.dataset import DPRTrainingDataset, DPRCollator
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import torch

from src.retrievers.dpr import DPR
from src.training.trainer import Trainer


def get_device(name: str) -> torch.device:
    """Falls back to CPU if the requested GPU is not available."""
    if name == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, using CPU.")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU.")
        return torch.device("cpu")
    return torch.device(name)


@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx],
                           id=corpus.train['query_id'][idx],
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           )
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx],
                         id=corpus.val['query_id'][idx],
                         relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           )
                        for idx in range(corpus.val.num_rows)
                    ]

    test_queries =  [Query(corpus.test['question'][idx],
                           id=corpus.test['query_id'][idx],
                           relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                           )
                        for idx in range(corpus.test.num_rows)
                    ]

    train_cfg = cfg.training
    device = get_device(cfg.device)
    print(f"Using device: {device}")

    # Use the same tokenizer for training and passage encoding.
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.tokenizer_name)

    # Make the encoder's embedding table fit this tokenizer exactly.
    cfg.model.vocab_size = len(tokenizer)

    dpr_dataset = DPRTrainingDataset(
        rows=corpus.train,
        max_examples=train_cfg.max_train_examples,
    )
    print(f"Training pairs: {len(dpr_dataset)}")

    train_loader = DataLoader(
        dpr_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        # drop_last: a tiny last batch has very few negatives and gives a noisy loss.
        drop_last=len(dpr_dataset) > train_cfg.batch_size,
        collate_fn=DPRCollator(
            tokenizer,
            query_max_length=cfg.model.query_max_len,
            passage_max_length=cfg.model.max_len,
        ),
    )

    # Build the DPR model with the corpus documents in its inherited index.
    dpr = DPR(
        cfg=cfg,
        documents=corpus.all_documents,
    )
    n_params = sum(p.numel() for p in {id(p): p for p in
                   list(dpr.query_encoder.parameters()) + list(dpr.document_encoder.parameters())}.values())
    print(f"Trainable parameters: {n_params:,}")

    # The trainer updates both encoders in place.
    trainer = Trainer(temperature=train_cfg.temperature)
    trainer.train(
        query_encoder=dpr.query_encoder,
        document_encoder=dpr.document_encoder,
        train_loader=train_loader,
        num_epochs=train_cfg.num_epochs,
        learning_rate=train_cfg.learning_rate,
        device=device,
        warmup_ratio=train_cfg.warmup_ratio,
        weight_decay=train_cfg.weight_decay,
        max_grad_norm=train_cfg.max_grad_norm,
    )

    # Save the trained weights so they can be loaded again via
    # model.query_encoder_weights_path / model.document_encoder_weights_path.
    if train_cfg.save_weights:
        output_dir = HydraConfig.get().runtime.output_dir
        torch.save(dpr.query_encoder.state_dict(), os.path.join(output_dir, "query_encoder.pt"))
        if dpr.document_encoder is not dpr.query_encoder:
            torch.save(dpr.document_encoder.state_dict(), os.path.join(output_dir, "document_encoder.pt"))
        print(f"Saved weights to {output_dir}")

    if not train_cfg.evaluate:
        return

    # Encode every indexed passage so DPR can score queries against them.
    print("Encoding passages...")
    dpr.BuildDocumentEmbeddings()

    # Retrieve passages for each split and check them against the known relevant IDs.
    train_relevancies = retrieveQueryAndGetRelevancies(dpr, train_queries, k=cfg.top_k)
    val_relevancies = retrieveQueryAndGetRelevancies(dpr, val_queries, k=cfg.top_k)
    test_relevancies = retrieveQueryAndGetRelevancies(dpr, test_queries, k=cfg.top_k)

    train_scores = Evaluate(train_relevancies, train_queries)
    val_scores = Evaluate(val_relevancies, val_queries)
    test_scores = Evaluate(test_relevancies, test_queries)

    print(f"DPR train results: {train_scores}")
    print(f"DPR validation results: {val_scores}")
    print(f"DPR test results: {test_scores}")

if __name__ == '__main__':
    main()
