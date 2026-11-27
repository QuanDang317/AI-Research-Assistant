import sys
import os
import uuid
from typing import List, Dict, Any

# Configure stdout for Windows console UTF-8 compatibility
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Ensure backend directory is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    Modifier,
    PointStruct,
    SparseVector,
)
from app.config import settings
from app.services.embedder import Embedder
from app.services.reranker import Reranker
from app.services.retriever import HybridRetriever
from app.services.evaluator import RAGEvaluator

BENCHMARK_COLLECTION = "rag_benchmark_isolated"
TOP_K = 5
CANDIDATES_K = 12


def make_uuid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, name))


def build_isolated_collection(client: QdrantClient, collection_name: str) -> None:
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=settings.DENSE_EMBEDDING_DIM,
                distance=Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(modifier=Modifier.IDF)
        },
    )


def build_benchmark_corpus() -> List[Dict[str, Any]]:
    """
    20 realistic academic chunks (>> K=5) covering CV, NLP, RAG, Agri-AI, and Medical Imaging,
    including lexically overlapping hard negatives to make Top-5 ranking non-trivial.
    """
    specs = [
        # --- ResNet cluster (1 target + 2 hard negatives) ---
        (
            "c_resnet_arch", "p_resnet", "Deep Residual Learning for Image Recognition", 2016, "CV", "Architecture", 3, 4,
            "ResNet introduces identity shortcut connections that bypass one or more convolutional layers, allowing gradients to flow directly through deep networks and mitigating the vanishing gradient degradation problem in 152-layer architectures."
        ),
        (
            "c_resnet_hardneg_1", "p_densenet", "Densely Connected Convolutional Networks", 2017, "CV", "Architecture", 2, 3,
            "Unlike ResNet identity shortcut summation, DenseNet concatenates feature maps from all preceding layers to improve gradient flow and parameter efficiency in deep convolutional neural networks."
        ),
        (
            "c_resnet_hardneg_2", "p_highway", "Training Very Deep Networks with Highway Gates", 2015, "CV", "Method", 2, 3,
            "Highway networks employ learned transform and carry gates to regulate information flow across layers and prevent vanishing gradients without parameter-free identity shortcuts."
        ),

        # --- Vision Transformer cluster (1 target + 2 hard negatives) ---
        (
            "c_vit_patch", "p_vit", "An Image is Worth 16x16 Words: Transformers for Image Recognition", 2020, "CV", "Method", 3, 4,
            "The Vision Transformer (ViT) splits an input image into fixed-size 16x16 pixel patches, flattens each patch, and maps it to a D-dimensional embedding via a trainable linear projection with learnable 1D position embeddings."
        ),
        (
            "c_vit_hardneg_1", "p_swin", "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", 2021, "CV", "Architecture", 2, 3,
            "Swin Transformer constructs hierarchical feature maps starting from 4x4 small-sized patches and computes self-attention within non-overlapping local windows shifted across consecutive layers."
        ),
        (
            "c_vit_hardneg_2", "p_deit", "Training Data-Efficient Image Transformers with Distillation", 2021, "CV", "Training", 4, 5,
            "DeiT trains Vision Transformers on ImageNet without external large-scale pretraining by introducing a distillation token that learns from a convolutional teacher network."
        ),

        # --- EfficientNet cluster (1 target + 1 hard negative) ---
        (
            "c_effnet_scale", "p_effnet", "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", 2019, "CV", "Compound Scaling", 4, 5,
            "EfficientNet proposes a compound scaling method that uniformly scales network depth, width, and input image resolution using a single compound coefficient phi constrained by available FLOPs."
        ),
        (
            "c_effnet_hardneg", "p_mobilenetv3", "Searching for MobileNetV3", 2019, "CV", "Architecture", 3, 4,
            "MobileNetV3 combines hardware-aware network architecture search with Squeeze-and-Excitation blocks and h-swish nonlinearities to optimize latency rather than compound depth-width-resolution scaling."
        ),

        # --- PlantVillage / Agri-AI cluster (2 targets + 2 hard negatives) ---
        (
            "c_plantvillage_data", "p_plantvillage", "An Open Access Repository of Images on Plant Health", 2015, "Agri-AI", "Dataset", 1, 2,
            "The PlantVillage dataset provides 54,306 curated leaf images covering 14 crop species and 26 diseases across 38 healthy and infected plant classes captured under controlled laboratory backgrounds."
        ),
        (
            "c_plant_field_hardneg", "p_plantdoc", "PlantDoc: A Dataset for Visual Plant Disease Detection in the Wild", 2020, "Agri-AI", "Dataset", 2, 3,
            "Unlike PlantVillage controlled lab photos, PlantDoc collects 2,598 in-the-wild field images across 13 plant species and 17 classes with complex natural lighting and cluttered backgrounds."
        ),
        (
            "c_rice_cnn", "p_rice_leaf", "Deep Convolutional Transfer Learning for Rice Leaf Disease Classification", 2021, "Agri-AI", "Experiments", 5, 6,
            "Using transfer learning with DenseNet-121 and focal loss on imbalanced field rice leaf images reduced false negatives on bacterial leaf blight and brown spot to below 3.2 percent."
        ),
        (
            "c_agri_hardneg", "p_crop_yield", "Satellite Multispectral Time-Series for Crop Yield Forecasting", 2022, "Agri-AI", "Methodology", 3, 4,
            "Temporal convolutional encoders process Sentinel-2 NDVI vegetation indices across growing seasons to estimate regional maize and wheat grain yields without leaf-level pathology labels."
        ),

        # --- RAG / Hybrid Retrieval / Reranking cluster (2 targets + 2 hard negatives) ---
        (
            "c_rag_lewis", "p_rag", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", 2020, "NLP", "Method", 2, 3,
            "RAG combines a parametric seq2seq generator with a non-parametric dense Wikipedia index accessed via Maximum Inner Product Search (MIPS) to ground open-domain question answering and reduce factual hallucinations."
        ),
        (
            "c_rrf_cormack", "p_rrf", "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods", 2009, "IR", "Algorithm", 1, 2,
            "Reciprocal Rank Fusion (RRF) merges heterogeneous ranked lists such as dense embeddings and sparse BM25 scores using 1 / (k + rank) with smoothing constant k=60, requiring no score calibration."
        ),
        (
            "c_bm25_hardneg", "p_splade", "SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking", 2021, "IR", "Method", 3, 4,
            "SPLADE learns sparse term weights over WordPiece vocabulary via log-saturation and FLOPs regularization, offering learned lexical expansion unlike classical BM25 term-frequency saturation."
        ),
        (
            "c_rerank_cross", "p_cross_enc", "Passage Re-ranking with BERT Cross-Encoders", 2019, "IR", "Architecture", 2, 3,
            "A Cross-Encoder concatenates the query and candidate passage with a separator token so full self-attention models fine-grained query-document token interactions for accurate top-K reranking."
        ),

        # --- NLP / Attention & Medical Imaging cluster (2 targets + 2 hard negatives) ---
        (
            "c_transformer_attn", "p_transformer", "Attention Is All You Need", 2017, "NLP", "Model Architecture", 3, 5,
            "Scaled dot-product attention computes attention weights as softmax((Q K^T) / sqrt(d_k)) V, where dividing by sqrt(d_k) prevents large dot products from pushing softmax into regions with tiny gradients."
        ),
        (
            "c_flash_attn_hardneg", "p_flash", "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 2022, "NLP", "Algorithm", 4, 5,
            "FlashAttention uses tiling and online softmax recomputation in GPU SRAM to compute exact scaled dot-product attention without materializing the N-by-N attention matrix in HBM."
        ),
        (
            "c_unet_med", "p_unet", "U-Net: Convolutional Networks for Biomedical Image Segmentation", 2015, "Medical", "Architecture", 2, 3,
            "U-Net pairs a contracting encoder path with a symmetric expanding decoder path linked by high-resolution skip connections to achieve precise pixel-level biomedical cell segmentation from few annotated scans."
        ),
        (
            "c_med_hardneg", "p_nnunet", "nnU-Net: Self-Configuring Method for Deep Learning-Based Biomedical Image Segmentation", 2021, "Medical", "Method", 3, 4,
            "nnU-Net automatically configures preprocessing, patch size, network topology, and resampling heuristics across diverse 3D CT and MRI medical segmentation benchmarks."
        ),
    ]

    corpus: List[Dict[str, Any]] = []
    for cid, pid, title, year, field, section, p_start, p_end, text in specs:
        corpus.append({
            "id": make_uuid(cid),
            "slug": cid,
            "paper_id": make_uuid(pid),
            "paper_title": title,
            "authors": ["Benchmark Author"],
            "year": year,
            "field": field,
            "section": section,
            "page_start": p_start,
            "page_end": p_end,
            "text": text,
            "token_count": int(len(text.split()) * 1.3),
        })
    return corpus


def index_isolated_corpus(
    client: QdrantClient,
    collection_name: str,
    corpus: List[Dict[str, Any]],
    embedder: Embedder,
) -> None:
    embeddings = embedder.embed_texts([c["text"] for c in corpus])
    points: List[PointStruct] = []
    for chunk, emb in zip(corpus, embeddings):
        sparse_data = emb["sparse"]
        points.append(
            PointStruct(
                id=chunk["id"],
                vector={
                    "dense": emb["dense"],
                    "sparse": SparseVector(
                        indices=sparse_data["indices"],
                        values=sparse_data["values"],
                    ),
                },
                payload={
                    "chunk_id": chunk["id"],
                    "paper_id": chunk["paper_id"],
                    "paper_title": chunk["paper_title"],
                    "authors": chunk["authors"],
                    "year": chunk["year"],
                    "field": chunk["field"],
                    "section": chunk["section"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "text": chunk["text"],
                    "token_count": chunk["token_count"],
                },
            )
        )
    client.upsert(collection_name=collection_name, points=points)


def build_benchmark_queries() -> List[Dict[str, Any]]:
    """
    10 evaluation queries (6 English + 4 Vietnamese) with explicit ground-truth chunk IDs.
    """
    return [
        {
            "id": "Q1-EN",
            "lang": "EN",
            "query": "How do identity shortcut connections in ResNet prevent vanishing gradient degradation in 152-layer networks?",
            "relevant_ids": [make_uuid("c_resnet_arch")],
        },
        {
            "id": "Q2-EN",
            "lang": "EN",
            "query": "What fixed patch size and linear projection does Vision Transformer (ViT) use for image embedding?",
            "relevant_ids": [make_uuid("c_vit_patch")],
        },
        {
            "id": "Q3-EN",
            "lang": "EN",
            "query": "How does EfficientNet compound scaling coefficient phi balance network depth, width, and resolution?",
            "relevant_ids": [make_uuid("c_effnet_scale")],
        },
        {
            "id": "Q4-EN",
            "lang": "EN",
            "query": "Why does scaled dot-product attention divide by sqrt(d_k) before applying softmax?",
            "relevant_ids": [make_uuid("c_transformer_attn")],
        },
        {
            "id": "Q5-EN",
            "lang": "EN",
            "query": "How does a BERT Cross-Encoder model query-document token interactions for passage reranking?",
            "relevant_ids": [make_uuid("c_rerank_cross")],
        },
        {
            "id": "Q6-EN",
            "lang": "EN",
            "query": "How does U-Net combine contracting encoder and expanding decoder paths for biomedical cell segmentation?",
            "relevant_ids": [make_uuid("c_unet_med")],
        },
        {
            "id": "Q7-VI",
            "lang": "VI",
            "query": "Dataset PlantVillage có bao nhiêu ảnh lá cây, bao nhiêu loài cây và bao nhiêu lớp bệnh?",
            "relevant_ids": [make_uuid("c_plantvillage_data")],
        },
        {
            "id": "Q8-VI",
            "lang": "VI",
            "query": "Công thức Reciprocal Rank Fusion (RRF) kết hợp dense embedding và sparse BM25 với hằng số k=60 hoạt động như thế nào?",
            "relevant_ids": [make_uuid("c_rrf_cormack")],
        },
        {
            "id": "Q9-VI",
            "lang": "VI",
            "query": "Mô hình RAG kết hợp seq2seq generator với Wikipedia MIPS index để giảm hallucination ra sao?",
            "relevant_ids": [make_uuid("c_rag_lewis")],
        },
        {
            "id": "Q10-VI",
            "lang": "VI",
            "query": "Transfer learning với DenseNet-121 và focal loss giúp phân loại bệnh lá lúa bacterial leaf blight đạt kết quả gì?",
            "relevant_ids": [make_uuid("c_rice_cnn")],
        },
    ]


def run_rag_benchmark() -> None:
    print("==========================================================================")
    print("[*] ISOLATED RAG EVALUATION BENCHMARK (IN-MEMORY QDRANT)")
    print("==========================================================================")
    print(f"Collection        : {BENCHMARK_COLLECTION} (Qdrant :memory:, live 'papers' untouched)")
    print(f"Dense Model       : {settings.DENSE_EMBEDDING_MODEL}")
    print(f"Sparse Model      : {settings.SPARSE_EMBEDDING_MODEL}")
    print(f"Reranker Model    : {settings.RERANKER_MODEL_NAME}")

    client = QdrantClient(location=":memory:")
    build_isolated_collection(client, BENCHMARK_COLLECTION)

    embedder = Embedder()
    reranker = Reranker()
    retriever = HybridRetriever(
        client=client,
        embedder=embedder,
        reranker=reranker,
        collection_name=BENCHMARK_COLLECTION,
    )

    corpus = build_benchmark_corpus()
    queries = build_benchmark_queries()
    print(f"Corpus Size       : {len(corpus)} chunks (strictly >> K={TOP_K})")
    print(f"Evaluation Queries: {len(queries)} ({sum(1 for q in queries if q['lang'] == 'EN')} EN + {sum(1 for q in queries if q['lang'] == 'VI')} VI)")
    print(f"Retrieval Budget  : candidates_k={CANDIDATES_K}, top_k={TOP_K}\n")

    print("Indexing isolated benchmark corpus...")
    index_isolated_corpus(client, BENCHMARK_COLLECTION, corpus, embedder)

    configs = [
        {"key": "dense", "name": "1. Dense Only (bge-small)"},
        {"key": "sparse", "name": "2. Sparse Only (BM25)"},
        {"key": "hybrid", "name": "3. Hybrid (Dense + BM25 RRF)"},
        {"key": "hybrid_rerank", "name": "4. Hybrid + Cross-Encoder Rerank"},
    ]

    results_table: List[Dict[str, Any]] = []
    hybrid_orders: Dict[str, List[str]] = {}
    rerank_applied_count = 0
    rank_changed_count = 0

    for cfg in configs:
        recalls: List[float] = []
        hit_rates: List[float] = []
        mrrs: List[float] = []
        ndcgs: List[float] = []
        per_query_ranks: List[str] = []

        for item in queries:
            qid = item["id"]
            q = item["query"]
            rel_ids = item["relevant_ids"]

            if cfg["key"] == "dense":
                dense_emb = embedder.embed_query(q)["dense"]
                q_res = client.query_points(
                    collection_name=BENCHMARK_COLLECTION,
                    query=dense_emb,
                    using="dense",
                    limit=TOP_K,
                )
                retrieved_ids = [str(pt.id) for pt in q_res.points]
            elif cfg["key"] == "sparse":
                sparse_data = embedder.embed_query(q)["sparse"]
                q_res = client.query_points(
                    collection_name=BENCHMARK_COLLECTION,
                    query=SparseVector(
                        indices=sparse_data["indices"],
                        values=sparse_data["values"],
                    ),
                    using="sparse",
                    limit=TOP_K,
                )
                retrieved_ids = [str(pt.id) for pt in q_res.points]
            elif cfg["key"] == "hybrid":
                chunks = retriever.retrieve(
                    query=q,
                    limit=TOP_K,
                    candidates_k=CANDIDATES_K,
                    apply_rerank=False,
                )
                retrieved_ids = [c["id"] for c in chunks]
                hybrid_orders[qid] = retrieved_ids
            else:
                chunks = retriever.retrieve(
                    query=q,
                    limit=TOP_K,
                    candidates_k=CANDIDATES_K,
                    apply_rerank=True,
                )
                retrieved_ids = [c["id"] for c in chunks]
                all_applied = bool(chunks) and all(c.get("rerank_applied") is True for c in chunks)
                assert all_applied, f"Expected rerank_applied=True for all returned chunks on {qid}"
                rerank_applied_count += 1
                if retrieved_ids != hybrid_orders.get(qid):
                    rank_changed_count += 1

            recalls.append(RAGEvaluator.recall_at_k(rel_ids, retrieved_ids, k=TOP_K))
            hit_rates.append(RAGEvaluator.hit_rate_at_k(rel_ids, retrieved_ids, k=TOP_K))
            mrrs.append(RAGEvaluator.mrr(rel_ids, retrieved_ids))
            ndcgs.append(RAGEvaluator.ndcg_at_k(rel_ids, retrieved_ids, k=TOP_K))

            first_rank = next((i for i, rid in enumerate(retrieved_ids, 1) if rid in rel_ids), None)
            per_query_ranks.append(f"{qid}:r{first_rank if first_rank else 'X'}")

        results_table.append({
            "config": cfg["name"],
            "recall": sum(recalls) / len(recalls),
            "hit_rate": sum(hit_rates) / len(hit_rates),
            "mrr": sum(mrrs) / len(mrrs),
            "ndcg": sum(ndcgs) / len(ndcgs),
            "ranks": " ".join(per_query_ranks),
        })

    print("\nPer-Query First Relevant Rank (Top-5):")
    for r in results_table:
        print(f"  {r['config']:<36} -> {r['ranks']}")

    print("\n--------------------------------------------------------------------------")
    print(f"{'Pipeline Configuration':<36} | {'Recall@5':<8} | {'Hit@5':<7} | {'MRR':<7} | {'nDCG@5':<7}")
    print("--------------------------------------------------------------------------")
    for r in results_table:
        print(
            f"{r['config']:<36} | {r['recall']:<8.3f} | {r['hit_rate']:<7.3f} | "
            f"{r['mrr']:<7.3f} | {r['ndcg']:<7.3f}"
        )
    print("--------------------------------------------------------------------------")
    print(f"Reranker Verification: rerank_applied=True on {rerank_applied_count}/{len(queries)} queries")
    print(f"Rank Changes from Cross-Encoder Reranking vs Hybrid RRF: {rank_changed_count}/{len(queries)} queries")
    print("[+] Isolated benchmark completed successfully!")


if __name__ == "__main__":
    run_rag_benchmark()
