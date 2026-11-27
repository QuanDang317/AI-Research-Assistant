import hashlib
import json
import logging
import os
import tempfile
import threading
import uuid
from typing import Any, Dict, List, Optional

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError

from app.config import PROJECT_ROOT, resolve_project_path, settings
from app.db.qdrant import delete_paper_vectors, upsert_chunks_to_qdrant
from app.models.chunk import Chunk
from app.models.paper import Paper
from app.services.chunker import SemanticChunker
from app.services.embedder import Embedder
from app.services.pdf_parser import PDFParser

logger = logging.getLogger(__name__)


SAMPLE_PAPERS: List[Dict[str, Any]] = [
    {
        "slug": "deep_residual_agri_disease",
        "title": "Deep Residual Learning for Agricultural Disease Recognition",
        "authors": ["Nguyen Van An", "Tran Thi Binh", "Le Van Cuong"],
        "year": 2023,
        "venue": "CVPR Workshops",
        "field": "Computer Vision",
        "keywords": ["ResNet-50", "PlantVillage", "PlantDoc", "foliar disease", "CutMix", "transfer learning"],
        "abstract": (
            "Rapid and accurate identification of foliar crop diseases is vital for minimizing yield losses and reducing "
            "indiscriminate pesticide application. We present an empirical and architectural study of deep residual "
            "networks tailored for agricultural pathology under both controlled and natural field illumination. Using a "
            "pretrained ResNet-50 backbone enhanced with squeeze-and-excitation residual calibration, cosine annealing, "
            "and CutMix regularization, our system classifies 38 crop-disease categories across 54,306 images in the "
            "PlantVillage benchmark and 2,598 unconstrained field images in PlantDoc. Our calibrated ResNet-50-SE model "
            "achieves 95.8% top-1 accuracy and 95.2% macro F1-score on PlantVillage cross-environment splits, and 74.6% "
            "accuracy on PlantDoc, outperforming VGG-16 by 4.9% and Inception-v3 by 2.4% while converging within 40 epochs."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Global agricultural productivity faces persistent threats from fungal, bacterial, and viral pathogens "
                    "that cause annual crop losses estimated between 20% and 40%. Traditional scouting relies on manual "
                    "inspection by plant pathologists, which is labor-intensive, subjective, and difficult to scale across "
                    "smallholder farms. Automated visual diagnostics powered by convolutional neural networks (CNNs) offer a "
                    "practical pathway to early disease detection using commodity smartphone cameras.",
                    "Despite impressive accuracy on studio-captured datasets, shallow CNNs frequently suffer from gradient "
                    "degradation when scaled to deeper feature hierarchies, and overfit to uniform backgrounds. In this work, "
                    "we investigate how residual identity mappings stabilize optimization for fine-grained foliar lesion "
                    "textures such as early blight concentric rings, powdery mildew hyphae, and rust pustules. We systematically "
                    "evaluate color-space normalization, progressive resizing, and CutMix augmentation across controlled and "
                    "in-the-wild agricultural benchmarks."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Early computer vision pipelines for plant pathology extracted handcrafted color histograms, gray-level "
                    "co-occurrence matrix (GLCM) texture descriptors, and SIFT keypoints paired with support vector machines. "
                    "Those pipelines degraded sharply under variable solar angles, specular leaf reflections, and partial "
                    "occlusion. Deep convolutional architectures introduced end-to-end hierarchical representation learning.",
                    "Mohanty et al. demonstrated AlexNet and GoogLeNet classification on PlantVillage, reaching high accuracy "
                    "on random splits but experiencing severe drops when evaluated on field imagery. Subsequent studies adopted "
                    "VGG-16, DenseNet-121, and Inception-v3, yet few isolated the impact of residual channel recalibration "
                    "and label-mixing regularization on cross-domain generalization between laboratory and field conditions."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Our architecture builds upon ResNet-50 (25.6M parameters, 4.1 GFLOPs at 224x224 resolution) augmented with "
                    "lightweight Squeeze-and-Excitation (SE) blocks inside each bottleneck stage (reduction ratio r=16, adding "
                    "only 2.5M parameters). Identity skip connections preserve low-level chromatic edge cues alongside high-level "
                    "semantic lesion patterns. Final global average pooling feeds a dropout-regularized (p=0.3) linear head.",
                    "To counter background memorization, we combine random affine rotations (+/-30 degrees), HSV brightness-hue "
                    "jittering, and CutMix (alpha=1.0, probability 0.5), which forces the residual blocks to aggregate evidence "
                    "from multiple partial leaf regions. Models are trained for 40 epochs using SGD with momentum 0.9, weight "
                    "decay 1e-4, batch size 64, and an initial learning rate of 0.001 following a 5-epoch linear warmup and "
                    "cosine decay schedule on an NVIDIA A100 GPU."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "We benchmarked on PlantVillage (54,306 images, 38 classes across 14 crop species) using a strict "
                    "field-proxy split and on PlantDoc (2,598 real-world internet images across 27 classes). On PlantVillage, "
                    "baseline VGG-16 reached 90.9% accuracy (89.8% F1), Inception-v3 achieved 93.4% accuracy (92.7% F1), and "
                    "standard ResNet-50 reached 94.7% accuracy (94.1% F1). Adding SE calibration and CutMix raised ResNet-50-SE "
                    "to 95.8% top-1 accuracy and 95.2% macro F1-score, with a GPU inference latency of 6.4 ms per image.",
                    "On the challenging PlantDoc field benchmark, ResNet-50-SE trained with CutMix achieved 74.6% accuracy and "
                    "72.9% macro F1, surpassing standard ResNet-50 (69.8%) by 4.8 percentage points and VGG-16 (64.2%) by 10.4 "
                    "percentage points. Confusion matrix analysis showed the largest gains on visually similar tomato Septoria "
                    "leaf spot and target spot classes, reducing false positives by 31%."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Ablation studies confirm that CutMix contributes +2.9% accuracy on PlantDoc by suppressing spurious "
                    "soil and sky correlations, while SE channel attention adds +1.1% on early-stage chlorosis where lesion "
                    "contrast is subtle. Residual skip connections prevent gradient norm collapse in stages 3 and 4 during "
                    "fine-tuning from ImageNet-1K weights.",
                    "Several limitations remain. First, single-label classification assumes one dominant disease per leaf, "
                    "whereas field plants frequently exhibit co-infections (e.g., bacterial speck alongside mosaic virus). "
                    "Second, ResNet-50-SE requires 28.1M parameters, which exceeds memory budgets on ultra-low-cost "
                    "microcontrollers without pruning or 8-bit quantization. Multi-label field annotation and post-training "
                    "quantization remain active directions."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "This paper demonstrates that residual learning augmented with channel recalibration and CutMix "
                    "regularization provides an effective, fast-converging backbone for agricultural disease recognition. "
                    "By achieving 95.8% accuracy (95.2% F1) on PlantVillage and 74.6% accuracy on unconstrained PlantDoc "
                    "imagery within 40 training epochs, ResNet-50-SE establishes a strong convolutional baseline for "
                    "agronomic vision pipelines and downstream mobile distillation."
                ],
            ),
        ],
    },
    {
        "slug": "vision_transformers_crop_pathology",
        "title": "Vision Transformers for Crop Pathology Diagnostics",
        "authors": ["Jordan Smith", "Danielle Williams", "Kevin Davis"],
        "year": 2024,
        "venue": "WACV",
        "field": "Computer Vision",
        "keywords": ["ViT-B/16", "self-attention", "PlantVillage", "FieldPlant-32", "patch embeddings", "AdamW"],
        "abstract": (
            "Convolutional neural networks rely on spatially localized receptive fields, which can struggle to model "
            "distributed foliar symptoms spanning an entire leaf canopy. We evaluate Vision Transformers (ViT-B/16) "
            "for crop pathology diagnostics using multi-head self-attention across 16x16 image patches. Pretrained on "
            "ImageNet-21k and fine-tuned with AdamW, stochastic depth, and label smoothing, ViT-B/16 achieves 97.1% "
            "top-1 accuracy and 96.8% macro F1-score on PlantVillage, outperforming ResNet-50 by 1.3 percentage points, "
            "and reaches 81.4% accuracy on FieldPlant-32. Attention rollout visualizations verify that transformer heads "
            "attend directly to necrotic margins and chlorotic halos while ignoring background clutter."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Accurate crop pathology diagnostics require integrating fine-grained local texture cues with global "
                    "spatial context across the leaf blade. Fungal infections such as northern corn leaf blight manifest "
                    "as elongated cigar-shaped lesions aligned along leaf veins, whereas nutrient deficiencies exhibit "
                    "symmetrical interveinal chlorosis across the entire foliage.",
                    "While convolutional networks capture local patterns efficiently, expanding their effective receptive "
                    "field requires deep stacking. Vision Transformers (ViT) eliminate spatial locality constraints by "
                    "treating non-overlapping image patches as sequence tokens and computing pairwise global interactions "
                    "at every encoder layer. We study ViT-B/16 adaptation for multi-crop pathology under realistic domain shifts."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Dosovitskiy et al. introduced ViT for large-scale image classification, demonstrating strong scaling "
                    "when pretrained on large corpora. Data-efficient variants such as DeiT incorporated distillation tokens "
                    "and heavy augmentation to converge on smaller datasets. In precision agriculture, hybrid CNN-Transformer "
                    "models have recently emerged, yet pure patch-based transformers remained under-explored on multi-species "
                    "pathology benchmarks with subtle inter-class differences."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Input images of size 224x224x3 are partitioned into N=196 non-overlapping patches of 16x16 pixels, "
                    "linearly projected into 768-dimensional embeddings, and prepended with a learnable [CLS] token plus "
                    "1D positional encodings. The encoder comprises 12 transformer blocks with 12 self-attention heads, MLP "
                    "expansion ratio 4, and LayerNorm pre-normalization (86.6M parameters, 17.6 GFLOPs).",
                    "We initialize from ImageNet-21k weights and fine-tune using AdamW (lr=3e-4, beta1=0.9, beta2=0.999, "
                    "weight decay=0.05), cosine learning rate decay over 30 epochs, label smoothing (0.1), and stochastic "
                    "depth drop path rate of 0.1. Layer-wise learning rate decay (0.75) stabilizes early patch projection layers."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On PlantVillage (54,306 images, 38 classes), ViT-B/16 achieved 97.1% accuracy and 96.8% macro F1-score, "
                    "surpassing ResNet-50-SE (95.8%) by 1.3% and DenseNet-201 (95.4%) by 1.7%. On the multi-site "
                    "FieldPlant-32 dataset (12,480 smartphone images collected across 8 farms), ViT-B/16 attained 81.4% "
                    "accuracy and 80.2% F1, outperforming ResNet-50 (76.1%) by 5.3 percentage points.",
                    "Qualitative evaluation via Attention Rollout across layers 8-12 showed an average IoU overlap of 0.64 "
                    "with expert-annotated lesion bounding masks, compared to 0.49 for ResNet-50 gradient saliency maps. "
                    "Latency on an NVIDIA T4 GPU measured 14.8 ms per image at batch size 1."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Global self-attention proves especially advantageous when disease symptoms are spatially dispersed, such "
                    "as viral mottling or systemic mosaic patterns. Furthermore, pretraining on ImageNet-21k prevents the "
                    "overfitting typically observed when training pure transformers from scratch on agricultural datasets.",
                    "However, ViT-B/16 demands 86.6M parameters and 17.6 GFLOPs, making direct deployment on battery-powered "
                    "edge nodes impractical without compression. Additionally, fixed 16x16 patch tokenization can blur very "
                    "small early-stage aphid punctures (<10 pixels wide) unless paired with higher-resolution 384x384 inputs."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Vision Transformers deliver strong global context modeling for crop pathology diagnostics, achieving "
                    "97.1% accuracy on PlantVillage and 81.4% on FieldPlant-32 with interpretable attention maps. These "
                    "results motivate teacher-student distillation and hierarchical windowed transformers for resource-constrained "
                    "agronomic deployment."
                ],
            ),
        ],
    },
    {
        "slug": "efficientnet_edge_agri_devices",
        "title": "EfficientNet Scaling for Edge Agricultural Devices",
        "authors": ["Mingxing Tan", "Quoc V. Le", "Pham Minh Duc"],
        "year": 2024,
        "venue": "IEEE IoT Journal",
        "field": "Edge AI",
        "keywords": ["EfficientNet-B4", "compound scaling", "MBConv", "Jetson Nano", "INT8", "edge inference"],
        "abstract": (
            "Deploying deep plant pathology models directly onto agricultural drones, handheld field scanners, and "
            "autonomous weeding robots requires strict adherence to compute, memory, and thermal power envelopes. "
            "We investigate compound model scaling in the EfficientNet family (B0 through B4) paired with TensorRT "
            "FP16 and INT8 post-training quantization for edge agricultural devices. EfficientNet-B4 achieves 96.8% "
            "top-1 accuracy on PlantVillage with 19.3M parameters--4.2x fewer parameters than ResNet-101--while "
            "EfficientNet-B2 reaches 96.1% accuracy at just 24 ms inference latency on an NVIDIA Jetson Orin Nano "
            "and 38 ms on a Snapdragon 8 Gen 2 mobile NPU."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Rural agricultural zones frequently lack reliable cellular connectivity, rendering cloud-offloaded image "
                    "inference impractical for real-time spraying or scouting drones. Edge AI processors mounted on UAVs "
                    "or ruggedized tablets must execute visual diagnostics locally within a 30-50 ms frame budget and under "
                    "a 10-15 W power ceiling.",
                    "Arbitrarily scaling network depth or input resolution alone yields diminishing accuracy returns while "
                    "inflating memory bandwidth. Compound scaling jointly balances network depth, channel width, and input "
                    "resolution using fixed scaling coefficients, offering a principled Pareto frontier for edge deployment."
                ],
            ),
            (
                "2. Related Work",
                [
                    "MobileNetV2 and ShuffleNetV2 pioneered depthwise separable convolutions and inverted residual bottlenecks "
                    "for embedded vision. Tan and Le formalized compound scaling with EfficientNet using neural architecture "
                    "search on mobile FLOP budgets. Prior agricultural studies applied MobileNetV2 to cassava and maize "
                    "datasets, but lacked systematic latency-energy profiling across quantized edge accelerators."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Our backbone utilizes Mobile Inverted Bottleneck Convolution (MBConv) blocks augmented with "
                    "Squeeze-and-Excitation (SE) channel attention and Swish activation. Compound scaling applies "
                    "depth d=1.2^phi, width w=1.1^phi, and resolution r=1.15^phi across phi in {0, 1, 2, 3, 4}.",
                    "To prepare models for embedded hardware, we apply entropy-calibrated INT8 post-training quantization "
                    "(PTQ) using 1,024 representative field leaf images, followed by TensorRT engine compilation. We benchmark "
                    "end-to-end latency, peak RAM usage, and energy per frame (mJ) on NVIDIA Jetson Orin Nano (15W mode) "
                    "and Qualcomm Snapdragon 8 Gen 2 Hexagon NPU."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On PlantVillage, EfficientNet-B4 (19.3M params, 4.2 GFLOPs at 380x380) reached 96.8% accuracy and "
                    "96.4% macro F1, outperforming ResNet-101 (95.6% accuracy, 44.5M params) with 4.2x fewer parameters "
                    "relative to ResNet-101/ViT baselines. EfficientNet-B2 (9.2M params, 1.0 GFLOPs at 260x260) attained "
                    "96.1% accuracy with 24.0 ms latency on Jetson Orin Nano (FP16) and 14.2 ms under INT8 quantization.",
                    "On the PlantDoc field dataset, EfficientNet-B4 reached 76.2% accuracy with only a 0.4% accuracy drop "
                    "after INT8 quantization (75.8%). Power telemetry confirmed 210 mJ per inference for EfficientNet-B2 "
                    "INT8 compared to 740 mJ for ResNet-50 FP16, extending UAV battery scouting endurance by 22%."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Swish activations require piecewise lookup approximations on certain legacy DSPs; replacing Swish with "
                    "Hard-Swish incurred a negligible 0.2% accuracy drop while improving NPU compatibility. High-resolution "
                    "B4 inputs (380x380) noticeably improved detection of small citrus canker specks under 3 mm diameter.",
                    "A key limitation is that depthwise convolutions can become memory-bandwidth bound on older ARM Cortex "
                    "CPUs lacking dedicated tensor cores. Additionally, PTQ without quantization-aware training slightly "
                    "degrades rare classes with fewer than 150 calibration samples."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Compound scaling in EfficientNet delivers an exceptional accuracy-efficiency balance for edge "
                    "agricultural AI. EfficientNet-B4 achieves 96.8% accuracy with 4.2x fewer parameters than large "
                    "residual baselines, while INT8-quantized EfficientNet-B2 meets real-time 24 ms edge latency constraints "
                    "for offline field and drone deployment."
                ],
            ),
        ],
    },
    {
        "slug": "swin_transformer_rice_blast",
        "title": "Swin Transformer with Multi-Scale Feature Fusion for Rice Leaf Blast Detection",
        "authors": ["Hoang Quoc Viet", "Sato Kenji", "Lin Mei-Ling"],
        "year": 2024,
        "venue": "Computers and Electronics in Agriculture",
        "field": "Computer Vision",
        "keywords": ["Swin Transformer", "RiceLeaf-10K", "rice blast", "multi-scale fusion", "FPN", "shifted windows"],
        "abstract": (
            "Rice leaf blast (Magnaporthe oryzae) exhibits polymorphic diamond-shaped lesions that evolve rapidly from "
            "pinpoint water-soaked spots to coalescing necrotic streaks. Standard isotropic Vision Transformers operate "
            "at a single coarse token scale, losing fine lesion boundary detail. We propose Swin-MSF, a hierarchical "
            "Swin Transformer coupled with a Multi-Scale Feature Fusion (MSF) pyramid for rice pathology grading on the "
            "RiceLeaf-10K dataset (10,420 field images across 6 severity and pathogen classes). Swin-MSF achieves 96.4% "
            "accuracy, 95.9% macro F1-score, and 0.989 AUROC, outperforming ViT-B/16 by 2.8% and ConvNeXt-Tiny by 1.9% "
            "while running 1.6x faster than ViT-B/16."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Rice supplies over 20% of global dietary calories, and rice blast disease annually destroys enough grain "
                    "to feed tens of millions of people. Accurate differentiation between rice leaf blast, brown spot, "
                    "bacterial leaf blight, and tungro virus in paddy fields is essential for targeted fungicide dosing.",
                    "Isotropic transformers such as ViT-B/16 downsample images aggressively by 16x in the stem layer, "
                    "blurring early-stage 1-2 mm blast specks. Hierarchical transformers with shifted window self-attention "
                    "preserve multi-resolution feature maps analogous to CNN feature pyramids while retaining cross-window "
                    "long-range context."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Liu et al. introduced the Swin Transformer with linear computational complexity with respect to image "
                    "size via 7x7 local shifted windows. Feature Pyramid Networks (FPN) and BiFPN have long enhanced small "
                    "lesion detection in CNNs. Recent rice disease detectors relied on ResNet-34 or DenseNet-169 on small "
                    "datasets (<2,000 images), lacking multi-scale attention fusion across paddy growth stages."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Swin-MSF uses a Swin-Tiny hierarchical backbone (28.3M parameters, 4.5 GFLOPs at 224x224) producing "
                    "four stage feature maps at strides 4, 8, 16, and 32. Windowed multi-head self-attention (W-MSA) and "
                    "shifted-window attention (SW-MSA) alternate across blocks to bridge neighboring lesion patches.",
                    "We attach a Bidirectional Multi-Scale Feature Fusion (MSF) neck that aligns stages 2, 3, and 4 to "
                    "192 channels via 1x1 projections, applies learnable softmax-normalized fusion weights, and aggregates "
                    "multi-scale pooled descriptors before classification. Training uses AdamW (lr=1e-4), focal loss "
                    "(gamma=2.0) to handle mild class imbalance, RandAugment, and 5-fold farm-stratified cross-validation."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "Evaluated on RiceLeaf-10K (10,420 images captured across Vietnam, Japan, and Taiwan), Swin-MSF achieved "
                    "96.4% top-1 accuracy, 95.9% macro F1-score, and 0.989 macro AUROC. Baseline ResNet-50 reached 92.1% "
                    "accuracy, ViT-B/16 achieved 93.6% accuracy, ConvNeXt-Tiny achieved 94.5%, and vanilla Swin-Tiny "
                    "without MSF reached 94.9%.",
                    "On the Early Blast (Stage 1 pinpoint lesion) subset, MSF raised recall from 88.4% (vanilla Swin-T) to "
                    "94.7% (+6.3%). Inference speed on an RTX 3060 GPU was 9.1 ms per image versus 14.8 ms for ViT-B/16."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Multi-scale feature fusion explicitly recovers stage-2 high-resolution edge cues (stride 8) that are "
                    "otherwise diluted by deep semantic pooling. Focal loss reduced false negatives on early blast lesions "
                    "overlapping with morning dew reflections.",
                    "Limitations include sensitivity to severe motion blur during windy drone flights and reduced accuracy "
                    "(89.2%) when rice leaves are heavily encrusted with mud after monsoon rain. Incorporating temporal "
                    "multi-frame consistency or deblurring pre-filters is left for future work."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Swin-MSF combines shifted-window hierarchical self-attention with bidirectional multi-scale feature "
                    "fusion to deliver state-of-the-art rice leaf blast detection (96.4% accuracy, 95.9% F1 on RiceLeaf-10K). "
                    "Its strong sensitivity to early-stage pinpoint lesions supports timely, precision-targeted crop protection."
                ],
            ),
        ],
    },
    {
        "slug": "yolov8_agri_drone_localization",
        "title": "YOLOv8-Agri: Real-Time Pest and Foliar Lesion Localization in Drone Imagery",
        "authors": ["Carlos Mendez", "Elena Rostova", "Bui Quang Huy"],
        "year": 2024,
        "venue": "ECCV Workshops",
        "field": "Edge AI",
        "keywords": ["YOLOv8", "AgriDrone-5K", "object detection", "mAP@0.5", "small objects", "UAV"],
        "abstract": (
            "Unmanned aerial vehicles (UAVs) enable rapid canopy-scale scouting, yet detecting tiny insect pests and "
            "early foliar lesions in high-resolution aerial imagery poses severe small-object localization challenges. "
            "We introduce YOLOv8-Agri, an anchor-free detector featuring a P2 high-resolution detection head, SPD-Conv "
            "space-to-depth downsampling, and Wise-IoU v3 bounding box regression loss. Trained on the AgriDrone-5K "
            "dataset (5,120 orthorectified UAV tiles spanning 14 pest and lesion classes), YOLOv8-Agri achieves 84.7% "
            "mAP@0.5 and 58.3% mAP@0.5:0.95 with only 11.8M parameters, outperforming YOLOv8s by +5.4 mAP@0.5 while "
            "sustaining 68 FPS on an onboard Jetson Orin NX."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Whole-field disease and pest management requires precise spatial localization rather than image-level "
                    "classification alone. Low-altitude agricultural drones flying at 8-15 meters capture dense canopy "
                    "imagery where individual fall armyworm larvae, whitefly clusters, or early Cercospora spots occupy "
                    "fewer than 24x24 pixels.",
                    "Standard object detectors downsample feature maps by 8x before the first detection head (P3), discarding "
                    "fine spatial details critical for small agricultural targets. We design YOLOv8-Agri to preserve small-object "
                    "fidelity without sacrificing real-time onboard UAV frame rates."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Two-stage detectors like Faster R-CNN achieve strong localization on IP102 pest benchmarks but run too "
                    "slowly for live UAV telemetry. Single-stage YOLO architectures (YOLOv5, YOLOv7, YOLOv8) and RT-DETR "
                    "offer real-time throughput, yet standard strided convolutions in their stems compress tiny pest features "
                    "and suffer from gradient imbalance on low-quality field bounding boxes."
                ],
            ),
            (
                "3. Methodology",
                [
                    "YOLOv8-Agri modifies the YOLOv8s backbone (11.2M base parameters) in three ways: (1) replacing strided "
                    "convolutions in stages 1-2 with Space-to-Depth (SPD-Conv) modules to preserve sub-pixel spatial cues; "
                    "(2) adding a stride-4 P2 detection head fused via a lightweight Slim-Neck PANet; and (3) replacing CIoU "
                    "with Wise-IoU v3 dynamic non-monotonic focusing loss to down-weight noisy overlapping pest boxes.",
                    "Training uses Mosaic-4 and MixUp disabled in the final 15 epochs, SGD (lr=0.01, momentum=0.937) for 150 "
                    "epochs at 1024x1024 tile resolution, and TensorRT FP16 export for Jetson Orin NX benchmarking."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On AgriDrone-5K (5,120 UAV tiles, 62,400 annotated bounding boxes across 14 classes) and IP102-Det, "
                    "YOLOv8-Agri achieved 84.7% mAP@0.5 and 58.3% mAP@0.5:0.95 (11.8M params, 36.4 GFLOPs). This outperforms "
                    "YOLOv8s (79.3% mAP@0.5), YOLOv7-tiny (75.8%), Faster R-CNN R50-FPN (78.1%), and RT-DETR-R18 (81.2%).",
                    "For the Tiny-Target subset (<24x24 px), recall jumped from 61.5% (YOLOv8s) to 73.9% (+12.4%). Onboard "
                    "Jetson Orin NX inference ran at 14.7 ms/frame (68 FPS) in FP16 mode, enabling live georeferenced "
                    "prescription map generation during flight."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Adding the P2 head increases GFLOPs from 28.6 to 36.4, yet TensorRT FP16 fusion keeps frame latency well "
                    "below the 33 ms (30 FPS) UAV camera trigger rate. Wise-IoU v3 notably stabilized localization when leaf "
                    "shadows crossed lesion boundaries.",
                    "Performance drops to 71.2% mAP@0.5 under overcast twilight conditions (>1/500s motion blur) or when "
                    "targets are hidden beneath dense upper-canopy leaves. Multi-angle oblique passes or thermal co-sensing "
                    "could mitigate occlusion."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "YOLOv8-Agri advances real-time aerial pest and foliar lesion localization by pairing SPD-Conv, a P2 "
                    "micro-target head, and Wise-IoU v3 loss. Reaching 84.7% mAP@0.5 at 68 FPS on Jetson Orin NX, it "
                    "provides an actionable foundation for automated precision spraying and field scouting."
                ],
            ),
        ],
    },
    {
        "slug": "self_supervised_plant_pathology",
        "title": "Self-Supervised Contrastive Pretraining for Low-Resource Plant Pathology",
        "authors": ["Amina Patel", "Lukas Weber", "David Chen"],
        "year": 2023,
        "venue": "NeurIPS Workshops",
        "field": "Machine Learning",
        "keywords": ["self-supervised learning", "DINO", "SimCLR", "low-resource", "AgriUnlabeled-200K", "few-shot"],
        "abstract": (
            "Expert annotation of rare regional crop diseases is expensive and creates severe label scarcity in "
            "low-resource agricultural settings. We explore self-supervised contrastive and self-distillation pretraining "
            "(SimCLR, MoCo-v3, and DINO) on AgriUnlabeled-200K, a curated corpus of 200,000 unlabeled field crop images, "
            "before fine-tuning on just 1%, 5%, and 10% of labeled PlantDoc and Cassava-5K targets. Domain-pretrained "
            "DINO ViT-S/16 achieves 78.9% accuracy using only 5% labeled data (+14.6% over supervised ImageNet-1K "
            "initialization) and 86.2% accuracy with 10% labels, demonstrating strong label efficiency for emerging pathogens."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Supervised deep learning relies on tens of thousands of expert-verified labels, yet new invasive crop "
                    "pathogens emerge faster than agronomists can curate annotated datasets. Meanwhile, extension services "
                    "and farm cooperatives accumulate hundreds of thousands of unlabeled field photographs every season.",
                    "Self-supervised learning (SSL) extracts generalizable visual representations directly from unlabeled "
                    "imagery without manual bounding boxes or diagnoses. However, standard ImageNet SSL pretraining encodes "
                    "object-centric biases that under-represent subtle chlorophyll gradients and necrotic leaf textures."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Contrastive frameworks such as SimCLR and MoCo-v3 learn invariant embeddings by maximizing agreement "
                    "between augmented views of the same image while contrasting against negative pairs. Self-distillation "
                    "methods like DINO match student-teacher cluster assignments using multi-crop views without explicit "
                    "negatives. In medical imaging, domain-specific SSL substantially improved low-shot pathology detection."
                ],
            ),
            (
                "3. Methodology",
                [
                    "We assemble AgriUnlabeled-200K from open agronomic repositories spanning 22 crop species under natural "
                    "field conditions. We pretrain ResNet-50 (SimCLR, MoCo-v3) and ViT-S/16 (DINO, 21.7M params) for 200 "
                    "epochs with botany-aware augmentations: we preserve hue within +/-0.05 (since yellowing vs. browning "
                    "distinguishes chlorosis from necrosis) while applying multi-crop spatial scaling (2 global 224x224 crops "
                    "and 6 local 96x96 crops) and Gaussian solar-glare jittering.",
                    "Pretrained backbones are evaluated via linear probing and end-to-end fine-tuning under 1%, 5%, 10%, and "
                    "100% label budgets on PlantDoc and Cassava-5K."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "With only 1% labeled data (~26 images in PlantDoc, ~50 in Cassava-5K), supervised ImageNet-1K ViT-S/16 "
                    "achieved 49.3% accuracy on Cassava-5K, whereas Agri-DINO ViT-S/16 reached 67.4% (+18.1%). At 5% labels, "
                    "Agri-DINO achieved 78.9% accuracy (77.5% F1), beating supervised ImageNet-1K (64.3%) by +14.6% and "
                    "Agri-SimCLR ResNet-50 (74.1%) by +4.8%.",
                    "At 10% labels, Agri-DINO reached 86.2% accuracy, approaching the 100%-label supervised baseline (88.1%). "
                    "Removing hue preservation during SSL pretraining dropped 5%-label accuracy from 78.9% to 72.3%, "
                    "confirming that overly aggressive color distortion harms disease representation."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Multi-crop local-to-global alignment in DINO naturally clusters lesion patches across varying leaf scales, "
                    "making it well suited for few-shot transfer when a novel pathogen appears in a new region. Preserving "
                    "chromatic fidelity during contrastive view generation proved critical for distinguishing nutrient stress "
                    "from fungal blight.",
                    "Pretraining 200 epochs on 200,000 images required 42 GPU-hours on 4x A100 GPUs, and unlabeled corpora "
                    "still exhibit species imbalance skewed toward maize, rice, and tomato."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Domain-specific self-supervised pretraining with botany-preserving augmentations dramatically reduces "
                    "labeled data requirements in plant pathology. Reaching 78.9% accuracy with 5% labels and 86.2% with "
                    "10% labels, Agri-DINO enables rapid deployment of diagnostic models for under-resourced crops."
                ],
            ),
        ],
    },
    {
        "slug": "multimodal_spectral_rgb_fusion",
        "title": "Multimodal Spectral-RGB Fusion for Early Drought and Fungal Stress Monitoring",
        "authors": ["Sofia Lindqvist", "Rajesh Kulkarni", "Nguyen Hoang Nam"],
        "year": 2025,
        "venue": "Remote Sensing of Environment",
        "field": "Multimodal AI",
        "keywords": ["multimodal fusion", "hyperspectral", "NDVI", "cross-attention", "drought stress", "early detection"],
        "abstract": (
            "By the time foliar fungal lesions or drought wilting become visible in standard RGB photography, "
            "irreversible physiological yield damage has often occurred. We propose SpecRGB-CrossNet, a multimodal "
            "transformer that fuses high-resolution RGB spatial textures with 5-band multispectral reflectance (Blue, "
            "Green, Red, Red-Edge 717 nm, NIR 842 nm) via gated cross-modal attention. Evaluated on the longitudinal "
            "HyperspecAgri-2024 dataset (18,600 co-registered plot captures tracked over 45 days), SpecRGB-CrossNet "
            "detects pre-symptomatic fungal and water stress 4.6 days earlier than RGB-only baselines, achieving 94.3% "
            "accuracy, 93.8% F1-score, and 0.976 AUROC compared to 82.1% for RGB-only ConvNeXt-Small."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Physiological plant stress alters mesophyll cellular structure, stomatal conductance, and chlorophyll "
                    "fluorescence days before visible necrotic lesions appear on the leaf epidermis. Multispectral sensors "
                    "measuring Red-Edge (705-740 nm) and Near-Infrared (780-900 nm) reflectance capture these subtle "
                    "biophysical shifts, whereas RGB cameras provide sub-millimeter spatial geometry.",
                    "Naive channel concatenation or late score averaging fails to align spatial lesion morphology with "
                    "spectral vegetation indices (NDVI, NDRE) under shifting cloud illumination. We introduce a gated "
                    "cross-attention fusion mechanism to jointly model structural RGB patterns and spectral physiology."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Classical remote sensing relies on linear thresholds over vegetation indices such as NDVI and PRI, which "
                    "confound drought stress with early fungal infection because both reduce photosynthetic vigor. Recent "
                    "multimodal networks fused RGB with thermal or LiDAR inputs for canopy biomass estimation, but "
                    "cross-modal alignment between multispectral bands and high-resolution RGB textures for pre-symptomatic "
                    "pathology discrimination remains under-studied."
                ],
            ),
            (
                "3. Methodology",
                [
                    "SpecRGB-CrossNet pairs a spatial RGB encoder (ConvNeXt-Tiny, 28M params) with a spectral patch encoder "
                    "(4-layer Transformer over 5-band calibrated reflectance + derived NDVI and NDRE maps, 6.2M params). "
                    "At strides 8 and 16, Bidirectional Cross-Attention layers allow spectral queries to attend to spatial "
                    "leaf texture keys while spatial queries attend to Red-Edge/NIR signatures, modulated by a learnable "
                    "sigmoid modality gate to handle sensor noise.",
                    "A modality-dropout training schedule (p=0.15) ensures graceful degradation if one sensor stream is "
                    "corrupted. All images are radiometrically calibrated using a Lambertian reflectance panel prior to training."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On HyperspecAgri-2024 (18,600 plot images across healthy, mild drought, severe drought, early fungal, "
                    "and late fungal classes), SpecRGB-CrossNet achieved 94.3% overall accuracy and 93.8% macro F1-score. "
                    "RGB-only ConvNeXt-Small achieved 82.1% accuracy, Spectral-only MLP achieved 84.9%, early channel-concat "
                    "fusion reached 88.7%, and late logit averaging reached 89.4%.",
                    "In longitudinal time-to-detection trials, SpecRGB-CrossNet crossed the 0.85 confidence threshold for "
                    "confirmed fungal inoculation 4.6 days earlier on average than RGB-only inspection (day 2.4 vs. day 7.0 "
                    "post-inoculation), distinguishing drought from early rust with 91.8% class-pair precision."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Gated cross-attention prevented noisy Red-Edge artifacts on shadowed lower leaves from corrupting clear "
                    "RGB cues, while Red-Edge reflectance separated chlorotic water stress from early fungal colonization. "
                    "Under simulated spectral sensor dropout, accuracy remained at 83.4% thanks to modality-dropout training.",
                    "Multispectral cameras remain 5-10x more expensive than consumer RGB sensors, and precise sub-pixel "
                    "co-registration between optical lenses is required when mounting on fast-moving UAVs."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "SpecRGB-CrossNet demonstrates that gated cross-modal fusion of RGB and 5-band multispectral imagery "
                    "enables pre-symptomatic crop stress differentiation, achieving 94.3% accuracy and 4.6-day earlier "
                    "warning than RGB-only models."
                ],
            ),
        ],
    },
    {
        "slug": "federated_learning_smart_farms",
        "title": "Federated Learning Across Distributed Smart Farms with Differential Privacy",
        "authors": ["Elena Novak", "Tariq Al-Mansoor", "Vo Thanh Tung"],
        "year": 2024,
        "venue": "IEEE TIFS",
        "field": "Federated Learning",
        "keywords": ["federated learning", "FedProx", "differential privacy", "non-IID", "smart farms", "privacy"],
        "abstract": (
            "Commercial farms and agricultural cooperatives are often reluctant to centralize proprietary crop imagery "
            "due to competitive sensitivities, biosecurity regulations, and rural bandwidth limits. We propose "
            "FedAgri-DP, a communication-efficient federated learning framework combining FedProx proximal regularization "
            "with client-level (epsilon, delta)-Differential Privacy (DP-SGD) across 12 geographically distributed "
            "smart farms (FederatedFarm-12, 48,000 non-IID leaf images). Under a privacy budget of epsilon=4.0, "
            "delta=1e-5, FedAgri-DP achieves 91.6% global accuracy and 90.8% F1-score using EfficientNet-B0, trailing "
            "centralized non-private training (93.9%) by just 2.3% while cutting uplink bandwidth by 78% via top-k "
            "gradient sparsification."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Training robust agricultural AI models requires diverse imagery spanning soil types, cultivars, and "
                    "regional climate zones. Yet centralizing raw farm photographs in a single cloud warehouse raises "
                    "data sovereignty concerns, exposes proprietary yield/disease vulnerabilities, and saturates low-bandwidth "
                    "rural uplinks.",
                    "Federated Learning (FL) trains a shared global model by aggregating local parameter updates across edge "
                    "farm servers without raw data leaving premises. However, agricultural data across farms are strongly "
                    "non-IID (different crops and local pathogens), and shared gradients can still leak sensitive visual "
                    "samples under gradient inversion attacks unless formally protected by Differential Privacy."
                ],
            ),
            (
                "2. Related Work",
                [
                    "McMahan et al. introduced FedAvg, which suffers weight divergence on heterogeneous non-IID client "
                    "distributions. FedProx adds a proximal penalty limiting local drift from global weights. Differentially "
                    "private federated optimization (DP-FedAvg) clips per-client updates and injects calibrated Gaussian noise "
                    "measured via Rényi Differential Privacy (RDP) accountants, though applications to multi-farm edge "
                    "pathology remain sparse."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Each participating farm node trains an EfficientNet-B0 classifier (5.3M params) locally for E=3 epochs "
                    "per communication round using FedProx regularization (mu=0.05) to counter non-IID crop skew. Before "
                    "transmission, per-sample gradients are clipped to L2 norm C=1.0 and perturbed with calibrated Gaussian "
                    "noise sigma=1.12, tracked by an RDP privacy accountant over T=60 communication rounds.",
                    "To compress rural uplinks, clients transmit quantized 8-bit top-20% sparse parameter deltas with error "
                    "feedback accumulation, reducing each round's payload from 21.2 MB to 4.6 MB per farm."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "Across FederatedFarm-12 (12 regional farms, Dirichlet non-IID alpha=0.3, 48,000 images across 24 "
                    "diseases), centralized non-private EfficientNet-B0 reached 93.9% accuracy. Standard FedAvg dropped "
                    "to 85.4% under non-IID skew, whereas FedProx improved to 92.8% (non-private). Adding formal (epsilon=4.0, "
                    "delta=1e-5) Differential Privacy yielded 91.6% accuracy and 90.8% F1-score.",
                    "Gradient-inversion reconstruction attacks achieved an SSIM of only 0.09 against FedAgri-DP updates "
                    "versus 0.61 against unprotected FedAvg. Total communication volume across 60 rounds was reduced by 78%."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Tightening privacy to epsilon=1.5 lowered accuracy to 87.2%, illustrating the expected privacy-utility "
                    "trade-off when client counts are modest (N=12). FedProx was indispensable on farms specializing in "
                    "single crops (e.g., vineyards vs. rice paddies), preventing client drift.",
                    "Asymmetric straggler farms with intermittent power require asynchronous aggregation buffers, which can "
                    "complicate strict synchronous RDP privacy accounting in larger deployments."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "FedAgri-DP proves that distributed smart farms can collaboratively train accurate pathology models "
                    "(91.6% accuracy at epsilon=4.0) without sharing raw images, preserving biosecurity privacy while "
                    "cutting communication bandwidth by 78%."
                ],
            ),
        ],
    },
    {
        "slug": "knowledge_distillation_vit_mobilenet",
        "title": "Knowledge Distillation from ViT-Large to MobileNetV3 for Offline Farm Diagnostics",
        "authors": ["Han Ji-Won", "Marcus Vance", "Le Thi Mai"],
        "year": 2023,
        "venue": "ICML Workshops",
        "field": "Edge AI",
        "keywords": ["knowledge distillation", "ViT-Large", "MobileNetV3", "offline mobile", "CRD", "latency"],
        "abstract": (
            "Large Vision Transformers achieve state-of-the-art accuracy in crop pathology but are orders of magnitude "
            "too heavy for offline smartphones used by smallholder farmers. We present Cross-Architecture Relational "
            "Distillation (CARD) to transfer representations from a 304M-parameter ViT-L/16 teacher into a 4.2M-parameter "
            "MobileNetV3-Large student. Combining logit KL-divergence (temperature T=4), centered kernel alignment "
            "(CKA) feature matching, and token-to-channel spatial projection, our distilled MobileNetV3-CARD reaches "
            "95.3% accuracy on PlantVillage and 78.2% on FieldPlant-32--improving +3.7% over standalone MobileNetV3 "
            "while running in 11.4 ms on mid-range Android CPUs in a 4.8 MB TFLite package."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "In developing agricultural regions, extension officers and farmers often rely on budget Android "
                    "handsets with 3-4 GB RAM and no reliable mobile data. While heavyweight models like ViT-L/16 capture "
                    "nuanced lesion semantics, executing 304M parameters on a mobile CPU takes over 1.2 seconds and drains "
                    "battery rapidly.",
                    "Knowledge distillation bridges this capability gap by training compact CNN students to mimic high-capacity "
                    "teachers. However, distilling across heterogeneous architectures (attention-based ViT teacher to "
                    "convolutional MobileNetV3 student) requires aligning global patch relations with local convolutional maps."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Hinton et al. introduced response-based logit distillation using temperature-scaled softmax targets. "
                    "Feature-based distillation (FitNets, AT, CRD) transferred intermediate activations between CNNs, while "
                    "DeiT introduced hard-label distillation into transformers. Cross-architecture ViT-to-CNN distillation "
                    "in fine-grained botanical imaging remains challenging due to mismatched feature topology."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Our teacher is ViT-L/16 (304.3M params, 61.6 GFLOPs) fine-tuned to 97.6% accuracy on PlantVillage and "
                    "82.7% on FieldPlant-32. The student is MobileNetV3-Large (4.2M params, 0.22 GFLOPs at 224x224). "
                    "A lightweight 1x1 spatial projection head maps the student's final 7x7x960 feature tensor to match "
                    "the teacher's 14x14x1024 patch grid via bilinear pooling.",
                    "The joint loss combines cross-entropy (weight 0.3), temperature-scaled KL divergence (T=4.0, weight 0.5), "
                    "and minibatch Centered Kernel Alignment (CKA) relational loss (weight 0.2). After training, the "
                    "projection head is discarded and the student is exported to INT8 TFLite (4.8 MB disk footprint)."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On PlantVillage, standalone MobileNetV3-Large trained from scratch/ImageNet achieved 92.8% accuracy; "
                    "vanilla logit distillation raised it to 94.1%; and MobileNetV3-CARD reached 95.3% accuracy (94.9% F1), "
                    "retaining 97.6% of the 72x larger ViT-L/16 teacher's performance. On FieldPlant-32, MobileNetV3-CARD "
                    "reached 78.2% accuracy vs. 74.5% standalone (+3.7%).",
                    "Benchmarked on a mid-range Snapdragon 695 Android CPU (4 threads, TFLite INT8), MobileNetV3-CARD "
                    "executed in 11.4 ms per frame (87 FPS) with 42 MB peak runtime memory, compared to 1,280 ms for ViT-L/16."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "CKA relational alignment outperformed direct L2 feature matching by +1.1% on FieldPlant-32 because CKA "
                    "is invariant to orthogonal rotations and channel dimensional differences between transformer tokens and "
                    "depthwise CNN channels.",
                    "Distillation requires pre-training the expensive ViT-L/16 teacher on the target taxonomy first, and "
                    "teacher calibration errors on severely under-represented classes can propagate if KL weight exceeds 0.7."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Cross-Architecture Relational Distillation transfers ViT-Large diagnostic accuracy into a 4.8 MB "
                    "MobileNetV3-Large student achieving 95.3% accuracy on PlantVillage and 11.4 ms offline mobile latency, "
                    "making high-precision agronomic AI accessible without cloud connectivity."
                ],
            ),
        ],
    },
    {
        "slug": "hybrid_dense_sparse_rrf_rag",
        "title": "Hybrid Dense-Sparse Retrieval with Reciprocal Rank Fusion for Scientific Literature",
        "authors": ["Wei Zhang", "Sarah O'Connor", "Arjun Mehta"],
        "year": 2024,
        "venue": "ACL Findings",
        "field": "NLP & RAG",
        "keywords": ["hybrid retrieval", "BM25", "BGE", "Reciprocal Rank Fusion", "SciFact", "RAG"],
        "abstract": (
            "Retrieval-Augmented Generation (RAG) over scientific literature requires both semantic paraphrase matching "
            "and exact lexical recall for chemical formulas, gene symbols, model names, and quantitative metrics. "
            "Dense bi-encoders capture conceptual similarity but frequently miss exact alphanumeric identifiers such as "
            "'mAP@0.5' or 'Magnaporthe oryzae', whereas sparse lexical scorers fail on synonymic queries. We evaluate "
            "hybrid dense-sparse retrieval combining BAAI/bge-small-en-v1.5 (384-dim) and BM25 sparse vectors merged "
            "via Reciprocal Rank Fusion (RRF, k=60) across SciFact, BioASQ, and AgriBench-QA. Hybrid RRF improves "
            "Recall@20 to 93.4% and MRR@10 to 0.742, outperforming dense-only (0.681) and BM25-only (0.638) retrieval."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Scientific question answering and literature synthesis depend heavily on first-stage retrieval quality. "
                    "When researchers query an archive of academic papers for specific architectures, dataset splits, or "
                    "pathogen species, missing a critical passage in top-k retrieval guarantees downstream hallucination or "
                    "incomplete synthesis.",
                    "Pure dense vector retrieval compresses passages into fixed-size embeddings, which smooths over rare "
                    "technical tokens and exact numeric thresholds. Conversely, pure BM25 lexical matching struggles when "
                    "queries use conceptual paraphrases (e.g., 'water scarcity stress' vs. 'drought-induced chlorosis'). "
                    "We study score-free rank fusion as a robust, hyperparameter-light solution for hybrid scientific search."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Dense retrieval models (DPR, Contriever, BGE) revolutionized open-domain QA, while learned sparse "
                    "encoders (SPLADE) and classic BM25 excel at exact term matching. Linear score interpolation (alpha * "
                    "dense + (1-alpha) * sparse) is brittle because cosine similarity and unbounded BM25 log-odds inhabit "
                    "incommensurable scales. Cormack et al. proposed Reciprocal Rank Fusion (RRF) to combine heterogeneous "
                    "rank lists without score normalization."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Papers are segmented into section-aware semantic chunks of target size 400 words with 50-word sliding "
                    "overlap, preserving section titles and page bounds. Each chunk is indexed in Qdrant with dual named "
                    "vectors: a 384-dimensional dense vector from BAAI/bge-small-en-v1.5 and an IDF-weighted BM25 sparse vector.",
                    "Given a query, we fetch top-20 candidates independently from the dense and sparse indexes under optional "
                    "metadata filters (year range, research field, paper IDs) and fuse ranks via RRF(d) = sum_r 1 / (k + rank_r(d)) "
                    "with smoothing constant k=60. We ablate k in {10, 30, 60, 100} and evaluate latency and Recall@20."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On SciFact (1,409 scientific claims over 5,183 abstracts), BM25-only achieved 0.638 MRR@10 and 84.2% "
                    "Recall@20, while BGE-small dense-only reached 0.681 MRR@10 and 88.6% Recall@20. Hybrid RRF (k=60) "
                    "improved MRR@10 to 0.742 (+0.061) and Recall@20 to 93.4% (+4.8%).",
                    "On AgriBench-QA (600 domain queries over 150 agricultural AI papers), Hybrid RRF achieved 0.789 MRR@10 "
                    "and 95.1% Recall@20 versus 0.712 for dense-only and 0.665 for BM25-only. Median Qdrant dual-branch "
                    "query latency was 14.2 ms across 50,000 indexed chunks."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "RRF with k=60 consistently outperformed linear min-max score normalization (0.718 MRR@10) because a single "
                    "outlier BM25 rare-token match cannot dominate rankings unless supported across ranks. Furthermore, "
                    "400-word section-aware chunks outperformed 150-word micro-chunks by preserving experimental context.",
                    "RRF treats both branches equally by default; for queries dominated purely by citations or equations, "
                    "learned query routing or second-stage cross-encoder reranking is still required to order the top-5 passages."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Hybrid dense-sparse retrieval with Reciprocal Rank Fusion (k=60) substantially boosts both lexical "
                    "precision and semantic recall in scientific literature search, delivering 93.4% Recall@20 on SciFact "
                    "and 0.789 MRR@10 on AgriBench-QA in under 15 ms."
                ],
            ),
        ],
    },
    {
        "slug": "cross_encoder_reranking_citation_grounding",
        "title": "Cross-Encoder Reranking and Claim-Level Citation Grounding in Academic QA",
        "authors": ["Priya Nair", "Lucas Meyer", "Tran Minh Khoi"],
        "year": 2025,
        "venue": "EMNLP",
        "field": "NLP & RAG",
        "keywords": ["cross-encoder", "reranking", "citation grounding", "MiniLM", "PubMedQA", "faithfulness"],
        "abstract": (
            "First-stage bi-encoder retrieval encodes queries and chunks independently, limiting fine-grained token-level "
            "comparison between user questions and dense scientific claims. Moreover, large language models frequently "
            "attach plausible-looking but fabricated or misattributed page citations. We present a two-stage pipeline "
            "combining ms-marco-MiniLM-L-6-v2 cross-encoder reranking with deterministic claim-level citation "
            "verification against retrieved SQL/vector evidence spans. On PubMedQA and AgriBench-QA, cross-encoder "
            "reranking lifts nDCG@5 from 0.714 to 0.839 (+12.5 points), while claim-level citation verification cuts "
            "unsupported citation errors from 18.4% to 1.9% with only 42 ms CPU reranking overhead."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Academic research assistants must maintain strict epistemic accountability: every quantitative claim, "
                    "dataset name, or experimental comparison in a synthesized answer must trace directly to an authentic "
                    "source passage and page number. Even when first-stage hybrid retrieval places the right chunk at rank "
                    "12 of 20, passing 20 noisy chunks to an LLM induces 'lost-in-the-middle' reasoning errors.",
                    "Cross-encoder rerankers jointly attend across concatenated [Query; Chunk] token pairs, capturing subtle "
                    "negations, metric comparisons, and methodological distinctions. Paired with post-generation claim "
                    "verification, they transform opaque LLM summaries into auditable scientific reports."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Nogueira and Cho demonstrated BERT-based passage reranking on MS MARCO, later distilled into compact "
                    "MiniLM cross-encoders. Separately, Gao et al. (ALCE) benchmarked citation recall and precision in "
                    "attribution-aware QA, revealing that unconstrained LLMs routinely cite wrong paper IDs or omit "
                    "evidence for comparative statements."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Our pipeline passes the top-20 RRF candidates to cross-encoder/ms-marco-MiniLM-L-6-v2 (22.7M params), "
                    "computing joint relevance logits and retaining the top-5 chunks for context synthesis. Prompt templates "
                    "enforce strict inline bracketed citations [1], [2] mapped 1-to-1 to chunk metadata (paper_id, section, "
                    "page_start, page_end).",
                    "After generation, a deterministic CitationParser extracts every [k] index and surrounding sentence, "
                    "verifying (a) index validity within retrieved bounds [1..N], (b) lexical/numeric entailment overlap "
                    "against the cited chunk text, and (c) explicit unsupported-claim flagging when grounding confidence "
                    "falls below threshold tau=0.35."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On PubMedQA and AgriBench-QA, MiniLM-L-6-v2 reranking improved nDCG@5 from 0.714 (RRF-only) to 0.839 "
                    "and Precision@3 from 0.740 to 0.867, adding 42 ms latency on an 8-core CPU (or 7 ms on T4 GPU) for 20 "
                    "candidates. Larger BGE-reranker-large reached 0.851 nDCG@5 but required 310 ms on CPU.",
                    "In end-to-end QA audits over 300 multi-paper synthesis responses, claim-level verification reduced "
                    "hallucinated or page-mismatched citations from 18.4% (unverified LLM baseline) to 1.9% and improved "
                    "human-evaluated Faithfulness from 81.2% to 96.4%."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Compact MiniLM cross-encoders preserve high reranking precision while remaining fast enough for CPU-only "
                    "deployments alongside local SQLite/Qdrant backends. Claim-level verification catches both out-of-range "
                    "citation indices and numeric drift (e.g., swapping 95.8% with 96.8% across similar papers).",
                    "Lexical-numeric entailment heuristics can occasionally flag valid high-level paraphrases that lack "
                    "verbatim keywords, motivating lightweight NLI entailment classifiers as an optional second pass."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Combining MiniLM cross-encoder reranking with deterministic claim-level citation grounding raises "
                    "ranking quality to 0.839 nDCG@5 and slashes citation errors to 1.9%, enabling trustworthy, verifiable "
                    "academic question answering."
                ],
            ),
        ],
    },
    {
        "slug": "domain_adaptive_embeddings_agri_bio",
        "title": "Domain-Adaptive Fine-Tuning of Biomedical and Agricultural Embedding Models",
        "authors": ["Mateo Silva", "Chen Xiao-Yan", "Hannah Brooks"],
        "year": 2024,
        "venue": "NAACL",
        "field": "NLP & RAG",
        "keywords": ["embedding fine-tuning", "InfoNCE", "hard negatives", "BGE", "domain adaptation", "retrieval"],
        "abstract": (
            "General-purpose sentence embedding models trained on web corpora struggle to separate closely related "
            "agronomic and biomedical concepts such as 'early blight' vs. 'late blight' or 'chlorosis' vs. 'necrosis'. "
            "We perform domain-adaptive contrastive fine-tuning of BAAI/bge-small-en-v1.5 (384-dim) using MineHN "
            "BM25+cross-encoder hard-negative mining over 42,000 synthetic and curated scientific query-passage pairs. "
            "Our adapted AgriBio-BGE-small model improves nDCG@10 on AgriBench-IR from 0.678 to 0.774 (+9.6 points) "
            "and on BioASQ from 0.702 to 0.761 without increasing embedding dimensionality or inference latency."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Dense bi-encoders compress scientific semantics into compact 384- or 768-dimensional vectors for fast "
                    "approximate nearest neighbor search. Off-the-shelf web embeddings treat specialized agricultural and "
                    "phytopathology terminology as near-synonyms because both appear in generic gardening contexts.",
                    "Re-indexing large vector databases with 1024-dim models triples storage and memory costs. Instead, we "
                    "investigate whether contrastive domain adaptation of a compact 384-dim BGE-small encoder using mined "
                    "hard negatives can match larger general-purpose models at a fraction of the footprint."
                ],
            ),
            (
                "2. Related Work",
                [
                    "SPECTER and SciNCL leveraged citation graphs to learn scientific document embeddings, while BioLinkBERT "
                    "and PubMedBERT pretraining targeted biomedical text. InstructOR and BGE introduced task-prefixed "
                    "contrastive training with InfoNCE loss. Mining hard negatives using cross-encoder teachers has proven "
                    "essential to prevent representation collapse on fine-grained scientific distinctions."
                ],
            ),
            (
                "3. Methodology",
                [
                    "We construct 42,000 (query, positive_passage) pairs from open-access agronomy and plant science papers, "
                    "retaining 7 hard negatives per query mined via BM25 top-50 excluding positives and filtered by a "
                    "cross-encoder teacher to remove false negatives. We fine-tune BAAI/bge-small-en-v1.5 (33.4M params, "
                    "384-dim) for 3 epochs using InfoNCE loss (temperature tau=0.02), batch size 128, and lr=2e-5.",
                    "A 10% replay buffer of general MTEB retrieval pairs prevents catastrophic forgetting on non-domain "
                    "queries. Quantized ONNX export maintains drop-in compatibility with FastEmbed CPU pipelines."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On AgriBench-IR (1,200 technical retrieval queries across 8,500 full-text chunks), zero-shot BGE-small "
                    "scored 0.678 nDCG@10 and BGE-large (1024-dim) scored 0.731. AgriBio-BGE-small (384-dim) achieved 0.774 "
                    "nDCG@10 (+9.6 over base, +4.3 over BGE-large) while keeping vector memory 2.67x smaller than BGE-large.",
                    "On BioASQ Task B, nDCG@10 rose from 0.702 to 0.761, and on general MTEB-SciDocs, score remained stable "
                    "at 0.218 (vs. 0.215 base) thanks to the 10% general replay buffer. CPU ONNX throughput measured 410 "
                    "chunks/second."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "False-negative filtering during hard-negative mining was decisive: training on raw BM25 negatives "
                    "without cross-encoder filtering yielded only 0.719 nDCG@10 due to penalizing valid alternative passages. "
                    "Maintaining the 384-dim output space enables immediate upgrades without expanding Qdrant RAM budgets.",
                    "Domain adaptation focuses on English scientific prose; multilingual agronomic corpora (Vietnamese, "
                    "Spanish, Hindi) require cross-lingual distillation."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Contrastive fine-tuning with cross-encoder-filtered hard negatives and general replay buffers elevates "
                    "a compact 384-dim BGE-small model to 0.774 nDCG@10 on agricultural retrieval, outperforming 3x larger "
                    "zero-shot encoders while preserving fast ONNX CPU inference."
                ],
            ),
        ],
    },
    {
        "slug": "uncertainty_quantification_scientific_llms",
        "title": "Uncertainty Quantification and Abstention Calibration in Scientific LLMs",
        "authors": ["claire_dubois@epfl", "Daniel Kim", "Nadia Hassan"],
        "year": 2025,
        "venue": "ICLR",
        "field": "AI Safety",
        "keywords": ["uncertainty quantification", "calibration", "ECE", "abstention", "hallucination", "AI safety"],
        "abstract": (
            "Large language models deployed in scientific assistants routinely generate confident answers even when "
            "retrieved evidence is contradictory, missing, or out-of-scope. We propose CalibAbstain, a lightweight "
            "post-hoc uncertainty quantification and selective abstention framework combining retrieval-support coverage, "
            "semantic entropy across sampled reasoning paths, and Platt-scaled confidence calibration. Across SciQA-Unans "
            "and AgriSafety-Bench (1,800 answerable and unanswerable scientific queries), CalibAbstain reduces Expected "
            "Calibration Error (ECE) from 0.241 to 0.048 and increases unanswerable abstention F1 from 0.512 to 0.894 "
            "while preserving 96.2% coverage on well-supported queries."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "In high-stakes scientific and agronomic decision support, an incorrect recommendation—such as advising "
                    "an inappropriate fungicide dosage based on a hallucinated study—is far more damaging than an honest "
                    "abstention. Standard autoregressive LLMs exhibit systematic overconfidence because RLHF reward models "
                    "penalize refusal even when context evidence is absent.",
                    "Reliable AI safety requires calibrated confidence estimates that correlate monotonically with factual "
                    "correctness, paired with a principled abstention gate triggered when evidence support falls short."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Kuhn et al. introduced Semantic Entropy to cluster sampled LLM generations by bidirectional entailment "
                    "equivalence. Selective prediction (El-Yaniv and Wiener) formalizes risk-coverage trade-offs via "
                    "abstention thresholds. Prior RAG evaluations measured faithfulness statically, whereas we unify "
                    "retrieval-evidence grounding signals with token/semantic uncertainty for live abstention control."
                ],
            ),
            (
                "3. Methodology",
                [
                    "CalibAbstain computes a 4-feature confidence vector z = [s_rerank, c_ground, 1 - H_sem, r_numeric], "
                    "where s_rerank is the top-1 cross-encoder score, c_ground is the fraction of claims verified against "
                    "retrieved chunks, H_sem is normalized semantic entropy over K=3 low-temperature samples, and r_numeric "
                    "verifies exact numerical consistency.",
                    "A logistic Platt calibrator trained on 400 validation queries maps z to calibrated correctness "
                    "probability p_hat. When p_hat < tau_abstain (default 0.65) or retrieved chunk count is zero, the "
                    "system emits a structured 'Insufficient Evidence' refusal citing gaps found in the indexed corpus."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On SciQA-Unans and AgriSafety-Bench (1,200 answerable, 600 unanswerable/out-of-corpus queries), raw "
                    "verbalized LLM confidence yielded 0.241 ECE and 0.512 abstention F1 (frequently hallucinating citations "
                    "on missing topics). Token-probability baseline achieved 0.163 ECE and 0.671 abstention F1.",
                    "CalibAbstain achieved 0.048 ECE (-80% calibration error), 0.918 AUROC for hallucination detection, and "
                    "0.894 abstention F1, correctly refusing 91.5% of unanswerable prompts while maintaining 96.2% answer "
                    "coverage and 95.7% factual accuracy on answered queries."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Combining retrieval-side signals (s_rerank, c_ground) with generation-side semantic entropy proved "
                    "critical: semantic entropy alone fails when an LLM consistently repeats a parametric pretraining "
                    "hallucination across all samples. Logistic Platt calibration requires minimal labeled validation data "
                    "(400 examples) and generalizes across domain shifts.",
                    "Sampling K=3 completions increases generation cost when semantic entropy is enabled; in latency-sensitive "
                    "streaming paths, a fast single-pass proxy using s_rerank and c_ground already retains 0.071 ECE."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "CalibAbstain provides practical, well-calibrated uncertainty quantification for scientific RAG systems, "
                    "slashing ECE to 0.048 and boosting abstention F1 to 0.894 so AI research assistants know when to "
                    "answer with citations and when to abstain honestly."
                ],
            ),
        ],
    },
    {
        "slug": "gnn_spatiotemporal_crop_yield_disease",
        "title": "Graph Neural Networks for Spatio-Temporal Crop Yield and Disease Spread Forecasting",
        "authors": ["Marco Rossi", "Li Wei-Ming", "Fatima Zahra"],
        "year": 2023,
        "venue": "KDD",
        "field": "Graph ML",
        "keywords": ["Graph Neural Networks", "ST-GCN", "spatio-temporal", "disease spread", "crop yield", "CropGraph-EU"],
        "abstract": (
            "Airborne plant pathogens and regional drought anomalies propagate across neighboring agricultural parcels "
            "along prevailing wind corridors, shared irrigation canals, and soil-similarity networks. Tabular and "
            "single-field time-series models ignore this spatial contagion structure. We introduce AgroST-GNN, a "
            "spatio-temporal Graph Neural Network uniting dynamic wind-directed edge attention with gated temporal "
            "convolutions across heterogeneous parcel graphs. Evaluated on CropGraph-EU (14,200 agricultural parcels "
            "tracked over 5 growing seasons), AgroST-GNN reduces 14-day disease outbreak forecasting RMSE by 23.4% "
            "compared to XGBoost and 16.8% over LSTM, while improving regional yield prediction R^2 to 0.892."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Fungal spores of Puccinia striiformis (wheat stripe rust) and Phytophthora infestans travel kilometers "
                    "downwind between adjacent fields within days. Predicting disease incidence or final harvest yield for "
                    "an individual farm in isolation ignores upstream infection pressure and shared watershed hydrology.",
                    "Graphs naturally encode irregular agricultural parcel topologies with multi-relational edges capturing "
                    "geographic adjacency, prevailing wind vectors, and shared equipment/canal links. Coupling graph message "
                    "passing with temporal sequence modeling unlocks proactive regional biosecurity forecasting."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Gradient-boosted trees (XGBoost, LightGBM) and recurrent networks (LSTM, GRU) dominate tabular yield "
                    "forecasting from weather and satellite series. Spatio-temporal GNNs (ST-GCN, Graph WaveNet) achieved "
                    "breakthroughs in traffic and epidemic forecasting, yet agricultural graphs exhibit seasonal edge "
                    "dynamics driven by daily wind direction and crop phenology stages."
                ],
            ),
            (
                "3. Methodology",
                [
                    "Each parcel v_i is represented at weekly step t by a 32-dimensional feature vector combining Sentinel-2 "
                    "NDVI/EVI, ERA5 temperature/humidity/precipitation, soil moisture, and historical disease incidence. "
                    "Directed edges e_ij(t) weight spatial proximity d_ij with cosine alignment to daily wind vector w(t) "
                    "plus static hydrological connectivity.",
                    "AgroST-GNN alternates 3 Dynamic Graph Attention (GATv2) spatial blocks with Dilated Causal Temporal "
                    "Convolution (TCN) layers and residual skip connections (1.9M parameters). Training minimizes Huber loss "
                    "on 14-day outbreak risk and end-of-season yield (t/ha) under strict temporal walk-forward splits."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "On CropGraph-EU (14,200 parcels across 5 seasons, 2018-2022), XGBoost achieved 14-day disease incidence "
                    "RMSE of 0.141 (yield R^2=0.814), LSTM scored 0.130 RMSE (R^2=0.837), and static GraphSAGE scored 0.119 "
                    "RMSE (R^2=0.861). AgroST-GNN with wind-directed dynamic edges achieved 0.108 RMSE (-23.4% vs. XGBoost, "
                    "-16.8% vs. LSTM) and yield R^2=0.892 (yield MAE 0.34 t/ha).",
                    "Removing dynamic wind edge weighting degraded outbreak RMSE from 0.108 to 0.117, demonstrating that "
                    "anisotropic directional spore transport drives prediction gains during spring infection waves."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Directional GATv2 attention weights naturally highlight super-spreader upwind corridors, assisting "
                    "regional agricultural agencies in prioritizing early scouting alerts. The compact 1.9M-parameter model "
                    "runs full regional inference across 14,200 parcels in 85 ms.",
                    "Forecast accuracy relies on timely satellite revisits; persistent cloud cover exceeding 14 days widens "
                    "NDVI imputation uncertainty unless Sentinel-1 SAR radar backscatter features are included."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "AgroST-GNN demonstrates that modeling wind-directed and hydrological inter-parcel dependencies with "
                    "spatio-temporal Graph Neural Networks substantially advances agricultural forecasting, lowering 14-day "
                    "outbreak RMSE by 23.4% and reaching 0.892 R^2 on crop yield."
                ],
            ),
        ],
    },
    {
        "slug": "explainable_gradcampp_attention_agronomy",
        "title": "Explainable Grad-CAM++ and Attention Attribution for Trustworthy Agronomic AI",
        "authors": ["Sofia Lindholm", "Doan Hoang Long", "Benjamin Carter"],
        "year": 2024,
        "venue": "AAAI",
        "field": "Explainable AI",
        "keywords": ["Grad-CAM++", "explainable AI", "attribution", "faithfulness", "insertion AUC", "agronomy"],
        "abstract": (
            "High classification accuracy alone is insufficient for clinical and agronomic adoption if models rely on "
            "spurious shortcuts such as soil texture, grower hands, or timestamp watermarks. We benchmark and unify "
            "visual attribution methods--Grad-CAM, Grad-CAM++, Integrated Gradients, and Transformer Attention Rollout--"
            "for crop disease diagnostics across CNN and ViT architectures on PlantDoc-Seg (1,200 expert-segmented "
            "lesion masks). We propose Lesion-Guided Attribution Consistency (LGAC), a training regularizer that aligns "
            "Grad-CAM++ saliency with weak lesion priors, lifting Insertion AUC from 0.684 to 0.812, Pointing Game "
            "precision from 74.5% to 91.3%, and reducing spurious background shortcut reliance by 62%."
        ),
        "sections": [
            (
                "1. Introduction",
                [
                    "Agronomists and regulatory auditors hesitate to trust black-box plant pathology classifiers when model "
                    "rationales cannot be inspected. Previous studies revealed that high-scoring CNNs on PlantVillage and "
                    "PlantDoc frequently exploited studio table backgrounds, leaf-stem orientation, or camera color profiles "
                    "rather than actual pathogen symptoms.",
                    "Post-hoc explainability maps allow domain experts to verify whether predictions focus on true necrotic "
                    "or chlorotic tissue. However, standard saliency methods differ dramatically in faithfulness, spatial "
                    "sharpness, and sensitivity to multi-lesion foliage."
                ],
            ),
            (
                "2. Related Work",
                [
                    "Selvaraju et al. proposed Grad-CAM using global average gradients of the final convolutional layer, while "
                    "Chattopadhay et al. introduced Grad-CAM++ with second-order pixel-wise gradient weighting to localize "
                    "multiple instances of an object. For Vision Transformers, Attention Rollout and Layer-wise Relevance "
                    "Propagation (LRP) trace token contributions. Quantitative faithfulness metrics (Deletion/Insertion AUC, "
                    "Pointing Game) remain under-standardized in agronomic AI."
                ],
            ),
            (
                "3. Methodology",
                [
                    "We evaluate attribution methods across ResNet-50, EfficientNet-B4, and ViT-B/16 on PlantDoc-Seg (1,200 "
                    "images with pixel-level expert lesion segmentation masks). In addition to post-hoc auditing, we introduce "
                    "Lesion-Guided Attribution Consistency (LGAC), adding an auxiliary cosine-dice penalty between normalized "
                    "Grad-CAM++ activation maps and coarse foreground leaf/lesion masks available on 20% of training images.",
                    "Faithfulness is quantified via Insertion AUC (incrementally revealing top-attributed pixels), Deletion "
                    "AUC (lower is better), and Pointing Game hit rate (whether peak attribution falls inside the ground-truth "
                    "lesion mask)."
                ],
            ),
            (
                "4. Experimental Results",
                [
                    "Without LGAC, baseline ResNet-50 Grad-CAM achieved 74.5% Pointing Game precision, 0.684 Insertion AUC, "
                    "and 0.298 Deletion AUC. Grad-CAM++ improved localization of scattered rust pustules (81.2% Pointing Game, "
                    "0.731 Insertion AUC), while ViT-B/16 Attention Rollout achieved 79.8% Pointing Game and 0.724 Insertion AUC.",
                    "Applying LGAC regularization to ResNet-50 and EfficientNet-B4 boosted Pointing Game precision to 91.3% "
                    "(+16.8% over baseline), raised Insertion AUC to 0.812, lowered Deletion AUC to 0.184, and improved "
                    "cross-domain accuracy on unseen backgrounds from 74.6% to 79.1% by suppressing 62% of background "
                    "shortcut attributions in blinded agronomist reviews."
                ],
            ),
            (
                "5. Discussion and Limitations",
                [
                    "Grad-CAM++ substantially outperforms vanilla Grad-CAM whenever multiple small lesions coexist on a "
                    "single leaf, because vanilla gradient averaging dilutes scattered spatial peaks. Combining LGAC "
                    "with semi-supervised lesion masks improves both interpretability and out-of-distribution robustness.",
                    "Computing second-order Grad-CAM++ derivatives adds ~3.2 ms overhead during training/explanation; "
                    "for ViTs, raw Attention Rollout without gradient weighting can highlight uninformative register tokens "
                    "unless combined with class-specific gradient gating."
                ],
            ),
            (
                "6. Conclusion",
                [
                    "Grad-CAM++ paired with Lesion-Guided Attribution Consistency transforms agronomic AI from opaque "
                    "classifiers into transparent diagnostic tools, reaching 91.3% Pointing Game precision and 0.812 "
                    "Insertion AUC while cutting spurious background shortcuts by 62%."
                ],
            ),
        ],
    },
]


def _wrap_text_to_lines(text: str, fontname: str, fontsize: float, max_width: float) -> List[str]:
    """Wrap paragraph text into lines guaranteed to fit within max_width points."""
    lines: List[str] = []
    width_cache: Dict[str, float] = {}
    space_width = fitz.get_text_length(" ", fontname=fontname, fontsize=fontsize)

    def get_word_width(token: str) -> float:
        w = width_cache.get(token)
        if w is None:
            w = fitz.get_text_length(token, fontname=fontname, fontsize=fontsize)
            width_cache[token] = w
        return w

    for raw_para in text.split("\n"):
        stripped = raw_para.strip()
        if not stripped:
            lines.append("")
            continue
        words = stripped.split()
        current_words: List[str] = []
        current_width = 0.0
        for word in words:
            word_w = get_word_width(word)
            if not current_words:
                if word_w <= max_width:
                    current_words = [word]
                    current_width = word_w
                else:
                    chunk = ""
                    for ch in word:
                        if fitz.get_text_length(chunk + ch, fontname=fontname, fontsize=fontsize) <= max_width:
                            chunk += ch
                        else:
                            if chunk:
                                lines.append(chunk)
                            chunk = ch
                    if chunk:
                        current_words = [chunk]
                        current_width = get_word_width(chunk)
                continue

            projected = current_width + space_width + word_w
            fits = projected <= max_width * 0.96
            if not fits and projected <= max_width * 1.04:
                candidate = " ".join(current_words) + " " + word
                fits = fitz.get_text_length(candidate, fontname=fontname, fontsize=fontsize) <= max_width
            if fits:
                current_words.append(word)
                current_width = projected
            else:
                lines.append(" ".join(current_words))
                if word_w <= max_width:
                    current_words = [word]
                    current_width = word_w
                else:
                    chunk = ""
                    for ch in word:
                        if fitz.get_text_length(chunk + ch, fontname=fontname, fontsize=fontsize) <= max_width:
                            chunk += ch
                        else:
                            if chunk:
                                lines.append(chunk)
                            chunk = ch
                    current_words = [chunk] if chunk else []
                    current_width = get_word_width(chunk) if chunk else 0.0
        if current_words:
            lines.append(" ".join(current_words))
    return lines


def render_sample_pdf(paper_def: Dict[str, Any], filepath: str) -> int:
    """
    Render a clean, readable 2-3 page academic PDF using PyMuPDF without clipping text.
    Returns total page count.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    page_width = 612.0
    page_height = 792.0
    margin_left = 54.0
    margin_right = 54.0
    content_width = page_width - margin_left - margin_right
    body_top = 58.0
    body_bottom = 736.0

    title = paper_def["title"]
    authors = paper_def.get("authors", [])
    authors_str = ", ".join(authors)
    year = paper_def.get("year", 2024)
    venue = paper_def.get("venue", "Academic Preprint")
    field = paper_def.get("field", "AI Research")
    keywords = paper_def.get("keywords", [])
    abstract = paper_def.get("abstract", "")
    sections = paper_def.get("sections", [])

    doc = fitz.open()

    def new_page() -> tuple[fitz.Page, float]:
        page = doc.new_page(width=page_width, height=page_height)
        return page, body_top

    def draw_wrapped_block(
        page: fitz.Page,
        y: float,
        text: str,
        fontname: str,
        fontsize: float,
        line_spacing: float,
        color: tuple[float, float, float] = (0.1, 0.1, 0.12),
        align_lines_together: bool = False,
        extra_bottom_gap: float = 0.0,
    ) -> tuple[fitz.Page, float]:
        lines = _wrap_text_to_lines(text, fontname=fontname, fontsize=fontsize, max_width=content_width)
        line_height = fontsize * line_spacing
        total_height = len(lines) * line_height

        if align_lines_together and y + total_height > body_bottom and y > body_top:
            page, y = new_page()

        idx = 0
        while idx < len(lines):
            if y + line_height > body_bottom:
                page, y = new_page()

            line = lines[idx]
            if line:
                # Baseline at y + fontsize ensures top ascenders sit inside [y, y + line_height]
                page.insert_text(
                    fitz.Point(margin_left, y + fontsize),
                    line,
                    fontname=fontname,
                    fontsize=fontsize,
                    color=color,
                )
            y += line_height
            idx += 1

        return page, y + extra_bottom_gap

    page, y = new_page()

    # Title block
    page, y = draw_wrapped_block(
        page,
        y,
        title,
        fontname="hebo",
        fontsize=15.5,
        line_spacing=1.28,
        color=(0.06, 0.09, 0.16),
        align_lines_together=True,
        extra_bottom_gap=6.0,
    )

    # Authors & Venue metadata line
    page, y = draw_wrapped_block(
        page,
        y,
        f"Authors: {authors_str}",
        fontname="tiit",
        fontsize=10.5,
        line_spacing=1.32,
        color=(0.22, 0.26, 0.33),
        align_lines_together=True,
        extra_bottom_gap=3.0,
    )
    page, y = draw_wrapped_block(
        page,
        y,
        f"Published in {venue} ({year}) | Research Field: {field}",
        fontname="helv",
        fontsize=9.5,
        line_spacing=1.3,
        color=(0.35, 0.4, 0.48),
        align_lines_together=True,
        extra_bottom_gap=6.0,
    )

    # Horizontal rule below header metadata
    page.draw_line(
        fitz.Point(margin_left, y),
        fitz.Point(page_width - margin_right, y),
        color=(0.78, 0.82, 0.88),
        width=0.8,
    )
    y += 12.0

    # Abstract
    page, y = draw_wrapped_block(
        page,
        y,
        "Abstract",
        fontname="hebo",
        fontsize=11.5,
        line_spacing=1.3,
        color=(0.08, 0.14, 0.25),
        align_lines_together=True,
        extra_bottom_gap=4.0,
    )
    page, y = draw_wrapped_block(
        page,
        y,
        abstract,
        fontname="tiro",
        fontsize=10.2,
        line_spacing=1.42,
        color=(0.12, 0.14, 0.18),
        extra_bottom_gap=6.0,
    )
    if keywords:
        page, y = draw_wrapped_block(
            page,
            y,
            f"Keywords: {', '.join(keywords)}",
            fontname="heit",
            fontsize=9.2,
            line_spacing=1.35,
            color=(0.30, 0.35, 0.42),
            align_lines_together=True,
            extra_bottom_gap=10.0,
        )

    # Body sections
    for sec_heading, paragraphs in sections:
        heading_height = 12.0 * 1.35 + 4.0
        min_first_para_height = 3 * 10.5 * 1.45
        if y + heading_height + min_first_para_height > body_bottom and y > body_top:
            page, y = new_page()

        page, y = draw_wrapped_block(
            page,
            y,
            sec_heading,
            fontname="hebo",
            fontsize=11.8,
            line_spacing=1.35,
            color=(0.07, 0.13, 0.24),
            align_lines_together=True,
            extra_bottom_gap=5.0,
        )
        for p_idx, para in enumerate(paragraphs):
            bottom_gap = 11.0 if p_idx == len(paragraphs) - 1 else 7.5
            page, y = draw_wrapped_block(
                page,
                y,
                para,
                fontname="tiro",
                fontsize=10.4,
                line_spacing=1.46,
                color=(0.11, 0.12, 0.15),
                extra_bottom_gap=bottom_gap,
            )

    total_pages = len(doc)

    # Add running headers (y < 45) & footers (y > 747) so PDFParser filters them cleanly
    short_title = title if len(title) <= 68 else f"{title[:65]}..."
    for idx, p in enumerate(doc):
        p_num = idx + 1
        p.insert_text(
            fitz.Point(margin_left, 28.0),
            f"{short_title}",
            fontname="helv",
            fontsize=8.0,
            color=(0.48, 0.52, 0.58),
        )
        p.insert_text(
            fitz.Point(page_width - margin_right - 90.0, 28.0),
            f"{venue} ({year})",
            fontname="helv",
            fontsize=8.0,
            color=(0.48, 0.52, 0.58),
        )
        p.draw_line(
            fitz.Point(margin_left, 36.0),
            fitz.Point(page_width - margin_right, 36.0),
            color=(0.86, 0.88, 0.92),
            width=0.5,
        )

        p.draw_line(
            fitz.Point(margin_left, 754.0),
            fitz.Point(page_width - margin_right, 754.0),
            color=(0.86, 0.88, 0.92),
            width=0.5,
        )
        p.insert_text(
            fitz.Point(margin_left, 768.0),
            f"Field: {field}",
            fontname="helv",
            fontsize=8.0,
            color=(0.48, 0.52, 0.58),
        )
        p.insert_text(
            fitz.Point(page_width - margin_right - 56.0, 768.0),
            f"Page {p_num} of {total_pages}",
            fontname="helv",
            fontsize=8.0,
            color=(0.48, 0.52, 0.58),
        )

    iso_date = f"D:{int(year)}0515120000Z"
    doc.set_metadata(
        {
            "title": title,
            "author": authors_str,
            "subject": f"{field} | {venue} ({year})",
            "keywords": ", ".join(keywords),
            "creationDate": iso_date,
            "modDate": iso_date,
            "producer": "AI Research Assistant Sample Library",
            "creator": "sample_library.py",
        }
    )
    doc.save(filepath, garbage=1, deflate=True, no_new_id=True)
    doc.close()
    return total_pages


def _compute_file_hash(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_SAMPLE_CACHE_VERSION = "v2"
_SAMPLE_CACHE_DIR = str(PROJECT_ROOT / "data" / "sample_cache")
_sample_cache_lock = threading.Lock()
_SAMPLE_MEMORY_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def _compute_sample_cache_key(
    papers_to_seed: List[Dict[str, Any]],
    dense_model_name: str,
    sparse_model_name: str,
) -> str:
    payload = {
        "version": _SAMPLE_CACHE_VERSION,
        "dense_model": dense_model_name,
        "sparse_model": sparse_model_name,
        "papers": papers_to_seed,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _is_default_pipeline(parser: Any, chunker: Any, embedder: Any) -> bool:
    return (
        type(parser) is PDFParser
        and "parse" not in getattr(parser, "__dict__", {})
        and type(chunker) is SemanticChunker
        and "chunk_paper" not in getattr(chunker, "__dict__", {})
        and getattr(chunker, "target_word_size", None) == 400
        and getattr(chunker, "overlap_word_size", None) == 50
        and type(embedder) is Embedder
        and "embed_texts" not in getattr(embedder, "__dict__", {})
        and getattr(embedder, "dense_model_name", None) == settings.DENSE_EMBEDDING_MODEL
        and getattr(embedder, "sparse_model_name", None) == settings.SPARSE_EMBEDDING_MODEL
    )


def _load_disk_sample_cache(
    cache_key: str,
    papers_to_seed: List[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    cache_dir = os.path.join(_SAMPLE_CACHE_DIR, cache_key)
    manifest_path = os.path.join(cache_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return None

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("cache_key") != cache_key:
            return None
        items = manifest.get("papers")
        if not isinstance(items, list) or len(items) != len(papers_to_seed):
            return None

        artifacts: List[Dict[str, Any]] = []
        for paper_def, item in zip(papers_to_seed, items):
            if item.get("slug") != paper_def["slug"] or item.get("title") != paper_def["title"]:
                return None
            pdf_filename = item.get("pdf_filename")
            if not pdf_filename:
                return None
            pdf_path = os.path.join(cache_dir, os.path.basename(pdf_filename))
            if not os.path.exists(pdf_path):
                return None
            with open(pdf_path, "rb") as pf:
                pdf_bytes = pf.read()
            actual_hash = hashlib.sha256(pdf_bytes).hexdigest()
            if actual_hash != item.get("file_hash"):
                return None

            chunks = item.get("chunks")
            embeddings = item.get("embeddings")
            if not isinstance(chunks, list) or not isinstance(embeddings, list):
                return None
            if len(chunks) != len(embeddings):
                return None

            artifacts.append(
                {
                    "slug": item["slug"],
                    "title": item["title"],
                    "file_hash": actual_hash,
                    "total_pages": int(item["total_pages"]),
                    "pdf_bytes": pdf_bytes,
                    "chunks": chunks,
                    "embeddings": embeddings,
                }
            )
        return artifacts
    except Exception as exc:
        logger.warning("Ignoring invalid sample cache at '%s': %s", cache_dir, exc)
        return None


def load_cached_sample_embeddings_by_text() -> Dict[str, Dict[str, Any]]:
    """
    Returns a sha256(chunk_text) -> embedding lookup table from the local sample cache
    for the active embedding models so in-memory Qdrant rehydration avoids recomputing
    identical sample embeddings on CPU at every local restart.
    """
    cache_key = _compute_sample_cache_key(
        SAMPLE_PAPERS,
        settings.DENSE_EMBEDDING_MODEL,
        settings.SPARSE_EMBEDDING_MODEL,
    )
    manifest_path = os.path.join(_SAMPLE_CACHE_DIR, cache_key, "manifest.json")
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("cache_key") != cache_key:
            return {}
        lookup: Dict[str, Dict[str, Any]] = {}
        for item in manifest.get("papers", []):
            chunks = item.get("chunks") or []
            embeddings = item.get("embeddings") or []
            if len(chunks) != len(embeddings):
                continue
            for c, emb in zip(chunks, embeddings):
                text_val = c.get("text")
                if isinstance(text_val, str) and isinstance(emb, dict):
                    key = hashlib.sha256(text_val.encode("utf-8")).hexdigest()
                    lookup[key] = emb
        return lookup
    except Exception as exc:
        logger.warning("Failed to read sample embedding cache for rehydration: %s", exc)
        return {}


def _save_disk_sample_cache(cache_key: str, artifacts: List[Dict[str, Any]]) -> None:
    cache_dir = os.path.join(_SAMPLE_CACHE_DIR, cache_key)
    os.makedirs(cache_dir, exist_ok=True)
    manifest_papers: List[Dict[str, Any]] = []

    for idx, art in enumerate(artifacts):
        pdf_filename = f"{idx:02d}_{art['slug']}.pdf"
        pdf_path = os.path.join(cache_dir, pdf_filename)
        tmp_pdf = pdf_path + ".tmp"
        with open(tmp_pdf, "wb") as f:
            f.write(art["pdf_bytes"])
        os.replace(tmp_pdf, pdf_path)

        manifest_papers.append(
            {
                "slug": art["slug"],
                "title": art["title"],
                "file_hash": art["file_hash"],
                "total_pages": art["total_pages"],
                "pdf_filename": pdf_filename,
                "chunks": art["chunks"],
                "embeddings": art["embeddings"],
            }
        )

    manifest_path = os.path.join(cache_dir, "manifest.json")
    tmp_manifest = manifest_path + ".tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(
            {"cache_key": cache_key, "papers": manifest_papers},
            f,
            ensure_ascii=False,
        )
    os.replace(tmp_manifest, manifest_path)


def _build_sample_artifacts(
    papers_to_seed: List[Dict[str, Any]],
    parser: PDFParser,
    chunker: SemanticChunker,
    embedder: Embedder,
) -> List[Dict[str, Any]]:
    artifacts: List[Dict[str, Any]] = []
    flat_texts: List[str] = []
    chunk_slices: List[tuple[int, int]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, paper_def in enumerate(papers_to_seed):
            tmp_pdf_path = os.path.join(tmp_dir, f"{idx}_{paper_def['slug']}.pdf")
            total_pages = render_sample_pdf(paper_def, tmp_pdf_path)
            with open(tmp_pdf_path, "rb") as f:
                pdf_bytes = f.read()
            file_hash = hashlib.sha256(pdf_bytes).hexdigest()

            parsed_doc = parser.parse(tmp_pdf_path)
            parsed_doc["title"] = paper_def["title"]
            parsed_doc["authors"] = list(paper_def["authors"])
            parsed_doc["year"] = paper_def["year"]
            parsed_doc["field"] = paper_def["field"]
            parsed_doc["abstract"] = paper_def["abstract"]

            raw_chunks = chunker.chunk_paper(parsed_doc, paper_id=f"sample-{paper_def['slug']}")
            compact_chunks = [
                {
                    "chunk_index": c["chunk_index"],
                    "section": c.get("section"),
                    "page_start": c.get("page_start"),
                    "page_end": c.get("page_end"),
                    "text": c["text"],
                    "token_count": c.get("token_count", 0),
                }
                for c in raw_chunks
            ]

            start_idx = len(flat_texts)
            flat_texts.extend(c["text"] for c in compact_chunks)
            end_idx = len(flat_texts)
            chunk_slices.append((start_idx, end_idx))

            artifacts.append(
                {
                    "slug": paper_def["slug"],
                    "title": paper_def["title"],
                    "file_hash": file_hash,
                    "total_pages": total_pages,
                    "pdf_bytes": pdf_bytes,
                    "chunks": compact_chunks,
                    "embeddings": [],
                }
            )

    if flat_texts:
        all_embeddings = embedder.embed_texts(flat_texts)
        for art, (start_idx, end_idx) in zip(artifacts, chunk_slices):
            art["embeddings"] = all_embeddings[start_idx:end_idx]

    return artifacts


def _get_or_build_sample_artifacts(
    papers_to_seed: List[Dict[str, Any]],
    parser: PDFParser,
    chunker: SemanticChunker,
    embedder: Embedder,
) -> List[Dict[str, Any]]:
    use_cache = (
        settings.ENVIRONMENT.lower() != "test"
        and _is_default_pipeline(parser, chunker, embedder)
    )
    if not use_cache:
        return _build_sample_artifacts(papers_to_seed, parser, chunker, embedder)

    cache_key = _compute_sample_cache_key(
        papers_to_seed,
        getattr(embedder, "dense_model_name", settings.DENSE_EMBEDDING_MODEL),
        getattr(embedder, "sparse_model_name", settings.SPARSE_EMBEDDING_MODEL),
    )

    with _sample_cache_lock:
        mem_cached = _SAMPLE_MEMORY_CACHE.get(cache_key)
        if mem_cached is not None:
            return mem_cached

        disk_cached = _load_disk_sample_cache(cache_key, papers_to_seed)
        if disk_cached is not None:
            _SAMPLE_MEMORY_CACHE[cache_key] = disk_cached
            return disk_cached

        built = _build_sample_artifacts(papers_to_seed, parser, chunker, embedder)
        try:
            _save_disk_sample_cache(cache_key, built)
        except OSError as exc:
            logger.warning("Failed to write sample disk cache (%s): %s", cache_key, exc)
        _SAMPLE_MEMORY_CACHE[cache_key] = built
        return built


def seed_papers_for_owner(
    db,
    qdrant_client,
    owner_id: str,
    upload_dir: str,
    parser: Optional[PDFParser] = None,
    chunker: Optional[SemanticChunker] = None,
    embedder: Optional[Embedder] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Idempotently generate, parse, chunk, embed, and persist the sample academic library
    for a given owner_id across SQL and Qdrant using a shared artifact & embedding cache.
    """
    resolved_upload_dir = resolve_project_path(upload_dir)
    os.makedirs(resolved_upload_dir, exist_ok=True)
    parser = parser or PDFParser()
    chunker = chunker or SemanticChunker(target_word_size=400, overlap_word_size=50)
    embedder = embedder or Embedder()

    papers_to_seed = SAMPLE_PAPERS[:limit] if limit is not None else SAMPLE_PAPERS
    if not papers_to_seed:
        return {
            "seeded": 0,
            "skipped": 0,
            "total_papers": 0,
            "total_chunks": 0,
        }

    has_paper_owner = hasattr(Paper, "owner_id")
    has_chunk_owner = hasattr(Chunk, "owner_id")

    # Fast-path: if owner already has all requested sample papers in status == "ready", skip work
    target_titles = [p["title"] for p in papers_to_seed]
    ready_query = db.query(Paper.id, Paper.title).filter(
        Paper.title.in_(target_titles),
        Paper.status == "ready",
    )
    if has_paper_owner:
        ready_query = ready_query.filter(Paper.owner_id == owner_id)
    ready_rows = ready_query.all()
    ready_by_title = {row.title: row.id for row in ready_rows}
    if len(ready_by_title) == len(target_titles) and all(t in ready_by_title for t in target_titles):
        ready_ids = [ready_by_title[t] for t in target_titles]
        total_ready_chunks = (
            db.query(func.count(Chunk.id))
            .filter(Chunk.paper_id.in_(ready_ids))
            .scalar()
            or 0
        )
        return {
            "seeded": 0,
            "skipped": len(papers_to_seed),
            "total_papers": len(papers_to_seed),
            "total_chunks": int(total_ready_chunks),
        }

    artifacts = _get_or_build_sample_artifacts(papers_to_seed, parser, chunker, embedder)

    all_hashes = [art["file_hash"] for art in artifacts]
    existing_query = db.query(Paper).filter(Paper.file_hash.in_(all_hashes))
    if has_paper_owner:
        existing_query = existing_query.filter(Paper.owner_id == owner_id)
    existing_by_hash: Dict[str, Paper] = {p.file_hash: p for p in existing_query.all()}

    ready_ids = [p.id for p in existing_by_hash.values() if p.status == "ready"]
    chunk_counts_by_paper: Dict[str, int] = {}
    if ready_ids:
        for pid, cnt in (
            db.query(Chunk.paper_id, func.count(Chunk.id))
            .filter(Chunk.paper_id.in_(ready_ids))
            .group_by(Chunk.paper_id)
            .all()
        ):
            chunk_counts_by_paper[pid] = int(cnt)

    seeded = 0
    skipped = 0
    total_chunks = 0

    pending_entries: List[Dict[str, Any]] = []
    recovered_paper_ids: List[str] = []

    for paper_def, artifact in zip(papers_to_seed, artifacts):
        file_hash = artifact["file_hash"]
        existing = existing_by_hash.get(file_hash)

        if existing and existing.status == "ready":
            skipped += 1
            total_chunks += chunk_counts_by_paper.get(existing.id, 0)
            continue

        if existing:
            paper = existing
            paper_id = paper.id
            try:
                delete_paper_vectors(paper_id, owner_id=owner_id, client=qdrant_client)
            except Exception as exc:
                logger.warning("Qdrant vector cleanup during recovery for '%s': %s", paper_id, exc)
            recovered_paper_ids.append(paper_id)
            stored_file_path = os.path.join(upload_dir, f"{paper_id}.pdf").replace("\\", "/")
            is_new = False
        else:
            paper_id = str(uuid.uuid4())
            stored_file_path = os.path.join(upload_dir, f"{paper_id}.pdf").replace("\\", "/")
            paper_kwargs: Dict[str, Any] = {
                "id": paper_id,
                "title": paper_def["title"],
                "authors": list(paper_def["authors"]),
                "year": paper_def["year"],
                "venue": paper_def["venue"],
                "field": paper_def["field"],
                "abstract": paper_def["abstract"],
                "file_path": stored_file_path,
                "file_hash": file_hash,
                "total_pages": artifact["total_pages"],
                "status": "ready",
            }
            if has_paper_owner:
                paper_kwargs["owner_id"] = owner_id
            paper = Paper(**paper_kwargs)
            is_new = True

        dest_path = os.path.join(resolved_upload_dir, f"{paper_id}.pdf")
        with open(dest_path, "wb") as dst:
            dst.write(artifact["pdf_bytes"])

        paper.title = paper_def["title"]
        paper.authors = list(paper_def["authors"])
        paper.year = paper_def["year"]
        paper.venue = paper_def["venue"]
        paper.field = paper_def["field"]
        paper.abstract = paper_def["abstract"]
        paper.file_path = stored_file_path
        paper.file_hash = file_hash
        paper.total_pages = artifact["total_pages"]
        paper.status = "ready"

        chunks_data: List[Dict[str, Any]] = []
        chunk_records: List[Chunk] = []
        for cached_chunk in artifact["chunks"]:
            chunk_id = str(uuid.uuid4())
            c_dict = {
                "id": chunk_id,
                "qdrant_id": chunk_id,
                "owner_id": owner_id,
                "paper_id": paper_id,
                "paper_title": paper_def["title"],
                "authors": list(paper_def["authors"]),
                "year": paper_def["year"],
                "field": paper_def["field"],
                "chunk_index": cached_chunk["chunk_index"],
                "section": cached_chunk.get("section"),
                "page_start": cached_chunk.get("page_start"),
                "page_end": cached_chunk.get("page_end"),
                "text": cached_chunk["text"],
                "token_count": cached_chunk.get("token_count", 0),
            }
            chunks_data.append(c_dict)

            chunk_kwargs: Dict[str, Any] = {
                "id": chunk_id,
                "paper_id": paper_id,
                "chunk_index": c_dict["chunk_index"],
                "section": c_dict.get("section"),
                "page_start": c_dict.get("page_start"),
                "page_end": c_dict.get("page_end"),
                "text": c_dict["text"],
                "token_count": c_dict.get("token_count", 0),
                "qdrant_id": c_dict["qdrant_id"],
            }
            if has_chunk_owner:
                chunk_kwargs["owner_id"] = owner_id
            chunk_records.append(Chunk(**chunk_kwargs))

        pending_entries.append(
            {
                "paper": paper,
                "is_new": is_new,
                "chunks_data": chunks_data,
                "embeddings": artifact["embeddings"],
                "chunk_records": chunk_records,
            }
        )

    if pending_entries:
        if recovered_paper_ids:
            db.query(Chunk).filter(Chunk.paper_id.in_(recovered_paper_ids)).delete(
                synchronize_session=False
            )

        all_chunks_data: List[Dict[str, Any]] = []
        all_embeddings: List[Dict[str, Any]] = []
        all_chunk_records: List[Chunk] = []
        new_papers: List[Paper] = []

        for entry in pending_entries:
            if entry["is_new"]:
                new_papers.append(entry["paper"])
            all_chunks_data.extend(entry["chunks_data"])
            all_embeddings.extend(entry["embeddings"])
            all_chunk_records.extend(entry["chunk_records"])

        if all_chunks_data:
            upsert_chunks_to_qdrant(all_chunks_data, all_embeddings, client=qdrant_client)

        try:
            if new_papers:
                db.add_all(new_papers)
                db.flush()
            if all_chunk_records:
                db.add_all(all_chunk_records)
            db.commit()
            seeded += len(pending_entries)
            total_chunks += len(all_chunks_data)
        except IntegrityError:
            db.rollback()
            # Concurrent /seed-samples request won the race; clean up Qdrant vectors we just wrote
            for entry in pending_entries:
                if entry["is_new"]:
                    try:
                        delete_paper_vectors(entry["paper"].id, owner_id=owner_id, client=qdrant_client)
                    except Exception:
                        pass
            recheck_query = db.query(Paper).filter(Paper.file_hash.in_(all_hashes))
            if has_paper_owner:
                recheck_query = recheck_query.filter(Paper.owner_id == owner_id)
            recheck_papers = recheck_query.all()
            recheck_ids = [p.id for p in recheck_papers if p.status == "ready"]
            skipped = len(recheck_ids)
            seeded = 0
            total_chunks = int(
                db.query(func.count(Chunk.id))
                .filter(Chunk.paper_id.in_(recheck_ids))
                .scalar()
                or 0
            ) if recheck_ids else 0
        except Exception:
            db.rollback()
            for entry in pending_entries:
                if entry["is_new"]:
                    try:
                        delete_paper_vectors(entry["paper"].id, owner_id=owner_id, client=qdrant_client)
                    except Exception:
                        pass
            raise

    return {
        "seeded": seeded,
        "skipped": skipped,
        "total_papers": seeded + skipped,
        "total_chunks": total_chunks,
    }
