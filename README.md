# Astra: Efficient Transformer Architecture and Contrastive Dynamics Learning for Embodied Instruction Following

[![ACL Anthology](https://img.shields.io/badge/ACL%20Anthology-2025.emnlp--main.688-blue.svg)](https://aclanthology.org/2025.emnlp-main.688/)
[![arXiv](https://img.shields.io/badge/arXiv-2408.01147-b31b1b.svg)](https://arxiv.org/abs/2408.01147)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Abstract
Vision-language-action models have gained significant attention for their ability to model multimodal sequences in embodied instruction following tasks. However, most existing models rely on causal attention, which we find suboptimal for processing sequences composed of interleaved segments from different modalities. In this paper, we introduce Astra, a novel Transformer architecture featuring trajectory attention and learnable action queries, designed to efficiently process segmented multimodal trajectories and predict actions for imitation learning. Furthermore, we propose a contrastive dynamics learning objective to enhance the model's understanding of environment dynamics and multimodal alignment, complementing the primary behavior cloning objective. Through extensive experiments on three large-scale robot manipulation benchmarks, Astra demonstrates substantial performance improvements over previous models.

<img src="figures/overview.png" alt="Astra System Overview" width="800">


## Astra Implementation
The `model/trajectory_transformer.py` file implements Astra's core Transformer architecture, a modified Transformer model featuring a custom **trajectory attention** mechanism. This attention type is specifically designed for processing multimodal trajectories in embodied instruction following tasks (EIF), where input sequences consist of interleaved segments from different modalities (prompt instructions, state observations, action queries, and predicted actions).

<img src="figures/intro.png" alt="Astra Architecture Introduction" width="400">

<img src="figures/matrix.png" alt="Trajectory Attention Matrix Visualization" width="800">

**Key Features:**
- **Trajectory Attention**: A specialized attention mechanism optimized for processing multimodal trajectories with interleaved segments from different modalities
- **Segment-Level Decoding Scheme**: Enables efficient decoding of actions at the segment level rather than token-by-token, improving computational efficiency

This approach improves upon standard causal attention by better modeling the structured nature of multimodal robot trajectories, enabling more effective action prediction for imitation learning.

## Contrastive Dynamics Learning

<img src="figures/CDL.png" alt="Contrastive Dynamics Learning Overview" width="800">

Our CDL objective leverages the encoding capabilities of Astra. As illustrated in Figure 4, we create positive samples using a novel action perturbation technique to augment action segments. Negative samples are constructed by mismatching segments with those from other trajectories, thereby violating the environment dynamics. By distinguishing positive samples from negative ones, it learns the correct dynamics, which in turn enhances performance on downstream EIF tasks. Due to the encoding nature of CDL, its implementation simply requires a classification head consisting of a pooling layer followed by a linear layer—a significantly lighter overhead compared to previous decoding-based dynamics learning methods. From another perspective, CDL also serves as a representation learning approach for multimodal alignment, as it requires effectively encoding the multimodal trajectories.


## Citation

```bibtex
@inproceedings{ma-etal-2025-astra,
    title = "Astra: Efficient Transformer Architecture and Contrastive Dynamics Learning for Embodied Instruction Following",
    author = "Ma, Yueen and Chi, DaFeng and Wu, Shiguang and Liu, Yuecheng and Zhuang, Yuzheng and King, Irwin",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    venue = "EMNLP 2025",
    year = "2025",
    url = "https://aclanthology.org/2025.emnlp-main.688/",
    doi = "10.18653/v1/2025.emnlp-main.688"
}
```