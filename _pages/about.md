---
permalink: /
title: ""
excerpt: ""
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

{% if site.google_scholar_stats_use_cdn %}
{% assign gsDataBaseUrl = "https://cdn.jsdelivr.net/gh/" | append: site.repository | append: "@" %}
{% else %}
{% assign gsDataBaseUrl = "https://raw.githubusercontent.com/" | append: site.repository | append: "/" %}
{% endif %}
{% assign url = gsDataBaseUrl | append: "google-scholar-stats/gs_data_shieldsio.json" %}

<span class='anchor' id='about-me'></span>

I'm a master's student in Computer Science at Zhejiang University, where I earned my bachelor's degree in Computer Engineering in 2025.

My research interests include AI agents, search and recommendation, AI safety, and infrastructure for training and inference.

I like to start with an observation, consider competing explanations, and develop theories whose predictions I can test. I use what I learn to design new methods. I'm always happy to connect with others who share these interests or this approach to research.

{% comment %}
# 📝 Publications

## Strategic Unlearnable Example Portfolios for Accountable Image Privacy
**Yizhou Chen**, Meng Zhang<br>
[ECCVW 2026](https://fd301.github.io/PFATCV26ECCV/)

## Personalized Local Differentially Private Federated Learning with Adaptive Client Sampling
**Yizhou Chen**\*, Wangjie Xu\*, Xincheng Wu\*, Meng Zhang, Bing Luo<br>
[ICASSP 2024](https://ieeexplore.ieee.org/abstract/document/10447542) · [Paper](https://github.com/jasonchen505/AdaDPFedAvg/blob/main/icassp2024.pdf) · [Code](https://github.com/jasonchen505/AdaDPFedAvg)

<small>* Equal contribution</small>
{% endcomment %}

# ✍️ Research Notes {#research-notes}

{% assign sc_posts = site.posts | where_exp: "post", "post.sc_part != nil" %}
**[Score Centering]({{ '/blog/score-centering/' | relative_url }}){:target="_self"}** · {{ sc_posts.size }} articles in Chinese

I write about how sampling, clipping, and KL regularization change policy gradients in off-policy reinforcement learning for language models.

[All blog posts →]({{ '/blog/' | relative_url }}){:target="_self"}

# 💻 Internships
- *2025.12 - 2026.05*, Agent Training and Multimodal Inference Intern at Tencent Youtu Lab.
- *2023.06 - 2023.12*, Research Intern at DCD, Zhejiang University.    Advised by Prof. Yin Zhang.

# 🛠️ Open Source {#opensource}

- **NVIDIA NeMo Molt** ([#197](https://github.com/NVIDIA-NeMo/labs-molt/pull/197)): Adapted DAPO and ProRL reward shaping for multi-turn agents.
- **Tencent Hunyuan UniRL** ([#631](https://github.com/Tencent-Hunyuan/UniRL/pull/631)): Fixed vLLM-Omni rollout logprob handling.
- **AgenticArXiv-RL** ([#113](https://github.com/Algorineko/AgenticArXiv-RL/pull/113), [#114](https://github.com/Algorineko/AgenticArXiv-RL/pull/114)): Fixed tool-result scoring and zero-variance reward classification in GRPO.
- **ZJU-REAL SDAR** ([#62](https://github.com/ZJU-REAL/SDAR/pull/62), [#63](https://github.com/ZJU-REAL/SDAR/pull/63)): Fixed validation metric bias from uneven batches and varying trajectory lengths.
- **MIT HAN Lab EvolvingInfra** ([#49](https://github.com/mit-han-lab/EvolvingInfra/pull/49)): Made exact replay reproducible by rejecting conflicting token records.

<details>
  <summary style="cursor: pointer;"><strong>More contributions</strong></summary>
  <ul>
    <li><strong>Alibaba InferSim</strong> (<a href="https://github.com/alibaba/InferSim/pull/20">#20</a>)</li>
    <li><strong>vLLM Speculators</strong> (<a href="https://github.com/vllm-project/speculators/pull/1200">#1200</a>)</li>
    <li><strong>NVIDIA NeMo ProRL-Agent-Server</strong> (<a href="https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/pull/58">#58</a>)</li>
    <li><strong>MLC-AI pith-train</strong> (<a href="https://github.com/mlc-ai/pith-train/pull/112">#112</a>)</li>
    <li><strong>REA</strong> (<a href="https://github.com/morluto/rea/pull/2693">#2693</a>)</li>
    <li><strong>penguin-harness</strong> (<a href="https://github.com/Prism-Shadow/penguin-harness/pull/1986">#1986</a>)</li>
  </ul>
</details>
