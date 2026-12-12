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

I'm a master's student in Computer Science at Zhejiang University. I received my bachelor's degree in Computer Engineering from Zhejiang University in 2025. My research interests include large language models, agents, training and inference systems, search and recommendation, distributed learning, and AI safety and privacy. My approach to research begins with observing phenomena, exploring possible explanations, developing theories, and testing their implications to arrive at solutions or methods. I'm always happy to connect with others who share these interests or a similar approach to research.



# 📝 Publications 
(\*: Equal Contribution; ${}^\dagger$: Corresponding Author)

## Strategic Unlearnable Example Portfolios for Accountable Image Privacy
**Yizhou Chen**, Meng Zhang
- ECCVW2026

## Personalized Local Differentially Private Federated Learning with Adaptive Client Sampling
**Yizhou Chen**\*, Wangjie Xu\*, Xincheng Wu\*, Meng Zhang, Bing Luo
-  [[ICASSP2024](https://ieeexplore.ieee.org/abstract/document/10447542)][[Paper](https://github.com/jasonchen505/AdaDPFedAvg/blob/main/icassp2024.pdf)]



# 💻 Internships
- *2025.12 - 2026.05*, Agent Training and Multimodal Inference Intern at Tencent Youtu Lab.
- *2023.06 - 2023.12*, Research Intern at DCD, Zhejiang University.    Advised by Prof. Yin Zhang.

# 🛠️ Open Source {#opensource}

- **NVIDIA NeMo Molt** ([#197](https://github.com/NVIDIA-NeMo/labs-molt/pull/197)): Adapted DAPO and ProRL reward shaping for multi-turn agents.
- **Tencent Hunyuan UniRL** ([#631](https://github.com/Tencent-Hunyuan/UniRL/pull/631)): Fixed vLLM-Omni rollout logprob handling.
- **AgenticArXiv-RL** ([#113](https://github.com/Algorineko/AgenticArXiv-RL/pull/113), [#114](https://github.com/Algorineko/AgenticArXiv-RL/pull/114)): Fixed tool-result scoring and zero-variance reward classification in GRPO.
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
