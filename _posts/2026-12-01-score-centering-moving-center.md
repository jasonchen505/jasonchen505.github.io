---
title: "Score Centering 的中心动了，梯度一定会变吗？"
date: "2026-12-01 00:00:00 -0800"
sc_part: 9
description: "移动 Score Centering 的中心，什么时候会改变期望梯度？从固定前缀出发，区分中心移动与 EPRO 的动作权重。"
toc: [{"title":"旧回答来自哪儿，中心又移到哪儿？","anchor":"old-rollouts"},{"title":"换中心给每个动作加了同一个向量","anchor":"moving-the-center"},{"title":"回到那 2.3 个百分点","anchor":"epro-results"}]
---
在旧 rollout 上更新模型，中心该留在生成回答的那一刻，还是跟着模型往前走？EPRO 在 Qwen3-4B-Base 上比较了这两种做法。在同一 PPO 门控下，Score Centering（SC）+ PPO gate 与 Transported Score Centering（TSC）+ PPO gate 的七项留出数学评测均分分别为 31.4% 和 33.7%。这 2.3 个百分点有多少能归给移动中心？[EPRO 表 1](https://arxiv.org/html/2611.32810v1#S5.T1)

先固定一个前缀，在同一个旧动作分布上取期望，使用相同的冻结反馈和精确中心，暂时去掉重要性权重和门控。**即使两个中心已经不同，只要该前缀上的平均 advantage 为零，两种期望梯度就完全相同。** 论文的两组还改了动作权重，这一点在第一次更新时就能看出来。

## 旧回答来自哪儿，中心又移到哪儿？ {#old-rollouts}

在这个前缀上，$q$ 是生成回答时的采样分布，$p_0$ 是同一检查点在训练端的分布，$p_\theta$ 是更新后的训练分布。假设词表有限、概率为正，$q$ 和 $p_0$ 在这次比较中固定，不参与求导。对某个 token，如果训练端把它的概率提高了一倍，可以先将它在 $q$ 中的概率也乘以二，再与其他 token 一起归一化。对所有动作这样做，就得到预测策略

$$
r_\theta(a)=
\frac{q(a)\,p_\theta(a)/p_0(a)}
     {\sum_v q(v)\,p_\theta(v)/p_0(v)}.
$$

锚点处 $p_\theta=p_0$，所以 $r_\theta=q$。我在之前的文章里用这个策略族解释 JPC（Jacobian Policy Correction）在采样点的反向规则。EPRO 又用它预测把新权重部署到原采样后端后的分布。代理怎样反传由公式确定，对后端预测得多准则要靠测量。[SC 与 IS](https://jasonchen505.github.io/blog/score-centering-and-importance-sampling/) · [EPRO 式 1–2](https://arxiv.org/html/2611.32810v1#S2.SS2)

记 $s(a)=\nabla_\theta\log p_\theta(a)$，即该 token 对训练参数的 score。普通 SC 减去它在旧行为 $q$ 下的均值。对 $\log r_\theta(a)$ 求导时，分母的对数导数给出另一种中心。

$$
\begin{aligned}
t_{\rm fix}(a)&=s(a)-\mathbb E_q s,\\
t_{\rm move}(a)&=s(a)-\mathbb E_{r_\theta}s
                 =\nabla_\theta\log r_\theta(a).
\end{aligned}
$$

这里固定的是取均值所用的分布 $q$；score 及其均值仍按当前参数重新计算，并不是缓存生成回答时的 score 数值。

## 换中心给每个动作加了同一个向量 {#moving-the-center}

两行相减，和动作有关的 $s(a)$ 消掉了。固定中心的 score 在 $q$ 下均值为零，所以这个差向量等于 $\mathbb E_q[t_{\rm move}]$。如果拿旧动作拟合 $r_\theta$，对数似然正好也沿这个方向上升。

令 $g_i=\mathbb E_q[A\,t_i(a)\mid h]$，$A$ 是反传时冻结的 advantage，期望也包括旧策略随后生成的回答。把与动作无关的差向量提出期望，令 $\bar A_h=\mathbb E_q[A\mid h]$，便得到

$$
g_{\rm move}-g_{\rm fix}
=-\bar A_h\,\nabla_\theta D_{\rm KL}(q\Vert r_\theta).
$$

这是我从两种 score 推出的差值。平均反馈为正时，多出的向量沿着拟合旧行为的方向，平均反馈为负时则反向。GRPO 让同一道题的一组回答具有零平均 advantage，但能走到某个中间前缀的回答可能大多成功，所以这里的 $\bar A_h$ 仍可非零。

例如，旧策略对两个动作各选一半，移动后的代理以 70% 的概率选动作一。以动作一的 log-odds 为参数，固定中心下的两个 score 是 $0.5,-0.5$，移动中心下是 $0.3,-0.7$。若两个动作的反馈分别为 $+1,-1$，两种期望更新都是 $0.5$。若该前缀的反馈是 $2,0$，两动作的反馈差仍是 2，固定中心的更新仍为 $0.5$，移动中心只剩 $0.3$。两种更新都还在提高动作一的概率，但换中心让这一步推得轻了一些。

## 回到那 2.3 个百分点 {#epro-results}

EPRO 还改了每个旧动作的权重。要用 $q$ 的样本估计 $r_\theta$ 下的更新，精确重要性比率应取 $w=r_\theta(a)/q(a)$。此时 $\mathbb E_q[w\,t_{\rm move}]=\mathbb E_{r_\theta}t_{\rm move}=0$。作者公开的 EPRO 代码将截断权重与 SSC 软门控作为冻结系数，乘在已经中心化的 score 外；表中上述两组对照的 PPO 门控则按附录 E 定义。当部分动作被截断或衰减时，剩下的加权 score 均值可以偏离零。[EPRO 更新公式](https://arxiv.org/html/2611.32810v1#S4.SS2) · [作者实现](https://github.com/yibowangnwu/EPRO/blob/1e7f53eed58dc7a3f9bdabe0435453f21f198ce8/epro/transported_sc.py#L160-L171)[^implementation]

再看训练的第一步。TSC 的比率是 $r_{\theta_0}/q=1$，论文中普通 SC 对照的截断前比率却是 $p_0/q$。如果采样端和训练端对同一个 token 给出了不同的概率，两组在中心完全重合时就可能走出不同的一步。表 1 的 2.3 个百分点是中心和权重同时替换后的实测差值，单独移动中心的贡献仍待分离。[EPRO 附录 E 的对照定义](https://arxiv.org/html/2611.32810v1#A5)

要单独检验中心的作用，可以在同一个参数点固定 rollout、advantage、动作权重和门控，只替换中心比较梯度；训练收益再用其余规则相同的消融实验检验。

[^implementation]: EPRO 的 head–tail 实现记录 top-32 行为概率，未记录的 tail 按旧 trainer $p_0$ 的比例补齐，并设有数值下限保护。本文的梯度差与精确 IS 恒等式以完整 $q$ 和精确中心为前提。[EPRO 附录 B](https://arxiv.org/html/2611.32810v1#A2) · [附录 F](https://arxiv.org/html/2611.32810v1#A6)
