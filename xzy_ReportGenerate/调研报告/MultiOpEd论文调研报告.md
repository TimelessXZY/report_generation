# MultiOpEd 论文调研报告

**论文题目**：MULTIOPED: A Corpus of Multi-Perspective News Editorials  
**作者**：Siyi Liu, Sihao Chen, Xander Uyttendaele, Dan Roth（University of Pennsylvania）  
**会议**：NAACL-HLT 2021（*Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*，线上，2021年6月6–11日）  
**页码**：4345–4361  
**DOI / URL**：https://doi.org/10.18653/v1/2021.naacl-main.344  
**PDF**：https://aclanthology.org/2021.naacl-main.344.pdf  
**代码与数据**：http://cogcomp.org/page/publication_view/935 ；GitHub：https://github.com/CogComp/MultiOpEd  
**数据来源网站**：https://www.theperspective.com/perspectives/  
**调研日期**：2026-08-28  
**调研目的**：服务于「真正好的社论/报告应该是什么、如何评测」这一研究方向，梳理该论文对新闻社论论证结构、主旨提炼与评测维度的贡献。

---

## 1. 一句话概括

MultiOpEd 构建了一个**开放域、成对对立的新闻社论语料**：每个争议问题配两篇立场相反的社论，并由人工给出**一句主旨（perspective）**和一段支撑摘要（abstract）。论文认为，社论的论证结构通常是隐含的，识别并抽象出这句主旨，是研究社论论证、立场与跨文对比的关键一步。作为案例，作者用多任务学习把「相关性」和「立场」作为辅助目标，提升主旨句生成质量。

---

## 2. 研究背景与要解决的问题

### 2.1 社论是什么

作者把 news editorial 定义为：报纸编辑部就争议议题发表的、带共识立场的劝说文。它类似议论文：

- 围绕一个**中心论点（thesis）**展开；
- 对议题持明确立场；
- 用大量事实证据支撑。

社论是专业生产的舆论话语，长期被用作情感、意见和论证研究的资源（Wilson & Wiebe, 2003；Yu & Hatzivassiloglou, 2003；Bal & Saint-Dizier, 2009 等）。

本文要解决的问题是：如何用计算方法**识别并比较**社论作者的观点及其支撑论证。

### 2.2 核心困难：论证结构是隐含的

社论很少把「我主张 X」直接写出来。El Baff et al. (2018) 指出，社论常用微妙修辞去**强化或挑战**读者既有立场。例如围绕「封锁是否应继续」的两篇社论，都可能不出现「封锁应该停止」这样的显式句子，但全文论证都围绕这一判断。

因此，传统**抽取式**论证挖掘（从原文中标出 claim / premise）对社论不够用。作者转向**抽象式（abstractive）**主旨发现：用一句话把全文论证压缩成可读的、可比较的 thesis。

### 2.3 他们把这句主旨叫做 Perspective

文中的 **perspective** 不是「角色人设」，而是：

> 在查询（query）语境下，用一句自然语言概括该社论关键论证的陈述。

例如查询为「封锁是否应继续」时，左侧社论的 perspective 可以是 *The lockdown should stop*。两篇社论的 perspective 构成对同一问题的**相反立场回答**。

作者认为，能从社论中抽象出这样的 perspective，才能：

1. 把长文论证压缩成可计算的判断单元；
2. 在同一议题下对比多篇社论；
3. 进一步研究跨文档的论证结构（正反如何对打）。

这一定义沿用 Chen et al. (2019) 的 perspective discovery，并接近论证结论生成（Alshomary et al., 2020），关键差别是：**有自然语言 query 作为话题条件**。

### 2.4 三项贡献

论文自称三点贡献：

1. 提出识别并抽象社论主旨与论证结构的概念框架，并定义一组必要任务；
2. 发布 MultiOpEd 语料，使多项论证相关任务可在同一高质量资源上联合研究；
3. 以主旨句生成为案例，把相关性分类和立场分类作为辅助目标，说明多任务学习有效。

---

## 3. 数据长什么样

数据来自网站 [theperspective.com](https://www.theperspective.com/perspectives/)，经网站 CEO Daniel Ravner 授权用于学术研究。专业写手为每个争议问题挑选两篇来源不同、观点相反的社论，并人工写出一句主旨和一段摘要。采集使用 BeautifulSoup 与 Newspaper3k。

### 3.1 一条样本的结构（论文 Figure 1）

对每个争议查询 \(q\)：

| 字段 | 含义 |
|------|------|
| Query \(q\) | 争议问题，如 *Should the lockdown continue?* |
| Editorial \(e_{pro}, e_{con}\) | 两篇长社论，分别支持 / 反对该问题 |
| Perspective \(p\) | 一句抽象式主旨，概括该社论在 query 语境下的关键论证 |
| Abstract \(a\) | 一段摘要，抽出支撑该主旨的相关论证细节（premises） |

关系可以写成：

```text
争议 Query
    ├─ 社论 A  →  Abstract A  →  Perspective A（正方）
    └─ 社论 B  →  Abstract B  →  Perspective B（反方）
```

两句 perspective 对同一 query 立场相反。

### 3.2 规模与长度（论文 Table 2）

长度以空格分词的 token 计。

| 实例 | 数量 | 平均 token 数 | 最短 | 最长 |
|------|------|---------------|------|------|
| Query | 1,397 | 7.4 | 3 | 15 |
| Perspective | 2,794 | 6.1 | 2 | 10 |
| Abstract | 2,794 | 101.9 | 47 | 160 |
| 全文社论 | 2,584 | 918.6 | 74 | 7,608 |

说明：部分链接失效或重定向无效，故全文社论略少于 2,794。每个 query 配两篇社论、两段 abstract、两句 perspective。Query 覆盖开放域议题，按 The Perspective 与主流媒体分类做成 9 个主题，三名众包标注者 Fleiss’ \(\kappa=0.65\)；43 条无法多数决的标为 other。两篇社论与对应 query 同属一个主题。

### 3.3 相对已有语料的三点差异（论文 Table 1）

论文从三个维度对比 ARAUCARIADB（Reed et al., 2008）、议论文论证标注（Stab & Gurevych, 2014a）、新闻抽取式论证（Eckle-Kohler et al., 2015）、Reddit/Wiki 论证生成（Hua & Wang, 2018）、PERSPECTRUM（Chen et al., 2019）等：

1. **Open domain**：议题不限于政治辩论，覆盖面广。
2. **Cross article**：同一 query 下两篇社论成对、立场相反，可研究**跨文档**论证，而不只是单篇内部结构。
3. **Abstractive**：主旨和摘要是人写的抽象概括，不是从原文抽出的句子。

作者强调：社论中的论证成分往往不显式出现，所以必须用抽象标注，而不是 span 抽取。既有语料大多只研究单篇内部结构；MultiOpEd 的成对对齐使「正反如何对打」成为可研究问题。

---

## 4. 语料诱导出的任务（评测社论时可直接借用）

论文把「自动发现 perspective」拆成一组可操作任务。这比「这篇社论好不好」更可落地。

### 4.1 生成 Abstract

**输入**：全文社论 \(e\) + query \(q\)  
**输出**：一段只保留与 query 相关的论证摘要 \(a\)  
**相近任务**：argument synthesis（El Baff et al., 2019；Hua et al., 2019）

案例实验中作者**没有做这一步**，直接使用金标 abstract。

### 4.2 Perspective Summarization（主案例）

**输入**：abstract \(a\) + query \(q\)  
**输出**：一句主旨 \(p\)  
**相近任务**：argument conclusion generation（Alshomary et al., 2020）  
**差别**：这里的话题以自然语言 query 给出，生成必须对着问题作答。

约束有两条，也是评测维度：

- **Stance**：\(p\) 对 \(q\) 的立场必须与原文社论一致；
- **Relevance**：\(p\) 必须是针对该 query 的相关论证，不能把文中无关细节写成主旨。社论可能包含与 query 不完全相关的内容，主旨却必须对题。

### 4.3 Stance Classification

判断 perspective（或社论）对 query 是支持还是反对（Hasan & Ng, 2013；Bar-Haim et al., 2017）。有了短主旨后，立场分类比从整篇长文推断更可操作。

### 4.4 Relevance Classification

判断 \(p\) 是否构成对 \(q\) 的有效相关论证（Chen et al., 2019；Ein-Dor et al., 2020）。用于检验主旨有没有跑题。

这四项合在一起，论文的隐含主张是：

> 读懂一篇社论，首先要能抽出「对着什么问题、持什么立场、用一句话说什么」；论证细节是为这句主旨服务的。

这对「好社论是什么」很有用：**好社论应能被压缩成一句与议题相关、立场清楚、且忠实于原文论证的 thesis。** 若压缩不出来，往往是主旨散、立场飘或论证与题目脱节。

---

## 5. 数据构建与标注质量

### 5.1 采集

用 BeautifulSoup 与 Newspaper3k 从 The Perspective 抽取 query、社论链接、人工 perspective 与 abstract。写手选择来源不同、观点相反的两篇社论，再写出一句回应 query 的主旨，以及一段支撑论证摘要。

### 5.2 众包设置

Amazon Mechanical Turk 工人须在美国（议题多为美国语境），并具备 Masters 资格。按每 10 条 query 计酬：

| 任务 | 报酬 |
|------|------|
| 代词/隐含指称补全 | $0.75 |
| 主题标注 | $1.00 |
| 立场标注 | $1.25 |

报酬按预估完成时间定。界面含定义、3–6 个示例，并用随机对照组过滤无效标注。细则见论文附录 B。

### 5.3 立场标注

原始网页只保证两篇相反，并不逐条标明 pro/con。

- 两名专家标注每条 perspective 相对 query 的立场，并协商；
- 1,397 条 query 中有 **30 条**是开放题（why/what），无法 yes/no 作答，不标立场、后续立场实验剔除（约占语料 2%）；
- 随机 500 条交给平均 3 名美国 Master 级 MTurk 工人复核：工人间 Fleiss’ \(\kappa=0.81\)，多数决与专家 Cohen’s \(\kappa=0.92\)。

### 5.4 代词补全（Implicit Reference Resolution）

部分主旨依赖 query 才能读懂。例如：

- Query：*Is Trump Right To Criticize Mail-In Voting?*
- 原 perspective：*It’s far too risky for an election*
- 修正后：*Mail-in voting is far too risky for an election*

作者要求 perspective **单独成句也必须是完整论证**。专家修改了 2,794 条中的 **1,301** 条。随机 500 条由三名工人判断「是否改义或引入语法错误」，多数答「否」的比例为 **84%**。语料同时保留修改前后两个版本。

### 5.5 伦理说明

数据经网站授权；众包按任务耗时付费。作者承认：写手虽力求少做主观裁剪，内容生产仍可能带有主观性。工作部分得到 Google Focused Award 与腾讯捐赠支持。

---

## 6. 案例实验：多任务主旨生成

### 6.1 设定

给定 query 与（金标）abstract，生成一句 perspective。除生成损失外，加入两个辅助任务：

- 生成的句子是否与 query **相关**；
- 生成的句子对 query 的 **立场**是否正确。

基座是 **BART-base**（139M，6 层 encoder/decoder，hidden 768）。Query 与 abstract 分别过 encoder-decoder，取 EOS 隐状态拼接后接两个线性层，预测 relevance / stance。优化器用 AdamW，学习率 \(3\times 10^{-5}\)。数据按 70%/10%/20% 划分，训练 6 epoch；12GB GPU 上约不到一小时。

### 6.2 蒸馏式监督

生成句没有金标 stance/relevance。做法类似知识蒸馏（Hinton et al., 2015）：

1. 在 PERSPECTRUM（Chen et al., 2019，约 7,000 条同类 query–perspective）上预训练 BERT 教师模型，再在 MultiOpEd 上微调；
2. 相关性用 BERT-mini（4 层，hidden 256），验证准确率约 **92%**；立场用更大 BERT（8 层，hidden 768），约 **75%**；30 条开放题不参与立场分类训练；
3. 用教师对生成句打软标签，与 BART 线性层预测做 MSE；
4. 总损失：

\[
\mathcal{L} = \mathcal{L}_{\text{SUM}} + \alpha_1 \mathcal{L}_{\text{REL}} + \alpha_2 \mathcal{L}_{\text{STANCE}}
\]

\(\mathcal{L}_{\text{SUM}}\) 为生成句与金标 perspective 的负对数似然。验证集上选用 \(\alpha_1=30\)（只加相关）、\(\alpha_2=1\)（只加立场）、联合时 \(\alpha_1=\alpha_2=1\)。\(\alpha\) 在 0.1–50 间搜索；若相关/立场分数打平，取 ROUGE-2 更高者。三次随机种子平均报告测试集结果。

### 6.3 自动评测（Table 3，三次随机种子平均）

| 模型 | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | 相关正确率 | 立场正确率 |
|------|---------|---------|---------|-----------|------------|------------|
| BART | 28.24 | 11.34 | 26.96 | 88.67 | 91.91 | 72.32 |
| + Rel | 28.35 | 11.51 | 27.12 | 88.69 | 92.98 | 72.68 |
| + Stance | 28.19 | 11.53 | 26.93 | 88.75 | 91.25 | 73.39 |
| + Rel & Stance | **29.18** | **11.92** | **27.94** | 88.74 | **94.64** | **74.29** |

联合两个辅助任务时，ROUGE 与分类正确率最好。BERTScore 几乎打平（约 88.7），说明表层语义相似度拉不开，真正改善的是**对题**和**立场不错**。相关/立场正确率由上述 BERT 教师模型判定，存在「自己评自己」的风险。

细看 Table 3：单独加 Stance 时 ROUGE-1 / ROUGE-L 相对纯 BART 略降，作者文中「两者都提升 ROUGE 与 BERTScore」的表述略宽；真正拉开差距的是联合训练。

### 6.4 人工评测（Table 4）

从测试集随机 100 条，两名标注者对四系统输出排序（允许并列），标准为：

1. Fluency（流畅）
2. Grammatical correctness（语法）
3. **Faithfulness to the arguments in the abstract**（忠实于摘要中的论证）
4. Salience（是否抓住要点）

另标：是否与 query 相关、立场是否正确。四类排序一致度 \(\kappa=0.35\)（偏低）；相关 \(\kappa=0.54\)，立场 \(\kappa=0.70\)。

| 模型 | 平均名次（1 最好） | 被评为第一的比例 | 相关 | 立场 |
|------|-------------------|------------------|------|------|
| BART | 2.09 | 49.50% | 77.00 | 70.50 |
| + Rel | **1.74** | **60.50%** | **87.00** | 70.50 |
| + Stance | 1.78 | 58.50% | 83.00 | **79.50** |
| + Rel & Stance | 1.76 | 59.00% | 82.00 | 69.00 |

要点：

- 单独加相关或立场，人评整体质量都优于纯 BART；
- **两个辅助任务一起加，人评并不更好**，立场正确率甚至下降（69%）；
- 这与自动指标「联合最好」不一致，说明 ROUGE 高 ≠ 人认为主旨更好；
- 纯 BART 已经很强，辅助任务是锦上添花。

### 6.5 定性例子（Table 5–6）

**相关性纠偏**  
Query：*Should Trump accept Democrats’ gov’t spending bill?*  
- BART 生成把摘要里的 *shutdown* 抽出来，脱离问题语境；  
- +Rel 生成 *Trump should accept the GOP budget*，更对着 query（金标是 *This deal is the most achievable compromise*）。

**立场纠偏**  
Query：*Is Apple’s iPhone X technology any good?*  
- BART 生成偏正面（*offers many great opportunities*）；  
- +Stance 生成 *raises many ethical issues*，与原文反对立场及金标 *raises many security concerns* 更一致。

### 6.6 作者自己承认的局限

- 纯 BART 已经很强，辅助任务是锦上添花；
- 案例**假定 abstract 已给定**；若先用模型生成摘要再抽主旨，效果会下降；
- 还可加入论证质量、说服力等辅助任务（Toledo et al., 2019；Carlile et al., 2018），本文未做。

---

## 7. 相关工作在论文中的位置

### 7.1 新闻社论中的论证

从情感意见（Wilson & Wiebe；Yu & Hatzivassiloglou）转到社论内部论证结构与说服效果（Reed et al., 2008；Al Khatib et al., 2016；El Baff et al., 2020），以及社论论证质量与生成（El Baff et al., 2018, 2019）。Kiesel et al. (2015) 曾组织报纸社论论证挖掘共享任务。MultiOpEd 强调：把论证要素当作**对全文的抽象**，并研究要素之间、文档之间的关系。

### 7.2 论证生成

从基于理论的规则合成（Reed et al., 1996；Zukerman et al., 2000），到神经端到端生成（Wang & Ling, 2016；Hua & Wang, 2018；Hua et al., 2019）。Perspective 生成接近结论生成（Alshomary et al., 2020），但 query 作为条件；难点是生成语义必须对 abstract/全文忠实（Habernal et al., 2018 讨论隐含 warrant）。作者用显著性和立场正确性来约束（Bar-Haim et al., 2017, 2020）。多任务思路接近 Guo et al. (2018) 用辅助任务改善摘要。

---

## 8. 对「好社论 / 好报告评测」的直接启发

结合当前「检索证据 → 多角色观点 → 质询裁判 → 写社论」一类系统的需求，可把该文收成下面几条。

### 8.1 好社论应能被压成一句 Perspective

可操作的合格线：

> 给定议题（query），读者或模型应能写出一句：对着问题、立场清楚、单独成句也完整、且能被正文论证支撑的判断。

若系统稿只能列出「政策、人才、应用」三条并列信息，压不成一句带立场的判断，按该文标准就还不是合格社论，只是材料汇编。作者特意做了 1,301 条代词补全，强调主旨必须**脱离原文也能独立成论**。

### 8.2 评测应至少分开四件事

不要用一个 1–5 总分混打：

| 维度 | 该文中的操作化 | 说明 |
|------|----------------|------|
| 主旨是否对题 | Relevance | 人评与 BERT 分类分开做；联合训练时自动分最好、人评未必最好 |
| 立场是否一致 | Stance | 社论体裁的核心；教师模型也只有 75% 准确率，自动打分需谨慎 |
| 是否忠实于论证 | Faithfulness to abstract | 针对**论证**而非只核数字 |
| 是否抓住要点 | Salience | 接近论证力 / 结构 |

人评还加了流畅与语法，那是底线，不是社论质量的主体。

### 8.3 「多视角」在该文里的含义

MultiOpEd 的 multi-perspective **不是**一篇文章里五个专家各说一段，而是：

- **同一争议，两篇专业社论，两个相反主旨**；
- 每篇内部仍是**单一、集中的 thesis**。

生成阶段可以需要异质角色，终稿阶段通常仍应收敛成**一个主判断 + 被认真对待的反驳**。该语料的成对结构，正好可以当「主判断 vs 对立判断」的金标形态。

### 8.4 自动指标与人评会打架

联合相关+立场时 ROUGE 最好，人评却并非最好（最好的是只加 Rel，平均名次 1.74）。对 LLM-as-judge 是提醒：整数四维同分、与过程指标微升，都不足以宣称终稿更好。至少要做人审的 **主旨可复述、立场、忠实、要点** 排序或 Likert。

### 8.5 可落地的下一步（不必复现 BART）

1. **主旨抽取检查**：对系统生成的社论，人工或模型写一句 perspective，看能否写出来、是否唯一、能否独立成句。  
2. **对照阅读**：用 The Perspective / 专业媒体对同一议题的正反社论，练「一句主旨 + 支撑要点」标注。  
3. **改评测协议**：终稿评估增加 relevance、stance、faithfulness、salience；相关性和立场尽量**分项**打，避免一次打四维塌缩。  
4. **谨慎使用 LLM 评委**：该文立场分类教师也只有 75% 准确率；辅助损失过强还会伤人评。人审校准不可省。

---

## 9. 局限（读这篇时要记住）

1. **不是终稿质量 benchmark**：评的是「从摘要生成一句主旨」，不是整篇社论好不好、文风像不像特定报纸。  
2. **摘要是金标**：真实流水线要从全文做起，难度更高；作者明确说用模型摘要会掉点。  
3. **英语、美国争议、The Perspective 编辑标准**：不能直接当中文区域国别报告或特定报纸风格的金标准。  
4. **人评一致性偏低**（整体排序 \(\kappa=0.35\)），说明「主旨质量」本身主观，和 El Baff 的读者立场差异可对照看。  
5. **2018–2021 前后的模型**（BART/BERT），方法部分已过时，**任务定义和评测拆分**仍然有用。  
6. **相关/立场自动正确率由教师 BERT 给出**，与多任务学生共享同一评价器，自动表上的 Rel%/Stance% 可能偏乐观。

---

## 10. 结论

MultiOpEd 的贡献主要是**资源 + 任务定义**，而不是一个新的社论打分公式：

1. 把隐含的社论论证，标注成「query–对立社论对–一句主旨–支撑摘要」；  
2. 说明读懂社论要同时解决：压缩论证、对题、立场正确、跨文对比；  
3. 用案例表明，把相关性和立场作为显式约束，有助于主旨生成，但自动分数不能代替人评。

对当前课题，最有用的不是复现其多任务 BART，而是吸收它的质量观：

> **一篇好的社论，首先应有一句在议题语境下站得住的 perspective；多视角应体现在对立论证被看见，而不是终稿失去单一主旨。**

---

## 参考文献

Liu, S., Chen, S., Uyttendaele, X., & Roth, D. (2021). MultiOpEd: A Corpus of Multi-Perspective News Editorials. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pp. 4345–4361. Association for Computational Linguistics. https://doi.org/10.18653/v1/2021.naacl-main.344

建议顺读：

- El Baff, R., Wachsmuth, H., Al Khatib, K., Stede, M., & Stein, B. (2018). Challenge or Empower: Revisiting Argumentation Quality in a News Editorial Corpus. *CoNLL*.
- Chen, S., Khashabi, D., Yin, W., Callison-Burch, C., & Roth, D. (2019). Seeing Things from a Different Angle: Discovering Diverse Perspectives about Claims. *NAACL*.
- Alshomary, M., Syed, S., Potthast, M., & Wachsmuth, H. (2020). Target Inference in Argument Conclusion Generation. *ACL*.
- Wachsmuth, H., Naderi, N., Hou, Y., et al. (2017). Computational Argumentation Quality Assessment in Natural Language. *EACL*.
- Bar-Haim, R., Eden, L., Friedman, R., Kantor, Y., Lahav, D., & Slonim, N. (2020). From Arguments to Key Points: Towards Automatic Argument Summarization. *ACL*.
- Toledo, A., Gretz, S., Cohen-Karlik, E., et al. (2019). Automatic Argument Quality Assessment: New Datasets and Methods. *EMNLP-IJCNLP*.
