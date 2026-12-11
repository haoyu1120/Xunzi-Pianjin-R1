# Xunzi-Pianjin-R1（荀子·骈锦）

**面向多重约束古典文体创作的骈文生成大模型**  
*Xunzi-Pianjin-R1: Learning to Compose Multi-Constraint Classical Chinese Parallel Prose*

> **模型权重（ModelScope）：** [wangxianji/Xunzi-Pianjin-R1](https://www.modelscope.cn/models/wangxianji/Xunzi-Pianjin-R1)  
> **项目仓库（GitHub）：** [haoyu1120/Xunzi-Pianjin-R1](https://github.com/haoyu1120/Xunzi-Pianjin-R1)  
> **基础模型：** Qwen3.8-27B  
> **研发团队：** 南京农业大学信息管理学院

## 简介

**Xunzi-Pianjin-R1** 基于 Qwen3.8-27B 构建，是一个专门面向古典骈文创作的大语言模型与推理框架。针对通用大模型写骈文时常见的“字面古雅、格律松散”问题，项目让模型在保持文意连贯的同时，兼顾句式、平仄对仗、句脚黏接与用典四项传统要求。

和句式工整的格律诗不同，骈文不要求通篇押韵，但在句式变化、字位平仄、联间黏接和用典上环环相扣——换一个词入典，往往牵动字数与声调；改一个句脚合黏，又可能打乱联内平仄。为此，我们将传统骈文规则量化为 **PianWenReward** 评价体系（平仄对仗 40 分、句脚黏接 30 分、句式 20 分、用典 10 分），通过“思维链蒸馏＋冷启动 SFT＋GRPO 强化学习”完成模型训练，并结合面向典故与《平水韵》的迭代式检索增强（Agentic RAG）在推理阶段进一步打磨声律与用典。

在 PianWenReward 评测中，**Xunzi-Pianjin-R1** 的综合得分达到 **87.82**，较基座模型 Qwen3.8-27B（**65.33**）大幅提升，超越通用大模型 DeepSeek-V4-Pro（**84.42**）与 DeepSeek-V4.1-Flash（**82.71**），超过人类作品基线（**82.42**），接近千古名篇《滕王阁序》（**90.66**）。

## 主要特点

- **轻量高效微调：** 基于 Qwen3.8-27B，在单张 NVIDIA A800-SXM4-80GB 上通过 4-bit NF4 量化与 LoRA 完成冷启动 SFT 与 GRPO 强化学习。
- **思维链蒸馏与冷启动：** 覆盖 12 个传统骈文大类、78 个主题词，构建 1000 条含 `<think>…</think>` 创作规划与正文的冷启动样本，并在训练集中贴合人类作者的句式分布。
- **PianWenReward 驱动的强化学习：** 将平仄对仗、句脚黏接、句式与用典的综合得分直接作为 GRPO 奖励信号，引导模型在训练中学会平衡各项格律要求。
- **面向声律与用典的 Agentic RAG：** 接入典故知识库与《平水韵》声律库，在写作前查典、成稿后查表核验并局部精修，进一步提升作品的声律准确度与用典质量。

## 使用方法

### 1. 环境准备

建议使用支持 PyTorch 的 GPU 环境，安装基础依赖：

```bash
pip install torch transformers accelerate peft bitsandbytes ms-swift modelscope
```

### 2. 模型加载（ModelScope）

```python
from modelscope import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "wangxianji/Xunzi-Pianjin-R1"
model_dir = snapshot_download(model_id)

tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
).eval()
```

### 3. 骈文生成示例

下面以《雪夜读书》为例。模型训练时采用了包含主题、创作内容、句式、声律、候选典故与输出格式的结构化提示，实际使用时建议按相同格式提供完整要求：

```python
query = """请严格按照下面要求创作一篇骈文：
1. 主题：雪夜读书
2. 创作内容：冬夜大雪，作者拥被坐在灯下读书，窗外风声与雪压竹枝声交错。他读到古人艰难著书处，放下卷册出神，想到自己虽贫寒尚能安心把卷，便提笔在册尾记下心得。
3. 句式：至少使用下面句式：双四、双六、四四、四六、双七、六四。其他句式可自然穿插，使用顺序和位置不限。
4. 声律：依《平水韵》，句内要做到平仄相对，联间要做到句脚黏接。
5. 用典：请从以下二十个候选典故中，选用四个最切合主题与创作内容的典故，自然融入正文。准确运用典意，避免为用典而牵强附会，不使用候选范围以外的典故。
候选典故：白猿公、齐歌、程孔倾盖、范羌归、狗监揄扬、孙康映雪、金蚕、龙城、山神请、三余、口蜜腹剑、鹑野、盗移、鸮灾、曲如钩、潘杨、龙阳泣鱼、闭户、管宁割席、韦编三绝。
6. 输出限制：
- 定稿部分仅输出骈文正文，不含标题、注释或解释
- 保持文意连贯、逻辑统一
- 不得误用典故、混淆史实
- 避免白话入文、辞藻堆砌及生硬对仗
- 正文不得出现句式名称与标注
- 字数控制在 200 字左右"""

messages = [{"role": "user", "content": query}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=8192,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    top_k=20,
)

new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

**生成案例**（`Xunzi-Pianjin-R1`，主题“雪夜读书”）：

> 风回北牖，雪满前庭。拥衾独坐寒窗，映雪长开古帙。炉红兽炭，砚冷寒冰；灯暗残编，窗明积雪。声闻戛戛，似碎玉之敲阶；影乱纷纷，如飞花之入牖。残编屡诵思前哲，冻砚初研忆古人。雪压寒枝有声，灯残古卷；风传夜壑无寐，人静深斋。读至古人著述，神游千载；感其勤苦经营，目断一编。每惜三余，韦编屡绝；甘心闭户，典籍常亲。虽处寒微，犹安素抱；既欣雪夜，更惜灯前。披襟坐久，忽觉春生；展卷忘疲，惟期道进。因题册尾，以记余闻。

该示例的 **PianWenReward** 综合得分为 **92.55 / 100**（平仄对仗 **37.85/40**、黏接 **24.71/30**、句式 **20.00/20**、用典 **10.00/10**）。

### 4. 支持的创作需求

Xunzi-Pianjin-R1 支持在以下维度指定骈文创作要求：

| 约束维度 | 说明 |
| --- | --- |
| 主题与情境 | 覆盖交游赠答、朝廷政务、仕宦陈情、人物品藻、文学学术、山水游观、身世感怀、哀祭追思、礼仪庆典、宗教哲思、史鉴怀古、咏物题画 **12 个大类、78 个代表性主题词** |
| 句式结构 | 参照人类骈文句式分布组合多种传统句式（如双四、双六、四四、四六、四五、双七等），满足指定句式且保持联内对仗字数工整 |
| 平仄对仗 | 依据《平水韵》检查各骈联上下句对应字位的平仄相对 |
| 句脚黏接 | 依据《平水韵》检查复联内部及相邻联间的同平或同仄衔接 |
| 典故应用 | 从 20 个候选典故中甄选切题典故自然入文 |
| 篇幅与格式 | 按指定字数生成连贯骈文正文，不含标题、注释或句式标注 |

## 技术细节

### 1. PianWenReward 评价体系

我们将骈文的传统创作规范量化为 **PianWenReward** 评价体系（满分 100 分），由四项核心指标构成：

| 评价维度 | 满分 | 考察对象与核心规则 |
| --- | :---: | --- |
| **平仄对仗（$S_1$）** | 40 | 骈偶句中，相对应的分句逐字平仄相反 |
| **句脚黏接（$S_2$）** | 30 | 复联内部及相邻联间的同平或同仄衔接 |
| **句式（$S_3$）** | 20 | 满足指定句式，且骈偶句中对仗整齐 |
| **用典（$S_4$）** | 10 | 选择恰当典故正确在文章中使用 |

四项得分相加得到基础分 $B = S_1 + S_2 + S_3 + S_4$；若检测到机械循环重复（$I_{\mathrm{loop}}=1$），总分 $S = (1 - I_{\mathrm{loop}})B$ 置 0；归一化后的 $r = S / 100 \in [0, 1]$ 直接作为 GRPO 强化学习的奖励信号。

### 2. 定向知识蒸馏与多阶段训练

| 阶段 | 方法 | 核心目标 |
| --- | --- | --- |
| Stage 1 | 思维链定向蒸馏与冷启动 SFT | 基于 1000 条六元组结构化指令 $L=(T, B, S, R, A, O)$ 及含 `<think>…</think>` 规划的示范样本，建立文体认知与规划习惯 |
| Stage 2 | 基于 PianWenReward 的 GRPO 强化学习 | 每题采样 $G=4$ 个候选输出，以 PianWenReward 评分计算组内相对优势，引导模型在训练中学会平衡各项格律要求 |
| Stage 3 | 推理期迭代式检索核验（Agentic RAG） | 结合典故知识库与《平水韵》查表核验，在推理阶段完成声律与用典的局部精修 |

冷启动 SFT 与 GRPO 均采用 **4-bit NF4 量化＋LoRA**（$r=16, \alpha=32, \mathrm{dropout}=0.05$，`bfloat16`）。SFT 阶段学习率为 $1\times10^{-4}$、有效批大小 16、训练 3 轮（`max_length=2048`）；GRPO 阶段学习率为 $5\times10^{-6}$、有效批大小 4、每阶段训练 1 轮（`max_length=32768`，`max_completion_length=8196`）。

### 3. 面向声律与用典的迭代式检索增强（Agentic RAG）

当前，检索增强（RAG）已经成为大语言模型在垂直领域应用中不可或缺的一环，但在古典骈文创作场景下，传统的推理前静态检索仍存在明显局限：典故适合在动笔前查阅以辅助立意选材，而《平水韵》的平仄与黏接则高度依赖成稿后的具体用字，仅靠“先查再写”往往难以对症纠偏，普通向量检索也容易在声调判断上引入误差。

为此，我们构建了一套面向古典骈文创作的迭代式检索增强框架（Agentic RAG），接入典故知识库与《平水韵》声律库，在知识检索时机、核验方式与局部修订流程上进行了针对性优化：

1. **查典与起草：** 在写作前先检索候选典故的典源与释义，辅助模型完成构思与初稿；成稿后核对典故使用是否贴切，并对已准确化用的典故加以保留，避免后续修改破坏用典。
2. **黏接核验与修订：** 针对全篇句脚不黏的位置，由模型构思多组自然改写方案，调用《平水韵》查表核验声调并兼顾相邻联的衔接关系，择优完成修订。
3. **平仄精修：** 在保持既有典故与黏接稳定的基础上，对联内平仄失对的字位继续开展“多候选生成—查表核验—择优替换”的局部打磨，进一步提升整篇骈文的声律表现。

## 实验环境

训练与评测所用的主要软硬件环境如下：

| 组件 | 配置 |
| --- | --- |
| 基础模型 | Qwen3.8-27B |
| 训练框架 | ms-swift 4.5.3（配合 TRL 0.29.1 / PEFT 0.20.0 / bitsandbytes 0.50.2） |
| 操作系统 | Ubuntu 22.04.5 LTS |
| CPU | Intel Xeon Gold 6342 @ 2.80 GHz |
| GPU | NVIDIA A800-SXM4-80GB × 1 |
| NVIDIA Driver | 470.57.02 |
| Python | 3.12.13 |
| CUDA（PyTorch 构建版本） | 13.0 |
| PyTorch | 2.13.0+cu130 |
| Transformers | 5.16.1 |

## 评估结果

### 多模型 PianWenReward 客观评测

在统一的结构化提示与 **PianWenReward** 评价体系下，各模型及《骈文类纂》人类基线的评测结果如下（满分 100 分，按总分从高到低排列）：

Ours 两行采用 **Clean Agentic RAG** 配置及 **DS 复核句式**口径：关闭思考使用前 50 题（50/50），开启思考使用全量 200 题（197/200）。

| 模型／配置名称 | Reasoning | 平仄对仗／40 | 黏接／30 | 句式／20 | 用典／10 | 总分／100 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Xunzi-Pianjin-R1（Ours）** | Yes | 34.16 | 27.69 | 17.15 | 8.82 | 87.82 |
| DeepSeek-V4-Pro | Yes | 31.96 | 26.24 | 18.47 | 7.75 | 84.42 |
| deepseek-v4.1-flash | Yes | 30.64 | 23.98 | 18.96 | 9.12 | 82.71 |
| 人类基线（《骈文类纂》） | — | 27.27 | 25.69 | 19.47 | 10.00 | 82.42 |
| **Xunzi-Pianjin-R1（Ours）** | N/A | 32.60 | 25.76 | 12.32 | 8.75 | 79.42 |
| DeepSeek-V4-Pro | N/A | 29.49 | 21.71 | 11.42 | 8.99 | 71.61 |
| deepseek-v4.1-flash | N/A | 29.13 | 20.88 | 12.28 | 8.59 | 70.89 |
| GLM-5.3-Flash | Yes | 28.43 | 20.48 | 10.39 | 7.91 | 67.21 |
| Qwen3.8-27B | Yes | 28.68 | 17.35 | 11.33 | 7.97 | 65.33 |
| Qwen3-14B | Yes | 27.68 | 17.89 | 8.35 | 8.78 | 62.70 |
| Qwen3-14B | N/A | 26.64 | 17.86 | 7.80 | 8.30 | 60.60 |
| GLM-5.3-Flash | N/A | 27.08 | 18.75 | 9.44 | 5.26 | 60.54 |
| Qwen3.8-27B | N/A | 27.08 | 18.36 | 7.10 | 7.03 | 59.56 |
| Qwen2.5-72B-Instruct-128K | N/A | 24.48 | 18.78 | 6.47 | 8.85 | 58.58 |
| Qwen2.5-32B-Instruct | N/A | 25.04 | 17.83 | 6.47 | 8.70 | 58.03 |

## 应用场景

- **古典骈文创作辅助：** 根据指定主题、情境、句式组合与候选典故生成符合传统声律与对偶要求的骈文初稿。
- **数字人文与计算文学：** 支持古典骈文的量化分析、格律评测与可控生成探索。
- **古典文学与声律教学：** 辅助演示四六隔句对、联内平仄相对与跨联句脚黏接等传统骈文规则。
- **古籍与韵书知识资源开发：** 为《平水韵》查表工具、典故知识库结构化利用及古典文学智能体构建提供参考。
- **人机协同修订与创作：** 结合《平水韵》查表与典故检索结果，辅助作者反复推敲与校订。

## 局限性

- **多约束协调与长上下文影响：** 引入外部典故检索与多轮声律修订后，上下文变长有时会分散模型对句式清单的注意力，复杂联间黏接的连续修订在长思考模式下也容易触及长度上限。
- **形式指标与文学审美差异：** PianWenReward 主要衡量声律、句式与用典等可量化规范，作品的意境、神韵与典故妙用仍需结合人工品鉴；《平水韵》中的多音字与历代声律变体也有待进一步细化。

## 开源说明与许可证

本项目代码及模型权重基于 [Apache License 2.0](LICENSE) 许可证开源，支持学术研究、模型推理与二次开发。所涉及的骈文语料、《平水韵》及典故资料遵循各自原始来源的授权与使用规定。

## 致谢

感谢南京农业大学信息管理学院团队成员在骈文语料整理、PianWenReward 规则设计、模型训练与评测工作中的贡献。

本项目使用了 [Qwen](https://github.com/QwenLM/Qwen3)、[DeepSeek](https://github.com/deepseek-ai)、[ms-swift](https://github.com/modelscope/ms-swift)、[TRL](https://github.com/huggingface/trl)、[PEFT](https://github.com/huggingface/peft) 等开源模型与工具，并参考了古典诗词生成项目 [Xunzi-Yayun-R1](https://github.com/Xunzi-LLM-of-Chinese-classics/Xunzi-Yayun-R1)。

## 引用

如果本项目对你的研究或工作有所帮助，欢迎引用：

```bibtex
@misc{xunzi_pianjin_r1,
  title        = {Xunzi-Pianjin-R1: Learning to Compose Multi-Constraint Classical Chinese Parallel Prose},
  author       = {吕昊宇 and 马欣怡 and 任松宝 and 史小漫 and 刘浏},
  howpublished = {\url{https://www.modelscope.cn/models/wangxianji/Xunzi-Pianjin-R1}}
}
```

## 联系方式

如在使用、复现或相关研究中遇到问题，欢迎通过 GitHub Issues 交流反馈。
