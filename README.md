# report_generation

基于多智能体协作与文风适配的社论辅助写作工具（毕业论文项目）。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| `xzy_ReportGenerate/` | 应用系统：Web 界面、检索、观点生成、专家审阅和社论写作流程 |
| `report_gen/` | 算法研究：文风训练、观点生成实验、专家反馈记忆、评测集与研究文档 |

两部分并列保存。应用配置与运行说明见 `xzy_ReportGenerate/README.md`。

## 训练模型下载

[Qwen2.5-7B-Instruct 澎湃社论文风 LoRA v2](https://github.com/TimelessXZY/report_generation/releases/tag/pengpai-lora-v2) 已作为 Release 附件提供，包含最终适配器及完整训练检查点。权重包分为六卷，下载后合并解压；具体步骤见 [模型下载与合并说明](report_gen/models/README.md)。使用时仍需另行准备 Qwen2.5-7B-Instruct 基础模型。

## 算法与实验资料

- `report_gen/benchmark_opinion/`、`report_gen/benchmark_style/`：评测数据、评分标准、标注和结果。
- `report_gen/opinion_gen_exps/`：观点生成方法、公开 baseline、实验配置与结果。
- `report_gen/rsi_writing_agents/`、`report_gen/distill/`：历史算法探索及训练、蒸馏脚本。
- `report_gen/research/docs/`：方法设计、记忆机制、文献调研及实验文档。
- `report_gen/pengpai_shelun/`：研究使用的语料与相关数据。

## 发布说明

这是服务器工程的发布副本；服务器原目录不作修改。依赖安装目录、缓存、运行日志、锁文件、模型权重和本地凭据不纳入 Git。运行前请按实际环境配置路径、模型服务和 API 密钥。

发布副本中，Creative-MAD 的模型配置和 SuperWriter 的注释示例使用认证占位符；观点评测查看器的符号链接改为仓库内相对路径。实验原始哈希清单保留不变，记录的是服务器实验版本。

第三方源码保留原有许可文件，源码及数据的使用条件以各上游项目和原始来源为准：

- [ArgGenBench](https://github.com/bj-jin/ArgGenBench)
- [Creative-MAD](https://github.com/DA2I2-SLM/Creative-MAD)
- [SuperWriter](https://github.com/mozhu621/SuperWriter)
- [HyperAgents](https://github.com/facebookresearch/HyperAgents)
