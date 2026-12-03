# 整体的澎湃社论风格控制器规划
包含两个方面：1. 风格控制器的训练（sft）；2. 风格控制器的评估

## 具体步骤
1. 先对1200多篇（具体在/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hlsc02-3a/3A/multimodal/xiaozhiyou/report_gen/pengpai_shelun文件夹下）文本进行逆向生成无风格事实性结构化json草稿，具体可参考‘文风控制技术调研报告.md’。
2. 接下来为我先构建一个初版的benchmark，从1200多篇文章选出质量较高的100篇文章，然后剩下的数据用作训练集。这个bench的输入和训练的输入类似，包含具体的提示词、社论无风格事实结构化json草稿，然后生成带风格特性的澎湃社论文章。具体的评估方式，就是通过具体的rubric，具体参考‘文风控制技术调研报告.md’。
3. 要求训练以及具体的bench的输入instruction，都是“你是一个澎湃网社论编辑，要求你结合提供的无风格结构化文章框架和草稿，编写带风格特性的澎湃社论文章。{json_info}”（直接一句话就可以，或者你可以适当优化一下）。
4. 在构建完benchmark之后，先为我用gpt5.5在这个bench上评测一下，报告一个具体的分数。
5. 接下来为我完成风格控制器的训练，具体利用/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hlsc02-3a/3A/multimodal/xiaozhiyou/LlamaFactory框架，认真了解该框架sft数据格式，然后构建训练集，然后编写训练配置文件，在本地机器上开始训练（4卡GPU H100）


## gpt 5.5 调用方式
参考/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hlsc02-3a/3A/multimodal/huanghai14/data_gen_pipeline/infograph_synth_200k/gen_images.py
`
    HERE = Path(__file__).resolve().parent
    BASE_URL = "https://aigc.sankuai.com/v1/openai/native"
    KEY = "2004071097641320529"
    MODEL = "gpt-5.5"
    IMG_DIR = HERE / "images"
    SIZE = "1536x1024"  # 回退默认 (行内无 size 时)
    VALID_SIZES = {"1024x1024", "1536x1024", "1024x1536"}
`
