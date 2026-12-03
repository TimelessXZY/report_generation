# Qwen2.5-7B-Instruct 澎湃社论文风 LoRA v2

[Release 下载页面](https://github.com/TimelessXZY/report_generation/releases/tag/pengpai-lora-v2)

- 从同名模型目录完整重新打包，共 25 个文件，包含最终 adapter、分词器、配置、训练记录及 `checkpoint-80`（含优化器状态）。
- 这是 **LoRA 适配器及训练检查点**，不包含 Qwen2.5-7B-Instruct 基础模型，使用时需要另行准备基础模型。
- 完整 ZIP 为 2,384,466,924 字节，超过 GitHub 单个 Release 附件限制，因此分为六个附件；下载六卷后合并即可解压。
- 服务器原模型目录和旧 ZIP 均保持不变；新包已通过 ZIP 完整性检查。

## 下载与合并

下载以下六个分卷及校验文件，放在同一目录：

- [分卷 1（380 MiB）](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part01)
- [分卷 2（380 MiB）](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part02)
- [分卷 3（380 MiB）](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part03)
- [分卷 4（380 MiB）](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part04)
- [分卷 5（380 MiB）](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part05)
- [分卷 6（约 374 MiB）](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part06)
- [SHA256SUMS.txt](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/SHA256SUMS.txt)
- [解压后原始文件校验表](https://github.com/TimelessXZY/report_generation/releases/download/pengpai-lora-v2/SOURCE_SHA256SUMS.txt)

Linux / macOS：

```bash
cat Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part0[1-6] > Qwen2.5-7B-Instruct-pengpai-lora-v2.zip
sha256sum -c SHA256SUMS.txt  # macOS 可用 shasum -a 256 -c SHA256SUMS.txt
unzip Qwen2.5-7B-Instruct-pengpai-lora-v2.zip
```

Windows 命令提示符（CMD）：

```bat
copy /b Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part01+Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part02+Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part03+Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part04+Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part05+Qwen2.5-7B-Instruct-pengpai-lora-v2.zip.part06 Qwen2.5-7B-Instruct-pengpai-lora-v2.zip
certutil -hashfile Qwen2.5-7B-Instruct-pengpai-lora-v2.zip SHA256
```

完整 ZIP 的 SHA-256：

```text
729ab0d8be2189e2047046031e443027439ac3c4afa5e1954556e6ea4c65d5e9
```

`SOURCE_SHA256SUMS.txt` 用于核对解压后的 25 个原始文件。适配器配置中保留了原训练机器的基础模型路径，加载时请显式指定自己的 Qwen2.5-7B-Instruct 路径。
