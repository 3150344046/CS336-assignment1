# Tokenizer 编码加速实验

从仓库根目录在 PowerShell 中执行。原版使用 `tokenizer_lab_code`，优化版使用 `plus.tokenizer_lab_code_plus`。

## 准备语料

将完整的 `TinyStoriesV2-GPT4-train.txt` 放在仓库根目录。截取实验所用的前 262,143,586 字节，结尾是完整故事分隔符。

```powershell
New-Item -ItemType Directory -Force var/test250 | Out-Null
@'
from pathlib import Path

source = Path("TinyStoriesV2-GPT4-train.txt")
target = Path("var/test250/TinyStories-250MiB.txt")
with source.open("rb") as stream:
    data = stream.read(262_143_586)
if len(data) != 262_143_586 or not data.endswith(b"<|endoftext|>"):
    raise ValueError("Unexpected TinyStories source file")
target.write_bytes(data)
'@ | uv run python -
```

## 分别训练

```powershell
$corpus = "var/test250/TinyStories-250MiB.txt"
uv run python -m tokenizer_lab_code.cli train --input $corpus --variant incremental --workers 1 --vocab-size 10000 --output var/test250/tokenizer-original.json
uv run python -m plus.tokenizer_lab_code_plus.cli train --input $corpus --variant incremental --workers 1 --vocab-size 10000 --output var/test250/tokenizer-id.json
```

## 计时编码

```powershell
uv run python -m plus.benchmark original var/test250/tokenizer-original.json $corpus
uv run python -m plus.benchmark plus var/test250/tokenizer-id.json $corpus
```

对比 `encode_seconds`、`tokens` 和 `tokens_per_second`。脚本逐篇计时，计入预分词、BPE 和输出 ID 列表的构建。每次命令重新加载模型，新版在一次运行中跨故事复用片段缓存。
