# M1　BPE 分词器

陈凯华　525033910030　代码版本 `81c5e8219b32da334a9f3b43e36253cf9a7fe34a`

Windows，Python 3.12.16，Intel Core i7-14650HX。运行 `python -m lab_tools.check m1` 通过 49 项，`python -m pytest tokenizer_lab_tests -m lab_b` 通过 9 项。

## 训练与编码

用 [tiny.txt](../tokenizer_lab_data/tiny.txt) 训练，目标和实际词表均为 280。前三轮依次合并 h＋e（10 次）、t＋he（7 次）、a＋n（7 次）。

- `aaa` 有两个相邻的 `aa`，统计时都计入。合并时中间的 a 只能用一次，得到 `(aa, a)`。
- 频次相同时取字节对元组中字典序较大的。编码时优先合并训练排名靠前的字节对。
- 逐字节编码也能还原原文，因此还需核对 token ID 和合并顺序。

用 TinyStories 10K 词表实测：

| 输入 | ID | 解码 |
|---|---|---|
| 你好 | 228, 189, 160, 229, 165, 189 | 你好 |
| 🙂 | 240, 159, 153, 130 | 🙂 |
| `<\|endoftext\|>` | 256 | `<\|endoftext\|>` |

## 增量更新

同一 CPU、单进程、31 种预分词、目标词表 280。交替运行两版，开启 trace，关闭 debug，计时排除读缓存。三次的逐轮合并、词表和合并表均一致。

| 训练耗时（ms） | 第一次 | 第二次 | 第三次 |
|---|---:|---:|---:|
| A 全量统计 | 1.855 | 1.493 | 1.625 |
| B 增量更新 | 1.154 | 0.879 | 1.089 |

B 版只更新含目标字节对的词。小样本耗时很短，加速比容易受系统调度影响。[计时记录](report_assets/compare.json)

## TinyStories 10K

[原始语料](https://huggingface.co/datasets/roneneldan/TinyStories)的 V2-GPT4 训练集共 2,227,753,162 字节，编码后 541,229,347 个 token。B 版合并 9,743 次，目标和实际词表均为 10,000，保存于 `var/full/tokenizer.json`。

- `var/full/counts.json` 的 SHA-256 为 `26c434b26cb1740024e0ab7748eb24a5e211000740979d6b329d9a79ca6bfd68`。
- 4 进程预分词，128 MiB 样本用时 10.22 秒。全量预分词耗时和进程树峰值内存未留存。
- 正式记录中读缓存 0.043 秒，BPE 合并 3.880 秒。独立复测训练命令共 5.05 秒。另一次从缓存训练，用 psutil 读取进程峰值工作集为 123.28 MiB。
- 最长普通词条之一为 ` accomplishment`，含前导空格共 15 字节。英文预分词保留词前空格，后续可与单词合并。
- 验证集前 10 篇共 10,908 字节、2,697 个 token，平均 4.04 字节/token。仅测 TinyStories，未做 OWT 32K 和跨语料对照。
