# M5　学习率与位置编码

陈凯华　525033910030　代码版本 `81c5e8219b32da334a9f3b43e36253cf9a7fe34a`

## 假设与计划

较小的峰值学习率可能让更新更平稳，也可能使固定步数内的收敛变慢。去掉 RoPE 后，模型仍有因果掩码，但失去显式的相对距离信息，预计验证损失上升。两组对照共用基线，以相同训练量下的最终验证损失为主指标。

## 实现与版本

相对[基线](../configs/m5_baseline.json)，第一组仅将[峰值学习率](../configs/m5_lr_0005.json)从 0.001 降到 0.0005，第二组仅[关闭 RoPE](../configs/m5_no_rope.json)。M5 的 5 项测试均通过，覆盖四种模型开关的有限梯度和未完成训练的识别。

三组使用同一份 TinyStories，数据和分词器指纹前 16 位分别为 `8e8bdaf187db6165`、`e589ad577021a585`。RTX 5060 Laptop GPU，FP32，种子 42。4 层、8 头，隐藏维度 256，FFN 维度 704，保留 RMSNorm 和 SwiGLU。

AdamW 预热 100 步后余弦衰减至 0.0001。每步 8 × 4 × 256 个 token，共 5,000 步。每 100 步在验证集前 64 批各取 8 条长 256 的非重叠窗口，共 131,072 个 token。

## 配置与结果

| 运行 | 改动 | 参数量 | 训练 token 数 | 时间（秒） | 验证损失 | token/s | 峰值显存（MiB） |
|---|---|---:|---:|---:|---:|---:|---:|
| 基线 | 默认 | 8,333,568 | 40,960,000 | 817.05 | 1.8583 | 50,132 | 869.74 |
| 降低学习率 | 峰值减半 | 8,333,568 | 40,960,000 | 817.88 | 1.9983 | 50,081 | 869.74 |
| NoPE | 关闭 RoPE | 8,333,568 | 40,960,000 | 851.33 | 2.0045 | 48,113 | 868.66 |

三次完整训练累计 2,486.25 秒，峰值显存按 PyTorch 分配量统计。现有 M5 日志中没有失败或提前停止的运行。独立测速未计入训练耗时。

![按训练量比较验证损失](report_assets/token_graph.png)

![按实际耗时比较验证损失](report_assets/time_graph.png)

## 生成比较

三组输入均为 `Once upon a time`，温度 0.8，top-p 0.9，种子 42，最多生成 128 个新 token。以下保留原始截断位置。

**基线**

> Once upon a time, there was a big, pretty ball. The ball was very fit and lived in a small house with a little girl named Lily. Lily loved to play with her ball and run around the house.
>
> One day, Lily's ball rolled into the house. She was very happy and started to play with it. But then, something unexpected happened. A big wind came and blew the ball into a little bird. The bird saw the ball and wanted to play too.
>
> Lily wanted to play with the ball. She put the ball in her pocket and ran to the bird. The bird started to play with the ball. Lily and the

**降低学习率**

> Once upon a time, there was a boy named Tom. Tom had a big smile on his face. He loved to wear it every day.
>
> One day, Tom went to the park with his mom. He saw a boy named Tim. Tim was sad because he lost his toy. Tom wanted to help Tim, so he said, "Don't worry, Tom. I will help you find your toy."
>
> Tim walked around the park to find his toy. He looked under his bed, in the park, and behind the trees. Tom was very happy to be home. He said, "Thank you, Tom!"
>
> But then, something unexpected

**NoPE**

> Once upon a time, there was a big, heavy barrel. The barrel was very hot. It was sad because it was all alone. One day, a little boy named Tim came to the barrel. He saw the barrel and wanted to help him.
>
> Tim said, "I can help you, please help me reach the barrel." He tried to reach the barrel, but it was too heavy. The barrel did not fit. The barrel started to move and move. Tim was sad.
>
> Then, something unexpected happened. The barrel turned into a big, shiny ball! Tim was very happy. He picked up the barrel and took it back to his

基线围绕 Lily 和球展开，但用 “very fit” 形容球较生硬。降低学习率后，Tom 安慰 Tim 时叫了自己的名字。NoPE 反复提到 barrel，桶变成球后又被称作桶。

## 解释与局限

- 降低学习率后，第 100 步验证损失落后 0.7599，最后差距缩至 0.1400。较小步长下前期收敛较慢，延长训练能否追上尚待验证。
- NoPE 的验证损失增加 0.1461，与预期一致。掩码限制可见范围，RoPE 还把相对距离引入注意力分数。去掉旋转表后参数量相同，因为旋转表无需训练。
- 每组只用一个种子，设备负载也会影响耗时。下一步固定训练量，换多个种子重复两组对照，比较损失差值的均值和波动。


## 探索性实验：Tokenizer 编码加速

### 优化方法

将训练和编码时的 BPE 序列由字节串改为整数 ID。训练按相邻 ID 对计数，频次相同时依次选择左 ID、右 ID 较小的候选。每轮选定合并规则后，将两个词条的字节串拼接并登记到词表。编码时按合并优先级查表替换 ID，并缓存预分词片段对应的 ID 序列。

### 实验设置

从 TinyStories 训练文件开头截取约 250 MiB，保留完整故事边界。两版分别采用增量 BPE 和 10000 的目标词表大小训练，再用各自的词表逐篇编码同一份文本。计时包含预分词与编码，排除文本读取和模型加载。

### 实验结果与结论

| 指标 | 原版 | 优化版 |
|---|---:|---:|
| 编码耗时（秒） | 427.178 | 47.625 |
| 吞吐量（token/s） | 149,087 | 1,337,253 |
| 输出 token 数 | 63,686,548 | 63,686,550 |

新版编码耗时减少 88.9%，加速约 8.97 倍。两版输出 token 总数相差 2 个。本次结果反映整体编码性能，ID 合并、片段缓存与平局规则变化各自的影响尚未单独测量。

优化代码位于仓库的 `plus` 文件夹，数据准备、训练及计时命令见 [plus/readme.md](../plus/readme.md)。
