# M4　训练、恢复与生成

陈凯华　525033910030　代码版本 `81c5e8219b32da334a9f3b43e36253cf9a7fe34a`

## 实现与排错

[数据加载](../training_lab_code/data.py)负责取样，[训练步骤](../training_lab_code/student.py)负责更新及验证，[采样](../generation_lab_code/sampling.py)负责选取下一 token。

首次 GPU 验证时，`masked_fill` 的分数在 CUDA 上，掩码在 CPU 上。给 `causal_mask` 中两处 `torch.arange` 传入 device 后，40 步调试训练顺利完成，验证损失从 5.9891 降至 3.9363。

## 正确性

M4 单阶段 9 项测试通过，M1～M4 累计 86 项通过。

- 输入 [12, 5, 8]，目标 [5, 8, 21]。同一位置的目标始终是原序列的下一个 token。
- CPU 固定批次训练 100 步，损失从 5.709407 降至 0.000520。
- 连续训练 6 步与第 3 步保存后再恢复 3 步，最终参数最大绝对差为 0。恢复内容包括模型、优化器、步数和随机状态。
- 同样的 4 条序列，整批更新与拆成两批累积梯度，连续两次更新的损失和参数均通过容差检查。

## 短训练

用本地 TinyStories 和 [M4 配置](../configs/m4_pilot.json) 验证完整流程。数据标识前 16 位为 `8e8bdaf187db6165`，10K 分词器指纹前 16 位为 `e589ad577021a585`。

4 层、8 头，隐藏维度 256，FFN 维度 704，FP32，种子 42。每批 8 条、每条 256 个 token，分 4 批累积以控制显存。每批损失除以 4 后反传，最后裁剪梯度、更新一次参数。

500 步共 4,096,000 个 token，耗时 113.85 秒。每 100 步取验证集前 64 批非重叠窗口，共 131,072 个 token。按 token 数加权平均，验证损失从 9.2347 降至 2.7991，最终困惑度 16.43。

![验证损失与更新步数](report_assets/pilot_graph.png)

## 生成

提示词 `Once upon a time`，种子 42，温度 0.8，top-p 0.9，最多续写 64 个 token。

> Once upon a time, there was a big, green wind. The box was very tall and shiny.
>
> One day, the box met a big dog named Max. Max saw a big red ball. He wanted to have the ball. Max thought, "I want to play with it. I am good for you." Max was sad

最后一个位置的 logits 对应下一 token。输入超过 256 个 token 时保留最近 256 个，生成 EOS 即停止。样本中风突然变成箱子，前后缺少衔接。
