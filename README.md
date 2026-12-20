# 答案放在第几段，真的重要吗？

读完 [Lost in the Middle](https://github.com/nelson-liu/lost-in-the-middle) 后，我拿 Qwen2.5-1.5B-Instruct 试了一下。每道题给十段材料，把含答案的那段挪到第 1、3、5、8、10 位，其他九段的先后顺序不变。

我原以为开头先问一遍会有帮助。跑完 100 题才发现，它只在第一段占了便宜。

| 问法 | 第 1 段 | 第 3 段 | 第 5 段 | 第 8 段 | 第 10 段 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 只在最后问 | 52% | 50% | 48% | 46% | 48% |
| 开头和最后各问一次 | 66% | 42% | 37% | 34% | 38% |

表里是回答包含标注答案的比例。模型有时会写很长的解释，所以也算了整条回答完全匹配的比例。

## 想看结果

不用显卡。装好 numpy 和 pandas，在这里运行 `python paired.py` 就行。它读的是 [scores.csv](scores.csv)，一共 1,200 行，只保留原始行号、实验条件、输入长度和两种评分。每题还有闭卷和只给正确段落两个对照。

## 想自己跑一遍

把 [position_qa.ipynb](position_qa.ipynb) 导入 Kaggle，打开 GPU 和 Internet。默认先试 10 题，确认没问题后把最后一格的 N 改成 100，再运行这一格。前 10 题会复用。结果在 `/kaggle/working/qwen_results`，关闭会话前记得保存。

本机也能跑。建议用 Python 3.11 或 3.12，先按显卡环境安装 PyTorch，再执行

```bash
python -m pip install -r requirements.txt
python position_qa.py --n 10
python position_qa.py --n 100
python verify_results.py
python paired.py qwen_results/predictions.csv
```

- `control.py` 用课程和教室号做对照，看看把中间六段拿掉会发生什么。
- `smoke_test.py` 用随机小模型检查生成和续跑，不下载权重。
- `verify_results.py` 需要完整跑完 100 题，逐条检查原始回答和评分。

问题来自[论文作者的十段数据](https://github.com/nelson-liu/lost-in-the-middle/tree/main/qa_data/10_total_documents)，模型在 [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。已有本地文件可设置 QA_DATA 和 QA_MODEL。本次用 Kaggle Tesla T4、PyTorch 2.11.0+cu130、Transformers 5.20.2、随机种子 42。没有锁定模型提交版本，换环境后数字可能略有不同。
