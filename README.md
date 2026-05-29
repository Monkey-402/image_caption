# 基于 BLIP 的图像自动描述生成

## 项目简介 | Project Overview

本项目为深圳大学《人工智能》课程实验三，主要实现基于 **BLIP（Bootstrapping Language-Image Pre-training）** 的图像自动描述生成。项目使用 Hugging Face Transformers 中的 `Salesforce/blip-image-captioning-base` 模型，对输入图片生成英文描述，并使用 `Helsinki-NLP/opus-mt-en-zh` 模型将英文描述翻译为中文。

项目支持单张图片测试和批量图片处理，能够读取 `images` 文件夹中的图片，生成对应的英文 caption 和中文翻译结果，并保存到 `results.txt` 中。

---

## 实验目标 | Objectives

- 了解 Image Captioning 图像描述生成任务的基本流程
- 学习使用 Hugging Face Transformers 加载预训练多模态模型
- 使用 BLIP 模型根据图片内容生成英文描述
- 使用机器翻译模型将英文描述转换为中文
- 完成单张图片可视化展示和多张图片批量处理

---

## 工程结构 | Project Structure

```text
image_cation/
|-- caption.py                         # 单张图片描述生成与结果可视化脚本
|-- batch_caption.py                   # 批量处理 images 文件夹中的图片
|-- results.txt                        # 批量生成的英文描述和中文翻译结果
|-- caption_result.jpg                 # 单张图片测试生成的可视化结果
|-- images/                            # 测试图片文件夹
|   |-- animal.jpg                     # 动物场景图片
|   |-- food.jpg                       # 食物场景图片
|   |-- park.jpg                       # 公园场景图片
|   |-- room.jpg                       # 房间场景图片
|   `-- street.jpg                     # 街道场景图片
|-- 实验三-基于 BLIP 的图像自动描述生成.pdf
`-- README.md
```

---

## 环境准备 | Environment Setup

实验使用 Python 环境运行，主要依赖如下：

```bash
pip install torch transformers pillow matplotlib sentencepiece sacremoses
```

首次运行时会自动下载以下模型：

| 模型 | 用途 |
| --- | --- |
| `Salesforce/blip-image-captioning-base` | 图像描述生成 |
| `Helsinki-NLP/opus-mt-en-zh` | 英文到中文翻译 |

模型下载完成后会缓存在本地，后续运行无需重复下载。

---

## 运行方式 | Usage

### 单张图片测试

运行 `caption.py`：

```bash
python caption.py
```

该脚本会读取指定图片，生成英文描述和中文翻译，并将可视化结果保存为：

```text
caption_result.jpg
```

### 批量图片处理

运行 `batch_caption.py`：

```bash
python batch_caption.py
```

该脚本会依次处理 `images` 文件夹中的图片，并将结果保存到：

```text
results.txt
```

---

## 示例图片与结果 | Example Results

![caption result](caption_result.jpg)

### 批量处理结果

| 图片文件 | 英文描述 | 中文描述 |
| --- | --- | --- |
| `animal.jpg` | a photo of a lion family | 狮子家族的照片 |
| `food.jpg` | a photo of raw beef steaks with rosemary and tomatoes on a wooden cutting board | 木制砧板上有迷迭香和西红柿的生牛排照片 |
| `park.jpg` | a photo of a park bench under a tree | 一张树下公园长椅的照片 |
| `room.jpg` | a photo of a modern living room with a gray armchair and a plant | 一张现代客厅照片，里面有灰色扶手椅和植物 |
| `street.jpg` | a photo of two people riding bikes on a city street | 一张两个人在城市街道上骑自行车的照片 |

---

## 结果分析 | Result Analysis

- 本实验对 `images` 文件夹中的 5 张图片进行了图像描述测试，包括动物、食物、公园、房间和街道等常见场景。
- 从输出结果来看，BLIP 模型能够识别图片中的主要对象。说明模型可以较准确地提取图片主体内容。
- 实验中发现，如果直接生成英文描述，模型有时会连续输出重复的单词，导致句子不自然。加入条件提示词 `a photo of` 后，输出结果更加稳定，基本没有出现重复单词的问题。
- 因此，本工程在批量处理时采用条件描述方式，先生成英文 caption，再使用翻译模型生成中文结果。这样虽然句式比较固定，但准确性和稳定性更好。
- 中文翻译结果整体能够表达英文描述的主要意思，但个别句子仍存在不够自然的问题，说明翻译模型还有一定局限。

---

## 后续改进方向 | Future Work

- 调整生成参数，减少模型自由生成时的重复词问题
- 增加更多不同场景的测试图片，进一步验证模型泛化效果
- 使用更大的 BLIP 模型或其他多模态大模型提升描述质量
- 对中文翻译结果进行后处理，使表达更加自然
- 结合目标检测模型，提升复杂场景中多个对象的描述准确性
