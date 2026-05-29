from transformers import BlipForConditionalGeneration, BlipProcessor
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
import torch


# 设置 matplotlib 的中文字体，避免图像标题里的中文显示异常。
matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 加载 BLIP 图像描述模型。第一次运行会从网络下载模型，之后会优先读取本地缓存。
print("正在加载 BLIP 模型，请稍候...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
model.eval()
print("模型加载完成。")

# 读取要进行图像描述的图片，并统一转换成 RGB 格式。
img_path = "images/food.jpg"
image = Image.open(img_path).convert("RGB")

# 无提示词生成：让模型直接根据图片内容生成英文描述。
inputs = processor(image, return_tensors="pt")
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=50)
caption_en = processor.decode(output[0], skip_special_tokens=True)
print(f"英文描述: {caption_en}")

# 条件生成：给模型一个开头提示词，让它在提示词基础上继续描述图片。
prompt = "a photo of"
inputs_cond = processor(image, prompt, return_tensors="pt")
with torch.no_grad():
    output_cond = model.generate(**inputs_cond, max_new_tokens=50)
caption_cond = processor.decode(output_cond[0], skip_special_tokens=True)
print(f"条件描述: {caption_cond}")

from transformers import MarianMTModel, MarianTokenizer


# 加载英文翻译成中文的 MarianMT 模型。
print("正在加载翻译模型...")
trans_model_name = "Helsinki-NLP/opus-mt-en-zh"
tokenizer = MarianTokenizer.from_pretrained(trans_model_name)
trans_model = MarianMTModel.from_pretrained(trans_model_name)

# 把条件描述转换成模型输入，再生成中文翻译。
inputs_zh = tokenizer(caption_cond, return_tensors="pt", padding=True)
translated = trans_model.generate(**inputs_zh)
caption_zh = tokenizer.decode(translated[0], skip_special_tokens=True)
print(f"中文翻译: {caption_zh}")

# 显示原图，并把英文描述和中文翻译作为标题保存到结果图片中。
fig, ax = plt.subplots(figsize=(7, 5))
ax.imshow(image)
ax.axis("off")
ax.set_title(
    f"英文: {caption_cond}\n中文: {caption_zh}",
    fontsize=11,
    pad=10,
)
plt.tight_layout()
plt.savefig("caption_result.jpg", dpi=150, bbox_inches="tight")
plt.show()
print("结果已保存至 caption_result.jpg")
