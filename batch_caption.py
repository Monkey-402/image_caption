from transformers import BlipForConditionalGeneration, BlipProcessor
from transformers import MarianMTModel, MarianTokenizer
from PIL import Image
import os
import torch


# 一次性加载图像描述模型和翻译模型，后面处理每张图片时重复使用。
print("正在加载模型，请稍候...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
blip.eval()

tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
translator = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
print("模型加载完成。\n")


def generate_caption(image):
    """使用 BLIP 模型为单张图片生成英文描述。"""
    prompt = "a photo of"
    inputs = processor(image, prompt, return_tensors="pt")
    with torch.no_grad():
        output = blip.generate(**inputs, max_new_tokens=50)
    return processor.decode(output[0], skip_special_tokens=True)


def translate(text):
    """使用 MarianMT 模型把英文描述翻译成中文。"""
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    with torch.no_grad():
        output = translator.generate(**inputs)
    return tokenizer.decode(output[0], skip_special_tokens=True)


# 设置图片文件夹和允许处理的图片格式。
img_dir = "images"
results = []
exts = {".jpg", ".jpeg", ".png", ".bmp"}

# 从 images 文件夹中筛选出图片文件，忽略其他类型的文件。
img_files = [
    f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in exts
]

print(f"共找到 {len(img_files)} 张图片，开始处理...\n")

# 逐张读取图片，生成英文描述，再翻译成中文。
for fname in img_files:
    img_path = os.path.join(img_dir, fname)
    image = Image.open(img_path).convert("RGB")

    caption_en = generate_caption(image)
    caption_zh = translate(caption_en)

    print(f"[{fname}]")
    print(f"英文: {caption_en}")
    print(f"中文: {caption_zh}\n")
    results.append((fname, caption_en, caption_zh))

# 把所有图片的识别和翻译结果统一写入文本文件。
with open("results.txt", "w", encoding="utf-8") as f:
    for fname, en, zh in results:
        f.write(f"文件: {fname}\n")
        f.write(f"英文: {en}\n")
        f.write(f"中文: {zh}\n")
        f.write("-" * 40 + "\n")

print("全部完成！结果已保存至 results.txt")
