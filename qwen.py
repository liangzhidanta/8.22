import torch
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, TextStreamer
from qwen_vl_utils import process_vision_info
# default processer
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
streamer = TextStreamer(processor, skip_special_tokens=True, clean_up_tokenization_spaces=True)
# default: Load the model on the available device(s)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct", dtype="bfloat16", device_map="cpu"
)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "image_224.png",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

# Preparation for inference
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)
inputs = inputs.to("cpu")

# 流式生成（核心修改）
print("Streaming output:")
generated_ids = model.generate(
    **inputs,
    max_new_tokens=32,
    streamer=streamer,  # 使用流式输出器
    do_sample=True,
    temperature=0.5
)
