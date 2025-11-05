# encode_to_bin.py
import numpy as np
import json
from cs336_basics.bpe_tokenizer import MyBpeTokenizer

vocab_path = "/mnt/c/Users/LidongLi/Desktop/standford-CS336/assignment1-basics-main/vocab.json"
merges_path = "/mnt/c/Users/LidongLi/Desktop/standford-CS336/assignment1-basics-main/merges.txt"
special_tokens = ["<|endoftext|>"]
input_file = "data/TinyStoriesV2-GPT4-valid.txt"     # 原始文本
output_file = "data/tokenized_data.bin"
# ==============================

# 1. 初始化分词器
tokenizer = MyBpeTokenizer.from_files(vocab_path, merges_path, special_tokens=special_tokens)
print("✅ 分词器已加载")

# 2. 读取文本数据
texts = []
with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            texts.append(line)

print(f"📄 共加载 {len(texts)} 条文本")

# 3. 编码所有文本为 token id
all_tokens = []
eos_id = tokenizer.encode("<|endoftext|>")[0]  # 句子分隔符

for text in texts:
    ids = tokenizer.encode(text)
    all_tokens.extend(ids + [eos_id])

# 4. 保存为 .bin 文件
tokens_np = np.array(all_tokens, dtype=np.uint16)
tokens_np.tofile(output_file)

print(f"✅ 已保存 {len(tokens_np)} 个 token 到 {output_file}")
