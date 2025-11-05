#!/usr/bin/env python3
"""
BPE Tokenizer 训练脚本

这个脚本会：
1. 读取一个大型原始文本文件。
2. 使用 Byte-Pair Encoding (BPE) 算法训练一个新的分词器。
3. 生成 vocab.json 和 merges.txt 文件。
"""

import os
import regex as re
import json
import multiprocessing as mp
import time
import cProfile
import pstats
import io
import argparse
from collections import defaultdict
from functools import partial
from typing import Any, BinaryIO
from cs336_basics.bpe_tokenizer import MyBpeTokenizer

# --- 在这里定义 BPE 训练所需的 CONFIG ---
CONFIG = {
    'enable_profiling': False,  # 设为 False 来禁用性能分析
    'profile_stats_count': 10
}



def get_tokenizer(
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
) -> Any:


    return MyBpeTokenizer(vocab, merges, special_tokens)


def process_chunk(chunk_data, special_tokens, PAT):
    """Process a single chunk of data and return its token frequencies."""
    start, end, file_path = chunk_data
    with open(file_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

    # Create regex pattern for special tokens
    special_tokens_pattern = "|".join(
        re.escape(token) for token in special_tokens)

    # Split the chunk by special tokens
    segments = re.split(f"({special_tokens_pattern})", chunk)

    # Count token frequencies
    token_freq = {}
    special_token_bytes = {token.encode('utf-8') for token in special_tokens}
    # print("segments length: ", len(segments))
    # Process each segment
    for segment in segments:
        # Skip empty segments
        if not segment:
            continue

        # If the segment is a special token, skip it
        if segment in special_tokens:
            continue

        # Run pre-tokenization on segment
        matches = re.finditer(PAT, segment)

        for match_token in matches:
            token = match_token.group(0)
            token_bytes = token.encode('utf-8')
            if token_bytes in special_token_bytes:
                continue
            token_tuple = tuple(bytes([b]) for b in token_bytes)
            token_freq[token_tuple] = token_freq.get(token_tuple, 0) + 1

    return token_freq


def run_train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # Create a Profile object if profiling is enabled
    profiler = cProfile.Profile() if CONFIG['enable_profiling'] else None

    # Start profiling if enabled
    if profiler:
        profiler.enable()

    try:
        start_time = time.time()
        print(f"Starting BPE training at: {start_time:.3f}")

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        # construct Vocabulary
        vocab = {}
        # Add bytes 0-255 to vocabulary
        for i in range(256):
            vocab[i] = bytes([i])

        # Add special tokens to vocabulary starting from ID 256
        current_id = 256
        for token in special_tokens:
            vocab[current_id] = token.encode('utf-8')
            current_id += 1

        print(
            f"Vocabulary initialized at: {time.time():.3f} (elapsed: {time.time() - start_time:.3f}s)")

        # Get boundaries first
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(
                f, mp.cpu_count(), "<|endoftext|>".encode("utf-8"))
            # Prepare chunk data for multiprocessing
            chunk_data = [(start, end, str(input_path))
                          for start, end in zip(boundaries[:-1], boundaries[1:])]

            # Create a partial function with fixed arguments
            process_chunk_partial = partial(
                process_chunk,
                special_tokens=special_tokens,
                PAT=PAT
            )

            # Use multiprocessing to process chunks in parallel
            with mp.Pool() as pool:
                chunk_freqs = pool.map(process_chunk_partial, chunk_data)

            print(
                f"Chunk processing completed at: {time.time():.3f} (elapsed: {time.time() - start_time:.3f}s)")

            # Merge token frequencies from all chunks
            token_freq = defaultdict(int)
            for chunk_freq in chunk_freqs:
                # ！！！！ 修正：将 itemFs() 改为 items() ！！！！
                for token, freq in chunk_freq.items():
                    token_freq[token] += freq

            print(
                f"Token frequency merging completed at: {time.time():.3f} (elapsed: {time.time() - start_time:.3f}s)")

            # Initialize pair frequency cache and pair-to-tokens mapping
            pair_freq_cache = {}
            # Maps each pair to list of (token_seq, freq) tuples that contain it
            pair_to_tokens = {}
            # Initial count of all adjacent pairs
            for token, freq in token_freq.items():
                for i in range(len(token) - 1):
                    pair = (token[i], token[i + 1])
                    pair_freq_cache[pair] = pair_freq_cache.get(pair, 0) + freq
                    # Track which tokens contain this pair
                    if pair not in pair_to_tokens:
                        pair_to_tokens[pair] = []
                    pair_to_tokens[pair].append((token, freq))

            # Perform merges until vocabulary size is reached
            print(f"Starting merge process at: {time.time():.3f}")
            all_merges = []
            merge_start_time = time.time()
            while len(vocab) < vocab_size:
                if len(vocab) % 1000 == 0:
                    elapsed_time = time.time() - merge_start_time
                    print(
                        f"Vocab size: {len(vocab)}, Elapsed time: {elapsed_time:.2f}s")

                # 注意：你提供的 perform_merge 实现（复制字典）性能可能较低
                token_freq, vocab, current_id, merges, pair_freq_cache, pair_to_tokens = perform_merge(
                    token_freq, vocab, current_id, pair_freq_cache, pair_to_tokens)

                if not merges:  # If no more merges possible
                    print("No more merges possible. Stopping.")
                    break
                all_merges.extend(merges)

        print(f"Training complete. Final vocab size: {len(vocab)}")
        return vocab, all_merges

    finally:
        # Stop profiling and print stats if enabled
        if profiler:
            profiler.disable()
            s = io.StringIO()
            ps = pstats.Stats(profiler, stream=s).sort_stats(
                pstats.SortKey.CUMULATIVE)
            ps.print_stats(CONFIG['profile_stats_count'])
            print("\nPerformance Profile:")
            print(s.getvalue())


def perform_merge(
        token_freq: dict[tuple[bytes, ...], int],
        vocab: dict[int, bytes],
        current_id: int,
        pair_freq_cache: dict[tuple[bytes, bytes], int],
        pair_to_tokens: dict[tuple[bytes, bytes],
        list[tuple[tuple[bytes, ...], int]]]
) -> tuple[
    dict[tuple[bytes, ...], int], dict[int, bytes], int, list[tuple[bytes, bytes]], dict[tuple[bytes, bytes], int],
    dict[tuple[bytes, bytes], list[tuple[tuple[bytes, ...], int]]]]:
    if not pair_freq_cache:
        return token_freq, vocab, current_id, [], pair_freq_cache, pair_to_tokens

    # Find the most frequent pair
    most_freq_pair = max(pair_freq_cache.items(), key=lambda x: (x[1], x[0]))
    merges = [most_freq_pair[0]]
    first_token, second_token = most_freq_pair[0]

    # Add the merged token to vocabulary
    merged_token = first_token + second_token
    vocab[current_id] = merged_token
    current_id += 1

    # Update token frequencies and pair frequencies
    new_token_freq = token_freq.copy()
    new_pair_freq_cache = pair_freq_cache.copy()
    new_pair_to_tokens = pair_to_tokens.copy()

    # Remove the frequency of the merged pair
    if most_freq_pair[0] in new_pair_freq_cache:
        del new_pair_freq_cache[most_freq_pair[0]]

    # Only process token sequences that contain the target pair
    target_pair = most_freq_pair[0]
    if target_pair not in pair_to_tokens:
        return new_token_freq, vocab, current_id, merges, new_pair_freq_cache, new_pair_to_tokens

    # Process only the token sequences that contain the target pair
    # (使用 set 来避免重复处理相同的 token_seq)
    sequences_to_process = set(pair_to_tokens[target_pair])

    for token_seq, freq in sequences_to_process:
        if token_seq not in new_token_freq:
            continue  # Skip if already processed or removed (e.g., from a previous iteration in this same merge step)

        # 这里的 freq 应该是在 pair_to_tokens 映射中存储的原始 freq
        # 我们需要从 new_token_freq 获取 *当前* 的 freq
        current_freq = new_token_freq.get(token_seq, 0)
        if current_freq == 0:
            continue

        new_seq = []
        i = 0
        while i < len(token_seq):
            if i < len(token_seq) - 1 and token_seq[i] == first_token and token_seq[i + 1] == second_token:
                # Update pair frequencies for the new token
                if i > 0:
                    # Handle the pair before the merge
                    prev_token = token_seq[i - 1]
                    # Remove old pair frequency
                    old_prev_pair = (prev_token, first_token)
                    if old_prev_pair in new_pair_freq_cache:
                        new_pair_freq_cache[old_prev_pair] -= current_freq
                        if new_pair_freq_cache[old_prev_pair] <= 0:
                            if old_prev_pair in new_pair_freq_cache:
                                del new_pair_freq_cache[old_prev_pair]
                    # Add new pair frequency
                    new_prev_pair = (prev_token, merged_token)
                    new_pair_freq_cache[new_prev_pair] = new_pair_freq_cache.get(
                        new_prev_pair, 0) + current_freq

                if i < len(token_seq) - 2:
                    # Handle the pair after the merge
                    next_token = token_seq[i + 2]
                    # Remove old pair frequency
                    old_next_pair = (second_token, next_token)
                    if old_next_pair in new_pair_freq_cache:
                        new_pair_freq_cache[old_next_pair] -= current_freq
                        if new_pair_freq_cache[old_next_pair] <= 0:
                            if old_next_pair in new_pair_freq_cache:
                                del new_pair_freq_cache[old_next_pair]
                    # Add new pair frequency
                    new_next_pair = (merged_token, next_token)
                    new_pair_freq_cache[new_next_pair] = new_pair_freq_cache.get(
                        new_next_pair, 0) + current_freq

                new_seq.append(merged_token)
                i += 2
            else:
                new_seq.append(token_seq[i])
                i += 1

        # Update token frequency
        new_seq = tuple(new_seq)
        # Remove old token frequency
        if token_seq in new_token_freq:
            del new_token_freq[token_seq]

        # Add new token frequency
        new_token_freq[new_seq] = new_token_freq.get(new_seq, 0) + current_freq

        # Update pair_to_tokens mapping for the new sequence
        for i in range(len(new_seq) - 1):
            pair = (new_seq[i], new_seq[i + 1])
            if pair not in new_pair_to_tokens:
                new_pair_to_tokens[pair] = []
            # 存储 (new_seq, current_freq)
            new_pair_to_tokens[pair].append((new_seq, current_freq))

    # 清理旧的 pair_to_tokens 条目
    # (注意：这个实现中没有高效地清理 pair_to_tokens，它可能会变得非常大)
    del new_pair_to_tokens[target_pair]  # 移除已处理的 pair

    return new_token_freq, vocab, current_id, merges, new_pair_freq_cache, new_pair_to_tokens


def find_chunk_boundaries(
        file: BinaryIO,
        desired_num_chunks: int,
        split_special_token: bytes
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), (
        "Must represent special token as a bytestring"
    )

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if file_size == 0:
        return [0, 0]

    chunk_size = file_size // desired_num_chunks
    if chunk_size == 0:
        desired_num_chunks = 1
        chunk_size = file_size

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks)]
    chunk_boundaries.append(file_size)  # 总是包含文件末尾

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time
    chunk_boundaries_len = len(chunk_boundaries) - 1

    adjusted_boundaries = [0]  # 总是从 0 开始

    for bi in range(1, chunk_boundaries_len):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess

        read_position = initial_position

        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                adjusted_boundaries.append(file_size)
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                # 找到边界
                boundary = read_position + found_at
                adjusted_boundaries.append(boundary)
                break

            read_position += mini_chunk_size
            if read_position >= file_size:
                # 如果搜索位置超出了文件大小（但文件未结束？）
                adjusted_boundaries.append(file_size)
                break

    if chunk_boundaries[-1] not in adjusted_boundaries:
        adjusted_boundaries.append(file_size)

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(adjusted_boundaries))



def save_tokenizer_files(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_path: str,
    merges_path: str,
) -> None:
    """
    始终写 UTF-8：
    - vocab.json: {str(int): str}，其中 value 由 bytes.decode('latin-1') 得到
    - merges.txt: 每行两个以空格分隔的“字符串 token”，由 bytes.decode('latin-1') 得到
    """
    import json

    # 1) 写 vocab.json（UTF-8）
    vocab_json_obj = {str(tok_id): tok_bytes.decode("latin-1") for tok_id, tok_bytes in vocab.items()}
    with open(vocab_path, "w", encoding="utf-8", newline="\n") as f:
        # ensure_ascii=True -> 所有非 ASCII 会被 \uXXXX 转义，跨平台最稳
        json.dump(vocab_json_obj, f, ensure_ascii=True, indent=2)

    # 2) 写 merges.txt（UTF-8）
    with open(merges_path, "w", encoding="utf-8", newline="\n") as f:
        # 可选：与常见实现兼容
        f.write("#version: 0.2\n")
        for a_bytes, b_bytes in merges:
            a = a_bytes.decode("latin-1")
            b = b_bytes.decode("latin-1")
            f.write(f"{a} {b}\n")




def main():
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer from a text file.")
    parser.add_argument("--input", type=str, default="data/TinyStoriesV2-GPT4-valid.txt",
                        help="Path to the input text file for training.")
    parser.add_argument("--vocab_out", type=str, default="vocab.json",
                        help="Path to save the output vocab.json file.")
    parser.add_argument("--merges_out", type=str, default="merges.txt",
                        help="Path to save the output merges.txt file.")
    parser.add_argument("--vocab_size", type=int, default=50257,
                        help="Total desired vocabulary size (e.g., 50257 for GPT-2).")
    parser.add_argument("--special_tokens", type=str, nargs='*', default=["<|endoftext|>"],
                        help="List of special tokens to include.")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"错误: 训练输入文件未找到: {args.input}")
        print("请确保你有一个用于训练的原始 .txt 文件，并使用 --input 指定路径。")
        return

    print(f"Starting BPE training...")
    print(f"Input file: {args.input}")
    print(f"Target vocab size: {args.vocab_size}")
    print(f"Special tokens: {args.special_tokens}")

    # 运行主训练函数
    vocab, all_merges = run_train_bpe(
        input_path=args.input,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens
    )

    print("Training complete. Instantiating tokenizer directly from memory...")

    try:
        # 调用你的函数
        tokenizer = get_tokenizer(vocab, all_merges, args.special_tokens)

        print(f"Successfully instantiated tokenizer: {tokenizer}")


        print("\n--- Testing the new tokenizer instance ---")
        test_text = "Hello world! This is a test. <|endoftext|>"
        encoded_ids = tokenizer.encode(test_text)
        print(f"Encoded '{test_text}': {encoded_ids}")

        decoded_text = tokenizer.decode(encoded_ids)
        print(f"Decoded {encoded_ids}: '{decoded_text}'")
        print("-------------------------------------------\n")

    except ImportError as e:
        print(f"Warning: Could not import MyBpeTokenizer for immediate testing. {e}")
        print(
            "Please ensure 'bpe_tokenizer.py' is accessible in your PYTHONPATH (e.g., as 'cs336_basics.bpe_tokenizer').")
    except Exception as e:
        print(f"An error occurred while trying to use get_tokenizer: {e}")


    # 保存结果
    save_tokenizer_files(vocab, all_merges, args.vocab_out, args.merges_out)


if __name__ == "__main__":
    main()