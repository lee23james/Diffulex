from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from diffulex import Diffulex, SamplingParams


HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
DEFAULT_MODEL_PATH = HF_HOME / "hub/models--apple--DiffuCoder-7B-Instruct/snapshots/4fdd4580064ca5d11808069ce78f88d068753c96"
DEFAULT_LORA_PATH = (
    HF_HOME
    / "hub/models--SJTU-DENG-Lab--D2F_DiffuCoder_Instruct_7B_Lora/snapshots/828e40a96b894e67325c18f58578012a5d33eba6"
)
DEFAULT_PROMPT = "Write a Python function that returns the longest common prefix of a list of strings."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end Diffulex smoke test for D2F DiffuCoder.")
    parser.add_argument("--model-path", default=os.environ.get("DIFFUCODER_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    parser.add_argument("--lora-path", default=os.environ.get("DIFFUCODER_LORA_PATH", str(DEFAULT_LORA_PATH)))
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-nfe", type=int, default=128)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-num-reqs", type=int, default=1)
    parser.add_argument("--max-num-batched-tokens", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--buffer-size", type=int, default=4)
    parser.add_argument("--mask-token-id", type=int, default=151666)
    parser.add_argument("--add-block-threshold", type=float, default=0.9)
    parser.add_argument("--semi-complete-threshold", type=float, default=0.95)
    parser.add_argument("--accept-threshold", type=float, default=0.95)
    parser.add_argument("--attn-impl", choices=["naive", "triton"], default="naive")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=2333)
    parser.add_argument("--use-tqdm", action="store_true")
    return parser.parse_args()


def build_prompt(engine: Diffulex, user_prompt: str) -> str:
    tokenizer = engine.tokenizer
    messages = [{"role": "user", "content": user_prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path).expanduser()
    lora_path = Path(args.lora_path).expanduser()

    if not model_path.is_dir():
        raise FileNotFoundError(f"DiffuCoder model path does not exist: {model_path}")
    if not lora_path.exists():
        raise FileNotFoundError(f"D2F LoRA path does not exist: {lora_path}")

    engine = Diffulex(
        str(model_path),
        model_name="diffucoder",
        decoding_strategy="d2f",
        mask_token_id=args.mask_token_id,
        use_lora=True,
        lora_path=str(lora_path),
        pre_merge_lora=True,
        tensor_parallel_size=args.tensor_parallel_size,
        master_addr=args.master_addr,
        master_port=args.master_port,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_reqs=args.max_num_reqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        block_size=args.block_size,
        buffer_size=args.buffer_size,
        add_block_threshold=args.add_block_threshold,
        semi_complete_threshold=args.semi_complete_threshold,
        accept_threshold=args.accept_threshold,
        enforce_eager=True,
        attn_impl=args.attn_impl,
        enable_torch_compile=False,
    )
    try:
        prompt = build_prompt(engine, args.prompt)
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_nfe=args.max_nfe,
        )
        outputs = engine.generate([prompt], sampling_params, use_tqdm=args.use_tqdm)
        benchmark_outputs = outputs.to_benchmark_format()
        first = benchmark_outputs[0]
        token_ids = first["token_ids"]
        generated_text = engine.tokenizer.decode(token_ids, skip_special_tokens=True)
        special_token_counts = {
            "mask": token_ids.count(int(args.mask_token_id)),
            "pad": token_ids.count(int(getattr(engine.tokenizer, "pad_token_id", -1))),
            "im_end": token_ids.count(151645),
        }
        result = {
            "model_path": str(model_path),
            "lora_path": str(lora_path),
            "prompt": args.prompt,
            "formatted_prompt": prompt,
            "generated_text": generated_text,
            "raw_generated_text": first["text"],
            "full_text": first["full_text"],
            "token_ids": token_ids,
            "special_token_counts": special_token_counts,
            "nfe": first["nfe"],
            "tpf": outputs.tpf,
            "ttft": outputs.ttft,
            "tpot": outputs.tpot,
            "e2e_throughput": outputs.e2e_throughput,
            "prefill_throughput": outputs.prefill_throughput,
            "decode_throughput": outputs.decode_throughput,
            "total_time": outputs.total_time,
            "e2e_total_time": outputs.e2e_total_time,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))

        if args.output_json:
            output_path = Path(args.output_json)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
