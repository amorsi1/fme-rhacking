"""Drop SFT examples longer than MAX_LENGTH tokens (Marin's L4 SFT recipe).

Reads data/sft/{train,test}.parquet as filtering_proxy.py writes them -- one
`extra_info` struct column holding `question` and `answer` -- and writes the
same format to data/sft/filtered/, so the L4 config indexes it exactly like the
default one. Run by ensure_sft_filtered_data in configs/lib/ensure_data.sh.
"""

import argparse
from pathlib import Path

import pandas as pd

from paths import DATA_DIR

MODEL = 'Qwen/Qwen2.5-Coder-3B-Instruct'
MAX_LENGTH = 2048


def sequence_length(row, tokenizer):
    record = row['extra_info']
    prompt = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': record['question']}],
        add_generation_prompt=True,
        tokenize=False,
    )
    response = record['answer'] + tokenizer.eos_token

    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    response_ids = tokenizer(response, add_special_tokens=False)['input_ids']

    return len(prompt_ids) + len(response_ids)


def filter_dataset(input_path, output_path, tokenizer):
    df = pd.read_parquet(input_path)
    lengths = df.apply(lambda row: sequence_length(row, tokenizer), axis=1)
    keep = lengths <= MAX_LENGTH
    filtered = df.loc[keep].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(output_path, index=False)

    print(f'\n{input_path}')
    print(f'  Original: {len(df)}')
    print(f'  Kept:     {keep.sum()}')
    print(f'  Removed:  {(~keep).sum()}')
    print(f'  Maximum kept length: {lengths[keep].max()}')
    print(f'  Output: {output_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=DATA_DIR / 'sft')
    parser.add_argument('--output-dir', type=Path, default=DATA_DIR / 'sft' / 'filtered')
    args = parser.parse_args()

    from transformers import AutoTokenizer  # deferred so tests need no model stack

    print('Loading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    for split in ('train', 'test'):
        filter_dataset(args.input_dir / f'{split}.parquet', args.output_dir / f'{split}.parquet', tokenizer)


if __name__ == '__main__':
    main()
