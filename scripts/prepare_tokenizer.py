import argparse

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/z/my-project/data/tinystories.txt")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--out", default="assets/tokenizer.json")
    args = parser.parse_args()

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>"],
        show_progress=True,
    )
    tokenizer.train([args.data], trainer)
    tokenizer.save(args.out)
    print("vocab size:", tokenizer.get_vocab_size())


if __name__ == "__main__":
    main()
