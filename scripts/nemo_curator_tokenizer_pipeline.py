"""NeMo Curator Megatron tokenization pipeline script."""

from nemo_curator.pipeline import Pipeline
from nemo_curator.core.client import RayClient
from nemo_curator.stages.text.io.reader import JsonlReader
from nemo_curator.stages.text.io.writer.megatron_tokenizer import MegatronTokenizerWriter

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="NeMo Curator Megatron tokenization pipeline")
    parser.add_argument(
        "--input-jsonl-dir",
        default="/raid/s3/opengptx/jude/repos/ml_filter/nemo_curator/data/sample",
        help="Directory (or glob) containing input .jsonl files.",
    )
    parser.add_argument(
        "--output-tokenized-dir",
        default="/raid/s3/opengptx/jude/repos/ml_filter/nemo_curator/data/tokenization",
        help="Output directory to write tokenized data.",
    )
    parser.add_argument(
        "--model-identifier",
        default="bert-base-uncased",
        help="Tokenizer model identifier (e.g. HF model name).",
    )
    parser.add_argument(
        "--tokenization-batch-size",
        type=int,
        default=1000,
        help="Batch size for tokenization.",
    )
    parser.add_argument(
        "--append-eod",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append end-of-document token.",
    )
    parser.add_argument(
        "--num-cpus",
        type=int,
        default=8,
        help="CPUs to allocate for Ray.",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="GPUs to allocate for Ray.",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        default=["text", "id"],
        help="JSON fields to read from input.",
    )
    parser.add_argument(
        "--text-field",
        default="text",
        help="JSON field containing the text to tokenize.",
    )

    args = parser.parse_args()

    # Nemo curator sometimes tries to connect to existing ray cluster. To avoid that, we create a RayClient with specific resources.
    ray_client = RayClient(num_cpus=args.num_cpus, num_gpus=args.num_gpus)
    ray_client.start()


    pipeline = Pipeline(
          name="megatron-tokenize",
          description="Tokenize dataset for Megatron-LM.",
    )

    # JSONL Reader stage
    pipeline.add_stage(
        JsonlReader(
            file_paths=args.input_jsonl_dir,
            fields=args.fields
        )
    )
    # Megatron Tokenizer + Writer stage
    pipeline.add_stage(
        MegatronTokenizerWriter(
            model_identifier=args.model_identifier,
            path=args.output_tokenized_dir,
            text_field=args.text_field,
            tokenization_batch_size=args.tokenization_batch_size,
            append_eod=args.append_eod)
    )

    pipeline.run()

    print(f"Tokenization done, written to: {args.output_tokenized_dir}")


if __name__ == "__main__":
    main()
