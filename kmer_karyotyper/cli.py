"""
Command-line argument parsing and dispatch.
"""

import argparse
import sys
from typing import List, Optional

from kmer_karyotyper.commands import (
    canonicalize_karyotype,
    classify_cli,
    parse_sample_arg,
    train_cli,
)


class KmerKaryotyperCLI:
    """Argument parser and command dispatcher for the k-mer karyotyper."""

    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser(description="kmer-karyotyper CLI tool")
        subparsers = self.parser.add_subparsers(dest="command", required=True)
        subparsers.add_parser("train", help="Train a k-mer karyotype classifier")
        subparsers.add_parser("classify", help="Classify samples with a trained model")

    def run(self, args_list: Optional[List[str]] = None) -> None:
        command_args = list(args_list) if args_list is not None else sys.argv[1:]
        if not command_args:
            self.parser.print_help()
            return

        command = command_args[0]
        remaining_args = command_args[1:]
        if command == "train":
            train_cli(remaining_args)
        elif command == "classify":
            classify_cli(remaining_args)
        else:
            self.parser.parse_args(command_args)

    def train(self, args_list: Optional[List[str]] = None) -> None:
        train_cli(args_list)

    def classify(self, args_list: Optional[List[str]] = None) -> None:
        classify_cli(args_list)


def main(args_list: Optional[List[str]] = None) -> None:
    KmerKaryotyperCLI().run(args_list)


__all__ = [
    "KmerKaryotyperCLI",
    "canonicalize_karyotype",
    "classify_cli",
    "main",
    "parse_sample_arg",
    "train_cli",
]


if __name__ == "__main__":
    main()
