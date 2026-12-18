"""
Tests for kmer-karyotyper data loading, modeling, CLI, FASTQ, and CRAM processing.
"""

import gzip
import os
import pytest
import pysam

from kmer_karyotyper.data import (
    get_kmers_from_sequence,
    read_fastq_sequences,
    read_cram_sequences,
    read_sequences,
    get_1000_genomes_url,
    count_kmers
)
from kmer_karyotyper.model import (
    KmerClassifier,
    KmerKaryotypeDataset,
    build_kmer_vocabulary,
    save_model,
    load_model
)
from kmer_karyotyper.cli import (
    KmerKaryotyperCLI,
    parse_sample_arg,
)
from kmer_karyotyper.commands import train_cli, classify_cli


@pytest.fixture
def sample_fastq_files(tmp_path):
    # Sample 1: XX (female)
    fq1 = tmp_path / "sample_XX.fastq"
    with open(fq1, "w") as f:
        f.write("@READ1\nACACACACACACACACACACACACACACAC\n+\n" + "~" * 30 + "\n")
        f.write("@READ2\nTGTGTGACACACACACACACACACACACAC\n+\n" + "~" * 30 + "\n")

    # Sample 2: XY (male)
    fq2 = tmp_path / "sample_XY.fastq.gz"
    with gzip.open(fq2, "wt") as f:
        f.write("@READ1\nGGGGGGCCCCCCGGGGGGCCCCCCGGGGGG\n+\n" + "~" * 30 + "\n")
        f.write("@READ2\nCCCCCCGGGGGGCCCCCCGGGGGGCCCCCC\n+\n" + "~" * 30 + "\n")

    return str(fq1), str(fq2)


@pytest.fixture
def sample_sam_file(tmp_path):
    sam_path = tmp_path / "sample.sam"
    header = {"HD": {"VN": "1.0"}, "SQ": [{"LN": 1000, "SN": "chr1"}]}
    with pysam.AlignmentFile(sam_path, "wh", header=header) as out_sam:
        a = pysam.AlignedSegment()
        a.query_name = "read1"
        a.query_sequence = "ATCGATCGATCGATCGATCGATCG"
        a.flag = 0
        a.reference_id = 0
        a.reference_start = 100
        a.mapping_quality = 20
        a.cigar = ((0, 24),)
        a.query_qualities = pysam.qualitystring_to_array("~" * 24)
        out_sam.write(a)
    return str(sam_path)


def test_get_kmers_from_sequence():
    seq = "ACGTACGT"
    kmers = get_kmers_from_sequence(seq, 3)
    assert kmers == ["ACG", "CGT", "GTA", "TAC", "ACG", "CGT"]

    # Test 'N' handling
    seq_n = "ACGNACGT"
    assert get_kmers_from_sequence(seq_n, 3) == []


def test_read_fastq_sequences(sample_fastq_files):
    fq1, fq2 = sample_fastq_files
    seqs1 = list(read_fastq_sequences(fq1))
    assert len(seqs1) == 2
    assert seqs1[0] == "ACACACACACACACACACACACACACACAC"

    seqs2 = list(read_fastq_sequences(fq2))
    assert len(seqs2) == 2
    assert seqs2[0] == "GGGGGGCCCCCCGGGGGGCCCCCCGGGGGG"


def test_read_cram_and_sam_sequences(sample_sam_file):
    seqs = list(read_cram_sequences(sample_sam_file))
    assert len(seqs) == 1
    assert seqs[0] == "ATCGATCGATCGATCGATCGATCG"

    # Unified reader
    seqs_unified = list(read_sequences(sample_sam_file))
    assert seqs_unified == ["ATCGATCGATCGATCGATCGATCG"]


def test_1000_genomes_url_resolution():
    url_96 = get_1000_genomes_url("HG00096", file_type="fastq")
    assert "SRR062634" in url_96

    url_96_cram = get_1000_genomes_url("HG00096", file_type="cram")
    assert "HG00096.final.cram" in url_96_cram

    with pytest.raises(ValueError):
        get_1000_genomes_url("UNKNOWN_SAMPLE")


def test_parse_sample_arg():
    path, label = parse_sample_arg("path/to/sample.fastq:XX")
    assert path == "path/to/sample.fastq"
    assert label == 0

    path, label = parse_sample_arg("path/to/sample.cram:1")
    assert path == "path/to/sample.cram"
    assert label == 1

    path, label = parse_sample_arg("HG00096:XY")
    assert path == "HG00096"
    assert label == 1

    # Minor sex karyotypes testing
    path, label = parse_sample_arg("sample_turner.fastq:X0")
    assert path == "sample_turner.fastq"
    assert label == 2

    path, label = parse_sample_arg("sample_turner.fastq:Turner")
    assert path == "sample_turner.fastq"
    assert label == 2

    path, label = parse_sample_arg("sample_klinefelter.fastq:XXY")
    assert path == "sample_klinefelter.fastq"
    assert label == 4

    path, label = parse_sample_arg("sample_pentasomy_x.fastq:XXXXX")
    assert path == "sample_pentasomy_x.fastq"
    assert label == 10

    path, label = parse_sample_arg("sample_pentasomy_49.fastq:XXXXY")
    assert path == "sample_pentasomy_49.fastq"
    assert label == 11

    path, label = parse_sample_arg("https://example.com/sample.fastq")
    assert path == "https://example.com/sample.fastq"
    assert label is None

    path, label = parse_sample_arg("https://example.com/sample.fastq:XX")
    assert path == "https://example.com/sample.fastq"
    assert label == 0


def test_cli_class_dispatches_commands():
    cli = KmerKaryotyperCLI()
    assert cli.parser is not None
    cli.run([])


def test_cli_train_and_classify_minor_karyotypes(tmp_path, capsys):
    # Create FASTQ files for multiple minor karyotypes: XX, XY, X0 (Turner), XXY (Klinefelter), XXXXX (Pentasomy X)
    samples = {
        "sample_XX.fastq": ("XX", "ACACACACACACACACACACACACACACAC"),
        "sample_XY.fastq": ("XY", "GGGGGGCCCCCCGGGGGGCCCCCCGGGGGG"),
        "sample_X0.fastq": ("X0", "AAAAAAAAAAAAAAACCCCCCCCCCCCCCC"),
        "sample_XXY.fastq": ("XXY", "TTTTTTTTTTTTTTTGGGGGGGGGGGGGGG"),
        "sample_XXXXX.fastq": ("XXXXX", "ATATATATATATATATATATATATATATAT"),
    }

    sample_args = []
    for fname, (label_str, seq) in samples.items():
        fpath = str(tmp_path / fname)
        with open(fpath, "w") as f:
            f.write(f"@READ1\n{seq}\n+\n" + "~" * len(seq) + "\n")
        sample_args.append(f"{fpath}:{label_str}")

    model_path = str(tmp_path / "minor_karyotypes_model.pt")

    train_args = [
        "--samples", *sample_args,
        "--output-model", model_path,
        "--k-size", "5",
        "--epochs", "10",
        "--max-vocab", "100"
    ]
    train_cli(train_args)
    assert os.path.exists(model_path)

    # Classify all samples
    test_files = [item.split(":")[0] for item in sample_args]
    classify_args = [
        "--model", model_path,
        "--samples", *test_files
    ]
    classify_cli(classify_args)

    captured = capsys.readouterr()
    assert "Classification Results" in captured.out
    assert "Predicted Karyotype" in captured.out


def test_count_kmers_from_reads(sample_fastq_files, sample_sam_file):
    fq1, fq2 = sample_fastq_files

    assert count_kmers(fq1, k=5)
    assert count_kmers(fq2, k=5)
    assert count_kmers(sample_sam_file, k=4)


def test_count_kmers_from_jellyfish_dump(tmp_path):
    dump_path = tmp_path / "sample.counts"
    dump_path.write_text("ACGTA 12\nTGCAT 4\n", encoding="utf-8")

    assert count_kmers(str(dump_path), k=5) == {"ACGTA": 12, "TGCAT": 4}
    assert count_kmers(str(dump_path), k=5, input_format="jellyfish") == {
        "ACGTA": 12,
        "TGCAT": 4,
    }

    vocab = build_kmer_vocabulary([str(dump_path)], k=5)
    dataset = KmerKaryotypeDataset([str(dump_path)], labels=None, kmer_to_idx=vocab, k=5)
    features, sample_path = dataset[0]
    assert features.sum().item() == 16
    assert sample_path == str(dump_path)

    with pytest.raises(ValueError, match="--max-reads"):
        count_kmers(str(dump_path), k=5, max_reads=10)


def test_vocabulary_prefers_label_discriminative_kmers(tmp_path):
    dumps = []
    contents = [
        "AAAAA 100\nCCCCC 1\n",
        "AAAAA 90\nCCCCC 2\n",
        "CCCCC 100\nAAAAA 1\n",
        "CCCCC 90\nAAAAA 2\n",
    ]
    for index, content in enumerate(contents):
        dump_path = tmp_path / f"sample_{index}.counts"
        dump_path.write_text(content, encoding="utf-8")
        dumps.append(str(dump_path))

    vocab = build_kmer_vocabulary(
        dumps,
        k=5,
        max_vocab_size=1,
        input_format="jellyfish",
        labels=[0, 0, 1, 1],
    )

    assert len(vocab) == 1
    assert next(iter(vocab)) in ("AAAAA", "CCCCC")

    with pytest.raises(ValueError, match="one label for each sample"):
        build_kmer_vocabulary(dumps, k=5, labels=[0, 1])


def test_count_kmers_from_jellyfish_dump_validates_rows(tmp_path):
    dump_path = tmp_path / "sample.dump"
    dump_path.write_text("ACGTA not-a-count\n", encoding="utf-8")

    with pytest.raises(ValueError, match="count must be an integer"):
        count_kmers(str(dump_path), k=5)


def test_count_kmers_rejects_binary_jellyfish_database(tmp_path):
    database_path = tmp_path / "sample.jf"
    database_path.write_bytes(b"binary database")

    with pytest.raises(ValueError, match="Binary Jellyfish databases are not supported"):
        count_kmers(str(database_path), k=5)


def test_large_vocab_from_reads(sample_fastq_files):
    fq1, fq2 = sample_fastq_files
    vocab = build_kmer_vocabulary([fq1, fq2], k=5, max_vocab_size=10000)
    assert len(vocab) > 0

    dataset = KmerKaryotypeDataset(
        [fq1, fq2],
        labels=[0, 1],
        kmer_to_idx=vocab,
        k=5,
    )
    feat0, lbl0 = dataset[0]
    assert feat0.shape[0] == len(vocab)
    assert lbl0.item() == 0
    assert feat0.sum() > 0


def test_model_training_and_serialization(sample_fastq_files, tmp_path):
    fq1, fq2 = sample_fastq_files
    filepaths = [fq1, fq2]
    labels = [0, 1]
    k_size = 5

    vocab = build_kmer_vocabulary(filepaths, k=k_size, max_vocab_size=100)
    assert len(vocab) > 0

    dataset = KmerKaryotypeDataset(filepaths, labels, vocab, k=k_size)
    assert len(dataset) == 2

    feat, lbl = dataset[0]
    assert feat.shape[0] == len(vocab)
    assert lbl.item() == 0

    model = KmerClassifier(vocab_size=len(vocab), num_classes=2)
    model.train()
    out = model(feat.unsqueeze(0))
    assert out.shape == (1, 2)

    model_path = str(tmp_path / "model.pt")
    label_map = {0: "XX", 1: "XY"}
    save_model(model, vocab, k_size, label_map, model_path)
    assert os.path.exists(model_path)

    loaded_model, loaded_vocab, loaded_k, loaded_map = load_model(model_path)
    assert loaded_k == k_size
    assert loaded_vocab == vocab
    assert loaded_map == label_map


def test_cli_train_and_classify_e2e(sample_fastq_files, tmp_path, capsys):
    fq1, fq2 = sample_fastq_files
    model_path = str(tmp_path / "e2e_model.pt")

    # Run train CLI
    train_args = [
        "--samples", f"{fq1}:XX", f"{fq2}:XY",
        "--output-model", model_path,
        "--k-size", "5",
        "--epochs", "5",
        "--max-vocab", "50"
    ]
    train_cli(train_args)
    assert os.path.exists(model_path)

    # Run classify CLI
    classify_args = [
        "--model", model_path,
        "--samples", fq1, fq2
    ]
    classify_cli(classify_args)

    captured = capsys.readouterr()
    assert "Classification Results" in captured.out
    assert "Predicted Karyotype" in captured.out


def test_cli_train_from_reads(sample_fastq_files, tmp_path, capsys):
    fq1, fq2 = sample_fastq_files
    model_path = str(tmp_path / "jf_model.pt")

    train_args = [
        "--samples", f"{fq1}:XX", f"{fq2}:XY",
        "--output-model", model_path,
        "--k-size", "5",
        "--max-vocab", "1000"
    ]
    train_cli(train_args)
    assert os.path.exists(model_path)
