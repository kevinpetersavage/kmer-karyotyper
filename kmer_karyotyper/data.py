"""
Data loading and sequence extraction module for FASTQ, CRAM, BAM, and SAM files,
as well as fetching 1000 Genomes data or remote URLs.
"""

import gzip
import os
import shutil
import subprocess
import tempfile
import urllib.request
from typing import Dict, Generator, List, Optional
import pysam

DEFAULT_CACHE_DIR = "/tmp/kmer_karyotyper_cache"

KNOWN_1000G_URLS = {
    "HG00096": {
        "fastq": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR062/SRR062634/SRR062634_1.fastq.gz",
        "cram": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/data/ERR3239276/HG00096.final.cram",
    },
    "HG00097": {
        "fastq": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR062/SRR062635/SRR062635_1.fastq.gz",
        "cram": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/data/ERR3239277/HG00097.final.cram",
    },
    "HG00099": {
        "fastq": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR062/SRR062637/SRR062637_1.fastq.gz",
    },
    "HG00100": {
        "fastq": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR062/SRR062641/SRR062641_1.fastq.gz",
    },
}


def is_url(path_or_url: str) -> bool:
    """Check if a string is an HTTP, HTTPS, or FTP URL."""
    return (
        path_or_url.startswith("http://")
        or path_or_url.startswith("https://")
        or path_or_url.startswith("ftp://")
    )


def download_file(url: str, output_path: str) -> str:
    """
    Download a file from a URL to a local destination.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response, open(output_path, "wb") as out_file:
        out_file.write(response.read())
    return output_path


def _resolve_local_path(filepath_or_url: str, cache_dir: Optional[str] = None) -> str:
    """Resolve local filepath, downloading URL if necessary."""
    if not is_url(filepath_or_url):
        return filepath_or_url

    filename = os.path.basename(filepath_or_url.split("?")[0])
    cache = cache_dir or DEFAULT_CACHE_DIR
    local_path = os.path.join(cache, filename)
    if not os.path.exists(local_path):
        download_file(filepath_or_url, local_path)
    return local_path


def get_1000_genomes_url(sample_id: str, file_type: str = "fastq") -> str:
    """
    Resolve or construct 1000 Genomes data URL for a given sample ID.
    Supports known standard test samples or general ENA/1000G path construction.
    """
    if sample_id in KNOWN_1000G_URLS and file_type in KNOWN_1000G_URLS[sample_id]:
        return KNOWN_1000G_URLS[sample_id][file_type]

    if is_url(sample_id):
        return sample_id

    raise ValueError(
        f"1000 Genomes URL for sample {sample_id} ({file_type}) not found in registry. "
        "Please specify a direct URL or path."
    )


def read_fastq_sequences(
    filepath_or_url: str,
    max_reads: Optional[int] = None,
    cache_dir: Optional[str] = None
) -> Generator[str, None, None]:
    """
    Yield nucleotide sequences from a FASTQ or FASTQ.GZ file or URL.
    """
    local_path = _resolve_local_path(filepath_or_url, cache_dir=cache_dir)
    handle = gzip.open(local_path, "rt") if local_path.endswith(".gz") else open(local_path, "rt")

    count = 0
    with handle as f:
        while True:
            header = f.readline()
            if not header:
                break
            seq = f.readline().strip()
            f.readline()  # separator '+'
            f.readline()  # quality string
            if seq:
                yield seq
                count += 1
                if max_reads is not None and count >= max_reads:
                    break


def read_cram_sequences(
    filepath_or_url: str,
    max_reads: Optional[int] = None,
    fasta_reference: Optional[str] = None
) -> Generator[str, None, None]:
    """
    Yield read sequences from a CRAM, BAM, or SAM file or URL using pysam.
    """
    if filepath_or_url.endswith(".cram"):
        mode = "rc"
    elif filepath_or_url.endswith(".bam"):
        mode = "rb"
    else:
        mode = "r"

    save_args = {}
    if fasta_reference:
        save_args["reference_filename"] = fasta_reference

    alignment_file = pysam.AlignmentFile(filepath_or_url, mode, check_sq=False, **save_args)
    count = 0
    try:
        for read in alignment_file.fetch(until_eof=True):
            seq = read.query_sequence
            if seq:
                yield seq
                count += 1
                if max_reads is not None and count >= max_reads:
                    break
    finally:
        alignment_file.close()


def read_sequences(
    source: str,
    max_reads: Optional[int] = None,
    fasta_reference: Optional[str] = None,
    cache_dir: Optional[str] = None
) -> Generator[str, None, None]:
    """
    Unified entry point to read sequences from FASTQ, CRAM, BAM, SAM files, 1000G sample IDs, or URLs.
    """
    if source in KNOWN_1000G_URLS:
        url = get_1000_genomes_url(source, file_type="fastq")
        yield from read_fastq_sequences(url, max_reads=max_reads, cache_dir=cache_dir)
        return

    lower_source = source.lower()
    if lower_source.endswith((".cram", ".bam", ".sam")):
        yield from read_cram_sequences(source, max_reads=max_reads, fasta_reference=fasta_reference)
    else:
        yield from read_fastq_sequences(source, max_reads=max_reads, cache_dir=cache_dir)


def get_kmers_from_sequence(sequence: str, k: int) -> List[str]:
    """Extract k-mers of length k from sequence, filtering out sequences with 'N'."""
    seq = sequence.upper()
    if 'N' in seq or len(seq) < k:
        return []
    return [seq[i : i + k] for i in range(len(seq) - k + 1)]


def _is_jellyfish_input(path: str, input_format: str) -> bool:
    if input_format == "jellyfish":
        return True
    if input_format == "reads":
        return False

    lower = path.lower()
    return lower.endswith((".jf", ".jellyfish", ".dump", ".counts", ".tsv", ".txt"))


def _read_jellyfish_counts(path: str, k: int) -> Dict[str, int]:
    """Read a Jellyfish database or `jellyfish dump -c` text output."""
    if path.lower().endswith((".jf", ".jellyfish")):
        import dna_jellyfish

        reader = dna_jellyfish.ReadMerFile(path)
        try:
            counts = {}
            for mer, count in reader:
                kmer = str(mer).upper()
                if len(kmer) != k or any(base not in "ACGT" for base in kmer):
                    raise ValueError(
                        f"Jellyfish database {path} contains a k-mer with unexpected length or bases; expected A/C/G/T k-mers of length {k}."
                    )
                counts[kmer] = int(count)
            return counts
        finally:
            del reader

    import collections

    counts = collections.Counter()
    with open(path, "rt") as count_file:
        for line_number, line in enumerate(count_file, start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 2:
                raise ValueError(
                    f"Invalid Jellyfish dump at {path}:{line_number}: expected a k-mer and count."
                )
            kmer, count_text = fields
            kmer = kmer.upper()
            if len(kmer) != k or any(base not in "ACGT" for base in kmer):
                raise ValueError(
                    f"Invalid Jellyfish dump at {path}:{line_number}: expected an A/C/G/T k-mer of length {k}."
                )
            try:
                count = int(count_text)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid Jellyfish dump at {path}:{line_number}: count must be an integer."
                ) from exc
            if count < 0:
                raise ValueError(
                    f"Invalid Jellyfish dump at {path}:{line_number}: count must not be negative."
                )
            counts[kmer] += count
    return dict(counts)


def count_kmers(
    source: str,
    k: int,
    backend: str = "auto",
    hash_size: str = "10M",
    threads: int = 1,
    canonical: bool = False,
    max_reads: Optional[int] = None,
    fasta_reference: Optional[str] = None,
    cache_dir: Optional[str] = None,
    input_format: str = "auto"
) -> Dict[str, int]:
    """
    Count k-mers in a sequence file or URL, or load precomputed Jellyfish counts.

    Args:
        source: File path, URL, or 1000G sample identifier.
        k: K-mer size.
        backend: 'auto' (use jellyfish if available, otherwise python), 'jellyfish', or 'python'.
        hash_size: Jellyfish initial hash size (e.g. '10M', '100M').
        threads: Number of threads for Jellyfish counting.
        canonical: Whether to count canonical k-mers (both strands).
        max_reads: Optional limit on number of reads to count.
        fasta_reference: FASTA reference file if required for CRAM.
        cache_dir: Directory to cache downloaded URLs.
        input_format: 'auto', 'reads', or precomputed 'jellyfish' counts.

    Returns:
        Dict mapping k-mer strings to their occurrence counts.
    """
    if input_format not in ("auto", "reads", "jellyfish"):
        raise ValueError("input_format must be 'auto', 'reads', or 'jellyfish'.")
    local_path = _resolve_local_path(source, cache_dir=cache_dir)
    if _is_jellyfish_input(local_path, input_format):
        if max_reads is not None:
            raise ValueError("--max-reads cannot be used with precomputed Jellyfish counts.")
        return _read_jellyfish_counts(local_path, k)

    use_jellyfish = False
    if backend == "jellyfish":
        use_jellyfish = True
    elif backend == "auto":
        use_jellyfish = shutil.which("jellyfish") is not None

    if not use_jellyfish:
        import collections
        counts = collections.Counter()
        for seq in read_sequences(source, max_reads=max_reads, fasta_reference=fasta_reference, cache_dir=cache_dir):
            counts.update(get_kmers_from_sequence(seq, k))
        return dict(counts)

    jf_bin = shutil.which("jellyfish")
    if not jf_bin:
        raise RuntimeError("Jellyfish backend requested but 'jellyfish' executable was not found.")

    lower = local_path.lower()
    is_direct_fastq = lower.endswith((".fastq", ".fq")) and max_reads is None
    is_gz_fastq = lower.endswith((".fastq.gz", ".fq.gz")) and max_reads is None

    with tempfile.NamedTemporaryFile(suffix=".jf", delete=False) as tmp_jf:
        jf_out = tmp_jf.name

    try:
        base_cmd = [jf_bin, "count", "-m", str(k), "-s", str(hash_size), "-t", str(threads), "-o", jf_out]
        if canonical:
            base_cmd.append("-C")

        if is_direct_fastq:
            cmd = base_cmd + [local_path]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Jellyfish counting failed: {res.stderr}")
        elif is_gz_fastq:
            cmd = base_cmd + ["/dev/fd/0"]
            decompress_cmd = ["gzip", "-dc", local_path]
            decomp_proc = subprocess.Popen(decompress_cmd, stdout=subprocess.PIPE)
            jf_proc = subprocess.run(cmd, stdin=decomp_proc.stdout, capture_output=True)
            decomp_proc.stdout.close()
            decomp_proc.wait()
            if jf_proc.returncode != 0:
                raise RuntimeError(f"Jellyfish counting failed: {jf_proc.stderr.decode('utf-8', errors='replace')}")
        else:
            cmd = base_cmd + ["/dev/fd/0"]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, stderr=subprocess.PIPE)
            seq_gen = read_sequences(
                source,
                max_reads=max_reads,
                fasta_reference=fasta_reference,
                cache_dir=cache_dir
            )
            fasta_input = []
            for i, seq in enumerate(seq_gen):
                if 'N' not in seq.upper():
                    fasta_input.append(f">r{i}\n{seq}\n")
            _, stderr = proc.communicate(input="".join(fasta_input))
            if proc.returncode != 0:
                raise RuntimeError(f"Jellyfish counting failed: {stderr}")

        # Read counts from Jellyfish output
        try:
            import dna_jellyfish
            reader = dna_jellyfish.ReadMerFile(jf_out)
            counts = {str(mer): cnt for mer, cnt in reader}
            del reader
        except ImportError:
            dump_proc = subprocess.Popen([jf_bin, "dump", "-c", "-t", jf_out], stdout=subprocess.PIPE, text=True)
            counts = {}
            for line in dump_proc.stdout:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) == 2:
                        counts[parts[0]] = int(parts[1])
            dump_proc.wait()

        return counts
    finally:
        if os.path.exists(jf_out):
            try:
                os.remove(jf_out)
            except OSError:
                pass
