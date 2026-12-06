"""Exercise CLI verification on an exactly reconstructible zero field."""

import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def main(executable):
    executable = Path(executable).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        def run(*args, success=True):
            result = subprocess.run(
                [executable, *args], cwd=work, capture_output=True, text=True
            )
            if (result.returncode == 0) != success:
                raise AssertionError(f"{args}: {result.stdout}{result.stderr}")
            return result.stdout + result.stderr

        count = 8 * 16 * 16
        (work / "zeros").write_bytes(bytes(4 * count))
        (work / "zeros64").write_bytes(bytes(8 * count))
        # These nonzero differences disappear when squared in float32.
        (work / "tiny").write_bytes(struct.pack("=ff", 0, 1e-25) * (count // 2))
        run(
            "compress",
            "zeros",
            "-s",
            "8,16,16",
            "-f",
            "8",
            "-e",
            "0.01",
            "-o",
            "sample",
        )
        verify = ("decompress", "sample", "--verify", "-o", "restored")
        run(*verify, "--original", "zeros")
        run(*verify, "--original", "zeros64", "--dtype", "fp64")
        run(*verify, "--original", "zeros64", success=False)
        run(*verify, "--original", "zeros", "--dtype", "fp64", success=False)
        run(
            "compress",
            "zeros64",
            "-s",
            "8,16,16",
            "-f",
            "8",
            "--dtype",
            "fp64",
            "-o",
            "sample64",
        )
        run(
            "decompress",
            "sample64",
            "--verify",
            "--original",
            "zeros64",
            "--dtype",
            "fp64",
            "-o",
            "restored64",
        )
        run(
            "compress",
            "zeros64",
            "-s",
            "8,16,16",
            "-f",
            "8",
            "--dtype",
            "invalid",
            success=False,
        )
        log = run(*verify, "--original", "tiny", success=False)
        for label, expected, tolerance in [
            ("NRMSE", math.sqrt(0.5), 1e-6),
            ("PSNR", 10 * math.log10(2), 0.005),
        ]:
            metric = re.search(rf"^\s*{label}:\s*(\S+)", log, re.MULTILINE)
            if not metric or not math.isclose(
                float(metric[1]), expected, abs_tol=tolerance
            ):
                raise AssertionError(log)
        run(*verify, "--original", "tiny", "--error-bound", "1", success=False)
        run(*verify, success=False)
        run("decompress", "sample", "--metrics-csv", "metrics.csv", success=False)

        # Version 1 has the same payload and omits the four-byte target.
        meta = work / "sample.meta"
        data = meta.read_bytes()
        if data[:12] != b"CAESAPI2" + struct.pack("=f", 0.01):
            raise AssertionError("Compression did not record the requested target")
        meta.write_bytes(b"CAESAPI1" + data[12:])
        run("decompress", "sample", "-o", "restored")
        run(*verify, "--original", "zeros", success=False)
        run(*verify, "--original", "zeros", "--error-bound", "0.01")


if __name__ == "__main__":
    main(sys.argv[1])
