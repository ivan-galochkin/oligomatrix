"""Regenerate the bundled PTX using NVRTC 12.9.86, or check source freshness."""

import argparse
from hashlib import sha256
from pathlib import Path


KERNEL = Path(__file__).resolve().parents[1] / "src" / "cuda"
OPTIONS = (b"--gpu-architecture=compute_75", b"--std=c++14", b"--fmad=false")


def compile_ptx(source, name, headers):
    from cuda.bindings import nvrtc

    def checked(result):
        status, *values = result
        if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"NVRTC returned {status}")
        return values

    (program,) = checked(nvrtc.nvrtcCreateProgram(
        source, name.encode(), len(headers), list(headers.values()), list(headers),
    ))
    try:
        status, = nvrtc.nvrtcCompileProgram(program, len(OPTIONS), OPTIONS)
        if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            (size,) = checked(nvrtc.nvrtcGetProgramLogSize(program))
            log = bytearray(size)
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.rstrip(b"\0").decode())
        (size,) = checked(nvrtc.nvrtcGetPTXSize(program))
        ptx = bytearray(size)
        checked(nvrtc.nvrtcGetPTX(program, ptx))
        return ptx.rstrip(b"\0").decode()
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))


def cuda_modules():
    for source_name, includes in (("fold.cu", ("energy.h", "fold.h")),
                                  ("approximate.cu", ("energy.h",)),
                                  ("approximate_configured.cu", ("energy.h",))):
        source_path = KERNEL / source_name
        source = source_path.read_text(encoding="utf-8").encode()
        headers = {name.encode(): (KERNEL.parent / "gpu" / name).read_text(encoding="utf-8").encode()
                   for name in includes}
        yield source_name, source, headers, source_path.with_suffix(".ptx")
        if source_name == "approximate.cu":
            # Keep the published U6 source byte-identical. NVRTC specializes both
            # loops and the shared row buffer from this one compile-time bound.
            declaration = b"constexpr int gap_limit = 6;"
            if source.count(declaration) != 1:
                raise ValueError("Expected one gap_limit declaration in approximate.cu")
            u4 = source.replace(declaration, b"constexpr int gap_limit = 4;")
            yield source_name, u4, headers, KERNEL / "approximate_u4.ptx"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify sources without loading CUDA")
    args = parser.parse_args()
    for source_name, source, headers, path in cuda_modules():
        digest = sha256(b"\0".join((source, *headers.values(), *OPTIONS))).hexdigest()
        stamp = f"// oligomatrix CUDA sources and compiler options: {digest}\n"
        if args.check:
            if not path.is_file() or not path.read_text(encoding="ascii").startswith(stamp):
                raise SystemExit(f"{path.name} is stale. Run python scripts/build_cuda.py")
        else:
            ptx = compile_ptx(source, source_name, headers).rstrip("\r\n") + "\n"
            path.write_text(stamp + ptx, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
