import json
import sys


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: compare_matrixflow_lattice_reconstruction.py X64.json ARM64.json')
    with open(sys.argv[1], encoding='utf-8') as f:
        x64 = json.load(f)
    with open(sys.argv[2], encoding='utf-8') as f:
        arm = json.load(f)
    if x64 != arm:
        raise SystemExit('FAIL: MatrixFlow lattice reports differ across architectures')
    if x64.get('requests') != 256 or x64.get('unique_outputs') != 256:
        raise SystemExit('FAIL: expected 256 distinct reconstructed outputs')
    print('PASS: all 256 lattice outputs and reconstruction metrics match x86-64/ARM64')


if __name__ == '__main__':
    main()
