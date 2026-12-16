'''
Splits the output of `uv export` (stdin) for package-macos:
the packages without usable wheels for Intel Macs on PyPI come from conda-forge, the others from PyPI.
The versions are always the ones from uv.lock.

Usage: package-macos-requirements.py CONDA_OUTPUT PYPI_OUTPUT
'''
import re
import sys

# PyPI name -> conda-forge name
CONDA_PACKAGES = {
    # No wheels for Intel Macs
    'cryptography': 'cryptography',
    'llvmlite': 'llvmlite',
    'numba': 'numba',
    'torch': 'pytorch',
    'torchvision': 'torchvision',
    # Binary dependencies of the above. They have to come from the same source,
    # otherwise there are two OpenMP runtimes in one process.
    'numpy': 'numpy',
    'pillow': 'pillow',
    'scikit-learn': 'scikit-learn',
    'scipy': 'scipy',
}

# Not imported by Learn2RAG, on macOS "keyboard" would install about 160 pyobjc packages
EXCLUDED = re.compile(r'keyboard$|pyobjc($|-)')


def main(conda_path: str, pypi_path: str) -> None:
    conda: dict[str, str] = {}
    pypi: list[str] = []
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        match = re.match(r'([A-Za-z0-9._-]+)(?:\[[^]]*\])?==([^\s;]+)', line)
        if match is None:
            sys.exit(f'Unexpected requirement: {line}')
        name, version = match.groups()
        if name in CONDA_PACKAGES:
            conda[name] = f'{CONDA_PACKAGES[name]}={version}'
        elif not EXCLUDED.match(name):
            pypi.append(line)
    if missing := CONDA_PACKAGES.keys() - conda.keys():
        sys.exit(f'Not found in uv.lock: {", ".join(sorted(missing))}')
    with open(conda_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(conda.values()) + '\n')
    with open(pypi_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(pypi) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
