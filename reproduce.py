"""Rebuilds the tables, the figures and the numbers of the paper from stored estimates and compares them with the paper.

    python reproduce.py                             uses the estimates in results/
    python reproduce.py --results output/results    uses new runs in this folder, and results/ for all other files

The new files are in output/tables, output/figures and output/numbers.txt. The program ends with exit code 1 if a table or a number
differs from the paper. A figure can differ if another version of Matplotlib or another font is installed.
"""
import argparse
from pathlib import Path

from analysis import estimates, figures, tables, text_numbers

ROOT = Path(__file__).resolve().parent
PAPER, OUTPUT = ROOT / 'paper', ROOT / 'output'


def different_files(folder, pattern):
    """Names of the files of the paper that are not the same in the output folder, and the number of files"""
    files = sorted((PAPER / folder).glob(pattern))
    return [file.name for file in files if file.read_bytes() != (OUTPUT / folder / file.name).read_bytes()], len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, help='folder that is searched before results/')
    args = parser.parse_args()
    if args.results:
        estimates.RESULTS.insert(0, args.results)

    tables.write(OUTPUT / 'tables')
    other_tables, number = different_files('tables', '*.tex')
    print(f'Tables:  {number - len(other_tables)} of {number} are the same as in the paper', *other_tables, sep='\n         ')

    figures.write(OUTPUT / 'figures')
    other_figures, number = different_files('figures', '*.pdf')
    print(f'Figures: {number - len(other_figures)} of {number} files are the same as in the paper', *other_figures, sep='\n         ')

    lines, agree, number = text_numbers.report()
    (OUTPUT / 'numbers.txt').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print(f'Numbers: {agree} of {number} agree with the text of the paper', *(x for x in lines if 'DIFFERS' in x), sep='\n')
    raise SystemExit(1 if other_tables or agree < number else 0)


if __name__ == '__main__':
    main()
