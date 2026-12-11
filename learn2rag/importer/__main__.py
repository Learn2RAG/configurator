import sys

from .main import main, ImporterArgumentParser

sys.exit(main(ImporterArgumentParser().parse_args()))
