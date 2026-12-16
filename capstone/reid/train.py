"""Train the segmentation + ReID model; run with --help for commands."""
from utils.cli.config import CONFIG, ROOT, path_from_config  # noqa: F401  (re-exported for data-preparation scripts)


def main():
    from utils.cli.commands import dispatch
    return dispatch('train')


if __name__ == '__main__':
    main()
