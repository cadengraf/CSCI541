"""Prepare the KITTI MOTS and VRAI datasets; run with --help for commands."""


def main():
    from utils.cli.commands import dispatch
    return dispatch('prepare')


if __name__ == '__main__':
    main()
