"""Run the final-project experiments and evaluations; run with --help for commands."""


def main():
    from utils.cli.commands import dispatch
    return dispatch('benchmark')


if __name__ == '__main__':
    main()
