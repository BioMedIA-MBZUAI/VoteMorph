import sys

from votemorph_cli import training_parser


def main(argv=None, default_model=None):
    parser = training_parser(default_model)
    arguments = list(sys.argv[1:] if argv is None else argv)
    normalized = []
    for i, item in enumerate(arguments):
        if item == '--no-scheduler':
            normalized.extend(['--scheduler', 'none'])
        elif item == '--scheduler' and (i+1 == len(arguments) or arguments[i+1].startswith('--')):
            normalized.extend(['--scheduler', 'plateau'])
        else:
            normalized.append(item)
    arguments = normalized
    args = parser.parse_args(arguments)
    if default_model and args.model != default_model:
        parser.error(f'This entry point is for {default_model}')
    args.explicit_options = [item.split('=')[0] for item in arguments if item.startswith('--')]
    from training import train
    return train(args, expected_model=default_model)


if __name__ == '__main__':
    main()
