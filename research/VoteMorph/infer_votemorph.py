from votemorph_cli import inference_parser


def main(argv=None, default_model=None):
    parser = inference_parser(default_model)
    import sys
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)
    args.explicit_options = [value.split('=')[0] for value in arguments if value.startswith('--')]
    if default_model and args.model != default_model:
        parser.error(f'This entry point is for {default_model}')
    from inference import infer
    return infer(args)


if __name__ == '__main__':
    main()
