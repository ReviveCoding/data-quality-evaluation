"""Group immutable prediction outputs by model panel and paired seed."""


def index_outputs(outputs):
    result = {}
    for (kind, classes, split, arm, audit, opt), values in outputs.items():
        result.setdefault((kind, classes, split, arm), {})[audit, opt] = values
    return result
