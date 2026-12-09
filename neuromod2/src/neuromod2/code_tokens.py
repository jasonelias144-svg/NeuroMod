"""Tokenization shared by the PyTorch and ONNX coding interfaces."""

import re

LEX = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|==|!=|<=|>=|->|\*\*|//|\n|[ \t]+|."
)
