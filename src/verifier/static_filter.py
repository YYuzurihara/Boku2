"""Reject malformed responses and prohibited Rust features before compilation."""

import re


TAGS = ("<think>", "</think>", "<code>", "</code>")
BLOCKS = re.compile(r"\s*<think>(.*?)</think>\s*<code>(.*?)</code>\s*(?:<\|im_end\|>\s*)?", re.S)
# Conservative first pass. The kernel sandbox is still required for both phases.
BLOCKED = re.compile(
    r"\b(?:unsafe|extern|fs|net|process|Command|File|OpenOptions|include(?:_str|_bytes)?|"
    r"global_asm|asm|macro_export|no_main|link_section|link_name|no_mangle)\b"
    r"|#\s*!?\s*\[\s*(?:path|cfg_attr|test|ignore|should_panic)\b"
)


def extract_code(completion):
    if len(completion) > 128 * 1024 or any(completion.count(tag) != 1 for tag in TAGS):
        return None
    match = BLOCKS.fullmatch(completion)
    return match.group(2).strip() if match else None
