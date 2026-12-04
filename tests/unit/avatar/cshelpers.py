"""Read C# the way a compiler would, not the way grep does.

Every scan of this bridge for a forbidden word has, at least once,
found the comment explaining why the word is forbidden. Stripping
comments first is the difference between a test that checks the code
and a test that checks the documentation.
"""


def strip_comments(text: str) -> str:
    """Remove // and /* */ comments, keeping code and string literals."""
    out = []
    i = 0
    in_line = in_block = in_string = False
    while i < len(text):
        two = text[i:i + 2]
        if in_line:
            if text[i] == "\n":
                in_line = False
                out.append("\n")
        elif in_block:
            if two == "*/":
                in_block = False
                i += 1
        elif in_string:
            out.append(text[i])
            if text[i] == "\\":
                i += 1
                if i < len(text):
                    out.append(text[i])
            elif text[i] == '"':
                in_string = False
        elif two == "//":
            in_line = True
            i += 1
        elif two == "/*":
            in_block = True
            i += 1
        else:
            if text[i] == '"':
                in_string = True
            out.append(text[i])
        i += 1
    return "".join(out)


def code_only(path) -> str:
    """The file's code, comments removed."""
    return strip_comments(path.read_text(encoding="utf-8"))
