"""Small centralized normalization to Taiwanese traditional Chinese."""


def to_traditional(text):
    if not isinstance(text, str) or not text:
        return text
    try:
        from opencc import OpenCC
    except ImportError:
        return text
    return OpenCC("s2twp").convert(text)
