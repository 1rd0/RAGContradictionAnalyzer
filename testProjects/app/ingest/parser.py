from fastapi import UploadFile


async def parse_uploaded_file(file: UploadFile) -> str:
    """MVP parser: supports txt/markdown-like text files.

    Add PDF/DOCX parsers later (pypdf, docx2txt, unstructured).
    """

    raw = await file.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""
