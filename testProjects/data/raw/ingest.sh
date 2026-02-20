#!/bin/bash

curl -X POST http://localhost:8080/ingest \
  -F "file=@data/raw/doc1.txt" \
  -F "source_id=doc-1" \
  -F "source_title=Medical Source A" \
  -F "source_url=https://example.com/a"

curl -X POST http://localhost:8080/ingest \
  -F "file=@data/raw/doc2.txt" \
  -F "source_id=doc-2" \
  -F "source_title=Medical Source B" \
  -F "source_url=https://example.com/b"
