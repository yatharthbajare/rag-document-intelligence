from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings
from .parsing import ParseError
from .service import DuplicateDocument, create_service


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sidenote", description="Ask questions of your documents."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the API and web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    add = commands.add_parser("add", help="add files to the library")
    add.add_argument("files", nargs="+", type=Path)
    commands.add_parser("samples", help="add the sample library")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return

    service = create_service(Settings())
    if args.command == "samples":
        for document in service.add_samples():
            print(f"{document.title}: {document.passages} passages")
    elif args.command == "add":
        failed = False
        for path in args.files:
            try:
                document = service.add(path.name, path.read_bytes())
                print(f"{document.title}: {document.passages} passages")
            except (OSError, ParseError, DuplicateDocument) as error:
                failed = True
                print(f"{path}: {error}", file=sys.stderr)
        sys.exit(failed)
    else:
        answer = service.ask(args.question)
        if not answer.answered:
            print("Nothing in the library answers that.")
        for statement in answer.statements:
            marks = "".join(f"[{c.source}]" for c in statement.citations)
            print(statement.text, marks)
        print()
        for number, source in enumerate(answer.sources, start=1):
            p = source.passage
            page = f", p. {p.page_start}" if p.page_start else ""
            print(f"[{number}] {p.title}{page}: {' > '.join(p.section)}")
