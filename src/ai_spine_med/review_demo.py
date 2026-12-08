"""Start the local review site with one fictional episode and no medical data."""

from __future__ import annotations

import argparse
import json
import secrets
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlencode

from .psp import PSPStore
from .review_demo_data import seed_demo
from .review_modules.fusion import ROUTES
from .review_server import ReviewServer
from .review_uploads import UploadStore


def prepare_demo(output: Path) -> None:
    """Copy trusted UI resources and initialize a deliberately empty cohort."""
    output.mkdir(mode=0o700)
    site = output / "site"
    data = site / "data"
    data.mkdir(parents=True)
    web = files("ai_spine_med").joinpath("review_web")
    for asset in web.iterdir():
        if asset.is_file() and Path(asset.name).suffix in {".html", ".css", ".js"}:
            (site / asset.name).write_bytes(asset.read_bytes())
    (output / "private-source-index.json").write_text(
        json.dumps({"schema_version": 1, "routes": {}}), encoding="utf-8"
    )
    (data / "index.json").write_text(json.dumps({"cases": [], "patients": []}), encoding="utf-8")
    (data / "nav-counts.json").write_text(json.dumps({"cohort": 0}), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new local output directory")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--fusion-route", choices=ROUTES, default="direct")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    host = "127.0.0.1"
    origin = f"http://{host}:{args.port}"
    token = secrets.token_urlsafe(32)
    try:
        prepare_demo(args.output)
        psp = PSPStore(args.output / "psp")
        episode = seed_demo(psp)
        uploads = UploadStore(args.output / "uploads", cache=args.output / "model-cache")
        try:
            server = ReviewServer(
                args.output,
                token,
                args.port,
                uploads=uploads,
                psp=psp,
                public_origin=origin,
                fusion_route=args.fusion_route,
            )
        except Exception:
            uploads.close()
            raise
    except FileExistsError:
        parser.error("--output must be a new directory")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with server:
        query = urlencode({"episode": episode["episode_id"]})
        print(f"Открыть вымышленный эпизод: {origin}{server.prefix}psp.html?{query}", flush=True)
        print("Распознавание МРТ отключено. Для остановки нажмите Ctrl+C.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
