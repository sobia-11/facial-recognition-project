"""Offline API checks. Writes only to a temporary gallery."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from fastapi.testclient import TestClient
from PIL import Image, ImageEnhance
import av
from backend import main
from backend.model import read_gallery, match, unit
import numpy as np


def run(folder, sample):
    main.STORE = folder / "gallery.json"
    main.os.environ.pop("USE_LFW_GALLERY", None)
    legacy = folder / "legacy.json"
    legacy.write_text(main.json.dumps({"Demo": [1]*128}))
    assert match(unit([1]*128), read_gallery(legacy), .9)["name"] == "Demo"
    with TestClient(main.app) as client:
        assert client.get("/health").json()["ok"], main.health()
        assert client.get("/").status_code == 200
        assert client.get("/gallery").json() == []
        bad = {"file": ("bad.jpg", b"bad")}
        for route in ["/image", "/video"]:
            assert client.post(route, files=bad).status_code == 400
        blank = BytesIO()
        Image.new("RGB", (200,200)).save(blank, "PNG")
        assert client.post("/image", files={"file": blank.getvalue()}).json()["faces"] == []
        assert client.post("/webcam", files=bad, data={"frame_skip": 1}).status_code == 422
        assert client.post("/webcam", files=bad, data={"frame_index": 1}).json()["reuse"]
        if not sample:
            print("Basic checks passed. Supply a single-face photo for the full check.")
            return
        im = Image.open(sample).convert("RGB")
        photos = []
        for factor in [1, .95]:
            buf = BytesIO()
            ImageEnhance.Brightness(im).enhance(factor).save(buf, "PNG")
            photos.append(("files", ("demo.png", buf.getvalue())))
        upload = {"file": photos[0][1]}
        assert client.post("/image", files=upload).json()["faces"][0]["name"] == "Unknown"
        r = client.post("/enrol", files=photos, data={"name":"Demo"})
        assert r.status_code == 200, r.text
        assert read_gallery(main.STORE)["Demo"]["photos"] == 2
        for route in ["/image", "/webcam"]:
            face = client.post(route, files=upload, data={"threshold":-1}).json()["faces"][0]
            assert face["name"] == "Demo" and abs(face["distance"]**2 - 2*(1-face["similarity"])) < .0001
            print(route, face)
        video = folder / "input.mp4"
        with av.open(str(video), "w") as dest:
            stream = dest.add_stream("libx264", rate=12)
            stream.width = stream.height = 320
            for _ in range(12):
                frame = av.VideoFrame.from_image(im.resize((320,320)))
                for packet in stream.encode(frame):
                    dest.mux(packet)
            for packet in stream.encode():
                dest.mux(packet)
        for skip in (2,3,4):
            r = client.post("/video", files={"file": video.read_bytes()}, data={"frame_skip": skip})
            assert r.status_code == 200, r.text[:200]
            assert int(r.headers["X-Runs"]) == 12 // skip
            print(skip, r.headers["X-Hits"], "hits")
            with av.open(BytesIO(r.content)) as clip:
                assert len(list(clip.decode(video=0))) == 12
        assert client.delete("/gallery/Demo").status_code == 200
        assert read_gallery(main.STORE) == {}
        print("Full smoke checks passed.")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        run(Path(temp), sys.argv[1] if len(sys.argv)>1 else None)
