"""Local digit demo. The browser captures pixels. Avalanche performs inference."""

from train import Model
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import numpy as np

model = Model("mnist")
model.load("mnist.npz")


def classify(raw):
    image = np.frombuffer(raw, dtype=np.uint8).reshape(28, 28)
    # Match the training images by moving the ink centroid to the center.
    y, x = np.indices(image.shape)
    mass = image.sum()
    if mass:
        dy, dx = [int(np.rint(13.5 - (axis * image).sum() / mass)) for axis in (y, x)]
        image = np.pad(image, 14)[14 - dy : 42 - dy, 14 - dx : 42 - dx]
    return model(image[None]).softmax().data[0].tolist()


class Handler(BaseHTTPRequestHandler):
    def reply(self, mime, body):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.reply("text/html; charset=utf-8", Path("index.html").read_bytes())

    def do_POST(self):
        if self.path != "/predict" or self.headers.get("Content-Length") != "784":
            return self.send_error(400)
        raw = self.rfile.read(784)
        if len(raw) != 784:
            return self.send_error(400)
        self.reply("application/json", json.dumps(classify(raw)).encode())


if __name__ == "__main__":
    print("Open http://127.0.0.1:8765 in your browser", flush=True)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
