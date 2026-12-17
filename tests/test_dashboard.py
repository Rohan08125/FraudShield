import asyncio
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from shield.replay import replay


@pytest.mark.benchmark
def test_live_demo(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB", str(tmp_path/"demo.db"))
    from shield import api
    api.initialize()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        monkeypatch.setenv("API_URL", url)
        server = uvicorn.Server(uvicorn.Config(api.app, log_level="warning"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            assert server.started
            for _ in range(2):
                asyncio.run(replay(url, "smoke", count=40, stress=.5, delay=0))
            with httpx.Client(base_url=url) as client:
                stats = client.get("/monitor").json()
                assert stats["n"] == 40
                assert 0 < stats["alerts"] < 40
            app = AppTest.from_file("dashboard.py", default_timeout=60).run()
            assert not app.exception and not app.error
            assert app.metric[0].value == "40"
            app.sidebar.radio[0].set_value("Alert review").run()
            assert not app.exception and not app.error
            next(b for b in app.button if b.label == "Record decision").click().run()
            assert httpx.get(url+"/monitor").json()["reviewed"] == 1
            app.sidebar.radio[0].set_value("Model evaluation").run()
            assert not app.exception and not app.error
            assert app.select_slider
        finally:
            server.should_exit = True
            worker.join(timeout=10)
