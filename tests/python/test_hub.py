"""Files come from the local folder; downloads are asked for and checked."""
import hashlib
import io
import urllib.request

import numpy as np
import pytest
import vein
from test_training import Net
from vein.hub import HubError, find, load

URL = "https://example.com/m"


@pytest.fixture
def model(tmp_path):
    vein.export_model(Net().eval(), (3, 12, 12), tmp_path / "source")
    return (tmp_path / "source").read_bytes()


@pytest.fixture
def web(monkeypatch, model):
    """Stands in for the network, and counts requests."""
    asked = []

    def urlopen(request, timeout):
        asked.append(request.full_url)
        return io.BytesIO(model)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return asked


def test_a_local_file_needs_no_network(lib, tmp_path, model, web):
    (tmp_path / "m.safetensors").write_bytes(model)
    with load("m.safetensors", root=tmp_path, library=lib, sha256=hashlib.sha256(model).hexdigest().upper(), url=URL, download=True) as net:
        assert net.run(np.zeros((1, 12, 12, 3), np.float32)).size == 6
    assert web == []
    with pytest.raises(HubError, match="another SHA-256"):
        find("m.safetensors", root=tmp_path, sha256="0" * 64, url=URL, download=True)
    assert web == []


def test_nothing_is_downloaded_unasked(tmp_path, model, web):
    digest = hashlib.sha256(model).hexdigest()
    for where in ({}, {"url": URL, "sha256": digest}, {"url": URL, "download": True}, {"sha256": digest, "download": True}):
        with pytest.raises(HubError):
            find("m", root=tmp_path / "hub", **where)
    with pytest.raises(HubError, match="https"):
        find("m", root=tmp_path / "hub", url="http://example.com/m", sha256=digest, download=True)
    assert web == [] and not (tmp_path / "hub").exists() or not list((tmp_path / "hub").iterdir())


def test_a_download_is_checked_and_kept(tmp_path, monkeypatch, model, web):
    monkeypatch.setenv("VEIN_HOME", str(tmp_path / "hub"))
    digest = hashlib.sha256(model).hexdigest()
    with pytest.raises(HubError, match="not 000"):
        find("m", url=URL, sha256="0" * 64, download=True)
    with pytest.raises(HubError, match="larger"):
        find("m", url=URL, sha256=digest, download=True, limit=100)
    assert list((tmp_path / "hub").iterdir()) == []
    path = find("m", url=URL, sha256=digest, download=True)
    assert path == tmp_path / "hub" / "m" and path.read_bytes() == model
    assert find("m") == path and len(web) == 3


@pytest.mark.parametrize("name", ["../m", "a/b", "", ".hidden", "m.pt", "M.PTH", "m.ckpt", "pytorch_model.bin"])
def test_unsafe_names_are_refused(tmp_path, name):
    with pytest.raises(HubError):
        find(name, root=tmp_path)


def test_a_pickle_under_another_name_is_refused(lib, tmp_path):
    import torch

    torch.save(Net().state_dict(), tmp_path / "m")
    with pytest.raises(vein.VeinError):
        load("m", root=tmp_path, library=lib)
