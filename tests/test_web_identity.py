"""Tests of the token exchange that gives Icechunk S3 credentials on Source Cooperative."""

import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import parse_qs

import httpx
import numpy as np
import pytest

from nwp_archivist.store import StoreLocation
from nwp_archivist.web_identity import WebIdentity, parse_credentials, web_identity_from_env

# The shape of Source Cooperative's answer as observed on 2026-12-18: no XML namespace, and a
# non-ARN `Arn`, which the AWS SDK for Rust rejects.
ANSWER = """<?xml version="1.0" encoding="UTF-8"?>
<AssumeRoleWithWebIdentityResponse>
  <AssumeRoleWithWebIdentityResult>
    <AssumedRoleUser><AssumedRoleId>FullAccess</AssumedRoleId><Arn>FullAccess</Arn></AssumedRoleUser>
    <Credentials>
      <AccessKeyId>testing</AccessKeyId>
      <SecretAccessKey>testing</SecretAccessKey>
      <SessionToken>session-token</SessionToken>
      <Expiration>2026-12-18T11:14:42.218Z</Expiration>
    </Credentials>
  </AssumeRoleWithWebIdentityResult>
</AssumeRoleWithWebIdentityResponse>"""


class _FakeTokenService(BaseHTTPRequestHandler):
    requests: ClassVar[list[dict[str, list[str]]]] = []

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        _FakeTokenService.requests.append(parse_qs(body))
        self.send_response(200)
        self.send_header("Content-Type", "text/xml")
        self.end_headers()
        self.wfile.write(ANSWER.encode())

    def log_message(self, format: str, *args: object) -> None:
        pass


class _RefusingTokenService(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(403)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def token_service() -> Iterator[str]:
    _FakeTokenService.requests = []
    server = HTTPServer(("127.0.0.1", 0), _FakeTokenService)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/.sts"
    server.shutdown()


@pytest.fixture
def token_file(tmp_path: Path) -> Path:
    path = tmp_path / "key"
    path.write_text("sck_example\n")  # as saved by pasting into `cat`, with a final newline
    return path


def test_the_answer_is_read_without_its_role_arn() -> None:
    credentials = parse_credentials(ANSWER)
    assert credentials.access_key_id == "testing"
    assert credentials.session_token == "session-token"
    # Five minutes before the stated expiry, so that a slightly slow clock still renews in time.
    assert credentials.expires_after == datetime(2026, 12, 18, 11, 9, 42, 218000, tzinfo=UTC)
    # Icechunk refuses any time zone object but `datetime.timezone.utc`.
    assert credentials.expires_after is not None
    assert credentials.expires_after.tzinfo is UTC


def test_an_answer_in_the_aws_namespace_is_read_too() -> None:
    namespaced = ANSWER.replace(
        "<AssumeRoleWithWebIdentityResponse>",
        '<AssumeRoleWithWebIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">',
    )
    assert parse_credentials(namespaced).access_key_id == "testing"


def test_an_expiry_without_an_offset_is_read_as_utc() -> None:
    credentials = parse_credentials(ANSWER.replace("42.218Z", "42.218"))
    assert credentials.expires_after == datetime(2026, 12, 18, 11, 9, 42, 218000, tzinfo=UTC)


def test_a_refused_exchange_raises(tmp_path: Path, token_file: Path) -> None:
    server = HTTPServer(("127.0.0.1", 0), _RefusingTokenService)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        identity = WebIdentity(
            sts_endpoint_url=f"http://127.0.0.1:{server.server_port}/.sts",
            role_arn="arn:aws:iam::x:role/FullAccess",
            token_file=token_file,
        )
        with pytest.raises(httpx.HTTPStatusError) as raised:
            identity()
        assert "sck_example" not in str(raised.value)
    finally:
        server.shutdown()


def test_an_answer_without_credentials_is_an_error() -> None:
    with pytest.raises(ValueError, match="Credentials"):
        parse_credentials('<Error xmlns="https://sts.amazonaws.com/doc/2011-06-15/"/>')


def test_the_exchange_sends_the_role_and_the_key_without_its_newline(
    token_service: str, token_file: Path
) -> None:
    role = "arn:aws:iam::jack-kelly--nwp-gb:role/FullAccess"
    WebIdentity(sts_endpoint_url=token_service, role_arn=role, token_file=token_file)()
    (request,) = _FakeTokenService.requests
    assert request["Action"] == ["AssumeRoleWithWebIdentity"]
    assert request["RoleArn"] == [role]
    assert request["WebIdentityToken"] == ["sck_example"]


def test_the_exchange_is_configured_only_when_all_three_variables_are_set() -> None:
    environ = {
        "AWS_ENDPOINT_URL_STS": "https://data.source.coop/.sts",
        "AWS_ROLE_ARN": "arn:aws:iam::x:role/FullAccess",
        "AWS_WEB_IDENTITY_TOKEN_FILE": "/home/user/.source-coop/key",
    }
    identity = web_identity_from_env(environ)
    assert identity == WebIdentity(
        sts_endpoint_url="https://data.source.coop/.sts",
        role_arn="arn:aws:iam::x:role/FullAccess",
        token_file=Path("/home/user/.source-coop/key"),
    )
    for name in environ:
        assert web_identity_from_env({k: v for k, v in environ.items() if k != name}) is None


def test_a_repository_is_written_and_reopened_with_exchanged_credentials(
    token_service: str, token_file: Path, s3_endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import boto3
    import icechunk
    import zarr

    # Only the exchanged credentials may reach the S3 server.
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
    boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        region_name="eu-west-2",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    ).create_bucket(Bucket="archive", CreateBucketConfiguration={"LocationConstraint": "eu-west-2"})
    location = StoreLocation(
        root="s3://archive/nwp-gb",
        s3_endpoint_url=s3_endpoint,
        web_identity=WebIdentity(
            sts_endpoint_url=token_service,
            role_arn="arn:aws:iam::x:role/FullAccess",
            token_file=token_file,
        ),
    )
    repository = icechunk.Repository.create(location.storage("tiny"))
    session = repository.writable_session("main")
    zarr.create_array(session.store, name="x", shape=(3,), dtype="int8")[:] = [1, 2, 3]
    session.commit("one")
    reopened = icechunk.Repository.open(location.storage("tiny"))
    values = zarr.open_array(reopened.readonly_session("main").store, path="x")[:]
    np.testing.assert_array_equal(values, [1, 2, 3])
    assert _FakeTokenService.requests
