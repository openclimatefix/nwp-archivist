"""Credentials for an S3 store whose token service the AWS SDK for Rust cannot use.

Source Cooperative gives a service account an API key, which its token service at
`https://data.source.coop/.sts` exchanges for S3 credentials that last an hour, through the standard
`AssumeRoleWithWebIdentity` call. The AWS SDK for Rust inside Icechunk refuses the answer, because
the service returns `FullAccess` where an ARN is expected ("ARN must have 6 components"). So the
recorder makes the call itself and hands the credentials to Icechunk, which calls again before they
expire.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final
from xml.etree import ElementTree

import httpx
import icechunk

_SESSION_NAME: Final[str] = "nwp-archivist"
_TIMEOUT_SECONDS: Final[float] = 30.0
# Icechunk renews credentials only about a minute before they expire, so a clock running slow by
# more than that would send expired credentials. Reporting the expiry earlier leaves a margin.
_RENEWAL_MARGIN: Final[timedelta] = timedelta(minutes=5)


@dataclass(frozen=True)
class WebIdentity:
    """Where and how to exchange a token file for S3 credentials.

    Attributes:
        sts_endpoint_url: The token service, such as `https://data.source.coop/.sts`.
        role_arn: The role to assume, such as
            `arn:aws:iam::<service-account-id>:role/FullAccess` on Source Cooperative.
        token_file: The file holding the token (a Source Cooperative API key). It is read at every
            exchange, so a replaced key takes effect without a restart.
    """

    sts_endpoint_url: str
    role_arn: str
    token_file: Path

    def __call__(self) -> icechunk.S3StaticCredentials:
        """Exchange the token for credentials. Icechunk calls this whenever they near expiry."""
        response = httpx.post(
            self.sts_endpoint_url,
            data={
                "Action": "AssumeRoleWithWebIdentity",
                "Version": "2011-06-15",
                "RoleArn": self.role_arn,
                "RoleSessionName": _SESSION_NAME,
                "WebIdentityToken": self.token_file.read_text().strip(),
            },
            timeout=_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return parse_credentials(response.text)


def parse_credentials(body: str) -> icechunk.S3StaticCredentials:
    """Read the credentials from an `AssumeRoleWithWebIdentity` answer.

    The role ARN fields of the answer are not read, because Source Cooperative's are not ARNs.
    Elements are matched by local name, because AWS puts its answer in the STS XML namespace and
    Source Cooperative uses none.
    """
    root = ElementTree.fromstring(body)
    credentials = next((e for e in root.iter() if _local_name(e) == "Credentials"), None)
    if credentials is None:
        raise ValueError("the token service's answer holds no Credentials element")

    def field(name: str) -> str:
        text = next((e.text for e in credentials if _local_name(e) == name), None)
        if not text:
            raise ValueError(f"the token service's answer has no {name}")
        return text

    expiration = datetime.fromisoformat(field("Expiration"))
    # A time without an offset is UTC in STS answers, not the machine's local time.
    if expiration.tzinfo is None:
        expiration = expiration.replace(tzinfo=UTC)
    expiration = expiration.astimezone(UTC) - _RENEWAL_MARGIN
    return icechunk.S3StaticCredentials(
        access_key_id=field("AccessKeyId"),
        secret_access_key=field("SecretAccessKey"),
        session_token=field("SessionToken"),
        expires_after=expiration,
    )


def _local_name(element: ElementTree.Element) -> str:
    """An element's tag without its `{namespace}` prefix."""
    return element.tag.rpartition("}")[2]


def web_identity_from_env(environ: Mapping[str, str] = os.environ) -> WebIdentity | None:
    """The token exchange named by the standard AWS variables, or `None` if any is unset.

    The variables are `AWS_ENDPOINT_URL_STS`, `AWS_ROLE_ARN`, and `AWS_WEB_IDENTITY_TOKEN_FILE`,
    which Source Cooperative's documentation tells a service account to set.
    """
    endpoint = environ.get("AWS_ENDPOINT_URL_STS")
    role_arn = environ.get("AWS_ROLE_ARN")
    token_file = environ.get("AWS_WEB_IDENTITY_TOKEN_FILE")
    if not (endpoint and role_arn and token_file):
        return None
    return WebIdentity(sts_endpoint_url=endpoint, role_arn=role_arn, token_file=Path(token_file))
