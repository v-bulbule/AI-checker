"""Wake service for the on-demand GPU instance. AWS Lambda (Python 3.12), exposed as a Function URL.

  POST /wake   start the instance if it is stopped (idempotent). Safe to call every few seconds while waiting.
  GET  /state  current state only.
Response: {"state": "stopped|starting|running|stopping|error", "instanceId": "..."}.
It only starts/describes ONE instance (IAM policy: infra/aws/iam/lambda_wake_policy.json) and checks a shared secret in X-Wake-Key.
Readiness of the AI service itself is probed by the caller (the backend) against http://<private-ip>:8080/ready."""
import hmac
import json
import os

import boto3
from botocore.exceptions import ClientError

EC2 = boto3.client("ec2")
INSTANCE_ID = os.environ["INSTANCE_ID"]
WAKE_KEY = os.environ["WAKE_KEY"]
_STATE = {"pending": "starting", "running": "running", "stopping": "stopping", "stopped": "stopped",
          "shutting-down": "error", "terminated": "error"}


def _reply(code: int, body: dict) -> dict:
    return {"statusCode": code, "headers": {"content-type": "application/json", "cache-control": "no-store"}, "body": json.dumps(body)}


def _state() -> str:
    r = EC2.describe_instances(InstanceIds=[INSTANCE_ID])
    return r["Reservations"][0]["Instances"][0]["State"]["Name"]


def handler(event, _context):
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    if not hmac.compare_digest(headers.get("x-wake-key", ""), WAKE_KEY):
        return _reply(401, {"error": "unauthorized"})
    http = (event.get("requestContext") or {}).get("http") or {}
    path, method = event.get("rawPath", "/"), http.get("method", "GET")
    try:
        state = _state()
        if method == "POST" and path.endswith("/wake") and state == "stopped":
            try:
                EC2.start_instances(InstanceIds=[INSTANCE_ID])
                state = "pending"
            except ClientError as e:                       # e.g. it just began stopping: the caller asks again in a few seconds
                if e.response["Error"]["Code"] != "IncorrectInstanceState":
                    raise
                state = "stopping"
        return _reply(200, {"state": _STATE.get(state, "error"), "instanceId": INSTANCE_ID})
    except Exception as e:  # noqa: BLE001
        return _reply(500, {"state": "error", "error": type(e).__name__})
