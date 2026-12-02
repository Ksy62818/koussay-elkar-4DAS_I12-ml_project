"""Recepteur du webhook GitHub : verifie la requete puis lance un deploiement."""

import hashlib
import hmac
import json
import os

from fastapi import FastAPI, HTTPException, Request
from prefect.deployments import run_deployment

app = FastAPI()

SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
BRANCH = "refs/heads/main"
DEPLOYMENT = "code/ml-pipeline-code"


@app.post("/webhook")
async def webhook(request: Request):
    body = await request.body()
    expected = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    received = request.headers.get("X-Hub-Signature-256", "")
    if not SECRET or not hmac.compare_digest(expected, received):
        raise HTTPException(status_code=401, detail="Signature invalide")
    payload = json.loads(body)
    if payload.get("ref") != BRANCH:
        return {"status": "ignore", "ref": payload.get("ref")}
    await run_deployment(name=DEPLOYMENT, timeout=0)
    return {"status": "deploiement lance", "deployment": DEPLOYMENT}
