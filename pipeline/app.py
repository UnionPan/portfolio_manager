"""CDK entry point for the data pipeline.

    cd pipeline
    npx aws-cdk@2 deploy            # uses cdk.json: this venv, alert email

The account and region come from your AWS profile (CDK_DEFAULT_ACCOUNT /
CDK_DEFAULT_REGION), so nothing account-specific lives in the code.
"""

from __future__ import annotations

import os

import aws_cdk as cdk
from data_stack import PROJECT_TAG, DataPipelineStack

app = cdk.App()
alert_email = app.node.try_get_context("alert_email")
if not alert_email:
    raise SystemExit("set the alert email in cdk.json context (alert_email)")

DataPipelineStack(
    app, "PortfolioManagerData",
    alert_email=alert_email,
    gcp_transfer_subject_id=app.node.try_get_context("gcp_transfer_subject_id"),
    description="Portfolio manager: market-data pipeline (S3 + Athena + Lambda)",
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1"),
    ),
)
cdk.Tags.of(app).add(*PROJECT_TAG)
app.synth()
