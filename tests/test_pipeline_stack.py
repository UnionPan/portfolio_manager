"""CDK assertions on the data-pipeline stack: cost guards and alert routing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

cdk = pytest.importorskip("aws_cdk")
from aws_cdk.assertions import Match, Template  # noqa: E402

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPELINE))
from data_stack import DataPipelineStack  # noqa: E402
from pm_pipeline import lake  # noqa: E402

EMAIL = json.loads((PIPELINE / "cdk.json").read_text())["context"]["alert_email"]


@pytest.fixture(scope="module")
def template() -> Template:
    app = cdk.App()
    stack = DataPipelineStack(app, "Test", alert_email=EMAIL, gcp_transfer_subject_id="1234567890",
                              env=cdk.Environment(account="123456789012", region="us-east-1"))
    return Template.from_stack(stack)


def test_alert_email_is_the_configured_address() -> None:
    assert EMAIL == "yp1170@nyu.edu"


def test_alerts_go_to_exactly_one_email(template: Template) -> None:
    subs = template.find_resources("AWS::SNS::Subscription")
    assert len(subs) == 1
    (sub,) = subs.values()
    assert sub["Properties"]["Protocol"] == "email"
    assert sub["Properties"]["Endpoint"] == EMAIL
    template.resource_count_is("AWS::SNS::Topic", 1)


def test_every_alarm_and_budget_notifies_only_the_topic(template: Template) -> None:
    topic_id = next(iter(template.find_resources("AWS::SNS::Topic")))
    for alarm in template.find_resources("AWS::CloudWatch::Alarm").values():
        assert alarm["Properties"]["AlarmActions"] == [{"Ref": topic_id}]
        assert "OKActions" not in alarm["Properties"]
    (budget,) = template.find_resources("AWS::Budgets::Budget").values()
    for n in budget["Properties"]["NotificationsWithSubscribers"]:
        assert n["Subscribers"] == [{"SubscriptionType": "SNS", "Address": {"Ref": topic_id}}]


def test_budget_is_scoped_to_project_tag(template: Template) -> None:
    template.has_resource_properties("AWS::Budgets::Budget", {"Budget": Match.object_like({
        "BudgetLimit": {"Amount": 10, "Unit": "USD"},
        "CostFilters": {"TagKeyValue": ["user:project$portfolio-manager"]},
    })})


def test_no_always_on_infrastructure(template: Template) -> None:
    resources = {r["Type"] for r in template.to_json()["Resources"].values()}
    for costly in ("AWS::EC2::NatGateway", "AWS::EC2::Instance", "AWS::EC2::VPC",
                   "AWS::EC2::EIP", "AWS::RDS::DBInstance", "AWS::ECS::Service"):
        assert costly not in resources


def test_bucket_is_private_encrypted_and_retained(template: Template) -> None:
    template.has_resource("AWS::S3::Bucket", {
        "DeletionPolicy": "Retain",
        "Properties": Match.object_like({
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True, "BlockPublicPolicy": True,
                "IgnorePublicAcls": True, "RestrictPublicBuckets": True},
            "BucketEncryption": Match.any_value(),
            "VersioningConfiguration": {"Status": "Enabled"},
        }),
    })


def test_athena_scan_cap(template: Template) -> None:
    template.has_resource_properties("AWS::Athena::WorkGroup", {
        "Name": "pm",
        "WorkGroupConfiguration": Match.object_like({
            "BytesScannedCutoffPerQuery": 1024 ** 3,
            "EnforceWorkGroupConfiguration": True,
        }),
    })


def test_schedules_run_in_new_york_time(template: Template) -> None:
    schedules = template.find_resources("AWS::Scheduler::Schedule")
    by_name = {s["Properties"]["Name"]: s["Properties"] for s in schedules.values()}
    assert set(by_name) == {"pm-token-keeper", "pm-collect-quotes", "pm-end-of-day",
                            "pm-daily-history", "pm-dividends", "pm-macro", "pm-cost-tag",
                            "pm-fundamentals", "pm-insider-trades", "pm-short-interest", "pm-analyst-ratings",
                            "pm-account"}
    for props in by_name.values():
        assert props["ScheduleExpressionTimezone"] == "America/New_York"
    assert by_name["pm-collect-quotes"]["ScheduleExpression"] == "cron(0/5 9-16 ? * MON-FRI *)"
    assert by_name["pm-end-of-day"]["ScheduleExpression"] == "cron(30 16 ? * MON-FRI *)"
    # daily bars are published after the evening: collect them the next morning
    assert by_name["pm-daily-history"]["ScheduleExpression"] == "cron(0 7 ? * TUE-SAT *)"
    assert by_name["pm-dividends"]["ScheduleExpression"] == "cron(30 6 ? * TUE-SAT *)"
    assert by_name["pm-fundamentals"]["ScheduleExpression"] == "cron(0 5 ? * SAT *)"
    assert by_name["pm-analyst-ratings"]["ScheduleExpression"] == "cron(15 18 ? * MON-FRI *)"
    # before the GCP mirror (07:30 ET in winter) and Monday's 09:00 risk check
    assert by_name["pm-account"]["ScheduleExpression"] == "cron(0 7 ? * MON *)"


def test_lambdas_are_arm64_python313(template: Template) -> None:
    fns = template.find_resources("AWS::Lambda::Function")
    assert len(fns) == 11
    for fn in fns.values():
        assert fn["Properties"]["Runtime"] == "python3.13"
        assert fn["Properties"]["Architectures"] == ["arm64"]


def test_only_token_keeper_can_write_the_session(template: Template) -> None:
    writers = []
    for pid, pol in template.find_resources("AWS::IAM::Policy").items():
        for stmt in pol["Properties"]["PolicyDocument"]["Statement"]:
            actions = stmt["Action"] if isinstance(stmt["Action"], list) else [stmt["Action"]]
            if "ssm:PutParameter" in actions:
                writers.append(pid)
    assert len(writers) == 1 and "tokenkeeper" in writers[0].lower()


def test_every_job_has_a_failure_alarm(template: Template) -> None:
    fns = template.find_resources("AWS::Lambda::Function")
    alarms = template.find_resources("AWS::CloudWatch::Alarm")
    assert len(alarms) == len(fns) == 11


def test_glue_tables(template: Template) -> None:
    tables = {t["Properties"]["TableInput"]["Name"]: t["Properties"]["TableInput"]
              for t in template.find_resources("AWS::Glue::Table").values()}
    assert set(tables) == {"bars_1m", "quotes", "bars_1d", "earnings", "macro_daily", "universe", "dividends",
                           "fundamentals", "insider_trades", "short_interest", "analyst_ratings"}
    partitioned = {n for n, t in tables.items() if t.get("PartitionKeys")}
    assert partitioned == {"bars_1m", "quotes", "earnings", "analyst_ratings"}
    # the columns are the lake's schemas
    names = [c["Name"] for c in tables["insider_trades"]["StorageDescriptor"]["Columns"]]
    assert names == lake.INSIDER_SCHEMA.names


def test_sec_requests_name_the_alert_address(template: Template) -> None:
    for fn in template.find_resources("AWS::Lambda::Function").values():
        assert fn["Properties"]["Environment"]["Variables"]["SEC_CONTACT"] == EMAIL


def test_gcp_mirror_role_is_read_only_and_trusts_one_google_identity(template: Template) -> None:
    roles = {k: r for k, r in template.find_resources("AWS::IAM::Role").items()
             if r["Properties"].get("RoleName") == "pm-gcp-transfer-reader"}
    assert len(roles) == 1
    (role_id, role), = roles.items()
    (stmt,) = role["Properties"]["AssumeRolePolicyDocument"]["Statement"]
    assert stmt["Action"] == "sts:AssumeRoleWithWebIdentity"
    assert stmt["Principal"] == {"Federated": "accounts.google.com"}
    assert stmt["Condition"] == {"StringEquals": {"accounts.google.com:sub": "1234567890"}}
    actions = set()
    for pol in template.find_resources("AWS::IAM::Policy").values():
        if any(r.get("Ref") == role_id for r in pol["Properties"]["Roles"]):
            for st in pol["Properties"]["PolicyDocument"]["Statement"]:
                actions.update(st["Action"] if isinstance(st["Action"], list) else [st["Action"]])
    assert actions == {"s3:ListBucket", "s3:GetBucketLocation", "s3:GetObject"}
    # it can read everything the mirror copies (pipeline/gcp/main.tf: the tables and snapshots/)
    readable = json.dumps([p["Properties"]["PolicyDocument"] for p in template.find_resources("AWS::IAM::Policy").values()
                           if any(r.get("Ref") == role_id for r in p["Properties"]["Roles"])])
    for prefix in ("bars_1d", "universe", "dividends", "fundamentals", "insider_trades", "history"):
        assert f"/{prefix}/*" in readable


def test_lambda_bundle_holds_only_the_collectors(tmp_path: Path) -> None:
    app = cdk.App(outdir=str(tmp_path))
    DataPipelineStack(app, "Bundle", alert_email=EMAIL,
                      env=cdk.Environment(account="123456789012", region="us-east-1"))
    app.synth()
    bundles = [d for d in tmp_path.glob("asset.*") if (d / "pm_pipeline").is_dir()]
    assert bundles
    for bundle in bundles:
        top = {p.name for p in bundle.iterdir()}
        assert "pm_pipeline" in top and "universe.csv" in top
        assert not top & {"gcp", "vol_pipeline", "cdk.out", "app.py", "data_stack.py"}


def test_jobs_that_rewrite_a_whole_file_never_run_twice_at_once(template: Template) -> None:
    single = {f["Properties"]["FunctionName"] for f in template.find_resources("AWS::Lambda::Function").values()
              if f["Properties"].get("ReservedConcurrentExecutions") == 1}
    assert single == {"pm-daily-history", "pm-dividends", "pm-fundamentals", "pm-insider-trades", "pm-short-interest"}
