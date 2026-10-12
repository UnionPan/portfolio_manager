"""CDK stack for the market-data pipeline.

    EventBridge Scheduler (America/New_York)
      ├─ 08:00 daily          → token_keeper   (renew Robinhood session, freshness check)
      ├─ every 5 min, RTH     → collect_quotes (bid/ask snapshots)
      ├─ 16:30 weekdays       → end_of_day     (1-minute bars, merge quotes)
      ├─ 07:00 Tue-Sat        → daily_history  (previous session's daily bars since 2016, earnings)
      ├─ 18:00 weekdays       → macro          (FRED, all vintages)
      └─ 07:00 daily          → Cost Explorer: keep the `project` cost-allocation tag active
    S3 (Parquet)  ←→  Glue tables (partition projection)  ←  Athena workgroup `pm`
    Failures and budget  →  SNS topic  →  one email address, nothing else

Serverless only: no VPC, NAT gateway, database server or public IP, so the
monthly cost is cents plus whatever you query.
"""

from __future__ import annotations

from pathlib import Path

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack, TimeZone
from aws_cdk import aws_athena as athena
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_cloudwatch as cw
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_glue as glue
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_scheduler as scheduler
from aws_cdk import aws_scheduler_targets as targets
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as subs
from aws_cdk import aws_ssm as ssm
from constructs import Construct

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_TAG = ("project", "portfolio-manager")
TOKEN_PARAMETER = "/pm/robinhood/oauth"
FRED_KEY_PARAMETER = "/pm/fred/api_key"
# AWS SDK for pandas publishes its layer ARNs as public SSM parameters.
SDK_PANDAS_LAYER = "/aws/service/aws-sdk-pandas/3.17.1/py3.13/arm64/layer-arn"
PARTITIONS_FROM = "2016-01-01"   # earliest `dt` Athena will consider (room for backfills)
MONTHLY_BUDGET_USD = 10
# Tables copied to the GCP mirror (everything except Athena's scratch results)
MIRRORED_TABLES = ("bars_1m", "quotes", "bars_1d", "earnings", "macro_daily", "universe", "dividends")

# (name, type) per table; `dt` partitions are added by projection.
BARS_COLUMNS = [
    ("symbol", "string"), ("ts", "timestamp"), ("open", "double"), ("high", "double"),
    ("low", "double"), ("close", "double"), ("volume", "bigint"), ("session", "string"),
    ("asset_class", "string"), ("source", "string"), ("ingested_at", "timestamp"),
]
QUOTES_COLUMNS = [
    ("snapshot_ts", "timestamp"), ("symbol", "string"), ("bid", "double"), ("ask", "double"),
    ("last_trade_price", "double"), ("last_trade_ts", "timestamp"), ("bid_ts", "timestamp"),
    ("ask_ts", "timestamp"), ("previous_close", "double"), ("previous_close_date", "date"),
    ("state", "string"), ("source", "string"), ("observed_at", "timestamp"),
]
MACRO_COLUMNS = [
    ("series_id", "string"), ("date", "date"), ("value", "double"),
    ("realtime_start", "date"), ("realtime_end", "date"), ("ingested_at", "timestamp"),
]
DAILY_COLUMNS = [
    ("symbol", "string"), ("date", "date"), ("open", "double"), ("high", "double"),
    ("low", "double"), ("close", "double"), ("volume", "bigint"), ("asset_class", "string"),
    ("adjustment", "string"), ("source", "string"), ("ingested_at", "timestamp"),
]
EARNINGS_COLUMNS = [
    ("symbol", "string"), ("fiscal_year", "int"), ("fiscal_quarter", "int"),
    ("report_date", "date"), ("timing", "string"), ("verified", "boolean"),
    ("eps_estimate", "double"), ("eps_actual", "double"), ("source", "string"),
    ("ingested_at", "timestamp"),
]
DIVIDENDS_COLUMNS = [
    ("symbol", "string"), ("ex_date", "date"), ("amount", "double"), ("source", "string"),
    ("ingested_at", "timestamp"),
]
UNIVERSE_COLUMNS = [
    ("symbol", "string"), ("name", "string"), ("asset_class", "string"), ("sector", "string"),
    ("reason", "string"), ("snapshot_date", "date"), ("history_start", "date"),
]


class DataPipelineStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, alert_email: str,
                 gcp_transfer_subject_id: str | None = None, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ---- Storage ---------------------------------------------------- #
        bucket = s3.Bucket(
            self, "Data",
            bucket_name=f"pm-data-{self.account}-{self.region}",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            # an accidental overwrite stays recoverable for a year; the tables rewritten in place
            # are also kept, version by version and indefinitely, under snapshots/ (pm_pipeline.lake)
            versioned=True,
            lifecycle_rules=[
                s3.LifecycleRule(id="athena-results", prefix="athena-results/",
                                 expiration=Duration.days(7)),
                s3.LifecycleRule(id="old-versions",
                                 noncurrent_version_expiration=Duration.days(365),
                                 abort_incomplete_multipart_upload_after=Duration.days(1)),
            ],
            removal_policy=RemovalPolicy.RETAIN,  # the data outlives the stack
        )

        # ---- Alerts: one topic, one email subscriber -------------------- #
        topic = sns.Topic(self, "Alerts", topic_name="pm-alerts",
                          display_name="Portfolio manager data pipeline", enforce_ssl=True)
        topic.add_subscription(subs.EmailSubscription(alert_email))
        for service in ("cloudwatch.amazonaws.com", "budgets.amazonaws.com"):
            topic.add_to_resource_policy(iam.PolicyStatement(
                principals=[iam.ServicePrincipal(service)],
                actions=["sns:Publish"],
                resources=[topic.topic_arn],
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            ))

        # ---- Lambdas ---------------------------------------------------- #
        layer = lambda_.LayerVersion.from_layer_version_arn(
            self, "SdkPandas", ssm.StringParameter.value_for_string_parameter(self, SDK_PANDAS_LAYER))
        code = lambda_.Code.from_asset(str(PIPELINE_DIR), exclude=[
            "cdk.out", "cdk.json", "app.py", "data_stack.py", "README.md", "gcp", "vol_pipeline",
            "**/__pycache__", "*.pyc",
        ])
        def param_arn(name: str) -> str:
            return f"arn:aws:ssm:{self.region}:{self.account}:parameter{name}"

        read_token = iam.PolicyStatement(actions=["ssm:GetParameter"],
                                         resources=[param_arn(TOKEN_PARAMETER)])

        def function(name: str, handler: str, *, memory: int, timeout: Duration,
                     retries: int, max_age: Duration, description: str) -> lambda_.Function:
            log_group = logs.LogGroup(self, f"{name}Logs", log_group_name=f"/aws/lambda/pm-{name}",
                                      retention=logs.RetentionDays.ONE_MONTH,
                                      removal_policy=RemovalPolicy.DESTROY)
            fn = lambda_.Function(
                self, name, function_name=f"pm-{name}", description=description,
                runtime=lambda_.Runtime.PYTHON_3_13, architecture=lambda_.Architecture.ARM_64,
                handler=f"pm_pipeline.handlers.{handler}", code=code, layers=[layer],
                memory_size=memory, timeout=timeout, log_group=log_group,
                retry_attempts=retries, max_event_age=max_age,
                environment={
                    "DATA_BUCKET": bucket.bucket_name,
                    "TOKEN_PARAMETER": TOKEN_PARAMETER,
                    "FRED_KEY_PARAMETER": FRED_KEY_PARAMETER,
                    "REFRESH_BELOW_DAYS": "2",
                },
            )
            return fn

        token_keeper = function(
            "token-keeper", "token_keeper", memory=512, timeout=Duration.minutes(2),
            retries=0, max_age=Duration.hours(1),
            description="Renew the Robinhood session when < 2 days remain; check data freshness")
        quotes = function(
            "collect-quotes", "collect_quotes", memory=512, timeout=Duration.seconds(90),
            retries=0, max_age=Duration.minutes(2),
            description="Bid/ask snapshot of the universe every 5 minutes in market hours")
        end_of_day = function(
            "end-of-day", "end_of_day", memory=1024, timeout=Duration.minutes(10),
            retries=2, max_age=Duration.hours(2),
            description="1-minute bars for the day, merge quote snapshots, universe snapshot")
        daily_history = function(
            "daily-history", "daily_history", memory=1024, timeout=Duration.minutes(10),
            retries=1, max_age=Duration.hours(2),
            description="Official daily bars since 2016 (rewritten nightly) and earnings dates")
        dividends = function(
            "dividends", "dividends", memory=512, timeout=Duration.minutes(5),
            retries=1, max_age=Duration.hours(2),
            description="Cash dividends since 2016 from Yahoo Finance (for total returns)")
        macro = function(
            # 1 GB: NFCI/STLFSI4 carry ~400k/250k vintage rows. No whole-job retry:
            # each FRED request is retried inside the job instead.
            "macro", "macro", memory=1024, timeout=Duration.minutes(15),
            retries=0, max_age=Duration.hours(2),
            description="FRED series with all vintages")

        bucket.grant_read(token_keeper)
        for fn in (quotes, end_of_day, daily_history, dividends, macro):
            bucket.grant_read_write(fn)
        for fn in (token_keeper, quotes, end_of_day, daily_history):
            fn.add_to_role_policy(read_token)
        # Only the token keeper may rotate the session (refresh tokens are single-use).
        token_keeper.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter"], resources=[param_arn(TOKEN_PARAMETER)]))
        macro.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"], resources=[param_arn(FRED_KEY_PARAMETER)]))

        # ---- Schedules (US/Eastern, so DST is handled) ------------------ #
        def cron(**kw) -> scheduler.ScheduleExpression:
            return scheduler.ScheduleExpression.cron(time_zone=TimeZone.AMERICA_NEW_YORK, **kw)

        def invoke(fn: lambda_.Function, max_age: Duration) -> targets.LambdaInvoke:
            return targets.LambdaInvoke(fn, retry_attempts=2, max_event_age=max_age)

        scheduler.Schedule(self, "TokenKeeperSchedule", schedule_name="pm-token-keeper",
                           schedule=cron(minute="0", hour="8"),
                           target=invoke(token_keeper, Duration.hours(1)))
        scheduler.Schedule(self, "QuotesSchedule", schedule_name="pm-collect-quotes",
                           schedule=cron(minute="0/5", hour="9-16", week_day="MON-FRI"),
                           target=invoke(quotes, Duration.minutes(2)))
        scheduler.Schedule(self, "EndOfDaySchedule", schedule_name="pm-end-of-day",
                           schedule=cron(minute="30", hour="16", week_day="MON-FRI"),
                           target=invoke(end_of_day, Duration.hours(2)))
        scheduler.Schedule(self, "DailyHistorySchedule", schedule_name="pm-daily-history",
                           # next morning: a day's daily bar is published after 17:00 ET
                           schedule=cron(minute="0", hour="7", week_day="TUE-SAT"),
                           target=invoke(daily_history, Duration.hours(2)))
        scheduler.Schedule(self, "DividendsSchedule", schedule_name="pm-dividends",
                           # before the 07:00 daily bars and the 12:30 UTC mirror to GCP
                           schedule=cron(minute="30", hour="6", week_day="TUE-SAT"),
                           target=invoke(dividends, Duration.hours(2)))
        scheduler.Schedule(self, "MacroSchedule", schedule_name="pm-macro",
                           schedule=cron(minute="0", hour="18", week_day="MON-FRI"),
                           target=invoke(macro, Duration.hours(2)))
        # Budgets can only filter on a cost-allocation tag once it is activated, and
        # AWS only lets you activate it after it has seen the tag on billed resources
        # (up to a day after the first deploy). Re-asserting it daily is free.
        scheduler.Schedule(
            self, "CostTagSchedule", schedule_name="pm-cost-tag",
            schedule=cron(minute="0", hour="7"),
            target=targets.Universal(
                service="costexplorer", action="updateCostAllocationTagsStatus",
                input=scheduler.ScheduleTargetInput.from_object({"CostAllocationTagsStatus": [
                    {"TagKey": PROJECT_TAG[0], "Status": "Active"}]}),
                policy_statements=[iam.PolicyStatement(
                    actions=["ce:UpdateCostAllocationTagsStatus"], resources=["*"])],
                retry_attempts=0,
            ))

        # ---- Failure alarms -> email ------------------------------------ #
        for fn, threshold, label in (
            (token_keeper, 1, "token keeper failed (session renewal or data freshness)"),
            (quotes, 3, "quote collector failed 3+ times in an hour"),
            (end_of_day, 1, "end-of-day bars job failed"),
            (daily_history, 1, "daily bars / earnings job failed"),
            (dividends, 1, "dividends job failed (Yahoo refusing requests?)"),
            (macro, 1, "macro (FRED) job failed"),
        ):
            alarm = cw.Alarm(
                self, f"{fn.node.id}Errors", alarm_name=f"{fn.function_name}-errors",
                alarm_description=f"Portfolio manager: {label}. See /aws/lambda/{fn.function_name}.",
                metric=fn.metric_errors(period=Duration.hours(1), statistic="Sum"),
                threshold=threshold, evaluation_periods=1,
                comparison_operator=cw.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
            )
            alarm.add_alarm_action(cw_actions.SnsAction(topic))

        # ---- Budget on this project's tagged resources only ------------- #
        def notification(kind: str, pct: float) -> budgets.CfnBudget.NotificationWithSubscribersProperty:
            return budgets.CfnBudget.NotificationWithSubscribersProperty(
                notification=budgets.CfnBudget.NotificationProperty(
                    notification_type=kind, comparison_operator="GREATER_THAN",
                    threshold=pct, threshold_type="PERCENTAGE"),
                subscribers=[budgets.CfnBudget.SubscriberProperty(
                    subscription_type="SNS", address=topic.topic_arn)],
            )

        budgets.CfnBudget(
            self, "Budget",
            budget=budgets.CfnBudget.BudgetDataProperty(
                budget_name="portfolio-manager-data",
                budget_type="COST", time_unit="MONTHLY",
                budget_limit=budgets.CfnBudget.SpendProperty(amount=MONTHLY_BUDGET_USD, unit="USD"),
                cost_filters={"TagKeyValue": [f"user:{PROJECT_TAG[0]}${PROJECT_TAG[1]}"]},
            ),
            notifications_with_subscribers=[
                notification("ACTUAL", 50),       # $5 spent
                notification("ACTUAL", 100),      # $10 spent
                notification("FORECASTED", 100),  # on track to exceed $10
            ],
        )

        # ---- Query layer: Glue catalog + Athena ------------------------- #
        database = glue.CfnDatabase(self, "Database", catalog_id=self.account,
                                    database_input=glue.CfnDatabase.DatabaseInputProperty(
                                        name="pm_lake",
                                        description="Portfolio manager market-data lake"))
        loc = f"s3://{bucket.bucket_name}"

        def table(name: str, columns: list[tuple[str, str]], *, partitioned: bool,
                  description: str) -> glue.CfnTable:
            params = {"classification": "parquet", "parquet.compression": "SNAPPY"}
            if partitioned:
                params.update({
                    "projection.enabled": "true",
                    "projection.dt.type": "date",
                    "projection.dt.format": "yyyy-MM-dd",
                    "projection.dt.range": f"{PARTITIONS_FROM},NOW",
                    "projection.dt.interval": "1",
                    "projection.dt.interval.unit": "DAYS",
                    "storage.location.template": f"{loc}/{name}/dt=${{dt}}/",
                })
            t = glue.CfnTable(
                self, f"{name}Table", catalog_id=self.account, database_name="pm_lake",
                table_input=glue.CfnTable.TableInputProperty(
                    name=name, description=description, table_type="EXTERNAL_TABLE",
                    parameters=params,
                    partition_keys=[glue.CfnTable.ColumnProperty(name="dt", type="string")]
                    if partitioned else None,
                    storage_descriptor=glue.CfnTable.StorageDescriptorProperty(
                        location=f"{loc}/{name}/",
                        columns=[glue.CfnTable.ColumnProperty(name=c, type=t_) for c, t_ in columns],
                        input_format="org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat",
                        output_format=(
                            "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat"),
                        serde_info=glue.CfnTable.SerdeInfoProperty(
                            serialization_library=(
                                "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe")),
                    ),
                ),
            )
            t.node.add_dependency(database)
            return t

        table("bars_1m", BARS_COLUMNS, partitioned=True,
              description="1-minute regular-session bars, raw prices, dt = US/Eastern date")
        table("quotes", QUOTES_COLUMNS, partitioned=True,
              description="Bid/ask/last snapshots every 5 minutes in market hours")
        table("macro_daily", MACRO_COLUMNS, partitioned=False,
              description="FRED observations with every vintage (realtime_start/end)")
        table("bars_1d", DAILY_COLUMNS, partitioned=False,
              description="Official daily bars since 2016, split-adjusted, rewritten nightly")
        table("earnings", EARNINGS_COLUMNS, partitioned=True,
              description="Earnings dates and EPS as known on each snapshot date (dt)")
        table("universe", UNIVERSE_COLUMNS, partitioned=False,
              description="The collection universe (latest snapshot)")
        table("dividends", DIVIDENDS_COLUMNS, partitioned=False,
              description="Cash dividends since 2016 (ex-date, amount on today's share basis)")

        workgroup = athena.CfnWorkGroup(
            self, "Workgroup", name="pm", state="ENABLED", recursive_delete_option=True,
            description="Portfolio manager queries (1 GB scan cap per query)",
            work_group_configuration=athena.CfnWorkGroup.WorkGroupConfigurationProperty(
                enforce_work_group_configuration=True,
                bytes_scanned_cutoff_per_query=1024 ** 3,
                publish_cloud_watch_metrics_enabled=False,
                engine_version=athena.CfnWorkGroup.EngineVersionProperty(
                    selected_engine_version="Athena engine version 3"),
                result_configuration=athena.CfnWorkGroup.ResultConfigurationProperty(
                    output_location=f"{loc}/athena-results/",
                    encryption_configuration=athena.CfnWorkGroup.EncryptionConfigurationProperty(
                        encryption_option="SSE_S3")),
            ),
        )

        # ---- Read-only access for the GCP mirror (pipeline/gcp) ---------- #
        # Google Storage Transfer assumes this role with its Google identity
        # (web identity federation): no AWS keys are stored in GCP, and only
        # that one Google service agent can assume it.
        if gcp_transfer_subject_id:
            transfer_role = iam.Role(
                self, "GcpTransferRole", role_name="pm-gcp-transfer-reader",
                description="Read-only lake access for the GCP mirror (Google Storage Transfer)",
                assumed_by=iam.WebIdentityPrincipal("accounts.google.com", conditions={
                    "StringEquals": {"accounts.google.com:sub": gcp_transfer_subject_id}}),
            )
            transfer_role.add_to_policy(iam.PolicyStatement(
                actions=["s3:ListBucket", "s3:GetBucketLocation"], resources=[bucket.bucket_arn]))
            transfer_role.add_to_policy(iam.PolicyStatement(
                actions=["s3:GetObject"],
                resources=[f"{bucket.bucket_arn}/{t}/*" for t in (*MIRRORED_TABLES, "snapshots")]))
            CfnOutput(self, "GcpTransferRoleArn", value=transfer_role.role_arn)

        for key, value in {
            "BucketName": bucket.bucket_name,
            "GlueDatabase": "pm_lake",
            "AthenaWorkgroup": workgroup.name,
            "AlertsTopicArn": topic.topic_arn,
            "TokenParameter": TOKEN_PARAMETER,
            "FredKeyParameter": FRED_KEY_PARAMETER,
        }.items():
            CfnOutput(self, key, value=value)
